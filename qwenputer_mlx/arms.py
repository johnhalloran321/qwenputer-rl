"""Arm definitions: everything that differs between arm A (plain Qwen3.5-0.8B) and arm B (merged CHIP-8)."""
import contextlib
import copy
import os
import sys

import mlx.core as mx
from mlx.utils import tree_flatten

from . import tasks as T

from . import paths as P


def default_path(arm: str) -> str:
    """Resolved at call time so QWENPUTER_MODELS_DIR / --model-dir take effect."""
    return str(P.models_dir() / (P.BASE_NAME if arm == "base" else P.CHIP_NAME))


def count_params(model):
    return sum(v.size for _, v in tree_flatten(model.parameters()))


class BaseArm:
    name = "base"
    system = "base"
    default_max_new = 256

    def __init__(self, path=None):
        self.path = path or default_path("base")

    def load(self):
        from mlx_lm import load
        return load(self.path)

    def setup_lora(self, model, rank, scale):
        from . import grpo as G
        return G.apply_lora(model, rank, scale)

    def apply_lora_cfg(self, model, cfg):
        from . import grpo as G
        G.apply_lora(model, cfg["lora_parameters"]["rank"], cfg["lora_parameters"]["scale"], 0.0, cfg["num_layers"])

    def stop_ids(self, tok):
        e = tok.eos_token_ids
        return list(e) if not isinstance(e, int) else [e]

    def base_cache(self, model):  # expensive, adapter-independent part of the prefix
        return None

    def step_cache(self, model, base, tok):  # rebuilt after every optimizer step
        return None

    def copy(self, cache):
        return None

    def suffix_ids(self, tok, problem):
        return T.build_prompt_ids(tok, problem, self.system)

    def hinted(self, hint):
        """Shallow copy of this arm whose system prompt has `hint` appended (prompt-only control; same weights)."""
        if not hint or not hint.strip():
            raise ValueError("empty system hint")
        a = copy.copy(self)
        a.system = T.SYSTEM_PROMPTS.get(self.system, self.system) + " " + hint.strip()
        return a

    def prefix_token_count(self):  # one-off cached tokens (not counted per problem)
        return 0

    def static_token_count(self):
        return 0

    def env_fn(self, ids):
        return None

    def make_sampler(self, temp, top_p=1.0):
        if temp <= 0:
            return None
        from mlx_lm.sample_utils import make_sampler
        return make_sampler(temp=temp, top_p=top_p)

    def reward_text(self, tok, comp):
        stop = set(self.stop_ids(tok))
        return tok.decode([t for t in comp if t not in stop])


class ChipArm(BaseArm):
    name = "chip8"
    system = "nudge+tools"
    default_max_new = 1500
    system_text = None   # None -> upstream NUDGE; set by hinted()
    _static = None
    _bios = None

    def __init__(self, path=None):
        from . import merged_mlx as MM
        self.MM = MM
        self.path = path or default_path("chip8")
        self._bios = None
        self._static = None
        self.off = MM._meta(self.path)["chip_token_offset"]

    def load(self):
        return self.MM.load_merged(self.path)

    def setup_lora(self, model, rank, scale):
        n = self.MM.lora_setup(model, rank=rank, scale=scale)
        return {"fine_tune_type": "lora_masked_chip8", "num_layers": len(model.layers) - model.chip_layers,
                "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.0}, "n_params": n}

    def apply_lora_cfg(self, model, cfg):
        lp = cfg["lora_parameters"]
        self.MM.lora_setup(model, rank=lp["rank"], scale=lp["scale"])

    def stop_ids(self, tok):
        return [self.MM.IM_END]

    def bios(self):
        if self._bios is None:
            self._bios = self.MM.bios_prefix_ids(self.path)
        return self._bios

    def static(self, tok):
        if self._static is None:
            self._static = (self.MM.static_prompt_ids(tok) if self.system_text is None
                            else self.MM.static_prompt_ids(tok, system=self.system_text))
        return self._static

    def base_cache(self, model):
        """BIOS cache, computed with the LoRA delta switched off (adapter-independent, so identical
        in training, rollouts and eval)."""
        from . import grpo as G
        mods = G._lora_modules(model)
        old = [m.scale for m in mods]
        for m in mods:
            m.scale = 0.0
        try:
            return self.MM.prefill_prefix_cache(model, self.bios())
        finally:
            for m, s in zip(mods, old):
                m.scale = s

    def step_cache(self, model, base, tok):
        return self.MM.prefill_prefix_cache(model, self.static(tok), cache=self.MM.copy_cache(base))

    def copy(self, cache):
        return self.MM.copy_cache(cache)

    def suffix_ids(self, tok, problem):
        ids = (self.MM.build_prompt_ids(tok, problem["question"]) if self.system_text is None
               else self.MM.build_prompt_ids(tok, problem["question"], system=self.system_text))
        st = self.static(tok)
        assert ids[:len(st)] == st
        return ids[len(st):]

    def hinted(self, hint):
        """Copy of this arm whose system prompt is NUDGE + ' ' + hint. Shares the (system-independent) BIOS prefix,
        gets its own static-prompt cache, so the standard arm's cache is never polluted. Same weights."""
        if not hint or not hint.strip():
            raise ValueError("empty system hint")
        self.bios()
        a = copy.copy(self)
        base = self.system_text if self.system_text is not None else self.MM._demo().NUDGE
        a.system_text = base + " " + hint.strip()
        a._static = None
        return a

    def prefix_token_count(self):
        return len(self.bios())

    def static_token_count(self):
        return len(self._static or [])

    def env_fn(self, ids):
        return [t >= self.off for t in ids]

    def make_sampler(self, temp, top_p=1.0):
        """Qwen-owned positions are sampled at `temp`; wherever the model's argmax is a chip token the
        (near-deterministic) circuit token is taken greedily, and chip ids can never be sampled
        from a text position. <|im_start|>/<|endoftext|> are banned (generation_config bad_words)."""
        off, ban = self.off, list(self.MM.BAN_IDS)
        cache = {}

        def sampler(logprobs):
            V = logprobs.shape[-1]
            ar = mx.arange(V)
            if "b" not in cache:
                b = mx.zeros((V,), dtype=logprobs.dtype)
                for i in ban:
                    b = b + mx.where(ar == i, -1e9, 0.0)
                cache["b"] = b
            lp = logprobs + cache["b"]
            am = mx.argmax(lp, axis=-1)
            if temp <= 0:
                return am
            txt = mx.where(ar >= off, -1e9, lp)
            samp = mx.random.categorical(txt * (1.0 / temp))
            return mx.where(am >= off, am, samp)
        return sampler

    def reward_text(self, tok, comp):
        body = [t for t in comp if t < self.off and t != self.MM.IM_END]
        text = tok.decode(body)
        k = text.rfind("</tool_response>")
        if k < 0:
            return text
        tail = text[k + len("</tool_response>"):]
        if T.extract_answer(tail) is None:  # model stopped right after the tool result: use it
            return text[:k]
        return tail


def get_arm(name, path=None):
    return BaseArm(path) if name == "base" else ChipArm(path)
