"""Run the 'Qwenputer' merged Qwen3.5-0.8B + CHIP-8 checkpoint under MLX (mlx-lm 0.31.x).

API
    load_merged(path)                 -> (model, tokenizer)    text-only, bf16 weights, fp32 norms
    bios_prefix_ids(path)             -> list[int]             BIOS boot record as chip token ids
    is_chip_token(id, path=None)      -> bool                  id >= chip_token_offset
    prefill_prefix_cache(model, ids)  -> prompt cache          reusable (use copy_cache() per rollout)
    copy_cache(cache)                 -> independent copy of a prompt cache
    build_prompt_ids(tok, question, system=NUDGE, tools=TOOLS) -> list[int]  (WITHOUT bios prefix)
    generate_ids(model, ids, cache=None, max_new=..., ...)       -> list[int] greedy / sampled
    hidden_states(model, ids, cache=None) / token_logits(model, h) : training helpers
    lora_setup(model, rank=8, ...)    -> freeze all, LoRA on Qwen layers only

Why a custom module instead of stock mlx_lm qwen3_5: the merged layer stack is
[15 chip linear-attn layers] + [Qwen's 24 layers] so ``(i+1) % full_attention_interval`` is wrong; the
circuit also needs more precision than stock mlx-lm uses in the gated-delta layer (HF reference
semantics: l2norm eps is added to the *sum* of squares, norm gains kept in fp32 as (1+w), g/beta in
fp32, state in fp32).  We subclass mlx_lm's classes; nothing in site-packages is edited.
"""
from __future__ import annotations

import copy
import glob
import json
import sys
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_5 as q35
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel, gated_delta_ops

from . import paths as _paths

# Defaults are resolved at import time from QWENPUTER_MODELS_DIR / QWENPUTER_UPSTREAM_DIR (see paths.py).
DEFAULT_PATH = _paths.models_dir() / _paths.CHIP_NAME
UPSTREAM = _paths.upstream_dir()  # checkout of the upstream qwenputer repo (provides the `chipformer` package)

IM_END = 248046
IM_START = 248045
ENDOFTEXT = 248044
BAN_IDS = (IM_START, ENDOFTEXT)  # generation_config bad_words_ids

# Behavioural switches (module level so tests can flip them).
CHUNKED_TRAIN = True  # use gdn_chunked in training for the (trainable) Qwen GDN layers
PRECISE_GDN = True  # use the HF-semantics path below (False = stock mlx_lm GatedDeltaNet)
# l2: 'stock' (mx.fast.rms_norm, bf16) | 'fp32' (HF formula in fp32) | 'hfbf16' (HF formula with torch-bf16 rounding)
CFG = {"l2": "hfbf16", "kernel_fp32": True}


def _l2norm_hf(x, eps=1e-6):
    mode = CFG["l2"]
    if mode == "fp32":
        x = x.astype(mx.float32)
    # in 'hfbf16' mode every op below rounds to x.dtype (bf16), like torch's bf16 l2norm
    return x * mx.rsqrt((x * x).sum(-1, keepdims=True) + eps)


class MergedGatedDeltaNet(q35.GatedDeltaNet):
    """GatedDeltaNet with HF-reference numerics (needed for the chip layers)."""

    def __call__(self, inputs, mask=None, cache=None):
        if not PRECISE_GDN:
            return super().__call__(inputs, mask, cache)
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        scale = self.head_k_dim ** -0.5
        if CFG["l2"] == "stock":
            q = (scale ** 2) * mx.fast.rms_norm(q, None, 1e-6)
            k = scale * mx.fast.rms_norm(k, None, 1e-6)
        else:
            q = _l2norm_hf(q).astype(mx.float32) * scale  # HF: scale applied in fp32 after the bf16 l2norm
            k = _l2norm_hf(k)
        if CFG["kernel_fp32"]:
            q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
        beta = mx.sigmoid(b)
        if CFG["kernel_fp32"]:
            beta = beta.astype(mx.float32)
        g_log = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        g = mx.exp(g_log)
        state = cache[1] if cache else None
        if state is None:
            state = mx.zeros((B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)
        if self.training and not getattr(self, "is_chip", False) and mask is None and S >= 2 and CHUNKED_TRAIN:
            # differentiable chunked kernel (Qwen layers only; chip layers are frozen -> Metal kernel)
            Hk, Hv = q.shape[-2], v.shape[-2]
            if Hv // Hk > 1:
                q = mx.repeat(q, Hv // Hk, -2); k = mx.repeat(k, Hv // Hk, -2)
            from . import gdn_chunked
            out, state = gdn_chunked.chunk_gated_delta(q, k, v, g_log, beta, state)
        elif (self.training and not getattr(self, "is_chip", False)) or mx.default_device() != mx.gpu:
            out, state = gated_delta_ops(q, k, v, g, beta, state, mask)
        else:
            out, state = gated_delta_kernel(q, k, v, g, beta, state, mask)
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = self.norm(out.astype(inputs.dtype), z)
        return self.out_proj(out.reshape(B, S, -1))


class MergedRMSNorm(nn.RMSNorm):
    """RMSNorm with fp32 (1+w) gain; output cast back to the input dtype like HF (`output.type_as(x)`).
    (mx.fast.rms_norm with an fp32 weight returns fp32, which would silently make the whole residual
    stream fp32.)"""

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps).astype(x.dtype)


class MergedDecoderLayer(nn.Module):
    def __init__(self, args: q35.TextModelArgs, is_linear: bool):
        super().__init__()
        self.is_linear = is_linear
        if is_linear:
            self.linear_attn = MergedGatedDeltaNet(args)
        else:
            self.self_attn = q35.Attention(args)
            hd = self.self_attn.head_dim
            self.self_attn.q_norm = MergedRMSNorm(hd, eps=args.rms_norm_eps)
            self.self_attn.k_norm = MergedRMSNorm(hd, eps=args.rms_norm_eps)
        self.input_layernorm = MergedRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = MergedRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp = q35.MLP(args.hidden_size, args.intermediate_size)

    def __call__(self, x, mask=None, cache=None):
        h_in = self.input_layernorm(x)
        r = self.linear_attn(h_in, mask, cache) if self.is_linear else self.self_attn(h_in, mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class MergedTextInner(nn.Module):
    def __init__(self, args, layer_types):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [MergedDecoderLayer(args, t == "linear_attention") for t in layer_types]
        self.norm = MergedRMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.act_dtype = mx.bfloat16
        self.ssm_idx = next(i for i, l in enumerate(self.layers) if l.is_linear)
        self.fa_idx = next(i for i, l in enumerate(self.layers) if not l.is_linear)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        h = h.astype(self.act_dtype)
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
        return self.norm(h)


class MergedTextModel(nn.Module):
    def __init__(self, args, layer_types):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MergedTextInner(args, layer_types)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        return self.model.embed_tokens.as_linear(h)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.layers]


class MergedModel(nn.Module):
    def __init__(self, text_config: dict, meta: dict):
        super().__init__()
        self.meta = meta
        self.chip_layers = meta["chip_layers"]
        self.chip_token_offset = meta["chip_token_offset"]
        args = q35.TextModelArgs.from_dict(text_config)
        self.language_model = MergedTextModel(args, text_config["layer_types"])
        for l in self.layers[: self.chip_layers]:  # frozen, no grads needed: keep the fast Metal kernel in train mode
            if l.is_linear:
                l.linear_attn.is_chip = True

    def __call__(self, inputs, cache=None, input_embeddings=None):
        return self.language_model(inputs, cache=cache, input_embeddings=input_embeddings)

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()


def _sanitize(weights: dict, drop_visual=True, mlx_layout=False) -> dict:
    """HF -> MLX: names, conv1d layout, zero-centred norms (+1 in fp32), fp32 A_log/dt_bias.
    mlx_layout=True: names/conv layout are already MLX's (export_mlx.py output, marked by mlx_export.json);
    only the norm +1 / fp32 casts are applied."""
    out = {}
    norm_sfx = (".input_layernorm.weight", ".post_attention_layernorm.weight", "language_model.norm.weight",
                ".q_norm.weight", ".k_norm.weight")
    for k, v in weights.items():
        if not mlx_layout:
            if k.startswith("mtp.") or ".mtp." in k or k.startswith("model.visual") or k == "lm_head.weight":
                continue
            k = k.replace("model.language_model.", "language_model.model.", 1)
        if not mlx_layout and "conv1d.weight" in k and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)
        if any(k.endswith(s) for s in norm_sfx):
            v = v.astype(mx.float32) + 1.0  # HF: output * (1 + w.float()), never rounded to bf16
        elif k.endswith("A_log") or k.endswith("dt_bias"):
            v = v.astype(mx.float32)
        out[k] = v
    return out


def load_merged(path=DEFAULT_PATH, lazy=False, act_dtype=mx.bfloat16):
    """-> (model, tokenizer).  bf16 matmul weights, fp32 norm gains / A_log / dt_bias."""
    from transformers import AutoTokenizer

    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    meta = json.loads((path / "chipformer.json").read_text())
    tcfg = dict(cfg["text_config"])
    tcfg["model_type"] = "qwen3_5_text"
    tcfg.setdefault("tie_word_embeddings", True)
    model = MergedModel(tcfg, meta)
    w = {}
    for f in sorted(glob.glob(str(path / "*.safetensors"))):
        w.update(mx.load(f))
    # exported dirs (export_mlx.py) already use MLX names/conv layout; plain HF dirs are converted here
    w = _sanitize(w, mlx_layout=(path / "mlx_export.json").exists())
    model.load_weights(list(w.items()), strict=True)
    model.language_model.model.act_dtype = act_dtype
    if not lazy:
        mx.eval(model.parameters())
    return model, AutoTokenizer.from_pretrained(path)


# ------------------------------------------------------------------ BIOS / chip tokens
_META: dict = {}


def _meta(path=None) -> dict:
    p = str(path or DEFAULT_PATH)
    if p not in _META:
        _META[p] = json.loads((Path(p) / "chipformer.json").read_text())
    return _META[p]


def bios_prefix_ids(path=DEFAULT_PATH) -> list[int]:
    """The BIOS boot record as token ids (~5k chip tokens).  Needs upstream repo importable."""
    _paths.ensure_upstream()
    from chipformer.q35.lib import bcd
    from chipformer.ref.emu import Chip8
    from chipformer.trace import boot_tokens

    off = _meta(path)["chip_token_offset"]
    return [t + off for t in boot_tokens(Chip8(bcd.ROM, bcd.QUIRKS).cells)]


def is_chip_token(i: int, path=None) -> bool:
    return i >= _meta(path)["chip_token_offset"]


# ------------------------------------------------------------------ prompts
def _demo():
    _paths.ensure_upstream()
    from chipformer.q35 import demo

    return demo


def build_prompt_ids(tok, question: str, system: Optional[str] = "NUDGE", tools="TOOLS") -> list[int]:
    """Chat-template ids (no BIOS prefix).  Defaults: upstream NUDGE system prompt + mul/add/sub/div/mod/gcd tools."""
    d = _demo()
    system = d.NUDGE if system == "NUDGE" else system
    tools = d.TOOLS if tools == "TOOLS" else tools
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True, return_dict=True)["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def static_prompt_ids(tok, system="NUDGE", tools="TOOLS") -> list[int]:
    """Token ids of the chat prompt that precede the user's question (identical for every question):
    system + tool declarations + '<|im_start|>user\\n'.  Cache them after the BIOS with
    prefill_prefix_cache(model, static, cache=copy_cache(bios_cache)); then feed only build_prompt_ids()[len(static):]."""
    a = build_prompt_ids(tok, "1 + 1", system, tools)
    b = build_prompt_ids(tok, "zebra quux 987", system, tools)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


# ------------------------------------------------------------------ caches / generation
def prefill_prefix_cache(model, ids, chunk=1024, cache=None):
    """Run `ids` (BIOS prefix) through the model without computing logits; return the prompt cache.
    Pass `cache=copy_cache(bios_cache)` to extend a cached prefix (e.g. with the static system/tools prompt)."""
    cache = model.make_cache() if cache is None else cache
    inner = model.language_model.model
    x = mx.array(ids)[None]
    for s in range(0, x.shape[1], chunk):
        inner(x[:, s:s + chunk], cache)
        mx.eval([c.state for c in cache])
    return cache


def copy_cache(cache):
    """Independent copy (mx arrays are immutable, so sharing the arrays is safe; KV buffers are
    sliced to the used length so a later in-place update cannot touch the original)."""
    out = []
    for c in cache:
        if isinstance(c, KVCache):
            n = KVCache()
            if c.keys is not None:
                n.keys = c.keys[..., : c.offset, :]
                n.values = c.values[..., : c.offset, :]
                n.offset = c.offset
            out.append(n)
        else:
            n = ArraysCache(size=len(c.cache))
            n.cache = list(c.cache)
            out.append(n)
    return out


def generate_ids(model, ids, cache=None, max_new=1500, temperature=0.0, stop=(IM_END,), ban=BAN_IDS,
                 key=None, return_logprobs=False):
    """Decode from prompt `ids` (continuing `cache`, which is mutated; pass copy_cache(prefix))."""
    if cache is None:
        cache = model.make_cache()
    out, lps = [], []
    x = mx.array(ids)[None]
    inner = model.language_model.model
    emb = inner.embed_tokens
    V = emb.weight.shape[0]
    bias = mx.zeros((V,), dtype=mx.float32)
    for bid in ban:
        bias = bias + mx.where(mx.arange(V) == bid, -1e9, 0.0)
    pos = 0
    while x.shape[1] - pos > 1024:  # chunk long prompts: bounds peak memory
        inner(x[:, pos:pos + 1024], cache)
        mx.eval([c.state for c in cache])
        pos += 1024
    x = x[:, pos:]
    for _ in range(max_new):
        h = inner(x, cache)[:, -1, :]
        logits = emb.as_linear(h).astype(mx.float32) + bias
        if temperature > 0:
            nxt = mx.random.categorical(logits / temperature, key=key)
        else:
            nxt = mx.argmax(logits, axis=-1)
        if return_logprobs:
            lps.append(logits[0, nxt[0]] - mx.logsumexp(logits[0]))
        mx.async_eval(nxt)
        t = int(nxt.item())
        out.append(t)
        if t in stop:
            break
        x = nxt.reshape(1, 1)
    return (out, [float(l) for l in lps]) if return_logprobs else out


# ------------------------------------------------------------------ training helpers
def hidden_states(model, ids, cache=None):
    """Final-normed hidden states [B,T,D] for ids [B,T] (or [T]); no logits (they are 257k wide)."""
    x = mx.array(ids) if not isinstance(ids, mx.array) else ids
    if x.ndim == 1:
        x = x[None]
    return model.language_model.model(x, cache)


def token_logits(model, h):
    """Tied-embedding logits for hidden states h (select positions first to save memory)."""
    return model.language_model.model.embed_tokens.as_linear(h)


from mlx_lm.tuner.lora import LoRALinear


class MaskedLoRALinear(LoRALinear):
    """LoRA restricted to Qwen's own hidden dims [0, d0): the delta never reads or writes the chip /
    ballast / code dims (dims >= d0).  Without this, grads on lora_b rows >= d0 are ~1e8 (the final norm
    gain on the code/tau dims is 2^20..2^60) and one Adam step destroys the circuit."""

    d0 = 1024

    def __call__(self, x):
        y = self.linear(x)
        n_in, n_out = self.lora_a.shape[0], self.lora_b.shape[1]
        if n_in > self.d0:
            x = x * (mx.arange(n_in) < self.d0).astype(x.dtype)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        if n_out > self.d0:
            z = z * (mx.arange(n_out) < self.d0).astype(z.dtype)
        return y + (self.scale * z).astype(x.dtype)


def lora_setup(model, rank=8, scale=20.0, dropout=0.0, keys=None):
    """Freeze everything, put LoRA on the Qwen layers only (index >= chip_layers). Returns #trainable params."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    n_qwen = len(model.layers) - model.chip_layers
    cfg = {"rank": rank, "scale": scale, "dropout": dropout}
    if keys is None:
        keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    cfg["keys"] = keys
    linear_to_lora_layers(model, n_qwen, cfg)
    d0 = model.meta["chip_dims_offset"]
    for l in model.layers[model.chip_layers:]:
        for _, m in l.named_modules():
            if isinstance(m, LoRALinear):
                m.__class__ = MaskedLoRALinear
                m.d0 = d0
    from mlx.utils import tree_flatten

    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
