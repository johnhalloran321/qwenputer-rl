"""From-scratch GRPO in MLX (LoRA, group sampling, token-level PG, optional env-token mask,
optional prefix cache, optional tiny KL to the frozen base).

Interface (generic over arms):
    load_fn() -> (model, tokenizer)
    prefix_ids: list[int]          token ids prepended to every prompt (e.g. chip BIOS). Their
                                   KV/recurrent state is computed once per step and copied.
    env_token_mask_fn(ids) -> list[bool]/np.ndarray  True = environment token (not trained on).
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

from . import gdn_chunked
from . import tasks as T
from .arms import count_params as arm_count_params

# --------------------------------------------------------------------------- LoRA
def apply_lora(model, rank=16, scale=4.0, dropout=0.0, num_layers=None):
    layers = model.layers
    num_layers = len(layers) if num_layers is None else num_layers
    model.freeze()
    cfg = {"rank": rank, "scale": scale, "dropout": dropout}
    linear_to_lora_layers(model, num_layers, cfg)
    return {"fine_tune_type": "lora", "num_layers": num_layers, "lora_parameters": cfg}


def save_adapters(model, path, config):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    w = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(path / "adapters.safetensors"), w)
    (path / "adapter_config.json").write_text(json.dumps(config))


def load_adapter_weights(model, path):
    model.load_weights(str(Path(path) / "adapters.safetensors"), strict=False)


def _lora_modules(model):
    return [m for _, m in model.named_modules() if hasattr(m, "lora_a") and hasattr(m, "scale")]


class lora_disabled:
    """Context manager: LoRA scale -> 0 (the frozen reference policy)."""
    def __init__(self, model): self.mods = _lora_modules(model)
    def __enter__(self):
        self.old = [m.scale for m in self.mods]
        for m in self.mods: m.scale = 0.0
    def __exit__(self, *a):
        for m, s in zip(self.mods, self.old): m.scale = s


# --------------------------------------------------------------------------- grad checkpointing
_CKPT = {"on": False, "patched": False}


def enable_grad_checkpoint(model):
    """Patch the decoder-layer class once; active only while _CKPT['on'] (never during sampling)."""
    if _CKPT["patched"]:
        return
    cls = type(model.layers[0])
    fn = cls.__call__

    def wrapped(self, *args, **kwargs):
        if not _CKPT["on"]:
            return fn(self, *args, **kwargs)

        def inner(params, *a, **k):
            self.update(params)
            return fn(self, *a, **k)
        return mx.checkpoint(inner)(self.trainable_parameters(), *args, **kwargs)
    cls.__call__ = wrapped
    _CKPT["patched"] = True


# --------------------------------------------------------------------------- caches / generation
def build_prefix_cache(model, prefix_ids):
    """Run prefix once (eval mode, no grad) and return the filled prompt cache (or None)."""
    if not prefix_ids:
        return None
    cache = make_prompt_cache(model)
    step = 2048
    for i in range(0, len(prefix_ids), step):
        model(mx.array(prefix_ids[i:i + step])[None], cache=cache)
        mx.eval([c.state for c in cache])
    return cache


def copy_cache(model, cache, batch=1):
    """Fresh cache with the prefix state copied (and tiled over `batch`)."""
    new = make_prompt_cache(model)
    for n, o in zip(new, cache):
        n.state = [None if x is None else (mx.repeat(x, batch, axis=0) if batch > 1 else x)
                   for x in o.state]
    return new


class _FrozenKV(KVCache):
    """Read-only prefix KV: update_and_fetch returns prefix+new without storing, so the layer is a
    pure function of its inputs (safe under mx.checkpoint and re-entrant across microbatches)."""
    def update_and_fetch(self, keys, values):
        return (mx.concatenate([self.keys[..., :self.offset, :], keys], axis=2),
                mx.concatenate([self.values[..., :self.offset, :], values], axis=2))


class _FrozenArrays(ArraysCache):
    def __setitem__(self, idx, value):
        pass

    def advance(self, n):
        pass


def frozen_cache(model, cache, batch=1):
    """Immutable, batch-tiled copy of the prefix state for the (differentiable) training forward."""
    out = []
    for o in cache:
        st = [None if x is None else (mx.repeat(x, batch, axis=0) if batch > 1 else x) for x in o.state]
        if isinstance(o, KVCache):
            c = _FrozenKV(); c.keys, c.values = st; c.offset = st[0].shape[2]
        else:
            c = _FrozenArrays(size=len(st)); c.cache = st
        out.append(c)
    return out


def generate_tokens(model, stop_ids, prompts, prefix_cache=None, max_tokens=256, sampler=None,
                    batch_size=32, copy_fn=None):
    """Batched sampling. `prompts` = token lists (suffix after any cached prefix).
    Returns list of (token_ids, finished). The stop token, if hit, is the last id."""
    n = len(prompts)
    gen = BatchGenerator(model, stop_tokens=[[t] for t in stop_ids], sampler=sampler,
                         max_tokens=max_tokens, completion_batch_size=min(batch_size, n),
                         prefill_batch_size=min(8, n))
    caches = [copy_fn(prefix_cache) for _ in prompts] if prefix_cache is not None else None
    uids = gen.insert(prompts, [max_tokens] * n, caches=caches)
    out = {u: [] for u in uids}
    fin = {u: False for u in uids}
    while True:
        rs = gen.next_generated()
        if not rs:
            break
        for r in rs:
            out[r.uid].append(r.token)
            if r.finish_reason == "stop":
                fin[r.uid] = True
    gen.close()
    return [(out[u], fin[u]) for u in uids]


# --------------------------------------------------------------------------- loss
def _head(model):
    lm = getattr(model, "language_model", model)
    inner = lm.model
    if hasattr(lm, "lm_head"):
        return inner, lm.lm_head
    return inner, inner.embed_tokens.as_linear


def token_logps(model, inputs, targets, start, sel, cache=None):
    """log p(target) at the selected (flat) positions of inputs[:, start:] only. `sel` = int array of
    indices into the flattened [B*(L-start)] grid (logits are 250k wide, so only train positions are
    materialised)."""
    inner, head = _head(model)
    h = inner(inputs, cache=cache)[:, start:]
    h = h.reshape(-1, h.shape[-1])[sel]
    tg = targets[:, start:].reshape(-1)[sel]
    logits = head(h).astype(mx.float32)
    return mx.take_along_axis(logits, tg[:, None], axis=-1)[:, 0] - mx.logsumexp(logits, axis=-1)


def make_loss_fn(start, kl_coef):
    def loss_fn(model, inputs, targets, sel, row_adv, ref, norm, cache):
        lp = token_logps(model, inputs, targets, start, sel, cache)
        per_tok = -row_adv * lp
        if kl_coef > 0:  # k3 estimator, ref/lp are log-probs of sampled tokens
            d = ref - lp
            per_tok = per_tok + kl_coef * (mx.exp(d) - d - 1)
        return per_tok.sum() / norm
    return loss_fn


# --------------------------------------------------------------------------- trainer
class GRPOTrainer:
    def __init__(self, arm, out_dir, lr=1e-5, rank=16, lora_scale=4.0, group_size=8, prompts_per_step=4,
                 temp=1.0, top_p=1.0, max_new_tokens=256, micro_batch=8, kl_coef=0.0,
                 grad_clip=1.0, grad_checkpoint=True, format_bonus=0.0, train_lengths=T.TRAIN_LENGTHS,
                 ops=("add", "sub", "mul"), seed=0, adapter_path=None, weight_decay=0.0, rollout_chunk=0):
        mx.random.seed(seed)
        gdn_chunked.patch()  # fast, low-memory differentiable linear-attention for training
        self.arm = arm
        self.rollout_chunk = rollout_chunk
        self.model, self.tok = arm.load()
        self.params_base = arm_count_params(self.model)  # before LoRA: used for FLOPs
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.G, self.P, self.temp, self.top_p = group_size, prompts_per_step, temp, top_p
        self.max_new, self.mb, self.kl_coef = max_new_tokens, micro_batch, kl_coef
        self.grad_clip, self.fmt_bonus = grad_clip, format_bonus
        self.lora_cfg = arm.setup_lora(self.model, rank, lora_scale)
        if adapter_path:
            load_adapter_weights(self.model, adapter_path)
        self.ckpt = grad_checkpoint
        if self.ckpt:
            enable_grad_checkpoint(self.model)
        self.opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
        self.sampler = T.ProblemSampler(seed, train_lengths, ops)
        self.step_i = 0
        self.base_cache = arm.base_cache(self.model)
        self.log_f = open(self.out / "train_log.jsonl", "a")
        n = sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))
        print(f"[grpo] arm={arm.name} trainable LoRA params: {n/1e6:.2f}M  params(base)={self.params_base/1e6:.1f}M "
              f"ckpt={self.ckpt}", flush=True)

    def prefix_cache(self):
        self.model.eval()
        return self.arm.step_cache(self.model, self.base_cache, self.tok)

    # -- one rollout phase
    def rollout(self, problems):
        self.model.eval()
        pc = self.prefix_cache()
        mx.eval([c.state for c in pc]) if pc is not None else None
        prompts, meta = [], []
        for pi, p in enumerate(problems):
            ids = self.arm.suffix_ids(self.tok, p)
            for _ in range(self.G):
                prompts.append(ids); meta.append(pi)
        t0 = time.time()
        ck = self.rollout_chunk or len(prompts)
        res = []
        for i in range(0, len(prompts), ck):  # chunked to bound memory (per-sequence KV/state copies)
            res += generate_tokens(self.model, self.arm.stop_ids(self.tok), prompts[i:i + ck], pc, self.max_new,
                                   self.arm.make_sampler(self.temp, self.top_p), batch_size=ck,
                                   copy_fn=self.arm.copy)
            mx.clear_cache()
        gen_t = time.time() - t0
        samples = []
        for ids, pi, (toks, fin) in zip(prompts, meta, res):
            text = self.arm.reward_text(self.tok, toks)
            r, ok = T.reward(problems[pi], text, fin, self.fmt_bonus)
            samples.append(dict(prompt=ids, comp=toks, finished=fin, reward=r, correct=ok, pi=pi, text=text))
        return samples, gen_t, pc

    def advantages(self, samples, n_prob):
        for pi in range(n_prob):
            g = [s for s in samples if s["pi"] == pi]
            r = np.array([s["reward"] for s in g], dtype=np.float32)
            a = (r - r.mean()) / (r.std() + 1e-4)
            for s, ai in zip(g, a):
                s["adv"] = float(ai) if r.std() > 1e-6 else 0.0

    def _batch(self, group):
        """Right-padded arrays for a microbatch of samples sharing the same prompt length.
        Returns inputs, targets, selected flat positions (train tokens), per-position advantage, start."""
        plen = len(group[0]["prompt"])
        seqs = [s["prompt"] + s["comp"] for s in group]
        L = max(len(x) for x in seqs)
        inp = np.zeros((len(seqs), L - 1), np.int32); tgt = np.zeros_like(inp)
        msk = np.zeros(inp.shape, bool)
        for i, (s, x) in enumerate(zip(group, seqs)):
            inp[i, :len(x) - 1] = x[:-1]; tgt[i, :len(x) - 1] = x[1:]
            m = np.ones(len(s["comp"]), bool)
            if self.arm.env_fn(s["comp"]) is not None:
                m[np.asarray(self.arm.env_fn(s["comp"]), bool)] = False
            msk[i, plen - 1:plen - 1 + len(m)] = m
        start = plen - 1
        m = msk[:, start:]
        sel = np.flatnonzero(m.reshape(-1))
        rows = sel // m.shape[1]
        adv = np.array([g_["adv"] for g_ in group], np.float32)[rows]
        return inp, tgt, sel.astype(np.int32), adv, start

    def train_step(self, samples, prefix_cache):
        train = [s for s in samples if s["adv"] != 0.0]
        if not train:
            return 0.0, 0.0, 0
        # group by prompt length so each microbatch shares the start offset (logits from `start`)
        train.sort(key=lambda s: (len(s["prompt"]), len(s["comp"])))
        mbs = []
        for s in train:
            if mbs and len(mbs[-1]) < self.mb and len(mbs[-1][0]["prompt"]) == len(s["prompt"]):
                mbs[-1].append(s)
            else:
                mbs.append([s])
        batches = [self._batch(g) for g in mbs]
        norm = max(1.0, float(sum(len(b[2]) for b in batches)))
        self.model.train()
        _CKPT["on"] = self.ckpt
        acc, total, ntok = None, 0.0, 0
        for g, (inp, tgt, sel, adv, start) in zip(mbs, batches):
            if len(sel) == 0:
                continue
            inp, tgt, sel, adv = mx.array(inp), mx.array(tgt), mx.array(sel), mx.array(adv)
            B = len(g)
            ref = mx.zeros((len(sel),))
            if self.kl_coef > 0:
                with lora_disabled(self.model):
                    c = frozen_cache(self.model, prefix_cache, B) if prefix_cache is not None else None
                    ref = mx.stop_gradient(token_logps(self.model, inp, tgt, start, sel, c))
            cache = frozen_cache(self.model, prefix_cache, B) if prefix_cache is not None else None
            lf = make_loss_fn(start, self.kl_coef)
            vg = nn.value_and_grad(self.model, lf)
            loss, grads = vg(self.model, inp, tgt, sel, adv, ref, norm, cache)
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
            mx.eval(loss, acc)
            total += loss.item(); ntok += len(sel)
            del grads, loss
            mx.clear_cache()
        _CKPT["on"] = False
        if acc is None:
            return 0.0, 0.0, 0
        acc, gn = optim.clip_grad_norm(acc, self.grad_clip)
        self.opt.update(self.model, acc)
        mx.eval(self.model.trainable_parameters(), self.opt.state)
        return total, float(gn.item()), ntok

    def step(self):
        t0 = time.time()
        mx.reset_peak_memory()
        problems = self.sampler.sample(self.P)
        samples, gen_t, pc = self.rollout(problems)
        self.advantages(samples, len(problems))
        t1 = time.time(); peak_gen = mx.get_peak_memory() / 1e9; mx.reset_peak_memory()
        loss, gn, ntok = self.train_step(samples, pc)
        t2 = time.time()
        self.step_i += 1
        rew = [s["reward"] for s in samples]
        rec = dict(step=self.step_i, loss=loss, grad_norm=gn, reward=float(np.mean(rew)),
                   acc=float(np.mean([s["correct"] for s in samples])),
                   frac_groups_signal=float(np.mean([any(s["adv"] != 0 for s in samples if s["pi"] == i) for i in range(len(problems))])),
                   mean_gen_tokens=float(np.mean([len(s["comp"]) for s in samples])),
                   frac_finished=float(np.mean([s["finished"] for s in samples])),
                   train_tokens=ntok, t_gen=gen_t, t_train=t2 - t1, t_step=t2 - t0,
                   gen_tokens_total=int(sum(len(s["comp"]) for s in samples)),
                   peak_gen_gb=peak_gen, peak_train_gb=mx.get_peak_memory() / 1e9)
        self.log_f.write(json.dumps(rec) + "\n"); self.log_f.flush()
        mx.clear_cache()
        return rec

    def save(self, name="adapters"):
        save_adapters(self.model, self.out / name, self.lora_cfg)

    def train(self, steps, save_every=0):
        while self.step_i < steps:
            r = self.step()
            print("[grpo] step {step} loss {loss:.4f} gn {grad_norm:.2f} acc {acc:.3f} tok {mean_gen_tokens:.0f} "
                  "gen {t_gen:.1f}s train {t_train:.1f}s peak gen/train {peak_gen_gb:.1f}/{peak_train_gb:.1f}GB".format(**r), flush=True)
            if save_every and self.step_i % save_every == 0:
                self.save(f"step_{self.step_i}")
        self.save()
