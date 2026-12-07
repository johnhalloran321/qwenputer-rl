"""Greedy eval over digit-length buckets. Outputs JSON.

    python -m qwenputer_mlx.eval --arm base --lengths 2 3 4 5 6 7 8 9 10 11 12 --n 20 [--adapter DIR] --out res.json
"""
import argparse
import json
import time
from collections import defaultdict

import mlx.core as mx
from mlx.utils import tree_flatten

from . import grpo as G
from . import paths as P
from . import tasks as T


def count_params(model):
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def evaluate(arm, model, tok, problems, max_tokens=384, batch_size=16, params=None, verbose=False, base_cache=None):
    """Greedy decode. Wall-clock is measured per batch (problems are batched, so seconds/problem is
    amortised throughput at `batch_size`; use batch_size=1 for latency).
    FLOPs = 2 * params * tokens; every generated token (incl. chip tokens) costs a full forward."""
    model.eval()
    params = params or count_params(model)
    if base_cache is None:
        base_cache = arm.base_cache(model)
    pc = arm.step_cache(model, base_cache, tok)
    if pc is not None:
        mx.eval([c.state for c in pc])
    stop = arm.stop_ids(tok)
    sampler = arm.make_sampler(0.0)
    rows = []
    chunks = []
    for d in sorted({p["digits"] for p in problems}):  # batch within a length bucket: per-bucket timing
        ps = [p for p in problems if p["digits"] == d]
        chunks += [ps[i:i + batch_size] for i in range(0, len(ps), batch_size)]
    for chunk in chunks:
        prompts = [arm.suffix_ids(tok, p) for p in chunk]
        mx.synchronize()
        t0 = time.perf_counter()
        res = G.generate_tokens(model, stop, prompts, pc, max_tokens, sampler, batch_size=batch_size,
                                copy_fn=arm.copy)
        mx.synchronize()
        dt = time.perf_counter() - t0
        for p, pr, (toks, fin) in zip(chunk, prompts, res):
            text = arm.reward_text(tok, toks)
            _, ok = T.reward(p, text)
            rows.append(dict(digits=p["digits"], op=p["op"], correct=ok, gen_tokens=len(toks),
                             n_chip_tokens=sum(bool(x) for x in (arm.env_fn(toks) or [])),
                             prompt_tokens=len(pr) + arm.static_token_count(), finished=fin,
                             sec=dt / len(chunk), text=text if verbose else text[-120:]))
    by = defaultdict(list)
    for r in rows:
        by[r["digits"]].append(r)

    def summ(rs):
        n, c = len(rs), sum(r["correct"] for r in rs)
        gt, sec = sum(r["gen_tokens"] for r in rs), sum(r["sec"] for r in rs)
        pt = sum(r["prompt_tokens"] for r in rs)
        fl = 2 * params * gt
        return dict(n=n, correct=c, accuracy=c / n, mean_gen_tokens=gt / n, sec_per_problem=sec / n,
                    sec_per_correct=(sec / c if c else None), tokens_per_sec=gt / sec if sec else None,
                    frac_finished=sum(r["finished"] for r in rs) / n,
                    mean_chip_tokens=sum(r["n_chip_tokens"] for r in rs) / n,
                    gen_flops_per_problem=fl / n, gen_flops_per_correct=(fl / c if c else None),
                    total_flops_per_problem=2 * params * (gt + pt) / n)
    out = dict(arm=arm.name, params_active=params, batch_size=batch_size, max_tokens=max_tokens,
               bios_tokens_cached=arm.prefix_token_count(),
               by_length={str(d): summ(rs) for d, rs in sorted(by.items())}, overall=summ(rows),
               by_op={op: summ([r for r in rows if r["op"] == op]) for op in sorted({r["op"] for r in rows})},
               peak_mem_gb=mx.get_peak_memory() / 1e9, rows=rows)
    return out


def print_table(res):
    print("digits    acc   gen_tok  s/prob  s/correct  tok/s")
    for d, r in res["by_length"].items():
        sc = f"{r['sec_per_correct']:.2f}" if r["sec_per_correct"] else "  -"
        print(f"{d:>6} {r['accuracy']:6.2f} {r['mean_gen_tokens']:8.1f} {r['sec_per_problem']:7.2f} {sc:>9} {r['tokens_per_sec']:7.1f}")
    o = res["overall"]
    print(f"overall {o['accuracy']:.3f}  tok/s {o['tokens_per_sec']:.1f}  peak {res['peak_mem_gb']:.1f}GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base", choices=["base", "chip8"])
    ap.add_argument("--model", default=None, help="explicit checkpoint dir (default: <model-dir>/<arm checkpoint>)")
    P.add_path_args(ap)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(T.TRAIN_LENGTHS + T.HELDOUT_LENGTHS))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--system", default=None, help="override base-arm system prompt (e.g. 'exact' for the NUDGE-style prompt)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P.apply_path_args(a)
    from .arms import get_arm
    arm = get_arm(a.arm, a.model)
    if a.system:
        arm.system = a.system
    model, tok = arm.load()
    params = count_params(model)
    if a.adapter:
        import json as _j, pathlib
        cfg = _j.load(open(pathlib.Path(a.adapter) / "adapter_config.json"))
        arm.apply_lora_cfg(model, cfg)
        G.load_adapter_weights(model, a.adapter)
    probs = T.make_eval_set(a.lengths, a.n, ops=tuple(a.ops))
    res = evaluate(arm, model, tok, probs, a.max_tokens or arm.default_max_new, a.batch_size, params)
    print_table(res)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
