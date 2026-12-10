"""Run the in-context-learning experiment for ONE model (GPU, MLX).

    PYTHONPATH=. python -m qwenputer_mlx.run_icl --model {pre,v1,curr,singles} --model-dir ../models \\
        --upstream-dir ../src/qwenputer-main [--out-dir results/icl/raw] [--split test|dev] [--cells F1_k0 ...]

Greedy decoding, chip8 arm with the standard system prompt (no hint). One JSON file per cell
(<out>/<model>/<cell>.json = {meta, rows}); a half-finished cell keeps <cell>.partial.json (one write per batch), and
re-running resumes from it. A cell file is reused only if the problem set (sha), adapter content id, max_new and
split match. Problems are identical for every model (deterministic generators in icl.py).
"""
import argparse
import json
import os
import time
from pathlib import Path

from . import icl as I
from . import paths as P

ADAPTERS = {  # relative to gh/ (the cwd used by the other scripts); None = pre-RL (LoRA scale 0)
    "pre": None,
    "v1": "../rl/runs/chip8/adapters",
    "curr": "runs/overnight_curriculum/seed0/step_100",
    "singles": "runs/overnight_singles/seed0/step_60",
}
RANK, SCALE = 16, 4.0
MEM_LIMIT_GB = 11.0


def atomic_json(path, obj):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def scorer_sha():
    """Hash of the scoring code (icl.score + rewards_v2): stored rows are only reused if it is unchanged."""
    import hashlib
    import inspect
    from . import rewards_v2 as RW
    return hashlib.sha1((inspect.getsource(I.score) + inspect.getsource(RW)).encode()).hexdigest()[:12]


def cell_meta(model, adapter_id, cell, problems, max_new, split):
    return dict(version=I.VERSION, model=model, adapter=adapter_id, cell=cell, n=len(problems), max_new=max_new,
                split=split, sha=I.problems_sha(problems), scorer=scorer_sha())


_META_KEYS = ("version", "model", "adapter", "cell", "n", "max_new", "split", "sha", "scorer")


def load_cell(path, meta):
    """Rows of a finished cell file iff it matches `meta`; None otherwise (missing, corrupt, other conditions)."""
    try:
        d = json.load(open(path))
        if any(d["meta"].get(k) != meta.get(k) for k in _META_KEYS):
            return None
        rows = d["rows"]
        return rows if len(rows) == meta["n"] and {r["id"] for r in rows} == set(meta["ids"]) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_partial(path, meta):
    """Rows saved so far for a half-finished cell (same matching rule), else []."""
    try:
        d = json.load(open(path))
        if any(d["meta"].get(k) != meta.get(k) for k in _META_KEYS):
            return []
        valid = set(meta["ids"])
        out, seen = [], set()
        for r in d["rows"]:
            if r["id"] in valid and r["id"] not in seen:
                seen.add(r["id"])
                out.append(r)
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return []


def run_cell(cell, problems, meta, out_dir, gen_fn, batch_size, resume=True, log=print):
    """gen_fn(list_of_problems) -> list of row dicts (same order). Chunks of `batch_size`; partial file after each."""
    final, part = Path(out_dir) / f"{cell}.json", Path(out_dir) / f"{cell}.partial.json"
    meta = dict(meta, ids=[p["id"] for p in problems])
    if resume:
        rows = load_cell(final, meta)
        if rows is not None:
            log(f"[icl] {cell}: done already, skipping")
            return rows
    rows = load_partial(part, meta) if resume else []
    done = {r["id"] for r in rows}
    todo = [p for p in problems if p["id"] not in done]
    t0 = time.time()
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        new = gen_fn(batch)
        if [r["id"] for r in new] != [p["id"] for p in batch]:
            raise RuntimeError(f"{cell}: generator returned ids {[r['id'] for r in new]} for batch {[p['id'] for p in batch]}")
        rows += new
        atomic_json(part, dict(meta=meta, rows=rows))
        log(f"[icl] {cell}: {len(rows)}/{len(problems)}  {time.time() - t0:.0f}s")
    order = {p["id"]: j for j, p in enumerate(problems)}
    rows = sorted(rows, key=lambda r: order[r["id"]])
    meta = dict(meta, wall_s=time.time() - t0, resumed_rows=len(done))
    atomic_json(final, dict(meta=meta, rows=rows))
    if part.exists():
        part.unlink()
    return rows


def resolve_adapter(model, override=None):
    p = override if override is not None else ADAPTERS[model]
    if p is None:
        return None
    p = Path(p)
    if not (p / "adapters.safetensors").is_file():
        raise FileNotFoundError(f"no adapters.safetensors in {p}")
    return p


def adapter_id(path):
    from .train_v2 import adapter_id as aid
    return aid(path)


class Runner:
    """Loads the chip8 arm once, applies (or disables) the adapter, and generates greedily in batches."""

    def __init__(self, model, adapter, max_new, batch_size):
        import mlx.core as mx
        from . import grpo as G
        from .arms import get_arm
        from .train_v2 import load_adapter_checked
        self.mx, self.G = mx, G
        mx.set_cache_limit(2 * 1024 ** 3)
        self.arm = get_arm("chip8")
        self.model, self.tok = self.arm.load()
        self.arm.setup_lora(self.model, RANK, SCALE)
        self.model.eval()
        if adapter is not None:
            load_adapter_checked(self.model, adapter)
        self.disabled = adapter is None
        self.max_new, self.batch_size = max_new, batch_size
        self.arm_name = model
        self._cache = None

    def _enter(self):
        return self.G.lora_disabled(self.model) if self.disabled else _Null()

    def prefix_cache(self):
        if self._cache is None:
            with self._enter():
                base = self.arm.base_cache(self.model)
                self._cache = self.arm.step_cache(self.model, base, self.tok)
                self.mx.eval([c.state for c in self._cache])
        return self._cache

    def generate(self, problems):
        """Greedy rows for `problems` (one batch)."""
        mx, arm, tok = self.mx, self.arm, self.tok
        pc = self.prefix_cache()
        prompts = [arm.suffix_ids(tok, p) for p in problems]
        stop = set(arm.stop_ids(tok))
        sampler = arm.make_sampler(0.0)
        mx.reset_peak_memory()
        mx.synchronize()
        t0 = time.perf_counter()
        with self._enter():
            res = self.G.generate_tokens(self.model, arm.stop_ids(tok), prompts, pc, self.max_new, sampler,
                                         batch_size=self.batch_size, copy_fn=arm.copy)
        mx.synchronize()
        dt = time.perf_counter() - t0
        rows = []
        for p, pr, (toks, fin) in zip(problems, prompts, res):
            raw = tok.decode([t for t in toks if t < arm.off and t not in stop])
            n_chip = sum(1 for t in toks if t >= arm.off)
            r = I.score(p, raw, fin, len(toks), n_chip)
            r.update(question=p["question"], raw=raw, prompt_tokens=len(pr) + arm.static_token_count(),
                     sec=dt / len(problems), name=p["name"], template=p["template"])
            rows.append(r)
        peak = mx.get_peak_memory() / 1e9
        self.peak_gb = max(getattr(self, "peak_gb", 0.0), peak)
        if peak > MEM_LIMIT_GB and self.batch_size > 4:     # keep <= ~12 GB on the 16 GB machine
            self.batch_size = max(4, self.batch_size // 2)
            print(f"[icl] peak {peak:.1f} GB > {MEM_LIMIT_GB} GB: decode batch size reduced to {self.batch_size}", flush=True)
        return rows


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def check_batch(runner, problems, log=print):
    """Cross-contamination check: the same prompts generated together (one batch, different lengths) and one by one
    must give identical greedy text. Returns the list of ids that differ."""
    batch = runner.generate(problems)
    bad = []
    for p, b in zip(problems, batch):
        s = runner.generate([p])[0]
        same = s["raw"] == b["raw"] and s["gen_tokens"] == b["gen_tokens"]
        log(f"[icl] batch-check {p['id']}: {'identical' if same else 'DIFFERENT'}  tokens batch/single "
            f"{b['gen_tokens']}/{s['gen_tokens']}  prompt tokens {b['prompt_tokens']}")
        if not same:
            bad.append(p["id"])
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--adapter", default=None, help="override the adapter dir (testing)")
    ap.add_argument("--out-dir", default="results/icl/raw")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--cells", nargs="+", default=list(I.CELLS), choices=list(I.CELLS))
    ap.add_argument("--n-f12", type=int, default=I.DEFAULT_N["f12"])
    ap.add_argument("--n-f3", type=int, default=I.DEFAULT_N["f3"])
    ap.add_argument("--n-f4", type=int, default=I.DEFAULT_N["f4"])
    ap.add_argument("--n-plain", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--check-batch", type=int, default=0, metavar="N",
                    help="only run the batch-vs-single equality check on N problems of F2_k4 (dev split) and exit")
    P.add_path_args(ap)
    a = ap.parse_args(argv)
    P.apply_path_args(a)
    adapter = resolve_adapter(a.model, a.adapter)
    out = Path(a.out_dir) / a.model
    out.mkdir(parents=True, exist_ok=True)
    cells = I.build_cells(a.split, a.n_f12, a.n_f3, a.n_f4, a.n_plain, tuple(a.cells))
    runner = Runner(a.model, adapter, a.max_new, a.batch_size)
    if a.check_batch:
        ps = I.build_cells("dev", n_f12=a.check_batch, cells=("F2_k4",))["F2_k4"]
        bad = check_batch(runner, ps)
        print("[icl] batch-check:", "OK" if not bad else f"MISMATCH {bad}", flush=True)
        return
    aid = adapter_id(adapter)
    print(f"[icl] model={a.model} adapter={adapter} id={aid} split={a.split} max_new={a.max_new} "
          f"batch={a.batch_size} cells={[(c, len(p)) for c, p in cells.items()]}", flush=True)
    for cell, problems in cells.items():
        meta = cell_meta(a.model, aid, cell, problems, a.max_new, a.split)
        rows = run_cell(cell, problems, meta, out, runner.generate, a.batch_size, resume=not a.no_resume,
                        log=lambda s: print(s, flush=True))
        acc = sum(r["correct"] for r in rows)
        print(f"[icl] {cell}: {acc}/{len(rows)} correct  mean tokens {sum(r['gen_tokens'] for r in rows) / len(rows):.0f}"
              f"  peak {getattr(runner, 'peak_gb', 0):.1f}GB", flush=True)
    atomic_json(out / "MODEL_DONE.json", dict(model=a.model, adapter=aid, split=a.split, max_new=a.max_new,
                                              cells=list(cells), peak_gb=getattr(runner, "peak_gb", None)))
    print("[icl] model done", flush=True)


if __name__ == "__main__":
    main()
