"""Paired result tables for an RL v2 run (CPU only, no model).

    python -m qwenputer_mlx.report_v2 --run runs/rl_v2/seed0 [runs/rl_v2/seed1 ...] \
        --baseline runs/rl_v2_eval_base/seed0 --control runs/rl_v2_control/seed0 [--out DIR]

Inputs are directories written by train_v2: per-suite `eval_<suite>.json` (run, baseline) and
`eval_control_<suite>.json` (prompt-only control); `eval_final.json` ({suite: rows}) is used for suites that have no
per-suite file. A --run dir without eval files is expanded to its `seed*/` subdirectories (each seed is an independent
replication). Output: report_v2.md + report_v2.json in --out (default: the first --run dir).

Per suite: correct/n for baseline, run(s), control; paired flips against the baseline and against the control
(worse = right before/wrong now, better = wrong before/right now; one-sided exact sign test for "better" and "worse").
Emergence families (tasks_v2.EMERGE_SUITES) additionally get the pre-registered verdict from guard_v2.emergence_verdict;
fewer than --min-seeds seeds is reported as 'insufficient seeds', never 'emerged'.
"""
import argparse
import json
from pathlib import Path

from . import guard_v2 as GD
from . import tasks_v2 as V


def _rows_of(d):
    return d["rows"] if isinstance(d, dict) else d


def load_dir_full(path, control=False):
    """({suite: rows}, {suite: meta}). control=True reads eval_control_<suite>.json only; eval_final.json (no meta) fills
    suites that have no per-suite file. Raises ValueError when one dir mixes adapters (stale files from another run)."""
    p = Path(path)
    prefix = "eval_control_" if control else "eval_"
    rows, metas = {}, {}
    for f in sorted(p.glob(prefix + "*.json")):
        name = f.stem[len(prefix):]
        if not control and (name == "final" or name.startswith("control_")):
            continue
        d = json.load(open(f))
        rows[name] = _rows_of(d)
        if isinstance(d, dict) and d.get("meta"):
            metas[name] = d["meta"]
    if not control and (p / "eval_final.json").is_file():
        for k, v in json.load(open(p / "eval_final.json")).items():
            rows.setdefault(k, v)
    ids = {m.get("adapter") for m in metas.values()}
    if len(ids) > 1:
        raise ValueError(f"{p}: per-suite files come from different adapters {sorted(map(str, ids))}: "
                         "stale files; re-run the eval into a clean dir (--out-dir) or delete the stale eval_*.json")
    return rows, metas


def load_dir(path, control=False):
    return load_dir_full(path, control)[0]


def _one(metas, key):
    v = {m.get(key) for m in metas.values() if key in m}
    return next(iter(v)) if len(v) == 1 else None


def check_provenance(base_m, run_ms, ctrl_m, allow_mixed=False):
    """Refuse to pair results that are not comparable (uses the meta written by train_v2; legacy files without meta
    are not checked). Baseline must be the pre-RL model, the control a control file on the pre-RL model, and
    max_tokens / reward config / batch size / model must agree everywhere. Returns a list of warnings."""
    errs = []
    if base_m:
        if _one(base_m, "adapter") != "pre_rl":
            errs.append(f"baseline adapter is {_one(base_m, 'adapter')!r}, not 'pre_rl'")
        if _one(base_m, "system_hint"):
            errs.append("baseline was evaluated with a system hint (it is a control, not the standard-prompt baseline)")
    if ctrl_m:
        if _one(ctrl_m, "kind") != "control" or _one(ctrl_m, "adapter") != "pre_rl":
            errs.append("control files are not kind=control on adapter=pre_rl")
    for k in ("max_tokens", "reward_sha", "batch_size", "model", "arm"):
        vals = {(lab, _one(m, k)) for lab, m in [("baseline", base_m), ("control", ctrl_m)] + list(run_ms.items()) if m}
        if len({v for _, v in vals if v is not None}) > 1:
            errs.append(f"{k} differs across inputs: {sorted(vals, key=str)}")
    if errs and not allow_mixed:
        raise ValueError("incomparable inputs: " + "; ".join(errs) + "  (--allow-mixed to override)")
    return errs


def dedupe_seeds(runs, run_ms):
    """Two seed dirs holding the SAME adapter (e.g. a copied dir) are one replication, not two."""
    seen, keep, warn = {}, {}, []
    for lab, rows in runs.items():
        aid = _one(run_ms.get(lab, {}), "adapter")
        if aid is not None and aid in seen:
            warn.append(f"{lab} has the same adapter as {seen[aid]}: counted once")
            continue
        if aid is not None:
            seen[aid] = lab
        keep[lab] = rows
    return keep, warn


def seed_dirs(path):
    p = Path(path)
    if any(p.glob("eval_*.json")):
        return [p]
    subs = sorted(d for d in p.glob("seed*") if d.is_dir() and any(d.glob("eval_*.json")))
    if not subs:
        raise FileNotFoundError(f"no eval_*.json in {p} or its seed*/ subdirectories")
    return subs


def _counts(rows):
    return None if rows is None else dict(n=len(rows), correct=sum(bool(r["correct"]) for r in rows))


def _pair(ref, cur):
    if ref is None or cur is None:
        return None
    try:
        d = GD.paired(ref, cur)
    except ValueError as e:
        return dict(error=str(e))
    return dict(n=d["n"], worse=d["worse"], better=d["better"], gain=d["acc_cur"] - d["acc_ref"],
                p_better=d["p_better"], p_worse=d["p_worse"])


def build_report(baseline, runs, control=None, min_gain=0.15, alpha=0.01, min_seeds=2):
    """baseline/control: {suite: rows} (control may be None); runs: {label: {suite: rows}} (one per seed)."""
    pools = [baseline, *runs.values()] + ([control] if control else [])
    known = list(V.SUITES) + ["guard_arith_v1", "guard_heldout_v1"]
    present = {s for d in pools for s in d}
    suites = [s for s in known if s in present] + sorted(present - set(known))   # external suites too
    tables = {}
    for s in suites:
        t = dict(baseline=_counts(baseline.get(s)), control=_counts(control.get(s)) if control else None, runs={})
        for lab, d in runs.items():
            t["runs"][lab] = dict(_counts(d.get(s)) or {}, vs_baseline=_pair(baseline.get(s), d.get(s)),
                                  vs_control=_pair(control.get(s), d.get(s)) if control else None)
        t["control_vs_baseline"] = _pair(baseline.get(s), control.get(s)) if control else None
        tables[s] = t
    fams = [s for s in suites if s in V.EMERGE_SUITES]
    verdict = GD.emergence_verdict(baseline, list(runs.values()), control, fams, min_gain=min_gain, alpha=alpha,
                                   min_seeds=min_seeds) if runs else {}
    return dict(suites=tables, emergence=verdict, seeds=list(runs), has_control=control is not None,
                params=dict(min_gain=min_gain, alpha=alpha, min_seeds=min_seeds))


def _cc(c):
    return "-" if not c else f"{c['correct']}/{c['n']}"


def _pr(p):
    if p is None:
        return "-"
    if "error" in p:
        return "ITEMS DIFFER"
    return f"{p['worse']}/{p['better']} p={p['p_better']:.3g}"


def to_markdown(rep):
    L = ["# RL v2 results (paired, frozen items)", "",
         "flips are `worse/better` = right-before-wrong-now / wrong-before-right-now; p is the one-sided exact sign test "
         "for 'better'. Seeds are independent replications, never pooled.", ""]
    labs = rep["seeds"]
    head = ["suite", "baseline", "control"] + sum(([f"{l}", f"{l} vs base", f"{l} vs ctrl"] for l in labs), [])
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s, t in rep["suites"].items():
        row = [s, _cc(t["baseline"]), _cc(t["control"])]
        for l in labs:
            r = t["runs"][l]
            row += [_cc(r if "n" in r else None), _pr(r["vs_baseline"]), _pr(r["vs_control"])]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Emergence verdict (pre-registered: every seed beats baseline AND prompt control by >= "
          f"{rep['params']['min_gain']:.2f}, p < {rep['params']['alpha']}, >= {rep['params']['min_seeds']} seeds)", ""]
    if not rep["emergence"]:
        L.append("no run given")
    else:
        L += ["| family | verdict | per-seed gain vs baseline | per-seed gain vs control |", "|---|---|---|---|"]
        for f, v in rep["emergence"].items():
            g = ", ".join(f"{x['gain']:+.2f}" for x in v["seeds"]) or "-"
            gc = ", ".join("-" if x["gain_vs_control"] is None else f"{x['gain_vs_control']:+.2f}" for x in v["seeds"]) or "-"
            L.append(f"| {f} | **{v['verdict']}** | {g} | {gc} |")
    for w in rep.get("warnings", []):
        L.append(f"\n> WARNING: {w}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--control", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-gain", type=float, default=0.15)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--min-seeds", type=int, default=2)
    ap.add_argument("--allow-mixed", action="store_true", help="only warn when inputs are not comparable")
    a = ap.parse_args(argv)
    dirs = [d for r in a.run for d in seed_dirs(r)]
    runs, run_ms = {}, {}
    for d in dirs:
        runs[str(d)], run_ms[str(d)] = load_dir_full(d)
    base, base_m = load_dir_full(seed_dirs(a.baseline)[0])
    ctrl, ctrl_m = None, {}
    if a.control:
        ctrl, ctrl_m = load_dir_full(seed_dirs(a.control)[0], control=True)
        if not ctrl:
            raise SystemExit(f"no eval_control_<suite>.json in {a.control}")
    warns = []
    try:
        warns += check_provenance(base_m, run_ms, ctrl_m, a.allow_mixed)
    except ValueError as e:
        raise SystemExit(str(e))
    runs, w2 = dedupe_seeds(runs, run_ms)
    warns += w2
    for w in warns:
        print("[report_v2] WARNING:", w)
    rep = build_report(base, runs, ctrl, a.min_gain, a.alpha, a.min_seeds)
    rep["warnings"] = warns
    out = Path(a.out) if a.out else dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_v2.md").write_text(to_markdown(rep))
    (out / "report_v2.json").write_text(json.dumps(rep, indent=1))
    print(to_markdown(rep))
    print(f"[report_v2] wrote {out / 'report_v2.md'} and {out / 'report_v2.json'}")


if __name__ == "__main__":
    main()
