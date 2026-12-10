"""Regression guard, checkpoint selection and emergence verdicts for RL v2 (CPU only, pure functions).

All comparisons are PAIRED on identical frozen items (rows are keyed by question), tested with an exact
one-sided sign test on discordant items: b = right before & wrong now, c = wrong before & right now.
The v1 gcd regression (27/29 -> 14/29 on 'Compute gcd(a, b).') has b=13, c=0, p=1.2e-4: caught.

rows: list of dicts with at least {"question": str, "correct": bool}; optional "category", "frac_plan".
"""
from math import comb

EPS = 1e-9   # float slack for threshold comparisons on ratios (0.12 - 0.10 < 0.02 in IEEE doubles)


def sign_test_p(b, c):
    """One-sided exact P(X >= b), X ~ Binomial(b + c, 1/2): small when b >> c (got worse)."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def as_map(rows):
    m = {}
    for r in rows:
        if r["question"] in m:
            raise ValueError("duplicate question in suite rows")
        m[r["question"]] = bool(r["correct"])
    return m


def paired(ref_rows, cur_rows):
    r, c = as_map(ref_rows), as_map(cur_rows)
    if set(r) != set(c):
        raise ValueError("suites differ: compare only identical frozen items")
    b = sum(1 for q in r if r[q] and not c[q])
    g = sum(1 for q in r if not r[q] and c[q])
    n = len(r)
    if n == 0:
        raise ValueError("empty suite")
    return dict(n=n, acc_ref=sum(r.values()) / n, acc_cur=sum(c.values()) / n, worse=b, better=g,
                p_worse=sign_test_p(b, g), p_better=sign_test_p(g, b))


def check_guard(ref_rows, cur_rows, abs_tol=0.05, alpha=0.05, min_flips=3, hard_abs=0.15):
    """'ok' | 'regress' (significant AND >= abs_tol worse) | 'hard' (>= hard_abs worse and significant at 0.01)."""
    d = paired(ref_rows, cur_rows)
    drop = d["acc_ref"] - d["acc_cur"]
    status = "ok"
    if d["worse"] - d["better"] >= min_flips and d["p_worse"] < alpha and drop >= abs_tol - EPS:
        status = "regress"
        if drop >= hard_abs - EPS and d["p_worse"] < 0.01:
            status = "hard"
    return dict(d, drop=drop, status=status)


def guard_all(ref, cur, guard_suites, **kw):
    """ref/cur: {suite: rows}. Returns {suite: check} for the guard suites present in both."""
    return {s: check_guard(ref[s], cur[s], **kw) for s in guard_suites if s in ref and s in cur}


def score(suites, names):
    """Macro-average accuracy over the named suites."""
    accs = [sum(bool(r["correct"]) for r in suites[n]) / len(suites[n]) for n in names if suites.get(n)]
    return sum(accs) / len(accs) if accs else float("nan")


def select_checkpoint(history, guard_suites, val_suites, min_gain=0.02, available=None, **kw):
    """history: [{"step": int, "suites": {name: rows}}, ...]; history[0] must be the pre-RL reference (step 0) and
    steps must be strictly increasing. Rule: among checkpoints with NO guard suite in status regress/hard (vs step 0),
    take the highest macro accuracy on the validation suites (in-distribution train compositions + singles; NEVER
    the emergence suites); ties go to the EARLIER step; a checkpoint must beat step 0 by `min_gain`, else step 0
    (= RL did not help).
    `available`: optional set of steps that exist on disk. A step outside it is reported (`on_disk: False`) and is
    never selectable, so the returned step is always realisable. Returns (step, report)."""
    if not history or history[0]["step"] != 0:
        raise ValueError("history[0] must be the step-0 reference")
    steps = [h["step"] for h in history]
    if any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError(f"history steps must be strictly increasing, got {steps}")
    if not val_suites or not any(n in history[0]["suites"] for n in val_suites):
        raise ValueError("no validation suite present in the step-0 reference: nothing to select on")
    ref = history[0]
    base = score(ref["suites"], val_suites)
    best, rep = (ref["step"], base), []
    for h in history[1:]:
        g = guard_all(ref["suites"], h["suites"], guard_suites, **kw)
        bad = sorted(s for s, c in g.items() if c["status"] != "ok")
        sc = score(h["suites"], val_suites)
        on_disk = available is None or h["step"] in available
        rep.append(dict(step=h["step"], val=sc, violated=bad, eligible=not bad and on_disk, on_disk=on_disk))
        if not bad and on_disk and sc - base >= min_gain - EPS and sc > best[1] + 1e-12:
            best = (h["step"], sc)
    return best[0], dict(baseline_val=base, selected_val=best[1], candidates=rep)


def should_stop(history, guard_suites, val_suites, patience=3, **kw):
    """Early stop after a guard check: stop if the latest checkpoint has a 'hard' violation, or the validation
    score has not improved for `patience` consecutive checks. Returns (stop, reason)."""
    if len(history) < 2:
        return False, ""
    ref, last = history[0], history[-1]
    g = guard_all(ref["suites"], last["suites"], guard_suites, **kw)
    hard = sorted(s for s, c in g.items() if c["status"] == "hard")
    if hard:
        return True, "hard regression on " + ",".join(hard)
    scores = [score(h["suites"], val_suites) for h in history]
    best_i = max(range(len(scores)), key=lambda i: (scores[i], -i))
    if len(scores) - 1 - best_i >= patience:
        return True, f"no val improvement for {patience} checks"
    return False, ""


def emergence_verdict(before, after_by_seed, control, families, min_gain=0.15, alpha=0.01, min_seeds=2,
                      require_control=True):
    """Per held-out family decide 'emerged' with the pre-registered rule:
        for EVERY seed: after beats before by >= min_gain (paired sign test p < alpha) AND
                        after beats the no-RL prompt-only control by >= min_gain (p < alpha).
    before/control: {suite: rows}; after_by_seed: [{suite: rows}, ...]; families: list of suite names.
    Result per family: dict(seeds=[...], emerged=bool, verdict=str) with verdict one of
        'emerged' | 'not emerged' | 'insufficient seeds' (fewer than `min_seeds` seeds: never 'emerged', even if the
        seeds that exist all pass) | 'no prompt control' (control missing and require_control) |
        'missing data' (family absent from a file) | 'mismatched items' (rows are not the same frozen items).
    A pass with too few seeds is still listed per seed (`passed`) so the reader sees the evidence.
    Also reports plan-level numbers (mean frac_plan) so tool-selection fixes can be told apart from
    compositional behaviour: a family where accuracy rises but frac_plan does not is suspicious, and a family
    where frac_plan rises without accuracy is 'right calls, lost answer' (the termination failure)."""
    out = {}
    for fam in families:
        seeds, problem = [], None
        for after in after_by_seed:
            need = [d for d in (before, after, control) if d is not None]
            if any(fam not in d for d in need):
                problem = "missing data"
                break
            try:
                vb = paired(before[fam], after[fam])
                vc = paired(control[fam], after[fam]) if control else None
            except ValueError:
                problem = "mismatched items"
                break
            gb = vb["acc_cur"] - vb["acc_ref"]
            gc = (vc["acc_cur"] - vc["acc_ref"]) if vc else None
            ok = gb >= min_gain - EPS and vb["p_better"] < alpha and (vc is None or (gc >= min_gain - EPS and vc["p_better"] < alpha))
            seeds.append(dict(acc_before=vb["acc_ref"], acc_after=vb["acc_cur"], gain=gb, p_vs_before=vb["p_better"],
                              acc_control=(vc["acc_ref"] if vc else None), gain_vs_control=gc,
                              p_vs_control=(vc["p_better"] if vc else None), passed=ok,
                              plan_before=_mean(before[fam], "frac_plan"), plan_after=_mean(after[fam], "frac_plan")))
        if problem:
            verdict = problem
        elif len(seeds) < min_seeds:
            verdict = "insufficient seeds"
        elif control is None and require_control:
            verdict = "no prompt control"
        else:
            verdict = "emerged" if all(s["passed"] for s in seeds) else "not emerged"
        out[fam] = dict(seeds=seeds, emerged=verdict == "emerged", verdict=verdict)
    return out


def _mean(rows, k):
    v = [r[k] for r in rows if k in r]
    return sum(v) / len(v) if v else None
