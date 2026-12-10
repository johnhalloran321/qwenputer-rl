"""Report for the in-context-learning experiment (CPU only): reads <raw>/<model>/<cell>.json written by run_icl and
writes results/icl/README.md + summary.json. All decision rules are those of results/icl/PREREG.md.

    PYTHONPATH=. python -m qwenputer_mlx.report_icl [--raw results/icl/raw] [--out results/icl]
"""
import argparse
import json
import math
import random
from pathlib import Path

from . import icl as I

MODELS = ("pre", "curr", "singles", "v1")
LABEL = {"pre": "pre-RL", "curr": "v2 curriculum (step 100)", "singles": "v2 singles-only (step 60)",
         "v1": "v1 RL (add/sub/mul)"}
ALPHA_PRIMARY = 0.0125
CELL_ORDER = I.CELLS
CELL_LABEL = {"F1_k0": "F1 defined k=0", "F2_k2": "F2 defined k=2", "F2_k4": "F2 defined k=4",
              "F2s_k4": "F2s symbolic demos k=4 (secondary)",
              "F3_k4": "F3 induced k=4", "F4_k4": "F4 distractor k=4", "plain": "plain arithmetic"}


# --------------------------------------------------------------------------- loading
def load_all(raw, split="test", skipped=None):
    """{model: {cell: rows}} for whatever files exist (a missing model/cell is simply absent). Files whose meta is
    not from the given split / this generator version are ignored (names go to `skipped`): a DEV smoke file in the
    same directory must never be read as TEST data."""
    raw = Path(raw)
    out = {}
    for m in MODELS:
        for cell in CELL_ORDER:
            f = raw / m / f"{cell}.json"
            if f.is_file():
                try:
                    d = json.load(open(f))
                    meta, rows = d.get("meta", {}), d["rows"]
                except (OSError, ValueError, KeyError, AttributeError):
                    continue
                if meta.get("split") != split or meta.get("version") != I.VERSION or meta.get("model") not in (None, m):
                    if skipped is not None:
                        skipped.append(f"{m}/{cell}")
                    continue
                out.setdefault(m, {})[cell] = rows
    return out


# --------------------------------------------------------------------------- statistics
def wilson(c, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = c / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - h), min(1.0, mid + h))


def frac(rows, key):
    return sum(bool(r[key]) for r in rows) / len(rows) if rows else float("nan")


def summarize(rows):
    n = len(rows)
    if n == 0:
        return None
    cls = {}
    for r in rows:
        cls[r["out_class"]] = cls.get(r["out_class"], 0) + 1
    return dict(n=n, correct=sum(bool(r["correct"]) for r in rows), answer_correct=sum(bool(r["answer_correct"]) for r in rows),
                plan_complete=sum(bool(r["plan_complete"]) for r in rows), exact_plan=sum(bool(r["exact_plan"]) for r in rows),
                under_called=sum(bool(r["under_called"]) for r in rows), over_called=sum(bool(r["over_called"]) for r in rows),
                no_tool=sum(bool(r["no_tool"]) for r in rows),
                mean_calls=sum(r["n_calls"] for r in rows) / n, mean_required=sum(r["n_required"] for r in rows) / n,
                mean_tokens=sum((r.get("gen_tokens") or 0) for r in rows) / n,
                stall=sum(bool(r["stall"]) for r in rows), capped=sum(not r["finished"] for r in rows), classes=cls,
                sec=sum(r.get("sec", 0.0) for r in rows))


def by_nops(rows, nops):
    return [r for r in rows if r["n_required"] == nops]


def bootstrap_delta_gain(rows_by_cell_a, rows_by_cell_b, reps=10000, seed=0):
    """Paired bootstrap over problem ids of (gain_b - gain_a), gain = acc(F2_k4) - acc(F1_k0). a = reference (pre)."""
    def vec(rbc):
        k0 = {r["id"]: float(r["correct"]) for r in rbc.get("F1_k0", [])}
        k4 = {r["id"]: float(r["correct"]) for r in rbc.get("F2_k4", [])}
        return k0, k4
    a0, a4 = vec(rows_by_cell_a)
    b0, b4 = vec(rows_by_cell_b)
    ids = sorted(set(a0) & set(a4) & set(b0) & set(b4))
    if not ids:
        return None
    d = [(b4[i] - b0[i]) - (a4[i] - a0[i]) for i in ids]
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return dict(n=n, mean=sum(d) / n, lo=ms[int(0.025 * reps)], hi=ms[int(0.975 * reps) - 1])


# --------------------------------------------------------------------------- tables
def pct(c, n):
    return "n/a" if n == 0 else f"{c}/{n} ({100 * c / n:.0f}%)"


def _models(data):
    return [m for m in MODELS if m in data]


def table_accuracy(data):
    ms = _models(data)
    out = ["| cell | " + " | ".join(LABEL[m] for m in ms) + " |", "|---|" + "---|" * len(ms)]
    for cell in CELL_ORDER:
        row = [CELL_LABEL[cell]]
        for m in ms:
            rows = data[m].get(cell)
            if not rows:
                row.append("not run")
                continue
            s = summarize(rows)
            lo, hi = wilson(s["correct"], s["n"])
            row.append(f"{pct(s['correct'], s['n'])} [{100 * lo:.0f}-{100 * hi:.0f}]")
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def table_nops(data):
    ms = _models(data)
    out = ["| cell | ops | " + " | ".join(LABEL[m] for m in ms) + " |", "|---|---|" + "---|" * len(ms)]
    for cell in ("F1_k0", "F2_k2", "F2_k4", "plain", "F4_k4"):
        for k in (2, 3):
            row = [CELL_LABEL[cell], str(k)]
            for m in ms:
                rows = by_nops(data[m].get(cell, []), k)
                row.append(pct(sum(r["correct"] for r in rows), len(rows)) if rows else "n/a")
            out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def table_plan(data):
    ms = _models(data)
    out = ["Plan completion = every required operation was called with the right operands (any order). Calls = mean tool calls made / mean required.",
           "", "| cell | model | plan complete | exact plan (no extra calls) | calls made / required | under-called | no tool call |",
           "|---|---|---|---|---|---|---|"]
    for cell in CELL_ORDER:
        for m in ms:
            rows = data[m].get(cell)
            if not rows:
                continue
            s = summarize(rows)
            out.append(f"| {CELL_LABEL[cell]} | {LABEL[m]} | {pct(s['plan_complete'], s['n'])} | {pct(s['exact_plan'], s['n'])} | "
                       f"{s['mean_calls']:.2f} / {s['mean_required']:.2f} | {pct(s['under_called'], s['n'])} | {pct(s['no_tool'], s['n'])} |")
    return "\n".join(out)


def table_classes(data):
    ms = _models(data)
    keys = ["correct_grounded", "correct_ungrounded", "correct_fake_response", "right_unfinished", "wrong_copied_tool_result",
            "wrong_ungrounded", "no_answer"]
    out = ["Answer class: grounded = the final integer matches a tool response (correct_grounded is the primary metric); "
           "wrong_copied_tool_result = wrong answer that equals some tool response (e.g. an intermediate result).", "",
           "| cell | model | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for cell in CELL_ORDER:
        for m in ms:
            rows = data[m].get(cell)
            if not rows:
                continue
            c = summarize(rows)["classes"]
            out.append(f"| {CELL_LABEL[cell]} | {LABEL[m]} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")
    return "\n".join(out)


def table_tokens(data):
    ms = _models(data)
    out = ["| cell | model | mean gen tokens | stall | hit the token cap | seconds/problem |", "|---|---|---|---|---|---|"]
    for cell in CELL_ORDER:
        for m in ms:
            rows = data[m].get(cell)
            if not rows:
                continue
            s = summarize(rows)
            out.append(f"| {CELL_LABEL[cell]} | {LABEL[m]} | {s['mean_tokens']:.0f} | {pct(s['stall'], s['n'])} | "
                       f"{pct(s['capped'], s['n'])} | {s['sec'] / s['n']:.1f} |")
    return "\n".join(out)


def flips_row(label, f):
    return f"| {label} | {f['a']}/{f['n']} | {f['b']}/{f['n']} | {f['better']} | {f['worse']} | {f['p']:.3g} |"


FLIP_HEAD = ["| comparison | from | to | better | worse | p (exact two-sided) |", "|---|---|---|---|---|---|"]


def readout1(data):
    """k=0 vs k=2 vs k=4 per model (paired)."""
    out, res = list(FLIP_HEAD), {}
    for m in _models(data):
        d = data[m]
        for a, b, tag in (("F1_k0", "F2_k2", "k0->k2"), ("F1_k0", "F2_k4", "k0->k4"), ("F2_k2", "F2_k4", "k2->k4"),
                          ("F2_k4", "F2s_k4", "worded->symbolic demos k=4 (secondary)")):
            if a in d and b in d:
                f = I.paired_flips(d[a], d[b])
                res[(m, tag)] = f
                out.append(flips_row(f"{LABEL[m]}: {tag}" + (" (primary)" if tag == "k0->k4" else ""), f))
    return "\n".join(out), res


def readout2(data):
    out, res = list(FLIP_HEAD), {}
    if "pre" not in data:
        return "pre-RL results missing.", res
    for m in _models(data):
        if m == "pre":
            continue
        for cell in CELL_ORDER:
            if cell in data[m] and cell in data["pre"]:
                f = I.paired_flips(data["pre"][cell], data[m][cell])
                res[(m, cell)] = f
                out.append(flips_row(f"{LABEL[m]} vs pre-RL: {CELL_LABEL[cell]}", f))
    out += ["", "Gain (k=4 minus k=0 accuracy) difference vs pre-RL, paired bootstrap over problems (10,000 resamples, seed 0):", "",
            "| model | gain pre-RL | gain model | difference [95% CI] |", "|---|---|---|---|"]
    boot = {}
    for m in _models(data):
        if m == "pre":
            continue
        b = bootstrap_delta_gain(data["pre"], data[m])
        if b is None:
            continue
        boot[m] = b

        def gain(d):
            return 100 * (summarize(d["F2_k4"])["correct"] / len(d["F2_k4"]) - summarize(d["F1_k0"])["correct"] / len(d["F1_k0"]))
        out.append(f"| {LABEL[m]} | {gain(data['pre']):+.1f} pts | {gain(data[m]):+.1f} pts | "
                   f"{100 * b['mean']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}] pts |")
    return "\n".join(out), dict(flips=res, boot=boot)


def readout_plain(data):
    out = ["Per model: problems solved with the plain expression vs with the definition only (F1_k0), same numbers. "
           "'plain only' = composition works but reading the definition fails.", "",
           "| model | both | plain only | F1 only | neither | plain acc | F1 acc |", "|---|---|---|---|---|---|---|"]
    res = {}
    for m in _models(data):
        d = data[m]
        if "plain" not in d or "F1_k0" not in d:
            continue
        P = {r["id"]: bool(r["correct"]) for r in d["plain"]}
        F = {r["id"]: bool(r["correct"]) for r in d["F1_k0"]}
        ids = sorted(set(P) & set(F))
        both = sum(P[i] and F[i] for i in ids)
        po = sum(P[i] and not F[i] for i in ids)
        fo = sum(F[i] and not P[i] for i in ids)
        ne = len(ids) - both - po - fo
        res[m] = dict(both=both, plain_only=po, f1_only=fo, neither=ne, n=len(ids))
        out.append(f"| {LABEL[m]} | {both} | {po} | {fo} | {ne} | {pct(both + po, len(ids))} | {pct(both + fo, len(ids))} |")
    return "\n".join(out), res


def readout3(data):
    out = ["Truth = follow the definition (T1). Pattern = the answer the shown examples' function (T2) would give.", "",
           "| model | n | definition-match | pattern-match | other | plan complete for T1 | plan complete for T2 | verdict (PREREG rule) |",
           "|---|---|---|---|---|---|---|---|"]
    res = {}
    for m in _models(data):
        rows = data[m].get("F4_k4")
        if not rows:
            continue
        n = len(rows)
        d = sum(r.get("rule") == "definition" for r in rows)
        p = sum(r.get("rule") == "pattern" for r in rows)
        t1 = sum(bool(r["plan_complete"]) for r in rows)
        t2 = sum(bool(r.get("pattern_plan_complete")) for r in rows)
        if d >= 2 * p and d >= 0.5 * n:
            v = "reads the definition"
        elif p >= d and p >= 0.25 * n:
            v = "copies the pattern"
        else:
            v = "inconclusive"
        res[m] = dict(n=n, definition=d, pattern=p, other=n - d - p, verdict=v)
        out.append(f"| {LABEL[m]} | {n} | {pct(d, n)} | {pct(p, n)} | {pct(n - d - p, n)} | {pct(t1, n)} | {pct(t2, n)} | {v} |")
    return "\n".join(out), res


def readout4(data):
    out = ["| model | correct (grounded) | answer right but ungrounded | plan complete | mean calls | verdict |", "|---|---|---|---|---|---|"]
    res = {}
    for m in _models(data):
        rows = data[m].get("F3_k4")
        if not rows:
            continue
        s = summarize(rows)
        c = s["correct"]
        v = "interesting (>= 5/30)" if c >= 5 else "anecdotal" if c >= 1 else "null"
        res[m] = dict(correct=c, n=s["n"], verdict=v)
        out.append(f"| {LABEL[m]} | {pct(c, s['n'])} | {s['classes'].get('correct_ungrounded', 0)} | {pct(s['plan_complete'], s['n'])} | "
                   f"{s['mean_calls']:.2f} | {v} |")
    return "\n".join(out), res


# --------------------------------------------------------------------------- verdicts (PREREG rules, mechanical)
def verdicts(data, r1, r2):
    """Mechanical application of the PREREG decision rules (see results/icl/PREREG.md)."""
    lines = []
    sig, neg, ceil, assessable, null_models = [], [], [], [], []
    for m in _models(data):
        f = r1.get((m, "k0->k4"))
        if not f or f["n"] == 0:
            continue
        k0 = f["a"] / f["n"]
        net = f["better"] - f["worse"]
        k2 = r1.get((m, "k0->k2"))
        if k0 >= 0.9:
            ceil.append(LABEL[m])
            if f["p"] < ALPHA_PRIMARY and net < 0:
                neg.append(LABEL[m])
            continue
        assessable.append(LABEL[m])
        if f["p"] < ALPHA_PRIMARY and net > 0 and (k2 is None or k2["b"] >= k2["a"]):
            sig.append(LABEL[m])
        elif f["p"] < ALPHA_PRIMARY and net < 0:
            neg.append(LABEL[m])
        elif abs(net) <= 3 or f["p"] > 0.05:
            null_models.append(LABEL[m])
    if not assessable and not ceil:
        lines.append("Readout 1: not assessable (no model has both F1_k0 and F2_k4).")
    else:
        lines.append("Readout 1 (primary, alpha = 0.0125): demos help significantly for: " + (", ".join(sig) or "no model") + ".")
        if neg:
            lines.append("Demos HURT significantly for: " + ", ".join(neg) + ".")
        if ceil:
            lines.append("At ceiling at k=0 (>= 90%), no gain possible, reported as ceiling not as null: " + ", ".join(ceil) + ".")
        if not sig and not neg and assessable:
            if len(null_models) == len(assessable):
                lines.append("Null by the PREREG definition (|net| <= 3 or p > 0.05 for every model not at ceiling).")
            else:
                lines.append("Not significant at the primary alpha, but not a clean null either (see table).")
    flips = r2.get("flips", {}) if isinstance(r2, dict) else {}
    boot = r2.get("boot", {}) if isinstance(r2, dict) else {}
    interesting, differs = [], False
    seen = False
    for m in _models(data):
        if m == "pre":
            continue
        f, g = flips.get((m, "F1_k0")), flips.get((m, "plain"))
        b = boot.get(m)
        h = flips.get((m, "F2_k4"))
        if f and f["n"]:
            seen = True
            bits = [f"F1_k0 vs pre-RL: {f['a']}/{f['n']} -> {f['b']}/{f['n']} (p {f['p']:.3g})"]
            if g:
                bits.append(f"plain: {g['a']}/{g['n']} -> {g['b']}/{g['n']} (p {g['p']:.3g})")
            if b:
                bits.append(f"gain difference {100 * b['mean']:+.1f} pts [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}]")
            beats = f["p"] < ALPHA_PRIMARY and f["better"] > f["worse"]
            ci_excl = bool(b) and (b["lo"] > 0 or b["hi"] < 0)
            if beats and ci_excl:
                interesting.append(LABEL[m])
                note = "interesting by the PREREG rule (beats pre-RL on F1_k0 and the gain difference excludes 0)"
                if g and g["p"] < ALPHA_PRIMARY and g["better"] > g["worse"]:
                    note += "; it also beats pre-RL on plain arithmetic, so attribute it to composition, not to reading definitions"
                bits.append(note)
            elif beats:
                bits.append("beats pre-RL on F1_k0 but the gain-difference interval includes 0 (not interesting by the PREREG rule)")
            if f["p"] < 0.05 or (h and h["n"] and h["p"] < 0.05):
                differs = True
            lines.append(f"Readout 2, {LABEL[m]}: " + "; ".join(bits) + ".")
    if seen:
        if interesting:
            lines.append("Readout 2: interesting for " + ", ".join(interesting) + ".")
        elif not differs:
            lines.append("Readout 2: null by the PREREG definition (no RL model differs from pre-RL on F1_k0 / F2_k4 at p < 0.05).")
    return lines


CAVEATS = """* **Single training seed per RL variant** (curriculum step 100, singles step 60, v1 step as shipped); no seed-to-seed variance is measured. A difference between two RL variants may be seed noise.
* **Small n**: 40 problems per F1/F2/plain cell, 30 for F3 and F4. One problem is 2.5 (3.3) points. The pre-registered primary family has four tests (alpha 0.0125); every other p-value is uncorrected and exploratory.
* **One phrasing family**: "Define f(a, b) = <infix expression>." / "Compute f(x, y)." with `+ - *` only; the same sentence frame in every problem. Other notations, languages, word problems and div/mod/gcd definitions are untested.
* **Demonstrations are text solutions** ("3 + 4 = 7, 7 * 4 = 28, ... Answer: 25"), not tool-call demonstrations; a model that has learned to imitate tool-call transcripts could behave differently.
* Operand sizes 3-5 digits (2-3 for F3, where 5-digit induction is hopeless); every intermediate is in [10, 1e10], so large products stay inside what the circuit was trained on. Functions with a repeated sub-expression or one that simplifies to fewer operations are excluded by construction.
* Greedy decoding only, max_new 2500; stalls and cap hits are reported but not retried.
* The F3 truth is well-defined only up to the 2-operation, 2-argument add/sub/mul template family; a model proposing a different formula that happens to fit is graded against that family's unique answer.
* The F4 distractor uses the same function name for the definition and the examples, so it is a deliberately adversarial prompt, not a naturally occurring one.
* Grounding uses `rewards_v2`: a final answer counts only if some tool response contains the same integer; the plan check counts a call as matching if op and operands match (commutative-aware), so a model could pass plan completion with order differences.
* The adapters were trained against the same system prompt used here; the prompt-only control of the earlier RL write-up is not part of this experiment.
* If a cell shows stalls or caps, accuracy there mixes composition errors with the known circuit-level stall behaviour."""


# --------------------------------------------------------------------------- writer
def build_report(data, meta_note=""):
    ms = _models(data)
    if not ms:
        return "No results found.\n", {}
    r1t, r1 = readout1(data)
    r2t, r2 = readout2(data)
    pt, pres = readout_plain(data)
    r3t, r3 = readout3(data)
    r4t, r4 = readout4(data)
    ns = {m: {c: len(rows) for c, rows in data[m].items()} for m in ms}
    missing = [f"{m}: {c}" for m in MODELS for c in CELL_ORDER if c not in data.get(m, {})]
    md = ["# In-context learning of new composite functions (chip8 + RL variants)", "",
          "Does the chip8 model learn from the PROMPT to compose exact tool calls for functions it has never seen, and how does each RL "
          "variant change that? Pre-registration: [`PREREG.md`](PREREG.md) (written before the run). Code: `qwenputer_mlx/icl.py`, "
          "`run_icl.py`, `report_icl.py`. Raw per-problem generations: `raw/<model>/<cell>.json`.", "",
          "**Read the caveats at the bottom first**: single seed per variant, n = 30-40 per cell, one phrasing family, text demos.", ""]
    if missing:
        md += ["**Incomplete run, missing cells:** " + "; ".join(missing), ""]
    if meta_note:
        md += [meta_note, ""]
    md += ["## Verdicts by the pre-registered rules", ""] + [f"* {v}" for v in verdicts(data, r1, r2)] + [""]
    md += ["## Accuracy (strict: right final integer, finished, grounded in a tool response)", "",
           "Wilson 95% interval in brackets. F1_k0, F2_k2, F2_k4 and plain are the same 40 function instances.", "", table_accuracy(data), "",
           "### By number of required operations", "", table_nops(data), "",
           "## Readout 1: does a demonstration help? (paired, per model)", "", r1t, "",
           "## Readout 2: does RL change this ability? (paired vs pre-RL)", "", r2t, "",
           "### Composition vs reading the definition (plain expression vs F1_k0)", "", pt, "",
           "## Readout 3: distractor control (F4)", "", r3t, "",
           "## Readout 4: induction (F3, exploratory)", "", r4t, "",
           "## Plan completion", "", table_plan(data), "",
           "## Grounded vs ungrounded answers", "", table_classes(data), "",
           "## Tokens and stalls", "", table_tokens(data), "",
           "## Caveats", "", CAVEATS, ""]
    summary = dict(n=ns, readout1={f"{m}|{t}": v for (m, t), v in r1.items()},
                   readout2={f"{m}|{c}": v for (m, c), v in r2.get("flips", {}).items()},
                   boot=r2.get("boot", {}), plain=pres, distractor=r3, induction=r4,
                   per_cell={m: {c: summarize(rows) for c, rows in data[m].items()} for m in ms})
    return "\n".join(md), summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/icl/raw")
    ap.add_argument("--out", default="results/icl")
    a = ap.parse_args(argv)
    skipped = []
    data = load_all(a.raw, skipped=skipped)
    if skipped:
        print("ignored (wrong split/version/model in meta):", skipped)
    md, summary = build_report(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(md)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out / 'README.md'} ({len(data)} models)")


if __name__ == "__main__":
    main()
