"""Aggregate runs/<arm>/ into results/ (copies JSON) and print markdown tables.

    python -m qwenputer_mlx.make_results [--runs-dir runs] [--results-dir results]
"""
import argparse, json, os, shutil


def main():
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--runs-dir", default="runs")
    _ap.add_argument("--results-dir", default="results")
    _a = _ap.parse_args()
    RUNS, RES = _a.runs_dir, _a.results_dir
    os.makedirs(RES, exist_ok=True)
    arms = [a for a in ["base", "base_exact", "chip8", "chip8_lowlr"] if os.path.isdir(f"{RUNS}/{a}")]
    E = {}
    for a in arms:
        for tag in ("before", "after"):
            p = f"{RUNS}/{a}/eval_{tag}.json"
            if os.path.exists(p):
                E[(a, tag)] = json.load(open(p)); shutil.copy(p, f"{RES}/{a}_eval_{tag}.json")
        for f in ("train_log.jsonl", "args.json"):
            if os.path.exists(f"{RUNS}/{a}/{f}"):
                shutil.copy(f"{RUNS}/{a}/{f}", f"{RES}/{a}_{f}")
    L = [str(d) for d in range(2, 13)]
    out = []
    def acc_table():
        cols = [(a, t) for a in arms for t in ("before", "after") if (a, t) in E]
        out.append("| digits | " + " | ".join(f"{a} {t}" for a, t in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        for d in L:
            seen = "seen" if int(d) <= 6 else "UNSEEN"
            row = [f"{d} ({seen})"]
            for c in cols:
                r = E[c]["by_length"].get(d)
                row.append(f"{100*r['accuracy']:.0f}% ({r['correct']}/{r['n']})" if r else "-")
            out.append("| " + " | ".join(row) + " |")
        for name, rng in (("mean seen 2-6", range(2, 7)), ("mean unseen 7-12", range(7, 13)), ("mean all", range(2, 13))):
            row = [name]
            for c in cols:
                rs = [E[c]["by_length"][str(d)] for d in rng if str(d) in E[c]["by_length"]]
                n = sum(r["n"] for r in rs); k = sum(r["correct"] for r in rs)
                row.append(f"{100*k/n:.1f}%" if n else "-")
            out.append("| **" + row[0] + "** | " + " | ".join(row[1:]) + " |")
    def speed_table():
        out.append("| run | params (M) | tokens/problem | sec/problem | sec/correct | tokens/s | GFLOPs/problem | GFLOPs/correct | acc |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for (a, t), e in E.items():
            for nm, rng in (("2-6", range(2, 7)), ("7-12", range(7, 13)), ("all", range(2, 13))):
                rows = [r for r in e["rows"] if int(r["digits"]) in rng]
                n = len(rows); c = sum(r["correct"] for r in rows); gt = sum(r["gen_tokens"] for r in rows); sec = sum(r["sec"] for r in rows)
                fl = 2 * e["params_active"] * gt
                out.append(f"| {a} {t} [{nm}] | {e['params_active']/1e6:.0f} | {gt/n:.0f} | {sec/n:.2f} | {(sec/c if c else float('nan')):.2f} | {gt/sec:.0f} | {fl/n/1e9:.0f} | {(fl/c/1e9 if c else float('nan')):.0f} | {100*c/n:.1f}% |")
    def train_table():
        out.append("| run | steps | s/step (mean) | gen s | train s | peak gen GB | peak train GB | first10 sampled acc | last10 sampled acc | first10 tok | last10 tok |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for a in arms:
            p = f"{RUNS}/{a}/train_log.jsonl"
            if not os.path.exists(p): continue
            rs = [json.loads(l) for l in open(p)]
            if len(rs) < 10: continue
            m = lambda k, x: sum(r[k] for r in x) / len(x)
            out.append(f"| {a} | {len(rs)} | {m('t_step', rs):.1f} | {m('t_gen', rs):.1f} | {m('t_train', rs):.1f} | {max(r['peak_gen_gb'] for r in rs):.1f} | {max(r['peak_train_gb'] for r in rs):.1f} | {m('acc', rs[:10]):.3f} | {m('acc', rs[-10:]):.3f} | {m('mean_gen_tokens', rs[:10]):.0f} | {m('mean_gen_tokens', rs[-10:]):.0f} |")
    for title, fn in (("Accuracy by digit length (greedy)", acc_table), ("Speed / FLOPs (greedy eval, batch 20)", speed_table), ("Training cost", train_table)):
        out.append(f"\n### {title}\n"); fn()
    print("\n".join(out))



if __name__ == "__main__":
    main()
