"""Print markdown tables from results/heldout/*.json (run from gh/)."""
import json, collections, os
D = "results/heldout/"
runs = [("chip8_before", "chip8 before RL"), ("chip8_after", "chip8 after RL"),
        ("base_before", "plain before RL"), ("base_after", "plain after RL")]
R = {k: json.load(open(D + k + ".json")) for k, _ in runs if os.path.exists(D + k + ".json")}
ops = ["div", "mod", "gcd"]
def acc(rs): return f"{sum(r['correct'] for r in rs)}/{len(rs)}"
print("### Accuracy per op (correct/n)\n\n| run | div | mod | gcd | all |\n|---|---|---|---|---|")
for k, n in runs:
    if k in R:
        rows = R[k]["rows"]
        print(f"| {n} | " + " | ".join(acc([r for r in rows if r['op'] == o]) for o in ops) + f" | {acc(rows)} ({sum(r['correct'] for r in rows)/len(rows):.1%}) |")
print("\n### Accuracy per digit length (correct/40)\n\n| run | " + " | ".join(str(d) for d in range(2, 9)) + " |\n|---|" + "---|" * 7)
for k, n in runs:
    if k in R:
        print(f"| {n} | " + " | ".join(acc([r for r in R[k]['rows'] if r['digits'] == d]) for d in range(2, 9)) + " |")
print("\n### Tokens / problem, sec / correct, finished\n\n| run | gen tok/problem | sec/correct | frac finished |\n|---|---|---|---|")
for k, n in runs:
    if k in R:
        o = R[k]["overall"]; print(f"| {n} | {o['mean_gen_tokens']:.0f} | {o['sec_per_correct']:.2f} | {o['frac_finished']:.2f} |")
print("\n### chip8: tool selection (right tool called at least once), no-call rate, tools used, answer acc\n")
print("| run | op | n | right tool | no tool call | tools used | answer acc | answer acc given right tool |\n|---|---|---|---|---|---|---|---|")
for k, n in runs[:2]:
    if k in R:
        for o in ops + ["all"]:
            rs = [r for r in R[k]["rows"] if o == "all" or r["op"] == o]
            used = collections.Counter(t for r in rs for t in r["tool_names"])
            rt = [r for r in rs if r["tool_right"]]
            print(f"| {n} | {o} | {len(rs)} | {sum(r['tool_right'] for r in rs)} | {sum(not r['tool_called'] for r in rs)} | {dict(used)} | {acc(rs)} | {acc(rt)} |")
print("\n### chip8: outcome categories\n")
cats = ["correct", "no_tool_call", "wrong_tool", "bad_tool_args", "tool_noninteger_output", "tool_output_wrong", "tool_ok_answer_lost"]
print("| run | op | " + " | ".join(cats) + " |\n|---|---|" + "---|" * len(cats))
for k, n in runs[:2]:
    if k in R:
        for o in ops:
            c = collections.Counter(r["category"] for r in R[k]["rows"] if r["op"] == o)
            print(f"| {n} | {o} | " + " | ".join(str(c.get(x, 0)) for x in cats) + " |")
print("\n### Control: add/sub/mul lengths 2,7,12 (n=40) vs earlier eval\n")
print("| run | len | this harness | earlier eval | rows identical-correctness |\n|---|---|---|---|---|")
for k, ref in [("chip8_before", "chip8_eval_before"), ("chip8_after", "chip8_eval_after")]:
    if k in R and "control" in R[k]:
        old = json.load(open(f"../rl/results/{ref}.json"))
        for d in (2, 7, 12):
            a = [r for r in R[k]["control"]["rows"] if r["digits"] == d]
            b = [r for r in old["rows"] if r["digits"] == d]
            same = sum(x["correct"] == y["correct"] for x, y in zip(a, b))
            print(f"| {k} | {d} | {acc(a)} | {acc(b)} | {same}/{len(a)} |")
