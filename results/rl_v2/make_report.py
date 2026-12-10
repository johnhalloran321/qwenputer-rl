"""Paired tables for the v2 curriculum run vs the pre-RL baseline (CPU only, reads JSON, no model).
Usage: python results/rl_v2/make_report.py > results/rl_v2/tables.md
"""
import json, collections
from math import comb
R = "runs/"
T = json.load(open(R + "eval_curriculum_step100/seed0/eval_final.json"))
B = json.load(open(R + "eval_preRL_baseline/seed0/eval_final.json"))
rows = lambda d: d["rows"] if isinstance(d, dict) else d

def sign_p(w, b):
    n = w + b
    if n == 0: return 1.0
    k = min(w, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

print("## Per suite: pre-RL vs step-100 (paired on identical items; exact two-sided sign test on discordant pairs)\n")
print("| suite | n | pre-RL | step100 | worse (right->wrong) | better (wrong->right) | p | mean tok pre | mean tok step100 | unfinished pre | unfinished step100 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
tot = [0, 0, 0, 0]
detail = {}
for s in T:
    t, b = rows(T[s]), rows(B[s])
    assert len(t) == len(b) and all(x["question"] == y["question"] for x, y in zip(t, b)), s
    w = sum(1 for x, y in zip(t, b) if y["correct"] and not x["correct"])
    g = sum(1 for x, y in zip(t, b) if x["correct"] and not y["correct"])
    cb, ct = sum(y["correct"] for y in b), sum(x["correct"] for x in t)
    mt = lambda r: sum(x["gen_tokens"] for x in r) / len(r)
    uf = lambda r: sum(1 for x in r if not x["finished"])
    print(f"| {s} | {len(t)} | {cb} ({cb/len(t):.0%}) | {ct} ({ct/len(t):.0%}) | {w} | {g} | {sign_p(w,g):.3g} | {mt(b):.0f} | {mt(t):.0f} | {uf(b)} | {uf(t)} |")
    detail[s] = (b, t)

print("\n## Category counts (pre-RL -> step100)\n")
for s, (b, t) in detail.items():
    cb, ct = collections.Counter(x["category"] for x in b), collections.Counter(x["category"] for x in t)
    print(f"- {s}: " + ", ".join(f"{c} {cb.get(c,0)}->{ct.get(c,0)}" for c in sorted(set(cb) | set(ct))))

print("\n## Per-key (op pair / op) breakdown for emerge_* and val_chain2 (pre-RL -> step100, correct/n)\n")
for s in T:
    if not (s.startswith("emerge_") or s == "val_chain2"): continue
    b, t = detail[s]
    keys = sorted(set(x["key"] for x in t))
    print(f"- {s}: " + "; ".join(f"{k} {sum(y['correct'] for y in b if y['key']==k)}->{sum(x['correct'] for x in t if x['key']==k)}/{sum(1 for x in t if x['key']==k)}" for k in keys))

print("\n## Selected sub-breakdowns\n")
b, t = detail["guard_gcd_call"]
print("guard_gcd_call by digits:", {d: (sum(y['correct'] for y in b if y['digits']==d), sum(x['correct'] for x in t if x['digits']==d), sum(1 for x in t if x['digits']==d)) for d in sorted(set(x['digits'] for x in t))})
b, t = detail["guard_heldout_v1"]
print("guard_heldout_v1 by key (pre->step100/n):", {k: (sum(y['correct'] for y in b if y['key']==k), sum(x['correct'] for x in t if x['key']==k), sum(1 for x in t if x['key']==k)) for k in sorted(set(x['key'] for x in t))})
b, t = detail["emerge_word"]
print("emerge_word categories step100:", dict(collections.Counter(x['category'] for x in t)))
if "pair_in_train" in t[0]:
    for f in (True, False):
        print("emerge_word pair_in_train=%s: pre %d step100 %d / %d" % (f, sum(y['correct'] for y in b if y['pair_in_train']==f), sum(x['correct'] for x in t if x['pair_in_train']==f), sum(1 for x in t if x['pair_in_train']==f)))
