"""Held-out tool transfer study: div / mod / gcd problems (never trained on; RL used add/sub/mul only).

    PYTHONPATH=. python -m qwenputer_mlx.heldout --arm chip8 [--adapter DIR] --out results/heldout/chip8_after.json [--control]

Reuses eval.evaluate unchanged: a thin arm subclass records the full decoded text (tool calls included, chip
tokens removed) on every reward_text call, so tool names / arguments / tool responses can be parsed afterwards.
Reward = exact match on the last integer in the text (tasks.extract_answer), same as the existing arms.
"""
import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict

from . import tasks as T

HELDOUT_OPS = ("div", "mod", "gcd")
HELDOUT_LENGTHS = (2, 3, 4, 5, 6, 7, 8)

PHRASES = {
    "div": ["Compute {a} divided by {b}.", "What is {a} / {b}?", "Divide {a} by {b}."],
    "mod": ["What is {a} mod {b}?", "Compute {a} modulo {b}.", "What is the remainder when {a} is divided by {b}?"],
    "gcd": ["What is the greatest common divisor of {a} and {b}?", "Compute gcd({a}, {b}).",
            "Find the GCD of {a} and {b}."],
}


def _rint(rng, nd):  # random integer with exactly nd digits
    return rng.randint(10 ** (nd - 1) if nd > 1 else 1, 10 ** nd - 1)


def make_heldout_problem(rng: random.Random, op: str, digits: int) -> dict:
    """`digits` = number of digits of the first operand a (a, b both `digits` long for gcd)."""
    if op == "div":  # exact: a = b*q, q has 2-5 digits, a has exactly `digits` digits
        while True:
            qlen = rng.randint(2, min(5, max(2, digits - 1)))
            blen = max(1, digits - qlen)
            b, q = max(2, _rint(rng, blen)), _rint(rng, qlen)
            a = b * q
            if len(str(a)) == digits:
                break
        ans = q
    elif op == "mod":  # a > b guaranteed (b shorter than a); b >= 2
        blen = rng.randint(1, max(1, digits - 1))
        a, b = _rint(rng, digits), max(2, _rint(rng, blen))
        ans = a % b
    elif op == "gcd":  # shared factor g >= 2, coprime cofactors
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        while True:
            g = rng.randint(2, max(2, min(10 ** max(1, digits // 2) - 1, hi // 2)))
            lo_m = max(2, -(-lo // g))
            if hi // g < lo_m + 1:
                continue
            m1, m2 = rng.randint(lo_m, hi // g), rng.randint(lo_m, hi // g)
            if m1 != m2 and math.gcd(m1, m2) == 1:
                break
        a, b = g * m1, g * m2
        ans = math.gcd(a, b)
    else:
        raise ValueError(op)
    q = rng.choice(PHRASES[op]).format(a=a, b=b)
    return {"op": op, "digits": digits, "a": a, "b": b, "answer": ans, "question": q}


def make_heldout_set(lengths=HELDOUT_LENGTHS, n_per_length=40, seed=4321, ops=HELDOUT_OPS):
    out = []
    for d in lengths:
        rng = random.Random(seed * 1000 + d)
        for i in range(n_per_length):
            out.append(make_heldout_problem(rng, ops[i % len(ops)], d))
    return out


# ---- parsing of generated text -------------------------------------------------------------------
_FN = re.compile(r"<function=([A-Za-z_0-9]+)>")
_PARAM = re.compile(r"<parameter=(\w+)>\s*(-?\d+)\s*</parameter>")
_RESP = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def parse_tool_calls(text: str):
    """[(name, {param: int})...] in order of appearance."""
    calls = []
    for m in re.finditer(r"<function=([A-Za-z_0-9]+)>(.*?)(?:</function>|$)", text, re.S):
        calls.append((m.group(1), {k: int(v) for k, v in _PARAM.findall(m.group(2))}))
    return calls


def parse_tool_responses(text: str):
    return [s.strip() for s in _RESP.findall(text)]


def annotate(row, problem, raw):
    calls = parse_tool_calls(raw)
    resp = parse_tool_responses(raw)
    names = [c[0] for c in calls]
    right = problem["op"]
    row.update(question=problem["question"], a=problem["a"], b=problem["b"], answer=problem["answer"],
               raw_tail=raw[-600:], tool_names=names, tool_called=bool(names),
               tool_right=right in names, tool_first_right=bool(names) and names[0] == right,
               tool_only_right=bool(names) and set(names) == {right},
               tool_args_ok=any(n == right and p.get("a") == problem["a"] and p.get("b") == problem["b"]
                                for n, p in calls),
               tool_responses=resp[:4],
               resp_noninteger=any(not re.fullmatch(r"-?\d+", r) for r in resp),
               resp_correct=any(r == str(problem["answer"]) for r in resp))
    return row


def classify(row):
    """Failure/success category (chip arms only; plain arm has no tools)."""
    if row["correct"]:
        return "correct"
    if not row["tool_called"]:
        return "no_tool_call"
    if not row["tool_right"]:
        return "wrong_tool"
    if not row["tool_args_ok"]:
        return "bad_tool_args"
    if row["resp_noninteger"]:
        return "tool_noninteger_output"
    if not row["resp_correct"]:
        return "tool_output_wrong"
    return "tool_ok_answer_lost"  # right tool+args, right circuit output, final extraction wrong


def run_eval(arm, model, tok, problems, max_tokens, batch_size, params=None):
    """Wraps eval.evaluate; returns its result dict with annotated rows."""
    from . import eval as E
    raws = []
    orig = arm.reward_text

    def rt(tok_, comp):
        raws.append(tok_.decode([t for t in comp if t < getattr(arm, "off", 1 << 60)
                                 and t not in set(arm.stop_ids(tok_))]))
        return orig(tok_, comp)

    arm.reward_text = rt
    try:
        # evaluate() batches per digit length in sorted order, rows follow that order
        ordered = [p for d in sorted({p["digits"] for p in problems}) for p in problems if p["digits"] == d]
        res = E.evaluate(arm, model, tok, ordered, max_tokens, batch_size, params, verbose=True)
    finally:
        del arm.reward_text
    assert len(raws) == len(res["rows"]) == len(ordered)
    for r, p, raw in zip(res["rows"], ordered, raws):
        annotate(r, p, raw)
        r["category"] = classify(r)
    res["rows"] = res["rows"]
    return res


def summarize(res, chip=True):
    rows = res["rows"]
    out = {}
    for op in sorted({r["op"] for r in rows}):
        rs = [r for r in rows if r["op"] == op]
        c = [r for r in rs if r["correct"]]
        d = dict(n=len(rs), acc=len(c) / len(rs), tok=sum(r["gen_tokens"] for r in rs) / len(rs),
                 sec_per_correct=(sum(r["sec"] for r in rs) / len(c) if c else None))
        if chip:
            d.update(tool_right=sum(r["tool_right"] for r in rs) / len(rs),
                     no_tool=sum(not r["tool_called"] for r in rs) / len(rs),
                     tools_used=dict(Counter(n for r in rs for n in r["tool_names"])),
                     categories=dict(Counter(r["category"] for r in rs)))
        out[op] = d
    return out


def main():
    from . import paths as P
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "chip8"])
    P.add_path_args(ap)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(HELDOUT_LENGTHS))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--control", action="store_true", help="also re-run add/sub/mul at lengths 2,7,12 (n=40)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P.apply_path_args(a)
    import mlx.core as mx
    mx.set_cache_limit(2 * 1024 ** 3)
    from . import grpo as G
    from .arms import get_arm
    from .eval import count_params
    arm = get_arm(a.arm)
    model, tok = arm.load()
    params = count_params(model)
    if a.adapter:
        import pathlib
        cfg = json.load(open(pathlib.Path(a.adapter) / "adapter_config.json"))
        arm.apply_lora_cfg(model, cfg)
        G.load_adapter_weights(model, a.adapter)
    mt = a.max_tokens or (3000 if a.arm == "chip8" else 768)
    probs = make_heldout_set(a.lengths, a.n)
    res = run_eval(arm, model, tok, probs, mt, a.batch_size, params)
    res["heldout_summary"] = summarize(res, chip=a.arm == "chip8")
    res["adapter"] = a.adapter
    if a.control:
        cp = T.make_eval_set([2, 7, 12], 40)
        ctl = run_eval(arm, model, tok, cp, mt, a.batch_size, params)
        res["control"] = {k: ctl[k] for k in ("by_length", "overall", "by_op", "rows")}
    json.dump(res, open(a.out, "w"), indent=1)
    print({k: (v["acc"], v["n"]) for k, v in res["heldout_summary"].items()}, "overall", res["overall"]["accuracy"])


if __name__ == "__main__":
    main()
