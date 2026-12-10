"""Capability probes for compositional / mixed-operation arithmetic (exact integer answers).

Families (all deterministic given a seed; operands of exactly `nd` digits):
  mixed2  'Compute a op1 b op2 c.'            a+b*c, a*b+c, a*b-c       (standard precedence)
  paren   'Compute (a + b) * c.'              (a+b)*c, a*(b+c), (a-b)*c, a*(b-c)
  chain   'Add a and b, then multiply by c, then subtract d.'   3-4 sequential ops, exactly one multiply
  word    short 2-3 op word problems (shop revenue, boxes, rows of trees, tickets)
  calc    the SAME expressions as mixed2/paren (first 15 of each per level), meant to be run with the
          upstream `calc` tool additionally declared (chip8 only; see run --calc).
Levels: 'in' = nd in 2..6 (6 problems per nd per 30), 'ext' = nd in 7..9 (10 per nd per 30).

Every problem carries `plan` (the correct sequence of binary ops with results, used to judge tool calls) and
`wrong_values` (answers a precedence / ignore-the-parentheses error would give).

    PYTHONPATH=. python -m qwenputer_mlx.probes --arm chip8 [--adapter DIR] --out results/probes/chip8_before.json
"""
import argparse
import ast
import json
import operator
import random
import re
import time
from collections import Counter
from fractions import Fraction

FAMILIES = ("mixed2", "paren", "chain", "word")
LEVELS = {"in": (2, 3, 4, 5, 6), "ext": (7, 8, 9)}
LEVEL_KEY = {"in": 1, "ext": 2}  # stored in problem["digits"]: only used by eval.evaluate for batching
SYM = {"add": "+", "sub": "-", "mul": "*"}
FN = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y}


def _rint(rng, nd):
    return rng.randint(10 ** (nd - 1), 10 ** nd - 1)


def _step(op, x, y):
    return {"op": op, "x": x, "y": y, "res": FN[op](x, y)}


def _finish(family, level, nd, question, answer, plan, wrong=None, expr=None):
    wrong = {k: v for k, v in (wrong or {}).items() if v != answer}
    return {"family": family, "level": level, "nd": nd, "digits": LEVEL_KEY[level], "op": family,
            "question": question, "answer": answer, "plan": plan, "wrong_values": wrong, "expr": expr}


# ------------------------------------------------------------------------------------------------ generators
def gen_mixed2(rng, nd, level):
    form = rng.choice(["a+b*c", "a*b+c", "a*b-c"])
    a, b, c = _rint(rng, nd), _rint(rng, nd), _rint(rng, nd)
    if form == "a+b*c":
        s1 = _step("mul", b, c)
        s2 = _step("add", a, s1["res"])
        expr, plan, ans, wrong = f"{a} + {b} * {c}", [s1, s2], a + b * c, {"left_to_right": (a + b) * c}
    elif form == "a*b+c":
        s1 = _step("mul", a, b)
        s2 = _step("add", s1["res"], c)
        expr, plan, ans, wrong = f"{a} * {b} + {c}", [s1, s2], a * b + c, {"left_to_right": a * (b + c)}
    else:  # a*b-c, a*b >= 10^(2nd-2) >= c for nd >= 2
        s1 = _step("mul", a, b)
        s2 = _step("sub", s1["res"], c)
        expr, plan, ans, wrong = f"{a} * {b} - {c}", [s1, s2], a * b - c, {"left_to_right": a * (b - c)}
    assert ans >= 0
    return _finish("mixed2", level, nd, f"Compute {expr}.", ans, plan, wrong, expr)


def gen_paren(rng, nd, level):
    form = rng.choice(["(a+b)*c", "a*(b+c)", "(a-b)*c", "a*(b-c)"])
    a, b, c = _rint(rng, nd), _rint(rng, nd), _rint(rng, nd)
    if form in ("(a-b)*c",) and a < b:
        a, b = b, a
    if form == "a*(b-c)" and b < c:
        b, c = c, b
    if form == "(a+b)*c":
        s1 = _step("add", a, b)
        plan, expr, wrong = [s1, _step("mul", s1["res"], c)], f"({a} + {b}) * {c}", {"ignore_parens": a + b * c}
    elif form == "a*(b+c)":
        s1 = _step("add", b, c)
        plan, expr, wrong = [s1, _step("mul", a, s1["res"])], f"{a} * ({b} + {c})", {"ignore_parens": a * b + c}
    elif form == "(a-b)*c":
        s1 = _step("sub", a, b)
        plan, expr, wrong = [s1, _step("mul", s1["res"], c)], f"({a} - {b}) * {c}", {"ignore_parens": a - b * c}
    else:
        s1 = _step("sub", b, c)
        plan, expr, wrong = [s1, _step("mul", a, s1["res"])], f"{a} * ({b} - {c})", {"ignore_parens": a * b - c}
    return _finish("paren", level, nd, f"Compute {expr}.", plan[-1]["res"], plan, wrong, expr)


def gen_chain(rng, nd, level):
    n_ops = rng.choice([3, 4])
    kinds = ["mul"] + [rng.choice(["add", "sub"]) for _ in range(n_ops - 1)]
    rng.shuffle(kinds)
    a, b = _rint(rng, nd), _rint(rng, nd)
    op0 = kinds[0]
    if op0 == "sub" and a < b:
        a, b = b, a
    st = _step(op0, a, b)
    plan = [st]
    words = {"add": f"Add {a} and {b}", "mul": f"Multiply {a} and {b}", "sub": f"Subtract {b} from {a}"}[op0]
    parts = [words]
    cur = st["res"]
    for k in kinds[1:]:
        v = _rint(rng, nd)
        if k == "sub" and v > cur:
            v = rng.randint(0, cur)
        plan.append(_step(k, cur, v))
        cur = plan[-1]["res"]
        parts.append({"add": f"add {v}", "mul": f"multiply by {v}", "sub": f"subtract {v}"}[k])
    q = ", then ".join(parts) + "."
    return _finish("chain", level, nd, q, cur, plan)


def gen_word(rng, nd, level):
    t = rng.randrange(4)
    x, y, p, q = (_rint(rng, nd) for _ in range(4))
    if t == 0:
        s1, s2 = _step("mul", x, p), _step("mul", y, q)
        plan = [s1, s2, _step("add", s1["res"], s2["res"])]
        qs = (f"A shop sells {x} items at {p} dollars each and a further {y} items at {q} dollars each. "
              f"What is the total revenue in dollars?")
    elif t == 1:
        s1 = _step("mul", y, x)
        z = rng.randint(1, s1["res"])
        plan = [s1, _step("sub", s1["res"], z)]
        qs = (f"A box holds {x} pencils. A school buys {y} boxes and then gives away {z} pencils. "
              f"How many pencils does it have left?")
    elif t == 2:
        s1 = _step("mul", x, y)
        plan = [s1, _step("add", s1["res"], p)]
        qs = (f"An orchard has {x} rows with {y} trees in each row. The farmer then plants {p} more trees. "
              f"How many trees are there in total?")
    else:
        s1 = _step("mul", x, p)
        d = rng.randint(1, s1["res"])
        plan = [s1, _step("sub", s1["res"], d)]
        qs = (f"Each ticket costs {p} dollars. A group buys {x} tickets and receives a discount of {d} "
              f"dollars on the whole order. How many dollars does the group pay?")
    return _finish("word", level, nd, qs, plan[-1]["res"], plan)


GENS = {"mixed2": gen_mixed2, "paren": gen_paren, "chain": gen_chain, "word": gen_word}


def make_family(family, level, n=30, seed=777):
    """n problems; nd cycles through the level's digit lengths, so counts per nd are balanced."""
    rng = random.Random(f"{seed}/{family}/{level}")
    nds = LEVELS[level]
    out = []
    for i in range(n):
        p = GENS[family](rng, nds[i % len(nds)], level)
        p["id"] = f"{family}-{level}-{i:02d}"
        out.append(p)
    return out


def make_probe_set(n=30, seed=777, families=FAMILIES):
    return [p for lv in LEVELS for f in families for p in make_family(f, lv, n, seed)]


def make_calc_set(n=30, seed=777):
    """The same expressions as mixed2/paren: first n//2 of each per level (n even), relabelled family 'calc'."""
    out = []
    for lv in LEVELS:
        for f in ("mixed2", "paren"):
            for p in make_family(f, lv, n, seed)[: n // 2]:
                q = dict(p)
                q["family"], q["op"], q["id"] = "calc", "calc", "calc-" + p["id"]
                q["src_family"] = f
                out.append(q)
    return out


# ------------------------------------------------------------------------------------------------ extraction
_TOKEN = re.compile(r"(?<![\d.,])(?<!\d)(?:(?<=[\s=(:$*>])-)?\d[\d,]*(?:\.\d+)?")
_BOXED = re.compile(r"\\boxed\{\s*([^{}]*?)\s*\}")


def _tok_to_int(s):
    """'1,234' -> 1234; '56.00' -> 56; '3.5' -> None (non-integer); trailing comma dropped."""
    s = s.rstrip(",").replace(",", "")
    if not s or s == "-":
        return None
    if "." in s:
        a, b = s.split(".", 1)
        return int(a) if set(b) <= {"0"} else None
    return int(s)


def extract_answer(text: str):
    """Final integer answer or None. Priority: last \\boxed{...}; else last integer token of the text
    (commas stripped, trailing sentence punctuation ignored, '56.0' -> 56, non-integer decimals do not
    count as an integer answer). A leading '-' only counts as a sign when preceded by whitespace/'='/'('."""
    if not text:
        return None
    bx = _BOXED.findall(text)
    if bx:
        t = re.sub(r"[\\$\s]|\\,|\\!|\\text\{[^}]*\}", "", bx[-1])
        m = re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", t)
        if m:
            return _tok_to_int(m.group(0))
    toks = _TOKEN.findall(text)
    for s in reversed(toks):
        v = _tok_to_int(s)
        if v is not None or "." in s:
            return v  # a non-integer decimal as the last number means: no valid integer answer
    return None


def reward(problem, text, finished=True):
    """(reward, correct, pred): 1.0 iff the extracted final integer equals the exact answer."""
    pred = extract_answer(text)
    ok = pred is not None and pred == problem["answer"]
    return (1.0 if ok else 0.0), ok, pred


# ------------------------------------------------------------------------------------------------ tool-call parsing
_CALL = re.compile(r"<function=([A-Za-z_0-9]+)>(.*?)(?:</function>|$)", re.S)
_PRM = re.compile(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", re.S)
_RESP = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_ALLOWED = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow}


def safe_eval(expr: str):
    """Exact evaluation of + - * / ^ ** and brackets with Fractions; None on anything else."""
    try:
        def ev(n):
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return Fraction(str(n.value))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                v = ev(n.operand)
                return -v if isinstance(n.op, ast.USub) else v
            if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED:
                l, r = ev(n.left), ev(n.right)
                if isinstance(n.op, ast.Pow):
                    if r.denominator != 1 or abs(r) > 64:
                        raise ValueError
                    return l ** int(r)
                return _ALLOWED[type(n.op)](l, r)
            raise ValueError
        return ev(ast.parse(expr.replace("^", "**").replace("\\times", "*").replace("×", "*"), mode="eval"))
    except Exception:
        return None


def parse_calls(text):
    """[{name, args:{param:str}}] in order."""
    return [{"name": m.group(1), "args": {k: v for k, v in _PRM.findall(m.group(2))}} for m in _CALL.finditer(text)]


def parse_responses(text):
    return [s.strip() for s in _RESP.findall(text)]


def expected_response(call):
    """Exact result string of a call, or None if unparsable. Mirrors the tool descriptions (div -> p/q if non-integer)."""
    n, a = call["name"], call["args"]
    try:
        if n == "calc":
            v = safe_eval(a.get("expression", ""))
            return None if v is None else (str(v.numerator) if v.denominator == 1 else str(v))
        x, y = int(a["a"]), int(a["b"])
        if n == "add":
            return str(x + y)
        if n == "sub":
            return str(x - y)
        if n == "mul":
            return str(x * y)
        if n == "mod":
            return str(x % y)
        if n == "gcd":
            import math
            return str(math.gcd(x, y))
        if n == "div":
            v = Fraction(x, y)
            return str(v.numerator) if v.denominator == 1 else None  # non-integer formats not modelled
    except Exception:
        return None
    return None


def _resp_matches(call, resp):
    e = expected_response(call)
    if e is not None:
        return resp == e
    if call["name"] == "div" or call["name"] == "calc":  # fraction / decimal outputs: compare numerically
        try:
            x, y = Fraction(int(call["args"]["a"])), Fraction(int(call["args"]["b"]))
            return Fraction(resp) == x / y
        except Exception:
            v = safe_eval(call["args"].get("expression", "")) if call["name"] == "calc" else None
            try:
                return v is not None and Fraction(resp) == v
            except Exception:
                return False
    return False


_EQ = re.compile(r"(\d+)\s*(\+|-|\\times|\*|×)\s*(\d+)\s*=\s*(\d+)")


def inline_equations(text):
    """('a op b = r') fills in the text (the circuit's inline '=' mechanism); returns (n, n_correct)."""
    n = c = 0
    for x, o, y, r in _EQ.findall(text):
        x, y = int(x), int(y)
        v = x + y if o == "+" else x - y if o == "-" else x * y
        n += 1
        c += v == int(r)
    return n, c


# ------------------------------------------------------------------------------------------------ annotation / diagnosis
def legit_values(p):
    vals = set()
    for s in p["plan"]:
        vals |= {s["x"], s["y"], s["res"]}
    vals |= set(p["wrong_values"].values())
    return vals


def annotate(p, raw, text, gen_tokens, finished, n_chip_tokens=0, chip=True):
    """Everything recorded per problem. `raw` = decoded generation (tool calls included), `text` = reward text."""
    rew, ok, pred = reward(p, text)
    calls, resps = parse_calls(raw), parse_responses(raw)
    names = [c["name"] for c in calls]
    resp_ok = [_resp_matches(c, r) for c, r in zip(calls, resps)]
    plan_ops = [s["op"] for s in p["plan"]]
    legit = legit_values(p)
    arg_vals = []
    for c in calls:
        for k, v in c["args"].items():
            try:
                arg_vals.append(int(v))
            except ValueError:
                pass
    n_inl, n_inl_ok = inline_equations(raw)
    row = dict(id=p["id"], family=p["family"], level=p["level"], nd=p["nd"], question=p["question"],
               answer=p["answer"], pred=pred, correct=ok, raw=raw, text=text, gen_tokens=gen_tokens,
               finished=finished, hit_cap=not finished, n_chip_tokens=n_chip_tokens,
               tool_names=names, n_tool_calls=len(calls), n_tool_responses=len(resps),
               tool_response_correct=resp_ok, all_tool_responses_correct=bool(resp_ok) and all(resp_ok),
               unanswered_call=len(calls) > len(resps),
               calc_called="calc" in names, plan_ops=plan_ops, tool_seq_matches_plan=names == plan_ops,
               tool_multiset_matches_plan=sorted(names) == sorted(plan_ops),
               n_inline_eq=n_inl, n_inline_eq_correct=n_inl_ok,
               args_nonint=any(not re.fullmatch(r"-?\d+", v) for c in calls for k, v in c["args"].items()
                               if c["name"] != "calc"),
               args_all_legit=all(v in legit for v in arg_vals) if arg_vals else None,
               last_response_is_answer=bool(resps) and resps[-1] == str(p["answer"]),
               true_answer_in_responses=str(p["answer"]) in resps,
               matches_wrong_value=next((k for k, v in p["wrong_values"].items() if pred == v), None))
    row["category"] = classify(row, p, chip)
    return row


def classify(r, p, chip=True):
    """Mutually exclusive failure category (first match)."""
    if r["correct"]:
        return "correct"
    if r["hit_cap"]:  # chip8: almost always the circuit stuck after the model wrote 'expr =' (inline-fill mechanism)
        return "nonterminating_after_eq" if r["raw"].rstrip().endswith("=") else "nonterminating"
    if r["matches_wrong_value"]:
        return "precedence_error"  # answer equals left-to-right / ignore-parentheses value
    if not chip:
        return "wrong_answer_no_tool"
    if r["n_tool_calls"] == 0 and r["n_inline_eq"] == 0:
        return "no_tool_call"
    if r["args_nonint"]:
        return "expression_in_tool_arg"  # e.g. <parameter=b>5117 + 7022</parameter>: circuit output is garbage
    if r["n_tool_responses"] and not r["all_tool_responses_correct"]:
        return "tool_response_wrong"
    if r["true_answer_in_responses"]:
        return "answer_lost_after_correct_tool"
    if r["n_tool_calls"] == 0:
        return "inline_only_wrong"
    n = r["n_tool_calls"]
    if n < len(r["plan_ops"]) and r["tool_names"] == r["plan_ops"][:n] and r["args_all_legit"] is not False:
        return "premature_stop"  # correct first call(s), then reported the partial result as the answer
    if not r["tool_seq_matches_plan"]:
        return "wrong_tool_or_order"  # e.g. add instead of mul, or steps in another order (results themselves correct)
    if r["args_all_legit"] is False:
        return "bad_tool_args"  # right tool sequence but a call used a number that is neither operand nor valid intermediate
    return "composition_wrong"  # every call executed correctly on legit numbers, but result is not the answer


# ------------------------------------------------------------------------------------------------ run
def _calc_tool_arm(base_cls_arm):
    """ChipArm variant that additionally declares the upstream CALC_TOOL (read from the upstream demo module)."""
    arm = base_cls_arm
    MM = arm.MM
    d = MM._demo()
    tools = list(d.TOOLS) + [d.CALC_TOOL]

    def static(tok):
        if arm._static is None:
            arm._static = MM.static_prompt_ids(tok, tools=tools)
        return arm._static

    def suffix_ids(tok, problem):
        ids = MM.build_prompt_ids(tok, problem["question"], tools=tools)
        st = static(tok)
        assert ids[: len(st)] == st
        return ids[len(st):]

    arm.static, arm.suffix_ids = static, suffix_ids
    return arm


def run_probe(arm, model, tok, problems, max_tokens, batch_size=20, params=None, log=print, partial=None):
    from . import eval as E
    chip = arm.name == "chip8"
    raws = []
    orig = arm.reward_text
    off = getattr(arm, "off", 1 << 60)

    def rt(tok_, comp):
        stop = set(arm.stop_ids(tok_))
        raws.append(tok_.decode([t for t in comp if t < off and t not in stop]))
        return orig(tok_, comp)

    arm.reward_text = rt
    rows = []
    t_start = time.time()
    base_cache = arm.base_cache(model)
    ordered = sorted(problems, key=lambda p: (p["digits"], p["family"]))
    try:
        for i in range(0, len(ordered), batch_size):
            chunk = ordered[i: i + batch_size]
            del raws[:]
            res = E.evaluate(arm, model, tok, chunk, max_tokens, batch_size, params, verbose=True, base_cache=base_cache)
            assert len(raws) == len(res["rows"]) == len(chunk)
            for p, r, raw in zip(chunk, res["rows"], raws):
                row = annotate(p, raw, r["text"], r["gen_tokens"], r["finished"], r["n_chip_tokens"], chip)
                row["sec"] = r["sec"]
                rows.append(row)
            log(f"[{time.time() - t_start:6.0f}s] {len(rows)}/{len(ordered)} acc so far "
                f"{sum(x['correct'] for x in rows)}/{len(rows)}")
            if partial:
                partial(rows)
    finally:
        del arm.reward_text
    return rows


def summarize(rows):
    out = {}
    keys = sorted({(r["family"], r["level"]) for r in rows})
    for f, lv in keys + [("ALL", lv) for lv in sorted({r["level"] for r in rows})] + [("ALL", "all")]:
        rs = [r for r in rows if (f == "ALL" or r["family"] == f) and (lv == "all" or r["level"] == lv)]
        if not rs:
            continue
        out[f"{f}/{lv}"] = dict(
            n=len(rs), correct=sum(r["correct"] for r in rs), tokens=sum(r["gen_tokens"] for r in rs) / len(rs),
            hit_cap=sum(r["hit_cap"] for r in rs), mean_tool_calls=sum(r["n_tool_calls"] for r in rs) / len(rs),
            no_tool=sum(r["n_tool_calls"] == 0 for r in rs), calc_called=sum(r["calc_called"] for r in rs),
            categories=dict(Counter(r["category"] for r in rs)), tools=dict(Counter(n for r in rs for n in r["tool_names"])))
    return out


def main():
    from . import paths as P
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "chip8"])
    ap.add_argument("--model", default=None, help="explicit checkpoint dir")
    P.add_path_args(ap)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=30, help="problems per family per level")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--calc", action="store_true", help="run the 'calc' family with CALC_TOOL declared (chip8 only)")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P.apply_path_args(a)
    import mlx.core as mx
    mx.set_cache_limit(2 * 1024 ** 3)
    from . import grpo as G
    from .arms import get_arm
    from .eval import count_params
    arm = get_arm(a.arm, a.model)
    model, tok = arm.load()
    params = count_params(model)
    if a.adapter:
        import pathlib
        cfg = json.load(open(pathlib.Path(a.adapter) / "adapter_config.json"))
        arm.apply_lora_cfg(model, cfg)
        G.load_adapter_weights(model, a.adapter)
    if a.calc:
        assert a.arm == "chip8"
        _calc_tool_arm(arm)
        probs = make_calc_set(a.n, a.seed)
    else:
        probs = make_probe_set(a.n, a.seed, a.families)
    mt = a.max_tokens or (2500 if a.arm == "chip8" else 1024)

    def dump(rows, final=False):
        json.dump(dict(arm=a.arm, adapter=a.adapter, calc_declared=a.calc, max_tokens=mt, seed=a.seed, n=a.n,
                       complete=final, summary=summarize(rows), rows=rows), open(a.out, "w"), indent=1)

    rows = run_probe(arm, model, tok, probs, mt, a.batch_size, params, partial=dump)
    dump(rows, True)
    for k, v in summarize(rows).items():
        print(k, f"{v['correct']}/{v['n']}", "tok", round(v["tokens"]), "cap", v["hit_cap"], "notool", v["no_tool"],
              "calc", v["calc_called"], v["categories"])


if __name__ == "__main__":
    main()
