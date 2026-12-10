"""CPU tests for qwenputer_mlx.icl: generators, holdout, determinism, leakage, scoring, statistics."""
import re
from math import comb

import pytest

from qwenputer_mlx import icl as I

NUM = re.compile(r"\d+")


def call(op, a, b, resp):
    return (f"<tool_call>\n<function={op}>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n"
            f"</function>\n</tool_call>\n<tool_response>\n{resp}\n</tool_response>\n<think>\n\n</think>\n\n")


@pytest.fixture(scope="module")
def test_cells():
    return I.build_cells("test")


@pytest.fixture(scope="module")
def dev_cells():
    return I.build_cells("dev", n_f12=8, n_f3=6, n_f4=6)


def py_eval(expr):
    assert re.fullmatch(r"[0-9 +\-*()]+", expr), expr
    return eval(expr)  # noqa: S307  (digits and + - * ( ) only)


# ----------------------------------------------------------------------------- rendering / templates
def test_render_matches_python_precedence_for_every_template():
    for nops in (2, 3):
        for arity in (2, 3):
            for t in I.all_templates(nops, arity):
                env = {"a": 7, "b": 11, "c": 13}
                s = I.render(t, {k: str(v) for k, v in env.items()})
                assert py_eval(s) == I.evaluate(t, env), (I.render(t), s)


def test_render_known():
    t = ("sub", ("mul", ("add", "a", "b"), "b"), "a")
    assert I.render(t) == "(a + b) * b - a"
    assert I.render(("sub", "a", ("sub", "b", "c"))) == "a - (b - c)"
    assert I.render(("add", "a", ("mul", "b", "c"))) == "a + b * c"


def test_templates_nontrivial_and_counted():
    for nops in (2, 3):
        for arity in (2, 3):
            ts = I.all_templates(nops, arity)
            assert len(ts) > 15
            for t in ts:
                assert I.n_ops(t) == nops and set(I.leaves(t)) == set("abc"[:arity])
                # no sub-expression equal to a variable/fewer-op expression, no repeated sub-expression
                assert not I._is_trivial(t, "abc"[:arity])
                assert not I._identical_children(t)


def test_template_split_disjoint_and_total():
    for nops in (2, 3):
        for arity in (2, 3):
            dev = {I.render(t) for t in I.template_pool(nops, arity, "dev")}
            tst = {I.render(t) for t in I.template_pool(nops, arity, "test")}
            assert dev and tst and not dev & tst
            assert dev | tst == {I.render(t) for t in I.all_templates(nops, arity)}


def test_name_pools_disjoint_and_nonreserved():
    d, t = set(I.fn_names("dev")), set(I.fn_names("test"))
    assert not d & t and len(d) >= 40 and len(t) >= 100
    assert not (d | t) & I.RESERVED_NAMES
    for n in d | t:
        assert re.fullmatch(r"[a-z]+", n)


def test_dev_and_test_cells_share_no_template_or_name(dev_cells, test_cells):
    for fam in ("F1_k0", "F3_k4", "F4_k4"):
        dt = {p["template"] for p in dev_cells[fam]} | {p.get("pattern_template") for p in dev_cells[fam]}
        tt = {p["template"] for p in test_cells[fam]} | {p.get("pattern_template") for p in test_cells[fam]}
        assert not (dt & tt) - {None}
        assert not {p["name"] for p in dev_cells[fam]} & {p["name"] for p in test_cells[fam]}


# ----------------------------------------------------------------------------- sizes / structure
def test_cell_sizes_and_pairing(test_cells):
    assert list(test_cells) == list(I.CELLS)
    assert [len(test_cells[c]) for c in I.CELLS] == [40, 40, 40, 40, 30, 30, 40]
    ids = [p["id"] for p in test_cells["F1_k0"]]
    for c in ("F2_k2", "F2_k4", "F2s_k4", "plain"):
        assert [p["id"] for p in test_cells[c]] == ids
        assert [p["answer"] for p in test_cells[c]] == [p["answer"] for p in test_cells["F1_k0"]]
    nops = [p["nops"] for p in test_cells["F1_k0"]]
    assert nops.count(2) == 20 and nops.count(3) == 20
    for c in I.CELLS:
        assert len({p["id"] for p in test_cells[c]}) == len(test_cells[c])
        assert all(len(p["plan"]) == p["nops"] for p in test_cells[c])
    # distinct functions and names within the paired set
    assert len({p["template"] for p in test_cells["F1_k0"]}) == 40
    assert len({p["name"] for p in test_cells["F1_k0"]}) == 40


def test_determinism_and_prefix_stability():
    a, b = I.build_cells("test"), I.build_cells("test")
    assert a == b
    small = I.build_cells("test", n_f12=6, n_f3=4, n_f4=4)
    for c in I.CELLS:
        assert small[c] == a[c][:len(small[c])]
    assert I.problems_sha(a["F1_k0"]) == I.problems_sha(b["F1_k0"]) != I.problems_sha(a["F2_k2"])


# ----------------------------------------------------------------------------- answers
DEF = re.compile(r"Define (\w+)\(([a-c, ]+)\) = (.+)\.")
ASK = re.compile(r"Compute (\w+)\(([\d, ]+)\)\.")
DEMO = re.compile(r"^(\w+)\(([\d, ]+)\): (.+)\. Answer: (\d+)$")
STEP = re.compile(r"(\d+) (\+|-|\*|plus|minus|times) (\d+) = (\d+)")
SYMOF = {"plus": "+", "minus": "-", "times": "*", "+": "+", "-": "-", "*": "*"}


def _subst(expr, vs, args):
    out = expr
    for v, x in zip(vs, args):
        out = re.sub(rf"\b{v}\b", str(x), out)
    return out


def check_demo_line(line, name, vs, expr):
    m = DEMO.match(line)
    assert m and m.group(1) == name
    args = [int(x) for x in m.group(2).split(",")]
    steps = STEP.findall(m.group(3))
    assert steps and len(steps) == len(re.findall(r"[+\-*]", expr))
    return_style = {"plus", "minus", "times"} & {st[1] for st in steps}
    assert (not return_style) or all(st[1] in ("plus", "minus", "times") for st in steps)  # no mixed styles
    for x, op, y, r in steps:
        assert py_eval(f"{x} {SYMOF[op]} {y}") == int(r)
    assert py_eval(_subst(expr, vs, args)) == int(m.group(4)) == int(steps[-1][3])
    return args


def test_defined_answers_and_demos_are_exact(test_cells):
    for cell in ("F1_k0", "F2_k2", "F2_k4", "F2s_k4"):
        for p in test_cells[cell]:
            q = p["question"]
            d = DEF.search(q)
            name, vs, expr = d.group(1), [v.strip() for v in d.group(2).split(",")], d.group(3)
            a = ASK.search(q)
            assert a.group(1) == name
            args = [int(x) for x in a.group(2).split(",")]
            assert py_eval(_subst(expr, vs, args)) == p["answer"] > 0
            assert all(100 <= x < 100000 for x in args), args
            demos = [l for l in q.splitlines() if DEMO.match(l)]
            assert len(demos) == p["k"]
            seen = set()
            for l in demos:
                da = check_demo_line(l, name, vs, expr)
                assert da != args and tuple(da) not in seen
                seen.add(tuple(da))


def test_plain_answers_are_exact(test_cells):
    for p in test_cells["plain"]:
        expr = re.fullmatch(r"Compute (.+)\.", p["question"]).group(1)
        assert py_eval(expr) == p["answer"]


def test_plain_same_numbers_as_f1(test_cells):
    for p, f in zip(test_cells["plain"], test_cells["F1_k0"]):
        nums = sorted(NUM.findall(p["question"]))
        args = sorted(NUM.findall(ASK.search(f["question"]).group(2)))
        assert set(args) <= set(nums)


def test_plan_replays_to_answer(test_cells):
    for c in I.CELLS:
        for p in test_cells[c]:
            vals = []
            for op, x, y in p["plan"]:
                assert x >= 0 and y >= 0
                vals.append(x + y if op == "add" else x - y if op == "sub" else x * y)
                assert 10 <= vals[-1] <= I.MAXV
            assert vals[-1] == p["answer"]
            keys = {(o, min(x, y), max(x, y)) if o != "sub" else (o, x, y) for o, x, y in p["plan"]}
            assert len(keys) == len(p["plan"])


def test_no_negative_anywhere(test_cells, dev_cells):
    for cells in (test_cells, dev_cells):
        for c in I.CELLS:
            for p in cells[c]:
                assert p["answer"] >= 10
                assert not re.search(r"(?<![\w)]) ?-\d", p["question"].replace(" - ", " "))
                for st in STEP.findall(p["question"]):
                    assert int(st[3]) >= 0


def test_f3_hidden_answer_and_identifiability(test_cells):
    for p in test_cells["F3_k4"]:
        pairs = [tuple(map(int, m)) for m in re.findall(r"\w+\((\d+), (\d+)\) = (\d+)", p["question"])]
        assert len(pairs) == 4
        q = re.search(r"What is \w+\((\d+), (\d+)\)\?", p["question"])
        qa, qb = int(q.group(1)), int(q.group(2))
        assert all(10 <= x < 1000 for x in (qa, qb))
        expr = p["template"]
        assert all(py_eval(_subst(expr, "ab", (x, y))) == o for x, y, o in pairs)
        assert py_eval(_subst(expr, "ab", (qa, qb))) == p["answer"]
        assert "Define" not in p["question"] and "Worked" not in p["question"]
        cons = [t for t in I.all_templates(2, 2) if all(I.evaluate(t, dict(a=x, b=y)) == o for x, y, o in pairs)]
        assert cons and {I.evaluate(t, dict(a=qa, b=qb)) for t in cons} == {p["answer"]}
        assert p["answer"] not in {o for _, _, o in pairs}


def test_f4_definition_vs_pattern(test_cells):
    for p in test_cells["F4_k4"]:
        d = DEF.search(p["question"])
        name, vs, expr = d.group(1), [v.strip() for v in d.group(2).split(",")], d.group(3)
        assert expr == p["template"] != p["pattern_template"]
        a = ASK.search(p["question"])
        args = [int(x) for x in a.group(2).split(",")]
        assert py_eval(_subst(expr, vs, args)) == p["answer"]
        assert py_eval(_subst(p["pattern_template"], vs, args)) == p["pattern_answer"] != p["answer"]
        demos = [l for l in p["question"].splitlines() if DEMO.match(l)]
        assert len(demos) == 4
        for l in demos:  # demos follow the PATTERN function, not the definition
            da = check_demo_line(l, name, vs, p["pattern_template"])
            dm = DEMO.match(l)
            assert int(dm.group(4)) == py_eval(_subst(p["pattern_template"], vs, da))
        assert len(p["pattern_plan"]) == len(p["plan"]) == p["nops"]


def test_digit_ranges(test_cells):
    for c in ("F1_k0", "F2_k4", "F4_k4"):
        ds = {p["digits"] for p in test_cells[c]}
        assert ds <= {3, 4, 5} and len(ds) >= 2
    assert {p["digits"] for p in test_cells["F3_k4"]} <= {2, 3}


# ----------------------------------------------------------------------------- leakage
def test_no_test_numbers_in_demos(test_cells, dev_cells):
    for cells in (test_cells, dev_cells):
        for cell in ("F2_k2", "F2_k4", "F2s_k4", "F4_k4", "F3_k4"):
            for p in cells[cell]:
                lines = p["question"].splitlines()
                a = ASK.search(p["question"]) or re.search(r"What is \w+\(([\d, ]+)\)\?", p["question"])
                test_args = {int(x) for x in re.findall(r"\d+", a.group(a.lastindex))}
                forbidden = test_args | {p["answer"]}
                if cell == "F4_k4":
                    forbidden |= {p["pattern_answer"]}
                demo_lines = [l for l in lines if (DEMO.match(l) or re.match(r"^\w+\(\d+, \d+\) = \d+$", l))]
                assert len(demo_lines) == p["k"]
                demo_nums = {int(x) for l in demo_lines for x in NUM.findall(l)}
                assert not demo_nums & forbidden, (p["id"], demo_nums & forbidden)
                # the exact test call and its answer never appear as text in the demos
                if cell != "F3_k4":
                    assert ASK.search(p["question"]).group(0) not in "\n".join(demo_lines)


def test_demos_nested_across_k(test_cells):
    for p2, p4 in zip(test_cells["F2_k2"], test_cells["F2_k4"]):
        d2 = [l for l in p2["question"].splitlines() if DEMO.match(l)]
        d4 = [l for l in p4["question"].splitlines() if DEMO.match(l)]
        assert d4[:2] == d2 and len(d4) == 4


def test_primary_demos_are_worded_and_sym_variant_is_symbolic(test_cells):
    for p, q in zip(test_cells["F2_k4"], test_cells["F2s_k4"]):
        assert " * " not in "\n".join(l for l in p["question"].splitlines() if DEMO.match(l))
        assert not re.search(r"\d [+*-] \d", p["question"])  # no 'number symbol number' anywhere in the worded prompt
        assert re.search(r"\d [+*-] \d", q["question"]) and q["answer"] == p["answer"]
        assert q["question"].splitlines()[0] == p["question"].splitlines()[0]


def test_k0_prompt_is_two_lines_no_examples(test_cells):
    for p in test_cells["F1_k0"]:
        assert p["question"].count("\n") == 1 and "Worked" not in p["question"] and "Answer" not in p["question"]
        assert p["question"].startswith("Define ")


def test_question_does_not_contain_answer_for_k0(test_cells):
    for p in test_cells["F1_k0"] + test_cells["plain"]:
        assert str(p["answer"]) not in NUM.findall(p["question"])


# ----------------------------------------------------------------------------- scoring on hand-written strings
P2 = dict(id="x", cell="F1_k0", family="F1", k=0, question="q", answer=11748951,
          plan=[["mul", 167, 70354], ["sub", 11749118, 167]], digits=5, op="icl")


def test_score_perfect_grounded():
    raw = call("mul", 167, 70354, 11749118) + call("sub", 11749118, 167, 11748951) + "The result is 11748951."
    r = I.score(P2, raw, True, 300, 120)
    assert r["correct"] and r["out_class"] == "correct_grounded" and r["exact_plan"] and r["calls_ok"]
    assert r["n_calls"] == 2 == r["n_required"] and not r["stall"] and r["plan_complete"]


def test_score_commutative_operand_order_ok():
    raw = call("mul", 70354, 167, 11749118) + call("sub", 11749118, 167, 11748951) + "11748951"
    assert I.score(P2, raw, True, 10, 5)["plan_complete"]
    bad = call("mul", 70354, 167, 11749118) + call("sub", 167, 11749118, 0) + "11748951"
    assert not I.score(P2, bad, True, 10, 5)["plan_complete"]  # sub is not commutative


def test_score_one_call_then_answer_is_partial():
    raw = call("mul", 167, 70354, 11749118) + "The result is 11749118."
    r = I.score(P2, raw, True, 100, 50)
    assert not r["correct"] and r["frac_plan"] == 0.5 and r["under_called"] and not r["plan_complete"]
    assert r["out_class"] == "wrong_copied_tool_result" and r["category"] == "partial_plan"


def test_score_right_answer_without_tool_is_ungrounded():
    r = I.score(P2, "The answer is 11748951.", True, 20, 0)
    assert not r["correct"] and r["answer_correct"] and r["out_class"] == "correct_ungrounded" and r["no_tool"]


def test_score_wrong_ungrounded_and_no_answer():
    r = I.score(P2, "I think it is 12345.", True, 20, 0)
    assert r["out_class"] == "wrong_ungrounded" and r["category"] == "no_tool_call"
    r = I.score(P2, "", True, 5, 0)
    assert r["out_class"] == "no_answer"


def test_score_stall_cap_and_repeat():
    raw = call("mul", 167, 70354, 11749118) * 5
    r = I.score(P2, raw, False, 2500, 500)
    assert r["stall"] and not r["correct"] and r["over_called"] and not r["finished"] and r["n_calls"] == 5
    assert "cap" in r["stall_reasons"]


def test_score_call_without_response():
    raw = ("<tool_call>\n<function=mul>\n<parameter=a>\n167\n</parameter>\n<parameter=b>\n70354\n</parameter>\n</function>\n</tool_call>\n")
    r = I.score(P2, raw, False, 2500, 200)
    assert "call_no_response" in r["stall_reasons"] and r["category"] == "stall_no_response"


def test_score_chip_only():
    r = I.score(P2, "", False, 2500, 2500)
    assert r["chip_only"] and r["no_tool"] and not r["correct"]
    assert not I.score(P2, "x", True, 10, 3)["chip_only"]


def test_score_f4_rule_detection():
    p = dict(P2, cell="F4_k4", family="F4", k=4, pattern_answer=777, pattern_plan=[["add", 167, 70354], ["add", 70521, 167]])
    ok = call("mul", 167, 70354, 11749118) + call("sub", 11749118, 167, 11748951) + "11748951"
    assert I.score(p, ok, True, 9, 4)["rule"] == "definition"
    pat = call("add", 167, 70354, 70521) + call("add", 70521, 167, 777) + "777"
    r = I.score(p, pat, True, 9, 4)
    assert r["rule"] == "pattern" and r["pattern_plan_complete"] and not r["plan_complete"] and not r["correct"]
    assert I.score(p, "5", True, 9, 0)["rule"] == "other"


# ----------------------------------------------------------------------------- statistics
def test_sign_test_exact():
    assert I.sign_test(0, 0) == 1.0
    assert I.sign_test(8, 0) == pytest.approx(2 / 256)
    assert I.sign_test(7, 0) == pytest.approx(2 / 128)
    assert I.sign_test(5, 5) == 1.0
    assert I.sign_test(1, 9) == pytest.approx(2 * (1 + 10) / 1024)
    assert I.sign_test(10, 1) == pytest.approx(2 * (1 + 11) / 2048)
    n, k = 13, 3
    assert I.sign_test(k, n - k) == pytest.approx(2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def test_paired_flips():
    a = [dict(id=str(i), correct=c) for i, c in enumerate([1, 1, 0, 0, 0, 1])]
    b = [dict(id=str(i), correct=c) for i, c in enumerate([1, 0, 1, 1, 0, 1])]
    f = I.paired_flips(a, b)
    assert (f["n"], f["a"], f["b"], f["better"], f["worse"]) == (6, 3, 4, 2, 1)
    # only common ids are paired
    assert I.paired_flips(a[:3], b[3:])["n"] == 0
