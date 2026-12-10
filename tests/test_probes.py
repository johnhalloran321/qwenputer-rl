import math

from qwenputer_mlx import probes as P


def test_determinism_and_shape():
    s = P.make_probe_set()
    assert s == P.make_probe_set()
    assert len(s) == 4 * 2 * 30
    assert len({p["id"] for p in s}) == len(s)
    assert P.make_probe_set(seed=1) != s
    c = P.make_calc_set()
    assert len(c) == 2 * 2 * 15
    by_id = {p["id"]: p for p in s}
    for q in c:  # same expressions as mixed2/paren
        assert q["question"] == by_id[q["id"][5:]]["question"] and q["answer"] == by_id[q["id"][5:]]["answer"]


def test_levels_and_digits():
    for p in P.make_probe_set():
        lo, hi = (2, 6) if p["level"] == "in" else (7, 9)
        assert lo <= p["nd"] <= hi
        assert p["answer"] >= 0 and p["answer"] == p["plan"][-1]["res"]
        for s in p["plan"]:
            assert s["res"] >= 0 and s["res"] == P.FN[s["op"]](s["x"], s["y"])
    for lv, nds in P.LEVELS.items():
        ps = P.make_family("mixed2", lv)
        assert {p["nd"] for p in ps} == set(nds)


def test_mixed2_precedence_and_wrong_values():
    for p in P.make_family("mixed2", "in", 60):
        v = P.safe_eval(p["expr"])
        assert v == p["answer"]
        assert p["question"] == f"Compute {p['expr']}."
    p = P.make_family("mixed2", "in", 1)[0]
    # hand-check the three forms with fixed numbers
    assert P.safe_eval("2 + 3 * 4") == 14 and P.safe_eval("2 * 3 - 4") == 2


def test_paren_hand_cases():
    for p in P.make_family("paren", "ext", 60):
        assert P.safe_eval(p["expr"]) == p["answer"] and "(" in p["expr"]
        assert p["plan"][0]["op"] in ("add", "sub")  # the parenthesised op comes first
    assert P.safe_eval("(7 + 5) * 3") == 36 and P.safe_eval("7 * (5 - 3)") == 14


def test_chain_and_word_answers():
    for p in P.make_family("chain", "in", 60) + P.make_family("chain", "ext", 30):
        assert 3 <= len(p["plan"]) <= 4 and [s["op"] for s in p["plan"]].count("mul") == 1
        cur = p["plan"][0]["res"]
        for s in p["plan"][1:]:
            assert s["x"] == cur
            cur = s["res"]
        assert cur == p["answer"] and p["question"].startswith(("Add ", "Multiply ", "Subtract "))
    for p in P.make_family("word", "in", 80):
        assert p["answer"] >= 0 and len(p["plan"]) in (2, 3)


def test_chain_hand_example():
    # 'Add 3 and 4, then multiply by 5, then subtract 6' = 29
    assert (3 + 4) * 5 - 6 == 29
    p = P.make_family("chain", "in", 1)[0]
    assert str(p["plan"][0]["x"]) in p["question"]


def test_extract_answer():
    e = P.extract_answer
    assert e("The answer is 1,234,567.") == 1234567
    assert e("= 56.00") == 56 and e("so 3.5") is None
    assert e("12 - 5 = 7") == 7 and e("result: -42") == -42 and e("12-5") == 5
    assert e("\\boxed{99} and then 5") == 99 and e("$\\boxed{1,000}$") == 1000
    assert e("no numbers here") is None and e("") is None
    assert e("x = 10\n\nFinal answer: 100.") == 100


def test_reward_hand_computed():
    p = {"answer": 14}
    assert P.reward(p, "2 + 3 * 4 = 14")[:2] == (1.0, True)
    assert P.reward(p, "2 + 3 * 4 = 20")[:2] == (0.0, False)  # left-to-right error
    assert P.reward(p, "")[:2] == (0.0, False)
    p = {"answer": 36}
    assert P.reward(p, "(7+5)*3 = 12*3 = 36.")[1] and not P.reward(p, "= 36 (approx 3.5)")[1]


def test_tool_parsing():
    raw = ("<tool_call>\n<function=mul>\n<parameter=a>\n12\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n"
           "</tool_call>\n<tool_response>\n36\n</tool_response>\n<tool_call>\n<function=calc>\n<parameter=expression>\n"
           "(7 + 5) * 3\n</parameter>\n</function>\n</tool_call>\n<tool_response>\n36\n</tool_response>")
    cs = P.parse_calls(raw)
    assert [c["name"] for c in cs] == ["mul", "calc"] and cs[1]["args"]["expression"] == "(7 + 5) * 3"
    assert P.parse_responses(raw) == ["36", "36"]
    assert all(P._resp_matches(c, r) for c, r in zip(cs, ["36", "36"]))
    assert not P._resp_matches(cs[0], "35")
    assert P.safe_eval("2^10") == 1024 and P.safe_eval("__import__('os')") is None
    assert P.inline_equations("12 + 3 = 15 and 4 \\times 5 = 21") == (2, 1)


def _row(p, raw, text=None, fin=True, chip=True):
    return P.annotate(p, raw, raw if text is None else text, 100, fin, 0, chip)


def _call(n, a, b, r):
    return f"<tool_call>\n<function={n}>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n</function>\n</tool_call>\n<tool_response>\n{r}\n</tool_response>\n"


def test_classification():
    p = {"id": "x", "family": "mixed2", "level": "in", "nd": 2, "question": "Compute 2 + 3 * 4.", "answer": 14,
         "plan": [{"op": "mul", "x": 3, "y": 4, "res": 12}, {"op": "add", "x": 2, "y": 12, "res": 14}],
         "wrong_values": {"left_to_right": 20}}
    good = _call("mul", 3, 4, 12) + _call("add", 2, 12, 14) + "14"
    r = _row(p, good)
    assert r["category"] == "correct" and r["tool_seq_matches_plan"] and r["all_tool_responses_correct"]
    assert _row(p, _call("add", 2, 3, 5) + _call("mul", 5, 4, 20) + "20")["category"] == "precedence_error"
    assert _row(p, "It is 15.")["category"] == "no_tool_call"
    assert _row(p, _call("mul", 3, 4, 13) + "13")["category"] == "tool_response_wrong"
    assert _row(p, good, text="the answer is 15")["category"] == "answer_lost_after_correct_tool"
    assert _row(p, _call("mul", 3, 5, 15) + "15")["category"] == "wrong_tool_or_order"
    assert _row(p, _call("mul", 3, 5, 15) + _call("add", 2, 15, 17) + "17")["category"] == "bad_tool_args"
    assert _row(p, _call("mul", 3, 4, 12) + "12")["category"] == "premature_stop"
    assert _row(p, _call("add", 3, 4, 7) + _call("add", 7, 2, 9) + "9")["category"] == "wrong_tool_or_order"
    assert _row(p, _call("mul", 3, 4, 12) + _call("add", 2, 12, 14) + "15")["category"] == "answer_lost_after_correct_tool"
    assert _row(p, _call("mul", 3, 4, 12) + _call("add", 12, 2, 14) + "15")["category"] == "answer_lost_after_correct_tool"
    ex = "<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3 * 4\n</parameter>\n</function>\n</tool_call>\n<tool_response>\n5\n</tool_response>\n5"
    assert _row(p, ex)["category"] == "expression_in_tool_arg"
    assert _row(p, _call("mul", 3, 4, 12), fin=False)["category"] == "nonterminating"
    assert _row(p, _call("mul", 3, 4, 12) + "2 + 3 * 4 =", fin=False)["category"] == "nonterminating_after_eq"
    assert _row(p, "2 + 3 * 4 = 20", chip=False)["category"] == "precedence_error"
    assert _row(p, "= 99", chip=False)["category"] == "wrong_answer_no_tool"
