import math
import re

from qwenputer_mlx import heldout as H
from qwenputer_mlx import tasks as T


def test_set_shape_and_determinism():
    s = H.make_heldout_set()
    assert len(s) == 7 * 40
    assert s == H.make_heldout_set()
    for d in H.HELDOUT_LENGTHS:
        assert len([p for p in s if p["digits"] == d]) == 40


def test_answers_correct_and_constraints():
    for p in H.make_heldout_set(n_per_length=60):
        a, b = p["a"], p["b"]
        assert len(str(a)) == p["digits"]
        if p["op"] == "div":
            assert a % b == 0 and a // b == p["answer"] and 10 <= p["answer"] < 10 ** 5 and b >= 2
        elif p["op"] == "mod":
            assert a > b >= 2 and p["answer"] == a % b
        else:
            assert p["answer"] == math.gcd(a, b) >= 2 and a != b
        assert str(a) in p["question"] and str(b) in p["question"]


def test_gcd_nontrivial_and_reward():
    g = [p for p in H.make_heldout_set() if p["op"] == "gcd"]
    assert all(p["answer"] > 1 for p in g)
    p = g[0]
    assert T.reward(p, f"The answer is {p['answer']}.")[1]
    assert not T.reward(p, "The answer is 0.")[1]


def test_tool_parsing():
    raw = ("<tool_call>\n<function=gcd>\n<parameter=a>\n84\n</parameter>\n<parameter=b>\n126\n</parameter>\n"
           "</function>\n</tool_call>\n<tool_response>\n42\n</tool_response>\nGCD is 42.")
    assert H.parse_tool_calls(raw) == [("gcd", {"a": 84, "b": 126})]
    assert H.parse_tool_responses(raw) == ["42"]
    assert H.parse_tool_calls("no tools 5") == []
    p = {"op": "gcd", "a": 84, "b": 126, "answer": 42, "question": "q"}
    r = H.annotate({"correct": True}, p, raw)
    assert r["tool_right"] and r["tool_args_ok"] and r["resp_correct"] and not r["resp_noninteger"]
    r2 = H.annotate({"correct": False}, p, raw.replace("gcd", "mod"))
    assert H.classify(r2) == "wrong_tool"
