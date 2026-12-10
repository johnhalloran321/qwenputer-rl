import json
import pathlib

import pytest

from qwenputer_mlx import rewards_v2 as R
from qwenputer_mlx import tasks_v2 as V
from qwenputer_mlx import heldout as H

CFG = R.RewardCfg()


def call(op, a, b, resp=None):
    s = f"<tool_call>\n<function={op}>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n</function>\n</tool_call>"
    if resp is not None:
        s += f"\n<tool_response>\n{resp}\n</tool_response>\n<think>\n\n</think>\n\n"
    return s


GCD = {"op": "gcd", "a": 3262, "b": 7182, "answer": 14, "digits": 4, "question": "Compute gcd(3262, 7182).",
       "plan": [("gcd", 3262, 7182)]}
# chain: (84 + 16) * 3 = 300
CH = {"op": "add>mul", "a": 84, "b": 16, "answer": 300, "digits": 2, "n_steps": 2,
      "question": "Compute (84 + 16) \\times 3.", "plan": [("add", 84, 16), ("mul", 100, 3)]}


def good_gcd(tail="gcd(3262, 7182) = 14."):
    return call("gcd", 3262, 7182, 14) + tail


# --- the observed failure strings (copied from results/heldout/chip8_after.json raw_tail) -------------------
LOOP = ("<tool_call>\n<function=gcd>\n<parameter=a>\n3262\n</parameter>\n<parameter=b>\n7182\n</parameter>\n"
        "</function>\n</tool_call>\n<tool_response>\n14\n</tool_response>\n<think>\n\n</think>\n\ngcd(3262, 7182) =")
NORESP = ("<tool_call>\n<function=gcd>\n<parameter=a>\n2741385\n</parameter>\n<parameter=b>\n7780056\n</parameter>\n"
          "</function>\n</tool_call>")
OK_PHRASED = ("<tool_call>\n<function=gcd>\n<parameter=a>\n65\n</parameter>\n<parameter=b>\n60\n</parameter>\n"
              "</function>\n</tool_call>\n<tool_response>\n5\n</tool_response>\n<think>\n\n</think>\n\n"
              "The GCD of 65 and 60 is 5.")


def test_v1_reward_was_fooled_by_the_loop():
    # documents the bug: v1 extraction returns the second operand of the echoed expression
    from qwenputer_mlx import tasks as T
    assert T.extract_answer("\n<think>\n\n</think>\n\ngcd(3262, 7182) =") == 7182


def test_loop_has_no_final_answer_and_is_stall():
    r = R.reward(GCD, LOOP, finished=False)
    assert r.final is None and not r.correct
    assert "trailing_eq" in r.flags and "cap" in r.flags
    assert r.parts["stall"] == -CFG.p_stall
    assert r.parts["tool"] == pytest.approx(CFG.w_tool)           # call and value were right
    assert R.classify(GCD, LOOP, False) == "post_tool_loop"


def test_loop_even_if_flagged_finished_is_not_correct():
    r = R.reward(GCD, LOOP, finished=True)
    assert not r.correct and "trailing_eq" in r.flags


def test_no_response_stall_7_8_digit():
    p = {"op": "gcd", "a": 2741385, "b": 7780056, "answer": 537, "digits": 7, "plan": [("gcd", 2741385, 7780056)]}
    r = R.reward(p, NORESP, finished=False)
    assert "call_no_response" in r.flags and not r.correct
    assert R.classify(p, NORESP, False) == "stall_no_response"


def test_phrasing_variants_correct():
    p = {"op": "gcd", "a": 65, "b": 60, "answer": 5, "digits": 2, "plan": [("gcd", 65, 60)]}
    r = R.reward(p, OK_PHRASED, True)
    assert r.correct and r.final == 5 and r.parts["correct"] == 1.0 and "len" in r.parts
    assert R.classify(p, OK_PHRASED, True) == "correct"
    r2 = R.reward(GCD, good_gcd(), True)  # 'gcd(a, b) = 14.' style (the pre-RL 27/29 behaviour)
    assert r2.correct and R.classify(GCD, good_gcd(), True) == "correct"


def test_best_case_value():
    r = R.reward(GCD, good_gcd("14"), True)
    assert r.total == pytest.approx(CFG.w_correct + CFG.w_tool + CFG.w_finish)
    assert r.flags == ()


def test_stop_after_tool_uses_response():
    raw = call("gcd", 3262, 7182, 14).replace("<think>\n\n</think>\n\n", "")
    r = R.reward(GCD, raw, True)
    assert r.final == 14 and r.correct


def test_wrong_answer_branches():
    wrong = call("gcd", 3262, 7182, 14) + "The answer is 7182."
    r = R.reward(GCD, wrong, True)
    assert not r.correct and r.parts["tool"] == pytest.approx(CFG.w_tool * 1.0) and "stall" not in r.parts
    assert R.classify(GCD, wrong, True) == "answer_lost"
    wt = call("div", 3262, 7182, "1631/3591") + "The answer is 1631."
    r = R.reward(GCD, wt, True)
    assert r.parts["tool"] == 0 and R.classify(GCD, wt, True) == "wrong_tool_or_args"


def test_no_tool_branches():
    no = "The greatest common divisor is 14."
    r = R.reward(GCD, no, True)
    assert r.answer_correct and not r.correct and "ungrounded_correct" in r.flags and r.total == pytest.approx(CFG.no_tool_cap)
    assert R.classify(GCD, no, True) == "ungrounded_correct"
    r = R.reward(GCD, "The greatest common divisor is 12.", True)
    assert r.parts["no_tool"] == -CFG.p_no_tool and R.classify(GCD, "x 12", True) == "no_tool_call"
    # small single-op problems may be answered directly without penalty or cap
    small = {"op": "add", "a": 12, "b": 30, "answer": 42, "digits": 2, "plan": [("add", 12, 30)]}
    r = R.reward(small, "12 + 30 = 42", True)
    assert r.correct and "ungrounded_correct" not in r.flags and r.parts["correct"] == 1.0
    r = R.reward(small, "12 + 30 = 43", True)
    assert "no_tool" not in r.parts


def test_two_step_chain():
    raw = call("add", 84, 16, 100) + call("mul", 100, 3, 300) + "The result is 300."
    r = R.reward(CH, raw, True)
    assert r.correct and r.parts["tool"] == pytest.approx(CFG.w_tool)
    # only the second step via tool, first done "in head" with correct value: partial tool credit, still grounded
    raw2 = call("mul", 100, 3, 300) + "300"
    r2 = R.reward(CH, raw2, True)
    assert r2.correct and 0 < r2.parts["tool"] < CFG.w_tool
    # right final answer without any tool on a chain is capped
    r3 = R.reward(CH, "(84 + 16) x 3 = 300", True)
    assert r3.answer_correct and not r3.correct
    assert "ungrounded_correct" in r3.flags and r3.total == pytest.approx(CFG.no_tool_cap)
    # swapped operands accepted for commutative op
    raw4 = call("add", 16, 84, 100) + call("mul", 3, 100, 300) + "300"
    assert R.reward(CH, raw4, True).parts["tool"] == pytest.approx(CFG.w_tool)
    # wrong plan: chains where the second call used the wrong first result
    raw5 = call("add", 84, 16, 100) + call("mul", 84, 3, 252) + "252"
    r5 = R.reward(CH, raw5, True)
    assert not r5.correct and R.classify(CH, raw5, True) == "partial_plan"


def test_sub_not_commutative_in_matching():
    p = {"op": "sub", "a": 50, "b": 8, "answer": 42, "digits": 2, "plan": [("sub", 50, 8)]}
    assert R.plan_fraction([("sub", {"a": 8, "b": 50})], p["plan"]) == 0.0
    assert R.plan_fraction([("sub", {"a": 50, "b": 8})], p["plan"]) == 1.0


def test_extra_call_spam_penalty_and_cap():
    raw = call("gcd", 3262, 7182, 14) * 6 + "14"
    r = R.reward(GCD, raw, True)
    assert r.parts["extra_calls"] == -CFG.max_extra and "extra_calls" in r.flags
    assert r.correct
    r2 = R.reward(GCD, call("gcd", 3262, 7182, 14) * 2 + "14", True)
    assert "extra_calls" not in r2.flags  # one extra verification call is free


def test_fake_response_guard():
    # model typed the tool response itself: no chip tokens were emitted
    r = R.reward(GCD, good_gcd("14"), True, n_chip_tokens=0)
    assert "fake_response" in r.flags and "ungrounded_correct" in r.flags and r.parts["tool"] == 0
    assert R.classify(GCD, good_gcd("14"), True, n_chip_tokens=0) == "fake_response"
    r = R.reward(GCD, good_gcd("14"), True, n_chip_tokens=40)
    assert r.parts["correct"] == 1.0


def test_length_penalty_only_when_correct_and_bounded():
    short = R.reward(GCD, good_gcd("14"), True)
    mid = R.reward(GCD, good_gcd("14. " + "x" * 350), True)
    huge = R.reward(GCD, good_gcd("14. " + "x" * 5000), True)
    assert short.total > mid.total > huge.total
    assert huge.parts["len"] == -CFG.w_len
    wrong = R.reward(GCD, call("gcd", 3262, 7182, 14) + "no " + "x" * 5000 + " 13", True)
    assert "len" not in wrong.parts


def test_repeated_lines_flag():
    raw = call("gcd", 3262, 7182, 14) + "\n".join(["gcd(3262, 7182) = 14"] * 4)
    assert "repeat_line" in R.reward(GCD, raw, True).flags


def test_reward_ordering_monotone():
    """Strict order of desirability (best first). Every adjacent pair must be strictly decreasing."""
    small_wrong = call("gcd", 3262, 7182, 14) + "The answer is 7182."
    traces = [
        ("best", R.reward(GCD, good_gcd("14"), True)),
        ("verbose_correct", R.reward(GCD, good_gcd("14. " + "x" * 5000), True)),
        ("correct_no_tool", R.reward(GCD, "It is 14.", True)),
        ("tool_ok_misreport", R.reward(GCD, small_wrong, True)),
        ("wrong_tool_finished", R.reward(GCD, call("div", 3262, 7182, "1631/3591") + "1631", True)),
        ("loop_right_tool", R.reward(GCD, LOOP, False)),
        ("wrong_no_tool", R.reward(GCD, "It is 12.", True)),
        ("unfinished_no_tool", R.reward(GCD, "Let me think " * 20, False)),
    ]
    tot = [t.total for _, t in traces]
    for (n1, _), (n2, _), a, b in zip(traces, traces[1:], tot, tot[1:]):
        assert a > b, (n1, a, n2, b)


def test_chain_ordering():
    full = call("add", 84, 16, 100) + call("mul", 100, 3, 300) + "300"
    half = call("add", 84, 16, 100) + "The result is 101."
    none = "The result is 101."
    loop = call("add", 84, 16, 100) + call("mul", 100, 3, 300) + "\n<think>\n\n</think>\n\n(84 + 16) \\times 3 ="
    t = [R.reward(CH, full, True).total, R.reward(CH, half, True).total, R.reward(CH, loop, False).total,
         R.reward(CH, none, True).total]
    assert t[0] > t[1] > t[2] > t[3], t


def test_no_tool_arm():
    cfg = R.RewardCfg(has_tools=False)
    p = {"op": "add", "a": 1, "b": 2, "answer": 3, "digits": 1}
    r = R.reward(p, "so 1 + 2 = 3", True, n_gen_tokens=50, cfg=cfg)
    assert r.correct and r.total == pytest.approx(cfg.w_correct + cfg.w_finish)
    long = R.reward(p, "so 1 + 2 = 3", True, n_gen_tokens=10_000, cfg=cfg)
    assert long.total == pytest.approx(cfg.w_correct + cfg.w_finish - cfg.w_len)
    cut = R.reward(p, "so 1 + 2 = 3", False, n_gen_tokens=768, cfg=cfg)
    assert not cut.correct and cut.parts["stall"] == -cfg.p_stall
    assert R.classify(p, "x", False, cfg=cfg) == "unfinished"


def test_cfg_validation():
    with pytest.raises(ValueError):
        R.RewardCfg(w_len=-1).validate()
    with pytest.raises(ValueError):
        R.RewardCfg(tail_free_chars=700).validate()


def test_group_advantages():
    assert R.group_advantages([1, 1, 1, 1]) == [0.0] * 4
    assert R.group_advantages([1.0, 1.02, 0.99, 1.01]) == [0.0] * 4          # shaping jitter is not amplified
    a = R.group_advantages([1.3, 1.1, 0.0, -0.1])
    assert a[0] > a[1] > a[2] > a[3] and abs(sum(a)) < 1e-9
    assert max(abs(x) for x in R.group_advantages([0.0, 0.0, 0.0, 0.06])) <= 3.0
    assert R.group_advantages([]) == []


def test_real_rows_from_heldout_json():
    """Replay every raw row of the v1 after-RL gcd run through the reward: all 13 loops must be flagged,
    stalls caught and correct rows paid, with finished taken from the row."""
    path = pathlib.Path(__file__).resolve().parents[1] / "results" / "heldout" / "chip8_after.json"
    if not path.exists():
        pytest.skip("raw results not present")
    rows = json.load(open(path))["rows"]
    n_loop = n_stall = n_ok = 0
    for row in rows:
        if row["op"] != "gcd":
            continue
        p = {"op": "gcd", "a": row["a"], "b": row["b"], "answer": row["answer"], "digits": row["digits"],
             "plan": [("gcd", row["a"], row["b"])]}
        r = R.reward(p, row["raw_tail"], row["finished"])
        cat = R.classify(p, row["raw_tail"], row["finished"])
        if row["category"] == "tool_ok_answer_lost":
            n_loop += 1
            assert cat == "post_tool_loop" and not r.correct and r.total < 0.2, (row["question"], cat, r)
        elif row["category"] == "tool_output_wrong":
            n_stall += 1
            assert cat == "stall_no_response" and not r.correct
        elif row["category"] == "correct":
            n_ok += 1
            assert r.correct and cat == "correct", (row["question"], row["raw_tail"], cat)
    assert (n_loop, n_stall, n_ok) == (13, 10, 68)


def test_parse_calls_matches_heldout_and_is_safe():
    raw = good_gcd()
    assert R.parse_calls(raw) == H.parse_tool_calls(raw)
    evil = "<tool_call>\n<function=add>\n<parameter=a>\n" + "1" * 6000 + "\n</parameter>\n</function>" + "7" * 6000
    r = R.reward(GCD, evil, False)               # must not raise
    assert not r.correct
    R.classify(GCD, evil, False)
