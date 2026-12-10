from qwenputer_mlx import stall_v2 as S


def row(q, correct, fin, tok, cat="correct", tail="x"):
    return dict(question=q, correct=correct, finished=fin, gen_tokens=tok, category=cat, raw_tail=tail)


def test_should_cut_rule():
    assert S.should_cut("", 151) and not S.should_cut("", 150) and not S.should_cut("", 999, saw_response=False)


def test_analyze_loop_savings_and_label_safety():
    before = [row("g1", True, True, 1000)]
    after = [row("g1", False, False, 3000, "tool_ok_answer_lost", "</tool_response>\n\ngcd(1, 2) ="),
             row("a", True, True, 200, tail="</tool_response>\n\nThe result is 5."),
             row("n", False, False, 3000, "stall_no_response", "</tool_call>")]
    r = S.analyze(after, before, k_tokens=150)
    assert r["tokens_saved_post_response_cutoff"] == 3000 - (940 + 150)       # onset = before tokens - 60
    assert r["label_changes"] == 0 and r["post_tool_loops"] == 1 and r["unfinished"] == 2
    assert S.budget_cut_risk(after + before, budgets=(100,))[100]["correct_lost"] == 2


def test_analyze_flags_unsafe_k():
    after = [row("a", True, True, 200, tail="</tool_response>" + "y" * 400)]
    assert S.analyze(after, k_tokens=150)["label_changes"] is None
