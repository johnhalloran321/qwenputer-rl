"""Adversarial review tests for the ICL experiment (CPU only). Tests named test_BUG_* are expected to FAIL until fixed."""
import collections
import json
import random

import pytest

from qwenputer_mlx import icl as I
from qwenputer_mlx import report_icl as R
from qwenputer_mlx import run_icl as RI


# ------------------------------------------------------------------ helpers
def _call(op, a, b):
    return f"<tool_call>\n<function={op}>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n</function>\n</tool_call>\n"


def _resp(v):
    return f"<tool_response>\n{v}\n</tool_response>\n"


@pytest.fixture(scope="module")
def prob():
    cores = {c["id"]: c for c in I.make_cores(40)}
    p = I.build_cells("test", cells=("F1_k0",))["F1_k0"][0]
    c = cores[p["id"]]
    (o1, x1, y1), (o2, x2, y2) = c["plan"]
    good = _call(o1, x1, y1) + _resp(c["steps"][0][3]) + _call(o2, x2, y2) + _resp(c["answer"]) + f"Answer: {c['answer']}"
    return p, c, good


def _row(p, ok):
    r = dict(id=p["id"], cell=p["cell"], correct=ok, answer_correct=ok, out_class="correct_grounded" if ok else "wrong_ungrounded",
             plan_complete=ok, exact_plan=ok, under_called=False, over_called=False, no_tool=False, n_calls=2,
             n_required=p["nops"], gen_tokens=10, stall=False, finished=True, sec=1.0)
    if "pattern_answer" in p:
        r.update(rule="definition" if ok else "other", pattern_plan_complete=False)
    return r


def _data(models=("pre", "curr"), acc=0.5, seed=0):
    cells = I.build_cells("test")
    rng = random.Random(seed)
    return {m: {c: [_row(p, rng.random() < acc) for p in ps] for c, ps in cells.items()} for m in models}


# ------------------------------------------------------------------ generators: things that are fine (pins)
def test_pin_no_number_leak_and_truth_well_defined():
    for sp in ("dev", "test"):
        for cell, ps in (I.build_cells(sp) if sp == "test" else I.build_cells(sp, n_f12=8, n_f3=10, n_f4=10)).items():
            for p in ps:
                if cell in ("F2_k2", "F2_k4", "F3_k4", "F4_k4"):
                    head, _, last = p["question"].rpartition("\n")
                    assert not (I.numbers_in(last) & I.numbers_in(head)), (cell, p["id"])
                    assert p["answer"] not in I.numbers_in(head)
                    if cell == "F4_k4":
                        assert p["pattern_answer"] not in I.numbers_in(p["question"])
        for core in I.make_induction(30, sp):
            pairs = [((d["args"][0], d["args"][1]), d["answer"]) for d in core["demos"]]
            outs = {I.evaluate(t, dict(a=core["args"][0], b=core["args"][1])) for t in I.all_templates(2, 2)
                    if all(I.evaluate(t, dict(a=x, b=y)) == o for (x, y), o in pairs)}
            assert outs == {core["answer"]}


def test_pin_render_matches_python_eval():
    rng = random.Random(1)
    for nops in (2, 3):
        for ar in (2, 3):
            for t in I.all_templates(nops, ar):
                env = {v: rng.randint(3, 99) for v in "abc"}
                assert eval(I.render(t), {}, dict(env)) == I.evaluate(t, env)


def test_pin_sign_test_8_0_claim():
    assert I.sign_test(8, 0) < 0.0125 <= I.sign_test(7, 0)
    assert I.sign_test(10, 1) < 0.0125 <= I.sign_test(9, 1)
    # no result with fewer than 8 discordant pairs reaches 0.0125
    assert all(I.sign_test(n - w, w) >= 0.0125 for n in range(0, 8) for w in range(n + 1))
    # and no result with net < 8 reaches it
    assert all(I.sign_test(b, w) >= 0.0125 for b in range(0, 40) for w in range(0, 40) if abs(b - w) < 8)


# ------------------------------------------------------------------ generators: bugs / risks
def test_BUG_templates_split_by_string_not_by_function():
    """'whole templates held out' is only string-level: `a * b - b` (test) and `b * a - b` (dev) are the same function."""
    for nops, ar in ((2, 2), (2, 3), (3, 2)):
        by = collections.defaultdict(set)
        for t in I.all_templates(nops, ar):
            by[I._sig(t)].add(I.split_of_template(t))
        shared = sum(len(s) == 2 for s in by.values())
        assert shared == 0, f"{shared} functions of ({nops} ops, {ar} args) exist in both DEV and TEST"


def test_BUG_f1_test_problems_repeat_the_same_function():
    sigs = collections.Counter(I._sig(I.from_json_tree(c["tree"])) for c in I.make_cores(40))
    assert max(sigs.values()) == 1, f"{sum(v > 1 for v in sigs.values())} functions appear more than once in the 40 F1 problems"


def test_make_cores_too_large_n_gives_clear_error():
    with pytest.raises(ValueError, match="too large"):
        I.make_cores(150)


def test_prereg_template_count_matches_text():
    n = sum(len(I.template_pool(a, b, "test")) for a in (2, 3) for b in (2, 3))
    assert n == 3268
    txt = open("results/icl/PREREG.md").read()
    assert "3,268" in txt


def test_pin_determinism_and_prefix_stability():
    assert I.make_cores(40)[:10] == I.make_cores(10)
    assert I.make_induction(30)[:5] == I.make_induction(5)
    assert I.make_distractors(30)[:5] == I.make_distractors(5)
    a = I.build_cells(n_f12=10, n_plain=40)
    assert a["F1_k0"] == I.build_cells()["F1_k0"][:10]


# ------------------------------------------------------------------ scoring
def test_pin_scoring_basics(prob):
    p, c, good = prob
    assert I.score(p, good, True, 100, 2)["out_class"] == "correct_grounded"
    assert I.score(p, "", True, 50, 50)["out_class"] == "no_answer"
    assert not I.score(p, good, False, 100, 2)["correct"]                      # finished=False
    assert not I.score(p, f"{c['answer']}", True, 20, 0)["correct"]            # no tool at all
    assert not I.score(p, _resp(c["answer"]) + str(c["answer"]), True, 20, 0)["correct"]  # typed response, no chip tokens
    assert not I.score(p, good + " (2 calls)", True, 100, 2)["correct"]        # trailing number: conservative
    assert not I.score(p, good.replace("Answer: ", "Answer: -"), True, 100, 2)["correct"]
    r = I.score(p, good + _call(*c["plan"][1]) + _resp(c["answer"]) + str(c["answer"]), True, 100, 3)
    assert r["correct"] and r["over_called"] and not r["exact_plan"]           # duplicated call still correct, flagged
    # sub is not commutative in the plan check
    q = [(pp, cc) for pp, cc in ((x, I.make_cores(40)[i]) for i, x in enumerate(I.build_cells(cells=("F1_k0",))["F1_k0"]))
         if any(s[0] == "sub" for s in cc["plan"])][0]
    pr, cr = q
    swapped = "".join(_call(o, y if o == "sub" else x, x if o == "sub" else y) + _resp(s[3]) for (o, x, y), s in zip(cr["plan"], cr["steps"]))
    assert I.score(pr, swapped + str(cr["answer"]), True, 50, 2)["frac_plan"] < 1.0


def test_pin_score_matches_train_v2_run_suite_semantics(prob):
    """icl.score.correct == rewards_v2.reward(..., default RewardCfg).correct, the call train_v2.run_suite makes."""
    from qwenputer_mlx import rewards_v2 as RW
    p, c, good = prob
    for raw, fin, nc in [(good, True, 2), (good, False, 2), (good, True, 0), (good, True, 1), (str(c["answer"]), True, 0),
                         (_call("add", 1, 2) + _resp(c["answer"]) + str(c["answer"]), True, 1)]:
        assert I.score(p, raw, fin, 100, nc)["correct"] == RW.reward(p, raw, fin, 100, nc, RW.RewardCfg()).correct


def test_pin_correct_does_not_require_plan(prob):
    """Documented behaviour (same as the repo): a right answer whose tool response matches, from a wrong call, is correct."""
    p, c, good = prob
    raw = _call("add", 1, 2) + _resp(c["answer"]) + str(c["answer"])
    r = I.score(p, raw, True, 100, 1)
    assert r["correct"] and not r["plan_complete"]


def test_BUG_unfinished_right_answer_is_labelled_wrong_copied_tool_result(prob):
    p, c, good = prob
    r = I.score(p, good, False, 2500, 2)
    assert r["out_class"] not in ("wrong_copied_tool_result", "wrong_ungrounded")  # final == truth, so 'wrong_*' is misleading


def test_BUG_fake_response_is_labelled_correct_ungrounded(prob):
    p, c, good = prob
    r = I.score(p, good, True, 100, 0)  # tool responses typed by the model (no chip tokens)
    assert r["category"] == "fake_response"
    assert r["out_class"] != "correct_ungrounded"  # PREREG: ungrounded = no matching tool response; here there is one, but fake


# ------------------------------------------------------------------ run_icl resume
def _probs(n=5):
    return [dict(id=f"p{i}", question=f"q{i}", answer=i) for i in range(n)]


def _gen(ps):
    return [dict(id=p["id"], correct=True, gen_tokens=5, finished=True, raw="") for p in ps]


def _meta(ps):
    return RI.cell_meta("pre", "pre_rl", "F1_k0", ps, 2500, "test")


def test_pin_resume_dedups_partial_and_ignores_foreign_ids(tmp_path):
    ps = _probs()
    m = dict(_meta(ps), ids=[p["id"] for p in ps])
    json.dump(dict(meta=m, rows=[dict(id="p1", correct=False, gen_tokens=1, finished=True),
                                 dict(id="p1", correct=True, gen_tokens=1, finished=True), dict(id="zz")]),
              open(tmp_path / "F1_k0.partial.json", "w"))
    rows = RI.run_cell("F1_k0", ps, _meta(ps), tmp_path, _gen, 2, log=lambda s: None)
    assert [r["id"] for r in rows] == [p["id"] for p in ps]
    assert dict((r["id"], r["correct"]) for r in rows)["p1"] is False  # first occurrence kept


def test_pin_resume_after_crash_and_stale_meta(tmp_path):
    ps = _probs()

    def bad(b):
        if any(p["id"] == "p3" for p in b):
            raise RuntimeError
        return _gen(b)
    with pytest.raises(RuntimeError):
        RI.run_cell("F1_k0", ps, _meta(ps), tmp_path, bad, 2, log=lambda s: None)
    seen = []
    rows = RI.run_cell("F1_k0", ps, _meta(ps), tmp_path, lambda b: (seen.extend(p["id"] for p in b), _gen(b))[1], 2, log=lambda s: None)
    assert seen == ["p2", "p3", "p4"] and len(rows) == 5
    # changed adapter -> everything regenerated
    seen.clear()
    m2 = RI.cell_meta("pre", "sha1:other", "F1_k0", ps, 2500, "test")
    RI.run_cell("F1_k0", ps, m2, tmp_path, lambda b: (seen.extend(p["id"] for p in b), _gen(b))[1], 2, log=lambda s: None)
    assert len(seen) == 5


def test_BUG_run_cell_accepts_short_or_duplicate_generator_output(tmp_path):
    ps = _probs()
    with pytest.raises(Exception):
        RI.run_cell("F1_k0", ps, _meta(ps), tmp_path, lambda b: _gen(b)[:-1], 2, log=lambda s: None)
    # the 'final' file must not be written with fewer rows than meta.n
    f = tmp_path / "F1_k0.json"
    assert not f.exists() or len(json.load(open(f))["rows"]) == len(ps)


# ------------------------------------------------------------------ report_icl
def test_pin_report_full_data_builds():
    md, s = R.build_report(_data())
    assert "Verdicts" in md and s["n"]["pre"]["F1_k0"] == 40


def test_pin_report_handles_missing_pre_and_missing_cell():
    d = _data()
    del d["curr"]["F2_k4"]
    R.build_report(d)
    R.build_report(_data(models=("curr",)))


def test_BUG_report_crashes_on_empty_cell():
    d = _data()
    d["curr"]["F1_k0"] = []  # run_cell with an empty file or a hand-edited cell
    R.build_report(d)        # ZeroDivisionError in verdicts: k0 = f['a'] / f['n']


def test_BUG_report_crashes_on_f4_rows_without_rule():
    d = _data()
    d["curr"]["F4_k4"] = [{k: v for k, v in r.items() if k not in ("rule", "pattern_plan_complete")} for r in d["curr"]["F4_k4"]]
    R.build_report(d)


def test_BUG_report_crashes_on_none_gen_tokens():
    d = _data()
    d["pre"]["F1_k0"][0]["gen_tokens"] = None
    R.build_report(d)


def test_BUG_vacuous_null_verdict_without_readout1_data():
    d = {"pre": {"F3_k4": _data()["pre"]["F3_k4"]}}
    md, _ = R.build_report(d)
    assert "Null by the PREREG" not in md  # no k=0 / k=4 cells exist, so no null can be claimed


def test_BUG_ceiling_model_is_also_reported_as_null():
    md, _ = R.build_report(_data(acc=1.0))
    assert "ceiling" in md.lower()
    assert "Null by the PREREG" not in md  # PREREG 1: ceiling is 'reported as ceiling, not as a null'


def test_BUG_readout2_decision_rule_not_implemented():
    """PREREG 2: RL 'beats pre on F1_k0 (p<0.0125) AND bootstrap CI excludes 0' = interesting; no mechanical verdict exists."""
    d = _data()
    for r in d["pre"]["F1_k0"]:
        r["correct"] = False
    for r in d["curr"]["F1_k0"]:
        r["correct"] = True
    for r in d["pre"]["F2_k4"]:
        r["correct"] = False
    for r in d["curr"]["F2_k4"]:
        r["correct"] = False
    lines = [l for l in R.verdicts(d, *_r12(d)) if l.startswith("Readout 2")]
    assert lines and any(w in " ".join(lines).lower() for w in ("interesting", "beats", "null"))


def _r12(d):
    return R.readout1(d)[1], R.readout2(d)[1]


def test_BUG_report_ignores_meta_split_and_version(tmp_path):
    """load_all trusts any <raw>/<model>/<cell>.json, even a DEV-split smoke file written to the default out dir."""
    (tmp_path / "pre").mkdir()
    ps = _probs(3)
    meta = RI.cell_meta("pre", "pre_rl", "F1_k0", ps, 2500, "dev")
    json.dump(dict(meta=meta, rows=[dict(id=p["id"], correct=True) for p in ps]), open(tmp_path / "pre" / "F1_k0.json", "w"))
    assert "F1_k0" not in R.load_all(tmp_path).get("pre", {})
