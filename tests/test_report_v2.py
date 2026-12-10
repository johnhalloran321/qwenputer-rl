"""Emergence verdict edge cases + report_v2 on synthetic rows (no model)."""
import json

import pytest

from qwenputer_mlx import guard_v2 as GD
from qwenputer_mlx import report_v2 as R
from qwenputer_mlx.train_v2 import _atomic_json


def suite(k, n=40, prefix="e"):
    return [{"question": f"{prefix}{i}", "correct": i < k, "frac_plan": 1.0 if i < k else 0.0} for i in range(n)]


FAM = ["emerge_pairs"]


def verdict(before, after, control, **kw):
    return GD.emergence_verdict({"emerge_pairs": before}, [{"emerge_pairs": a} for a in after],
                                {"emerge_pairs": control} if control is not None else None, FAM, **kw)["emerge_pairs"]


def test_one_seed_is_insufficient_not_emerged():
    v = verdict(suite(6), [suite(38)], suite(8))      # a huge gain, but a single seed
    assert v["verdict"] == "insufficient seeds" and v["emerged"] is False
    assert v["seeds"][0]["passed"] is True            # evidence still listed


def test_zero_seeds_is_insufficient():
    assert verdict(suite(6), [], suite(8))["verdict"] == "insufficient seeds"


def test_two_seeds_both_pass_emerged_and_one_fails_not():
    assert verdict(suite(6), [suite(30), suite(30)], suite(8))["verdict"] == "emerged"
    assert verdict(suite(6), [suite(30), suite(9)], suite(8))["verdict"] == "not emerged"


def test_control_explains_the_gain():
    assert verdict(suite(6), [suite(30), suite(30)], suite(29))["verdict"] == "not emerged"


def test_missing_control_blocks_emerged_unless_waived():
    assert verdict(suite(6), [suite(30), suite(30)], None)["verdict"] == "no prompt control"
    assert verdict(suite(6), [suite(30), suite(30)], None, require_control=False)["verdict"] == "emerged"


def test_missing_family_and_mismatched_items():
    r = GD.emergence_verdict({}, [{"emerge_pairs": suite(30)}] * 2, None, FAM)
    assert r["emerge_pairs"]["verdict"] == "missing data" and not r["emerge_pairs"]["emerged"]
    r = GD.emergence_verdict({"emerge_pairs": suite(6, prefix="x")}, [{"emerge_pairs": suite(30)}] * 2, None, FAM)
    assert r["emerge_pairs"]["verdict"] == "mismatched items"


def test_gain_below_threshold_or_not_significant():
    assert verdict(suite(6), [suite(10), suite(10)], suite(8))["verdict"] == "not emerged"       # +10 points < 15
    small = [{"question": f"e{i}", "correct": i < 3} for i in range(8)]                          # n=8: 3 flips, p = 0.125
    base = [{"question": f"e{i}", "correct": False} for i in range(8)]
    assert verdict(base, [small, small], base)["verdict"] == "not emerged"


def test_empty_suite_raises_not_zerodiv():
    with pytest.raises(ValueError):
        GD.paired([], [])


# ------------------------------------------------------------------ report on files written by the eval pipeline
def write_dir(path, suites, control=False, meta=None):
    path.mkdir(parents=True, exist_ok=True)
    for name, rows in suites.items():
        _atomic_json(path / (f"eval_control_{name}.json" if control else f"eval_{name}.json"),
            dict(meta=meta or {}, n=len(rows), correct=sum(r["correct"] for r in rows), rows=rows))


def make_tree(tmp_path, seeds=2, gain=30, ctrl=8):
    write_dir(tmp_path / "base", {"emerge_pairs": suite(6), "guard_gcd_call": suite(30)})
    write_dir(tmp_path / "ctrl", {"emerge_pairs": suite(ctrl)}, control=True)
    for s in range(seeds):
        write_dir(tmp_path / "run" / f"seed{s}", {"emerge_pairs": suite(gain), "guard_gcd_call": suite(28)})
    return tmp_path


def test_report_cli_tables_and_json(tmp_path):
    make_tree(tmp_path)
    R.main(["--run", str(tmp_path / "run"), "--baseline", str(tmp_path / "base"), "--control", str(tmp_path / "ctrl"),
            "--out", str(tmp_path / "out")])
    md = (tmp_path / "out" / "report_v2.md").read_text()
    js = json.loads((tmp_path / "out" / "report_v2.json").read_text())
    assert "emerge_pairs" in md and "6/40" in md and "30/40" in md and "8/40" in md
    t = js["suites"]["emerge_pairs"]
    assert t["baseline"] == dict(n=40, correct=6) and t["control"] == dict(n=40, correct=8)
    r0 = t["runs"][str(tmp_path / "run" / "seed0")]
    assert r0["vs_baseline"]["better"] == 24 and r0["vs_baseline"]["worse"] == 0
    assert r0["vs_baseline"]["p_better"] == pytest.approx(2 ** -24)
    assert js["emergence"]["emerge_pairs"]["verdict"] == "emerged"
    assert "guard_gcd_call" in md and js["suites"]["guard_gcd_call"]["runs"][str(tmp_path / "run" / "seed0")]["vs_baseline"]["worse"] == 2


def test_report_single_seed_says_insufficient(tmp_path):
    make_tree(tmp_path, seeds=1)
    R.main(["--run", str(tmp_path / "run" / "seed0"), "--baseline", str(tmp_path / "base"), "--control", str(tmp_path / "ctrl"),
            "--out", str(tmp_path / "o")])
    md = (tmp_path / "o" / "report_v2.md").read_text()
    assert "insufficient seeds" in md and "**emerged**" not in md


def test_report_reads_legacy_eval_final_and_flags_item_mismatch(tmp_path):
    (tmp_path / "base").mkdir(); (tmp_path / "run").mkdir()
    json.dump({"emerge_pairs": suite(6)}, open(tmp_path / "base" / "eval_final.json", "w"))
    json.dump({"emerge_pairs": suite(30, prefix="zz")}, open(tmp_path / "run" / "eval_final.json", "w"))
    rep = R.build_report(R.load_dir(tmp_path / "base"), {"r": R.load_dir(tmp_path / "run")})
    assert rep["suites"]["emerge_pairs"]["runs"]["r"]["vs_baseline"] == {"error": "suites differ: compare only identical frozen items"}
    assert "ITEMS DIFFER" in R.to_markdown(rep)


def test_load_dir_ignores_control_and_final_names(tmp_path):
    write_dir(tmp_path, {"a": suite(3)})
    write_dir(tmp_path, {"a": suite(5)}, control=True)
    json.dump({"b": suite(2)}, open(tmp_path / "eval_final.json", "w"))
    assert set(R.load_dir(tmp_path)) == {"a", "b"} and sum(r["correct"] for r in R.load_dir(tmp_path)["a"]) == 3
    assert sum(r["correct"] for r in R.load_dir(tmp_path, control=True)["a"]) == 5
