"""CPU tests for run_icl (resume logic, chunking) and report_icl (synthetic results). No model is loaded."""
import json

import pytest

from qwenputer_mlx import icl as I
from qwenputer_mlx import report_icl as R
from qwenputer_mlx import run_icl as RI


def fake_gen(log, fail_at=None):
    def gen(problems):
        if fail_at is not None and any(p["id"] == fail_at for p in problems):
            raise RuntimeError("boom")
        log.append([p["id"] for p in problems])
        return [dict(id=p["id"], correct=True, gen_tokens=5, finished=True, raw="") for p in problems]
    return gen


def probs(n=5):
    return [dict(id=f"p{i}", question=f"q{i}", answer=i) for i in range(n)]


def meta(ps, **kw):
    return RI.cell_meta("pre", "pre_rl", "F1_k0", ps, kw.pop("max_new", 2500), kw.pop("split", "test"))


def test_run_cell_writes_final_and_removes_partial(tmp_path):
    ps, log = probs(5), []
    rows = RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log), 2, log=lambda s: None)
    assert [r["id"] for r in rows] == [p["id"] for p in ps]
    assert log == [["p0", "p1"], ["p2", "p3"], ["p4"]]
    assert (tmp_path / "F1_k0.json").exists() and not (tmp_path / "F1_k0.partial.json").exists()
    d = json.load(open(tmp_path / "F1_k0.json"))
    assert d["meta"]["n"] == 5 and d["meta"]["ids"] == [p["id"] for p in ps]


def test_resume_skips_finished_cell(tmp_path):
    ps = probs(4)
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen([]), 2, log=lambda s: None)
    log = []
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log), 2, log=lambda s: None)
    assert log == []


def test_resume_after_crash_continues_from_partial(tmp_path):
    ps, log = probs(6), []
    with pytest.raises(RuntimeError):
        RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log, fail_at="p4"), 2, log=lambda s: None)
    assert (tmp_path / "F1_k0.partial.json").exists() and not (tmp_path / "F1_k0.json").exists()
    assert log == [["p0", "p1"], ["p2", "p3"]]
    log2 = []
    rows = RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log2), 2, log=lambda s: None)
    assert log2 == [["p4", "p5"]] and [r["id"] for r in rows] == [p["id"] for p in ps]
    assert json.load(open(tmp_path / "F1_k0.json"))["meta"]["resumed_rows"] == 4


def test_stale_conditions_force_rerun(tmp_path):
    ps = probs(4)
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen([]), 2, log=lambda s: None)
    # the stale-detector itself
    m = meta(ps)
    m["ids"] = [p["id"] for p in ps]
    assert RI.load_cell(tmp_path / "F1_k0.json", m) is not None
    for bad in (dict(m, max_new=1), dict(m, adapter="x"), dict(m, sha="0"), dict(m, split="dev"), dict(m, n=5), dict(m, model="v1")):
        assert RI.load_cell(tmp_path / "F1_k0.json", bad) is None


def test_corrupt_files_are_rerun(tmp_path):
    ps = probs(3)
    (tmp_path / "F1_k0.json").write_text("{not json")
    (tmp_path / "F1_k0.partial.json").write_text("[1,2")
    log = []
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log), 8, log=lambda s: None)
    assert log == [["p0", "p1", "p2"]]


def test_partial_with_foreign_ids_ignored(tmp_path):
    ps = probs(3)
    m = dict(meta(ps), ids=[p["id"] for p in ps])
    RI.atomic_json(tmp_path / "F1_k0.partial.json", dict(meta=m, rows=[dict(id="zzz", correct=True), dict(id="p0", correct=True, gen_tokens=1, finished=True)]))
    log = []
    rows = RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log), 8, log=lambda s: None)
    assert log == [["p1", "p2"]] and sorted(r["id"] for r in rows) == ["p0", "p1", "p2"]


def test_no_resume_flag(tmp_path):
    ps = probs(3)
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen([]), 8, log=lambda s: None)
    log = []
    RI.run_cell("F1_k0", ps, meta(ps), tmp_path, fake_gen(log), 8, resume=False, log=lambda s: None)
    assert log == [["p0", "p1", "p2"]]


def test_adapter_resolution(tmp_path):
    assert RI.resolve_adapter("pre") is None
    with pytest.raises(FileNotFoundError):
        RI.resolve_adapter("curr", tmp_path)
    (tmp_path / "adapters.safetensors").write_bytes(b"x")
    assert RI.resolve_adapter("curr", tmp_path) == tmp_path
    assert set(RI.ADAPTERS) == {"pre", "v1", "curr", "singles"}


# ----------------------------------------------------------------------------- report on synthetic rows
def synth_rows(cell, ids, ok, nreq=2, rule=None):
    rows = []
    for i, (pid, c) in enumerate(zip(ids, ok)):
        r = dict(id=pid, cell=cell, k=I.CELL_INFO[cell][1], family=I.CELL_INFO[cell][0], nops=nreq, correct=bool(c),
                 answer_correct=bool(c), final=1, truth=1, category="correct" if c else "partial_plan",
                 out_class="correct_grounded" if c else "wrong_copied_tool_result", n_calls=nreq if c else 1, n_required=nreq,
                 calls_ok=bool(c), frac_plan=1.0 if c else 0.5, plan_complete=bool(c), exact_plan=bool(c),
                 under_called=not c, over_called=False, no_tool=False, finished=True, stall=False, stall_reasons=[],
                 gen_tokens=100, n_chip=50, sec=1.0)
        if cell == "F4_k4":
            r.update(rule="definition" if c else "pattern", pattern_frac_plan=0.0 if c else 1.0, pattern_plan_complete=not c,
                     pattern_answer_in_tool_resp=not c)
        rows.append(r)
    return rows


def synth_data(models=("pre", "curr")):
    data = {}
    ids = [f"F12-{i:03d}" for i in range(40)]
    for m in models:
        gain = {"pre": (10, 14, 20), "curr": (30, 36, 39)}[m]
        d = {}
        for cell, n_ok in zip(("F1_k0", "F2_k2", "F2_k4"), gain):
            d[cell] = synth_rows(cell, ids, [i < n_ok for i in range(40)], nreq=2)
            for r, j in zip(d[cell], range(40)):
                r["n_required"] = 2 if j % 2 == 0 else 3
        d["plain"] = synth_rows("plain", ids, [i < 25 for i in range(40)])
        d["F3_k4"] = synth_rows("F3_k4", [f"F3-{i:03d}" for i in range(30)], [i < 2 for i in range(30)])
        d["F4_k4"] = synth_rows("F4_k4", [f"F4-{i:03d}" for i in range(30)], [i < 20 for i in range(30)])
        data[m] = d
    return data


def test_report_builds_and_reads_flips():
    data = synth_data()
    md, summ = R.build_report(data)
    assert "Readout 1" in md and "Readout 2" in md and "Caveats" in md
    f = summ["readout1"]["pre|k0->k4"]
    assert (f["a"], f["b"], f["better"], f["worse"], f["n"]) == (10, 20, 10, 0, 40)
    assert f["p"] == pytest.approx(2 / 2 ** 10)
    f2 = summ["readout2"]["curr|F1_k0"]
    assert f2["better"] == 20 and f2["worse"] == 0
    assert summ["distractor"]["pre"]["verdict"] == "reads the definition"
    assert summ["induction"]["pre"]["verdict"] == "anecdotal"
    assert "pre-RL" in md and "v2 curriculum" in md and "Incomplete run" in md  # singles/v1 missing
    assert summ["boot"]["curr"]["n"] == 40


def test_report_handles_empty_and_partial(tmp_path):
    assert R.build_report({})[0].startswith("No results")
    data = {"pre": {"F1_k0": synth_rows("F1_k0", ["a", "b"], [1, 0])}}
    md, _ = R.build_report(data)
    assert "not run" in md


def test_report_load_all_and_main(tmp_path):
    raw = tmp_path / "raw"
    for m, d in synth_data().items():
        (raw / m).mkdir(parents=True)
        for cell, rows in d.items():
            RI.atomic_json(raw / m / f"{cell}.json", dict(meta=dict(split="test", version=I.VERSION, model=m), rows=rows))
    (raw / "pre" / "F1_k0.partial.json").write_text("{}")  # ignored
    R.main(["--raw", str(raw), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "README.md").read_text().startswith("# In-context")
    assert json.load(open(tmp_path / "out" / "summary.json"))["n"]["pre"]["F1_k0"] == 40


def test_ceiling_and_negative_verdicts():
    data = synth_data(("pre",))
    ids = [f"F12-{i:03d}" for i in range(40)]
    data["pre"]["F1_k0"] = synth_rows("F1_k0", ids, [i < 38 for i in range(40)])
    data["pre"]["F2_k4"] = synth_rows("F2_k4", ids, [i < 20 for i in range(40)])
    data["pre"]["F2_k2"] = synth_rows("F2_k2", ids, [i < 30 for i in range(40)])
    md, _ = R.build_report(data)
    assert "HURT significantly" in md and "ceiling" in md


def test_wilson_bounds():
    lo, hi = R.wilson(0, 40)
    assert lo == 0.0 and 0 < hi < 0.15
    lo, hi = R.wilson(40, 40)
    assert hi == 1.0 and lo > 0.85
    assert R.wilson(0, 0)[0] != R.wilson(0, 0)[0]  # nan
