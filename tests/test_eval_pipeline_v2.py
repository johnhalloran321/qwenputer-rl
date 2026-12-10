"""Incremental per-suite eval files + resume, system-variant plumbing (fake tokenizer / fake merged module)."""
import json

import pytest

from qwenputer_mlx import tasks_v2 as V
from qwenputer_mlx.train_v2 import eval_path, load_suite_file, run_eval_suites


def probs(n=4, name="s"):
    return [{"question": f"{name} {i}", "answer": i, "digits": 2} for i in range(n)]


def fake_eval(calls):
    def fn(name, ps):
        calls.append(name)
        return [{"question": p["question"], "correct": p["answer"] % 2 == 0} for p in ps]
    return fn


META = dict(adapter="sha1:abc", adapter_step=5, max_tokens=3000, system_hint=None)


def test_per_suite_files_written_and_resumed(tmp_path):
    suites = {"a": probs(4, "a"), "b": probs(6, "b")}
    calls = []
    res = run_eval_suites(tmp_path, suites, fake_eval(calls), META, log=lambda *_: None)
    assert calls == ["a", "b"] and set(res) == {"a", "b"}
    d = load_suite_file(eval_path(tmp_path, "a"))
    assert d["n"] == 4 and d["correct"] == 2 and d["meta"]["suite_sha"] == V.suite_hash(suites["a"]) and d["meta"]["kind"] == "eval"
    calls.clear()
    res2 = run_eval_suites(tmp_path, suites, fake_eval(calls), META, log=lambda *_: None)   # all done: nothing re-run
    assert calls == [] and res2 == res


def test_crash_midway_keeps_finished_suites(tmp_path):
    suites = {"a": probs(4, "a"), "b": probs(4, "b"), "c": probs(4, "c")}
    calls = []

    def boom(name, ps):
        if name == "b":
            raise RuntimeError("OOM")
        return fake_eval(calls)(name, ps)
    with pytest.raises(RuntimeError):
        run_eval_suites(tmp_path, suites, boom, META, log=lambda *_: None)
    assert eval_path(tmp_path, "a").exists() and not eval_path(tmp_path, "b").exists()
    assert not list(tmp_path.glob("*.tmp"))
    calls.clear()
    run_eval_suites(tmp_path, suites, fake_eval(calls), META, log=lambda *_: None)
    assert calls == ["b", "c"]                                                           # resumed after the crash


@pytest.mark.parametrize("change", [dict(adapter="sha1:other"), dict(max_tokens=1000), dict(system_hint="hint")])
def test_resume_never_reuses_results_of_a_different_condition(tmp_path, change):
    suites = {"a": probs(4, "a")}
    run_eval_suites(tmp_path, suites, fake_eval([]), META, log=lambda *_: None)
    calls = []
    run_eval_suites(tmp_path, suites, fake_eval(calls), dict(META, **change), log=lambda *_: None)
    assert calls == ["a"]


def test_resume_rejects_changed_suite_corrupt_file_and_no_resume(tmp_path):
    suites = {"a": probs(4, "a")}
    run_eval_suites(tmp_path, suites, fake_eval([]), META, log=lambda *_: None)
    calls = []
    run_eval_suites(tmp_path, {"a": probs(5, "a")}, fake_eval(calls), META, log=lambda *_: None)   # suite changed
    assert calls == ["a"]
    eval_path(tmp_path, "a").write_text("{not json")                                              # corrupt (crash mid-write)
    calls.clear()
    run_eval_suites(tmp_path, {"a": probs(5, "a")}, fake_eval(calls), META, log=lambda *_: None)
    assert calls == ["a"]
    calls.clear()
    run_eval_suites(tmp_path, {"a": probs(5, "a")}, fake_eval(calls), META, resume=False, log=lambda *_: None)
    assert calls == ["a"]


def test_control_files_are_separate(tmp_path):
    suites = {"a": probs(4, "a")}
    run_eval_suites(tmp_path, suites, fake_eval([]), META, log=lambda *_: None)
    calls = []
    run_eval_suites(tmp_path, suites, fake_eval(calls), dict(META, adapter="pre_rl", system_hint="h"), control=True,
                    log=lambda *_: None)
    assert calls == ["a"] and eval_path(tmp_path, "a", control=True).name == "eval_control_a.json"
    assert load_suite_file(eval_path(tmp_path, "a", control=True))["meta"]["kind"] == "control"


# ------------------------------------------------------------------ system-variant plumbing
class FakeTok:
    eos_token_ids = [9]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeMM:
    """Stands in for merged_mlx: ids = chars of '<sys:SYSTEM>user:QUESTION' so prefix logic is exercised for real."""
    class _D:
        NUDGE = "NUDGE-TEXT"

    @staticmethod
    def _demo():
        return FakeMM._D

    @staticmethod
    def build_prompt_ids(tok, q, system="NUDGE", tools="TOOLS"):
        system = FakeMM._D.NUDGE if system == "NUDGE" else system
        return [ord(c) for c in f"<sys:{system}>user:{q}"]

    @staticmethod
    def static_prompt_ids(tok, system="NUDGE", tools="TOOLS"):
        a, b = FakeMM.build_prompt_ids(tok, "1 + 1", system), FakeMM.build_prompt_ids(tok, "zebra quux 987", system)
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return a[:n]


def chip_arm():
    from qwenputer_mlx.arms import ChipArm
    arm = object.__new__(ChipArm)
    arm.MM, arm.off, arm._bios = FakeMM, 1000, [1, 2, 3]
    return arm


def test_hinted_chip_arm_changes_prompt_not_standard_cache():
    std = chip_arm()
    st0 = std.static(FakeTok())
    hint = "Call one tool per operation."
    h = std.hinted(hint)
    sh = h.static(FakeTok())
    assert sh != st0
    text = "".join(map(chr, sh))
    assert "NUDGE-TEXT " + hint in text and std.static(FakeTok()) is st0           # standard cache untouched
    q = {"question": "Compute 3 + 4."}
    assert "".join(map(chr, h.suffix_ids(FakeTok(), q))) == "Compute 3 + 4."       # suffix = question only; static holds system
    assert h.static_token_count() == len(sh) and std.static_token_count() == len(st0)
    assert h.bios() is std.bios() and h.off == std.off and h.system_text is not None and std.system_text is None


def test_hinted_is_stackable_and_rejects_empty():
    std = chip_arm()
    with pytest.raises(ValueError):
        std.hinted("  ")
    h2 = std.hinted("A.").hinted("B.")
    assert h2.system_text == "NUDGE-TEXT A. B."


def test_hinted_base_arm_prompt_contains_hint():
    from qwenputer_mlx.arms import BaseArm
    from qwenputer_mlx import tasks as T
    arm = BaseArm("unused")
    h = arm.hinted("Use one step at a time.")
    assert h.system == T.SYSTEM_PROMPTS["base"] + " Use one step at a time." and arm.system == "base"


def test_control_hint_config_default_and_validation():
    from qwenputer_mlx import config_v2 as C
    cfg = C.RunConfig()
    assert "one tool per operation" in cfg.eval.control_hint and "whole numbers" in cfg.eval.control_hint
    with pytest.raises(ValueError):
        C.EvalCfg(control_hint="  ").validate()
    with pytest.raises(ValueError):
        C.EvalCfg(control_hint="a\nb").validate()
    d = cfg.to_dict(); d["eval"]["control_hint"] = "custom hint."
    assert C.from_dict(d).eval.control_hint == "custom hint."
