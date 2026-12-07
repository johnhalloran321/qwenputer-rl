"""Arm logic that needs no weights (fake tokenizer / fake meta)."""
import pytest

from qwenputer_mlx import paths


class FakeTok:
    eos_token_ids = [9]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_base_reward_text_strips_stop_tokens():
    from qwenputer_mlx.arms import BaseArm
    arm = BaseArm("unused")
    assert arm.reward_text(FakeTok(), [ord("4"), ord("2"), 9]) == "42"


def _chip_arm(off=1000):
    from qwenputer_mlx.arms import ChipArm
    arm = object.__new__(ChipArm)  # skip __init__ (needs chipformer.json)
    from qwenputer_mlx import merged_mlx as MM
    arm.MM, arm.off = MM, off
    return arm


def test_chip_reward_text_uses_text_after_tool_response():
    arm = _chip_arm()
    ids = [ord(c) for c in "<tool_response>5</tool_response>The answer is 7"] + [1005, 1006]
    assert arm.reward_text(FakeTok(), ids) == "The answer is 7"


def test_chip_reward_text_falls_back_to_tool_response():
    arm = _chip_arm()
    ids = [ord(c) for c in "x=<tool_response>55</tool_response>"]
    assert "55" in arm.reward_text(FakeTok(), ids)


def test_chip_env_mask():
    assert _chip_arm(1000).env_fn([5, 999, 1000, 2000]) == [False, False, True, True]


def test_default_paths_follow_env(monkeypatch, tmp_path):
    from qwenputer_mlx.arms import default_path
    monkeypatch.setenv("QWENPUTER_MODELS_DIR", str(tmp_path))
    assert default_path("base") == str(tmp_path / "Qwen3.5-0.8B")
    assert default_path("chip8") == str(tmp_path / "Qwen3.5-0.8B-chip8")


def test_missing_upstream_gives_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("QWENPUTER_UPSTREAM_DIR", str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="Upstream Qwenputer checkout not found"):
        paths.ensure_upstream()
