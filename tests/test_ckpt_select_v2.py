import json
import struct

import pytest

from qwenputer_mlx import config_v2 as C
from qwenputer_mlx import guard_v2 as GD
from qwenputer_mlx.train_v2 import (adapter_header, check_adapter_dir, check_adapter_matches_model, existing_run_artifacts,
                                    publish_selected, realisable_steps, resolve_adapter, should_save)


def write_adapter(d, names=("layers.0.q.lora_a", "layers.0.q.lora_b"), cfg=True, truncate=0):
    """Minimal valid safetensors file (header + zero bytes) so the checks run without MLX."""
    d.mkdir(parents=True, exist_ok=True)
    hdr, off = {}, 0
    for n in names:
        hdr[n] = {"dtype": "F32", "shape": [4], "data_offsets": [off, off + 16]}
        off += 16
    h = json.dumps(hdr).encode()
    blob = struct.pack("<Q", len(h)) + h + b"\0" * (off - truncate)
    (d / "adapters.safetensors").write_bytes(blob)
    if cfg:
        (d / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": 16, "scale": 4.0}}))
    return d


# ------------------------------------------------------------------ the original bug
def test_every_eval_step_is_saved():
    # eval_every=25, save_every=20: step 25 was selectable but never saved
    saved = [s for s in range(1, 101) if should_save(s, 20, 25)]
    assert {25, 50, 75, 100} <= set(saved) and {20, 40, 60, 80} <= set(saved)


def test_save_every_zero_means_only_eval_steps():
    assert [s for s in range(1, 31) if should_save(s, 0, 10)] == [10, 20, 30]


@pytest.mark.parametrize("steps,eval_every,save_every,at_end", [
    (100, 25, 20, True), (100, 40, 20, True), (300, 40, 20, True), (30, 7, 0, True), (30, 7, 5, False), (10, 10, 3, True)])
def test_selection_realisable_by_construction(steps, eval_every, save_every, at_end):
    """Simulate the training loop's save/eval cadence: every step that can enter `history` has a checkpoint."""
    cfg = C.RunConfig(grpo=C.GrpoCfg(steps=steps, save_every=save_every), guard=C.GuardCfg(eval_every=eval_every, eval_at_end=at_end))
    saved = {0} | {s for s in range(1, steps + 1) if should_save(s, save_every, eval_every)}
    evaluated = set(cfg.eval_steps())
    last = steps
    if at_end:
        saved.add(last)      # train loop saves the last step when it adds the end-of-training guard eval
    assert evaluated <= saved
    assert all(s % eval_every == 0 or s == steps for s in evaluated)


def test_config_rejects_guard_that_never_runs():
    with pytest.raises(ValueError, match="never run"):
        C.RunConfig(grpo=C.GrpoCfg(steps=20), guard=C.GuardCfg(eval_every=25)).validate()
    with pytest.raises(ValueError, match="val_suites"):
        C.GuardCfg(val_suites=[]).validate()
    with pytest.raises(ValueError):
        C.GrpoCfg(save_every=-1).validate()


def test_shipped_configs_have_realisable_eval_steps():
    import pathlib
    for f in sorted((pathlib.Path(__file__).resolve().parents[1] / "configs").glob("rl_v2_*.json")):
        cfg = C.load_config(f)
        assert cfg.eval_steps() and cfg.eval_steps()[0] >= 1


# ------------------------------------------------------------------ adapter file checks
def test_adapter_checks(tmp_path):
    d = write_adapter(tmp_path / "ok")
    assert check_adapter_dir(d)["lora_parameters"]["rank"] == 16
    with pytest.raises(ValueError, match="truncated"):
        check_adapter_dir(write_adapter(tmp_path / "trunc", truncate=5))
    with pytest.raises(ValueError, match="adapter config"):
        check_adapter_dir(write_adapter(tmp_path / "nocfg", cfg=False))
    with pytest.raises(ValueError, match="no lora"):
        check_adapter_dir(write_adapter(tmp_path / "nolora", names=("w",)))
    with pytest.raises(ValueError, match="missing"):
        adapter_header(tmp_path / "nothing")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "adapters.safetensors").write_bytes(b"abc")
    with pytest.raises(ValueError):
        adapter_header(tmp_path / "junk")


def test_adapter_must_match_model_keys(tmp_path):
    d = write_adapter(tmp_path / "a")
    assert check_adapter_matches_model(d, {"layers.0.q.lora_a", "layers.0.q.lora_b", "x"}) == 2
    with pytest.raises(ValueError, match="does not"):
        check_adapter_matches_model(d, {"layers.0.q.lora_a"})   # strict=False would have silently ignored lora_b


# ------------------------------------------------------------------ publish / resolve
def test_publish_selected_copies_adapter_and_is_idempotent(tmp_path):
    write_adapter(tmp_path / "step_25")
    d = publish_selected(tmp_path, 25, {"x": 1})
    assert (d / "adapters.safetensors").exists() and json.loads((d / "SELECTED.json").read_text())["step"] == 25
    publish_selected(tmp_path, 25)
    assert not (tmp_path / ".selected.tmp").exists() and not (tmp_path / ".selected.old").exists()


def test_publish_replaces_previous_selection(tmp_path):
    write_adapter(tmp_path / "step_0"); write_adapter(tmp_path / "step_5", names=("a.lora_a",))
    publish_selected(tmp_path, 5)
    d = publish_selected(tmp_path, 0)
    assert set(adapter_header(d)) == {"layers.0.q.lora_a", "layers.0.q.lora_b"}
    assert (d / "PRE_RL.txt").exists()      # step 0, no init adapter


def test_publish_missing_or_broken_checkpoint_raises_and_keeps_old(tmp_path):
    write_adapter(tmp_path / "step_5")
    publish_selected(tmp_path, 5)
    with pytest.raises(FileNotFoundError):
        publish_selected(tmp_path, 25)
    write_adapter(tmp_path / "step_30", truncate=3)
    with pytest.raises(ValueError):
        publish_selected(tmp_path, 30)
    assert (tmp_path / "selected" / "adapters.safetensors").exists()    # old selection untouched


def test_step0_with_init_adapter_is_not_marked_pre_rl(tmp_path):
    write_adapter(tmp_path / "step_0")
    d = publish_selected(tmp_path, 0, {"init_adapter": "runs/v1"})
    assert not (d / "PRE_RL.txt").exists()


def test_resolve_adapter(tmp_path):
    write_adapter(tmp_path / "run" / "step_3")
    publish_selected(tmp_path / "run", 3)
    assert resolve_adapter(tmp_path / "run" / "step_3") == tmp_path / "run" / "step_3"
    assert resolve_adapter(tmp_path / "run") == tmp_path / "run" / "selected"
    write_adapter(tmp_path / "multi" / "seed1" / "selected")
    assert resolve_adapter(tmp_path / "multi", seed=1) == tmp_path / "multi" / "seed1" / "selected"
    with pytest.raises(FileNotFoundError):
        resolve_adapter(tmp_path / "multi", seed=0)
    with pytest.raises(FileNotFoundError):                 # never silently fall back to adapters/ (final != selected)
        write_adapter(tmp_path / "r2" / "adapters")
        resolve_adapter(tmp_path / "r2")
    (tmp_path / "legacy" / "selected").mkdir(parents=True)
    (tmp_path / "legacy" / "selected" / "PRE_RL.txt").write_text("x")
    assert resolve_adapter(tmp_path / "legacy") is None


def test_realisable_steps_and_existing_artifacts(tmp_path):
    write_adapter(tmp_path / "step_0"); write_adapter(tmp_path / "step_20", truncate=2)
    assert realisable_steps(tmp_path, [0, 20, 25]) == {0}
    assert existing_run_artifacts(tmp_path) == ["step_0", "step_20"]


# ------------------------------------------------------------------ selection rule
def _rows(flags, p="q"):
    return [{"question": f"{p}{i}", "correct": bool(f)} for i, f in enumerate(flags)]


def _h(step, val, guard=None):
    return dict(step=step, suites={"v": _rows(val), "g": _rows(guard if guard is not None else [1] * 10)})


def test_select_ties_go_to_earlier_step():
    hist = [_h(0, [0] * 10), _h(25, [1] * 6 + [0] * 4), _h(50, [1] * 6 + [0] * 4), _h(75, [1] * 5 + [0] * 5)]
    assert GD.select_checkpoint(hist, ["g"], ["v"])[0] == 25


def test_select_never_returns_step_missing_on_disk():
    hist = [_h(0, [0] * 10), _h(25, [1] * 9 + [0]), _h(50, [1] * 6 + [0] * 4)]
    step, rep = GD.select_checkpoint(hist, ["g"], ["v"], available={0, 50})
    assert step == 50 and rep["candidates"][0]["on_disk"] is False and rep["candidates"][0]["eligible"] is False
    assert GD.select_checkpoint(hist, ["g"], ["v"], available={0})[0] == 0
    assert GD.select_checkpoint(hist, ["g"], ["v"])[0] == 25


def test_select_step0_when_no_gain_or_guard_violation():
    hist = [_h(0, [1] * 5 + [0] * 5), _h(25, [1] * 5 + [0] * 5)]              # no gain
    assert GD.select_checkpoint(hist, ["g"], ["v"], min_gain=0.02)[0] == 0
    hist = [_h(0, [0] * 10), _h(25, [1] * 10, guard=[0] * 10)]               # big val gain but guard 'hard'
    assert GD.select_checkpoint(hist, ["g"], ["v"])[0] == 0


def test_select_rejects_malformed_history():
    with pytest.raises(ValueError):
        GD.select_checkpoint([_h(5, [1])], ["g"], ["v"])                      # no step-0 reference
    with pytest.raises(ValueError):
        GD.select_checkpoint([_h(0, [1]), _h(25, [1]), _h(25, [1])], ["g"], ["v"])
    with pytest.raises(ValueError):
        GD.select_checkpoint([_h(0, [1])], ["g"], [])
    with pytest.raises(ValueError):
        GD.select_checkpoint([_h(0, [1])], ["g"], ["not_there"])
