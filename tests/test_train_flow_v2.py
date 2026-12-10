"""CPU simulation of _Trainer.run / eval_only / main guards with a fake trainer (no model, no MLX compute)."""
import json
import struct
import sys
import types
from pathlib import Path

import pytest

from qwenputer_mlx import config_v2 as C
from qwenputer_mlx import train_v2 as TV


def write_adapter(d, scale=4.0):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    names = ["layers.0.q.lora_a", "layers.0.q.lora_b"]
    hdr = json.dumps({n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, n in enumerate(names)}).encode()
    (d / "adapters.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8)
    (d / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": 16, "scale": scale}}))


class FakeModel:
    def trainable_parameters(self):
        return {"layers.0.q.lora_a": 0, "layers.0.q.lora_b": 0}

    def named_modules(self):
        return [("layers.0.q", types.SimpleNamespace(lora_a=0, lora_b=0, scale=4.0))]

    def eval(self):
        pass

    loaded = []

    def load_weights(self, f, strict=True):
        self.loaded.append((f, strict))


class FakeTr:
    def __init__(self, out):
        self.out, self.step_i, self.model, self.saved = Path(out), 0, FakeModel(), []

    def save(self, name="adapters"):
        self.saved.append(name)
        write_adapter(self.out / name)

    def step(self):
        self.step_i += 1
        return dict(step=self.step_i, reward=0.5, acc=0.5, mean_gen_tokens=10, t_gen=1, t_train=1)


def make(tmp_path, steps=7, eval_every=3, save_every=0, **eval_kw):
    cfg = C.RunConfig(grpo=C.GrpoCfg(steps=steps, save_every=save_every),
                      guard=C.GuardCfg(eval_every=eval_every, lite_stride=1, guard_suites=["guard_gcd_call"],
                                       val_suites=["val_chain2"], min_gain=0.02),
                      eval=C.EvalCfg(suites=["guard_gcd_call", "val_chain2"], **eval_kw)).validate()
    t = object.__new__(TV._Trainer)
    t.cfg, t.out, t.seed = cfg, Path(tmp_path), 0
    t.tr = FakeTr(tmp_path)
    t.std_arm = types.SimpleNamespace(path="m", hinted=lambda h: types.SimpleNamespace(hint=h))
    t.calls = []

    def fake_eval(suites, max_tokens=None, arm=None):
        t.calls.append((tuple(suites), getattr(arm, "hint", None), t.tr.step_i))
        good = t.tr.step_i >= 3 or arm is not None and False
        return {n: [dict(question=p["question"], correct=(good or i % 3 == 0), frac_plan=1.0) for i, p in enumerate(ps)]
                for n, ps in suites.items()}
    t._eval = fake_eval
    return t


def test_run_trains_selects_publishes_and_evals_selected(tmp_path):
    t = make(tmp_path, steps=7, eval_every=3, after_training=True, prompt_control=True)
    t.run()
    assert "step_0" in t.tr.saved and "step_3" in t.tr.saved and "step_6" in t.tr.saved
    assert "step_7" in t.tr.saved                                    # last step is not an eval step: saved + evaluated
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert sel["selected_step"] == 3                                  # earliest step that reaches the best val (ties -> earlier)
    assert (tmp_path / "selected" / "adapters.safetensors").exists()
    assert json.loads((tmp_path / "selected" / "SELECTED.json").read_text())["step"] == 3
    for s in ("guard_gcd_call", "val_chain2"):                        # per-suite eval + control files exist
        assert (tmp_path / f"eval_{s}.json").exists() and (tmp_path / f"eval_control_{s}.json").exists()
    assert (tmp_path / "eval_final.json").exists()
    assert {c[1] for c in t.calls if c[1]} == {t.cfg.eval.control_hint}
    assert FakeModel.loaded[-1][0] == str(tmp_path / "selected" / "adapters.safetensors")   # final eval ran on selected/
    assert all((tmp_path / f"guard_step{s}.json").exists() for s in (0, 3, 6, 7))


def test_run_without_after_training_still_publishes(tmp_path):
    t = make(tmp_path, after_training=False)
    t.run()
    assert (tmp_path / "selected").is_dir() and not (tmp_path / "eval_guard_gcd_call.json").exists()


def test_eval_only_resumes_and_control_only(tmp_path, monkeypatch):
    write_adapter(tmp_path / "ad")
    t = make(tmp_path / "o", prompt_control=False)
    (tmp_path / "o").mkdir(exist_ok=True)
    monkeypatch.setattr(TV, "load_adapter_checked", lambda m, p: None)
    t.eval_only(tmp_path / "ad")
    n = len(t.calls)
    t.eval_only(tmp_path / "ad")                                      # resume: nothing re-run
    assert len(t.calls) == n and n == 2
    t.eval_only(tmp_path / "ad", control=True, main=False)           # control only
    assert len(t.calls) == n + 2 and all(c[1] for c in t.calls[n:])


def _argv(monkeypatch, tmp_path, *extra):
    cfgf = tmp_path / "c.json"
    cfgf.write_text(json.dumps(C.RunConfig(out_dir=str(tmp_path / "runs")).to_dict()))
    monkeypatch.setattr(sys, "argv", ["train_v2", "--config", str(cfgf), "--seed", "0", *extra])


def test_main_rejects_adapter_without_eval_only(monkeypatch, tmp_path):
    write_adapter(tmp_path / "ad")
    _argv(monkeypatch, tmp_path, "--adapter", str(tmp_path / "ad"))
    with pytest.raises(SystemExit, match="eval-only"):
        TV.main()


def test_main_rejects_adapter_with_wrong_scale_before_loading_a_model(monkeypatch, tmp_path):
    write_adapter(tmp_path / "ad", scale=20.0)
    _argv(monkeypatch, tmp_path, "--eval-only", "--adapter", str(tmp_path / "ad"))
    with pytest.raises(SystemExit, match="rank/scale"):
        TV.main()


def test_main_refuses_to_train_into_existing_run_and_to_mix_eval_into_training_dir(monkeypatch, tmp_path):
    out = tmp_path / "runs" / "seed0"
    out.mkdir(parents=True)
    (out / "step_5").mkdir()
    _argv(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="no training resume"):
        TV.main()
    (out / "selection.json").write_text("{}")
    _argv(monkeypatch, tmp_path, "--eval-only")                       # baseline eval into a training dir
    with pytest.raises(SystemExit, match="--out-dir"):
        TV.main()
