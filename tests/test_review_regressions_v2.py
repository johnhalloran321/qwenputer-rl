"""Adversarial tests (CPU only). Each test is named test_regress_<n>_... and is Regression tests written by the independent reviewer; each was FAILING against the first implementation
if the bug is real; once fixed it should pass."""
import json
import struct
import types
from pathlib import Path

import pytest

from qwenputer_mlx import guard_v2 as GD
from qwenputer_mlx import report_v2 as R
from qwenputer_mlx import train_v2 as TV
from qwenputer_mlx.config_v2 import load_config

ROOT = Path(__file__).resolve().parent.parent


def suite(k, n=40, prefix="e"):
    return [{"question": f"{prefix}{i}", "correct": i < k, "frac_plan": 1.0 if i < k else 0.0} for i in range(n)]


def write_suite(path, name, rows, meta, control=False):
    path.mkdir(parents=True, exist_ok=True)
    TV._atomic_json(path / (f"eval_control_{name}.json" if control else f"eval_{name}.json"),
                    dict(meta=meta, n=len(rows), correct=sum(r["correct"] for r in rows), rows=rows))


def fake_adapter(d, names, scale=4.0, rank=16):
    d.mkdir(parents=True, exist_ok=True)
    meta = {n: dict(dtype="F32", shape=[1], data_offsets=[4 * i, 4 * i + 4]) for i, n in enumerate(names)}
    hdr = json.dumps(meta).encode()
    (d / "adapters.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * (4 * len(names)))
    (d / "adapter_config.json").write_text(json.dumps(
        dict(fine_tune_type="lora", num_layers=1, lora_parameters=dict(rank=rank, scale=scale, dropout=0.0))))
    return d


# ---- 1: eval-only loads adapters with the config's lora_scale, never compares it to adapter_config.json
def test_regress_1_adapter_scale_mismatch_is_silently_accepted(tmp_path, monkeypatch):
    from qwenputer_mlx import grpo as G
    monkeypatch.setattr(G, "load_adapter_weights", lambda m, p: None)
    ad = fake_adapter(tmp_path / "a", ["layers.0.lora_a", "layers.0.lora_b"], scale=20.0)

    class M:   # model built by the trainer with cfg.grpo.lora_scale = 4.0
        def trainable_parameters(self):
            return {"layers.0.lora_a": 0, "layers.0.lora_b": 0}

        def named_modules(self):
            return [("layers.0", types.SimpleNamespace(lora_a=0, lora_b=0, scale=4.0))]
    with pytest.raises(ValueError):
        TV.load_adapter_checked(M(), ad)      # trained at scale 20, evaluated at scale 4: must refuse


# ---- 2: prompt_control=true but after_training defaults False -> the control (and final eval) silently never run
@pytest.mark.parametrize("cfgfile", sorted((ROOT / "configs").glob("rl_v2_*.json")))
def test_regress_2_prompt_control_requested_but_never_runs(cfgfile):
    if cfgfile.name == "suites_manifest_v2.json":
        pytest.skip()
    cfg = load_config(cfgfile)
    if cfg.system_variant != "standard":
        pytest.skip()
    assert not (cfg.eval.prompt_control and not cfg.eval.after_training), \
        "eval.prompt_control=true is ignored unless eval.after_training=true (or --final-eval)"


# ---- 3: report never checks provenance (meta) of what it pairs
def test_regress_3a_baseline_that_is_not_pre_rl_is_accepted(tmp_path):
    write_suite(tmp_path / "base", "emerge_pairs", suite(6), dict(adapter="sha1:deadbeef", max_tokens=3000, kind="eval"))
    for s in range(2):
        write_suite(tmp_path / "run" / f"seed{s}", "emerge_pairs", suite(30), dict(adapter=f"sha1:{s}", max_tokens=3000, kind="eval"))
    write_suite(tmp_path / "ctrl", "emerge_pairs", suite(8), dict(adapter="pre_rl", max_tokens=3000, kind="control"), control=True)
    with pytest.raises((SystemExit, ValueError)):
        R.main(["--run", str(tmp_path / "run"), "--baseline", str(tmp_path / "base"), "--control", str(tmp_path / "ctrl"),
                "--out", str(tmp_path / "o")])


def test_regress_3b_two_seed_dirs_with_the_same_adapter_count_as_two_replications(tmp_path):
    for s in range(2):   # same adapter evaluated twice (e.g. a copied dir) -> not independent seeds
        write_suite(tmp_path / "run" / f"seed{s}", "emerge_pairs", suite(30), dict(adapter="sha1:same", max_tokens=3000, kind="eval"))
    write_suite(tmp_path / "base", "emerge_pairs", suite(6), dict(adapter="pre_rl", max_tokens=3000, kind="eval"))
    write_suite(tmp_path / "ctrl", "emerge_pairs", suite(8), dict(adapter="pre_rl", max_tokens=3000, kind="control"), control=True)
    R.main(["--run", str(tmp_path / "run"), "--baseline", str(tmp_path / "base"), "--control", str(tmp_path / "ctrl"),
            "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "report_v2.json").read_text())["emergence"]["emerge_pairs"]["verdict"]
    assert v != "emerged"


def test_regress_3c_mixed_adapters_within_one_run_dir_are_merged(tmp_path):
    d = tmp_path / "run"      # stale per-suite file from an older adapter next to a fresh one
    write_suite(d, "guard_gcd_call", suite(30), dict(adapter="sha1:OLD", max_tokens=3000, kind="eval"))
    write_suite(d, "emerge_pairs", suite(30), dict(adapter="sha1:NEW", max_tokens=3000, kind="eval"))
    with pytest.raises(ValueError):
        R.load_dir(d)


# ---- 4: resume key ignores reward config / arm (rows' `correct` is computed with the reward cfg)
def test_regress_4_resume_meta_ignores_reward_cfg(tmp_path):
    from qwenputer_mlx.config_v2 import from_dict
    c1 = from_dict({})
    c2 = from_dict({})
    c2.reward.has_tools = c1.reward.has_tools
    import dataclasses
    # change any other reward field
    f = next(f.name for f in dataclasses.fields(c2.reward) if isinstance(getattr(c2.reward, f.name), float))
    setattr(c2.reward, f, getattr(c2.reward, f) + 0.5)
    t1, t2 = object.__new__(TV._Trainer), object.__new__(TV._Trainer)
    t1.cfg, t2.cfg = c1, c2
    m1, m2 = t1._meta(None), t2._meta(None)
    key = lambda m: {k: m[k] for k in ("adapter", "max_tokens", "system_hint", "arm")}
    assert m1 != m2 or key(m1) != key(m2), "meta (resume key) must change when the reward config changes"


# ---- 5: leftover train_log.jsonl (opened in append mode by GRPOTrainer) is not detected as an existing run
def test_regress_5_existing_run_artifacts_misses_train_log(tmp_path):
    (tmp_path / "train_log.jsonl").write_text("{}\n")
    assert TV.existing_run_artifacts(tmp_path)


# ---- 6: float equality at the min_gain boundary rejects a checkpoint that is exactly min_gain better
def test_regress_6_min_gain_boundary_float_error():
    def rows(k, n=50):
        return [{"question": f"q{i}", "correct": i < k} for i in range(n)]
    hist = [dict(step=0, suites={"v": rows(5), "g": rows(40)}), dict(step=10, suites={"v": rows(6), "g": rows(40)})]
    step, rep = GD.select_checkpoint(hist, ["g"], ["v"], min_gain=0.02)   # 0.12 vs 0.10 + 0.02
    assert step == 10, rep


# ---- 7: plan-level: training should reject --adapter silently ignored (documented via main source)
def test_regress_7_train_mode_ignores_adapter_flag():
    src = (ROOT / "qwenputer_mlx" / "train_v2.py").read_text()
    assert "--adapter is eval-only" in src or "a.adapter and not a.eval_only" in src
