"""Tests for qwenputer_mlx.fuse and qwenputer_mlx.export_mlx.

Fast tests: tiny synthetic tensors.  Slow tests (`pytest -m slow`, or just set the env var) run on the real
checkpoint and need  QWENPUTER_MODELS_DIR  (dir holding Qwen3.5-0.8B-chip8/ and Qwen3.5-0.8B/) and
QWENPUTER_ADAPTERS_DIR (dir holding chip8/adapters and base/adapters, e.g. rl/runs); they are skipped otherwise.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
import mlx.nn as nn

from qwenputer_mlx import export_mlx as EX
from qwenputer_mlx import fuse as F

MODELS = os.environ.get("QWENPUTER_MODELS_DIR")
ADAPTERS = os.environ.get("QWENPUTER_ADAPTERS_DIR")
slow = pytest.mark.slow
needs_models = pytest.mark.skipif(not MODELS, reason="QWENPUTER_MODELS_DIR not set")
needs_adapters = pytest.mark.skipif(not (MODELS and ADAPTERS), reason="QWENPUTER_MODELS_DIR / QWENPUTER_ADAPTERS_DIR not set")


def rnd(*shape, seed=0, dtype=mx.float32, scale=1.0):
    return (mx.random.normal(shape, key=mx.random.key(seed)) * scale).astype(dtype)


def np32(x):
    return np.array(x.astype(mx.float32))


def bf16_from_np(x):
    return mx.array(x.astype(np.float32)).astype(mx.bfloat16)


# ----------------------------------------------------------------------------- math
def test_unmasked_delta_matches_numpy_reference():
    a, b = rnd(6, 3, seed=1), rnd(3, 5, seed=2)  # in=6, r=3, out=5
    block, ro, ci = F.lora_block(a, b, 4.0, None)
    assert (ro, ci) == (5, 6) and block.shape == (5, 6)
    ref = 4.0 * (np32(a) @ np32(b)).T
    np.testing.assert_allclose(np32(block), ref, rtol=1e-5, atol=1e-5)


def test_masked_block_only_and_untouched_bits():
    d0 = 4
    in_, out_, r = 7, 9, 2
    a, b = rnd(in_, r, seed=3), rnd(r, out_, seed=4)
    w = rnd(out_, in_, seed=5, dtype=mx.bfloat16)
    wf, block = F.fuse_tensor(w, a, b, 2.5, d0)
    assert block.shape == (d0, d0)
    # outside [:d0,:d0] bit-identical
    mask = np.zeros((out_, in_), bool)
    mask[:d0, :d0] = True
    assert np.array_equal(np32(wf)[~mask], np32(w)[~mask])
    full = 2.5 * (np32(a) @ np32(b)).T
    ref = bf16_from_np(np32(w)[:d0, :d0] + full[:d0, :d0])
    assert np.array_equal(np32(wf)[:d0, :d0], np32(ref))


@pytest.mark.parametrize("in_,out_", [(7, 9), (3, 9), (7, 3), (3, 3), (4, 9), (9, 4)])
def test_masked_semantics_equal_MaskedLoRALinear_forward(in_, out_):
    """W' x == MaskedLoRALinear(x) for every size regime (in/out larger, smaller or equal to d0)."""
    from qwenputer_mlx import merged_mlx as MM
    d0 = 4
    lin = nn.Linear(in_, out_, bias=False)
    lin.weight = rnd(out_, in_, seed=6)  # fp32 so only the algebra is tested
    from mlx_lm.tuner.lora import LoRALinear
    layer = LoRALinear.from_base(lin, r=2, scale=3.0, dropout=0.0)
    layer.__class__ = MM.MaskedLoRALinear  # same trick as merged_mlx.lora_setup
    layer.d0 = d0
    layer.lora_a = rnd(in_, 2, seed=7)
    layer.lora_b = rnd(2, out_, seed=8)
    x = rnd(5, in_, seed=9)
    y_ref = layer(x)
    if in_ > d0 or out_ > d0:  # guard: the mask must really be active (LoRALinear.from_base returns the stock class)
        stock = LoRALinear.from_base(lin, r=2, scale=3.0, dropout=0.0)
        stock.lora_a, stock.lora_b = layer.lora_a, layer.lora_b
        assert float(mx.abs(stock(x) - y_ref).max().item()) > 1e-3
    wf, _ = F.fuse_tensor(lin.weight, layer.lora_a, layer.lora_b, 3.0, d0)
    y = x @ wf.T
    np.testing.assert_allclose(np32(y), np32(y_ref), rtol=1e-5, atol=1e-5)


def test_stock_lora_semantics_equal_LoRALinear_forward():
    from mlx_lm.tuner.lora import LoRALinear
    lin = nn.Linear(6, 5, bias=False)
    lin.weight = rnd(5, 6, seed=10)
    layer = LoRALinear.from_base(lin, r=3, scale=4.0, dropout=0.0)
    layer.lora_a, layer.lora_b = rnd(6, 3, seed=11), rnd(3, 5, seed=12)
    x = rnd(4, 6, seed=13)
    wf, _ = F.fuse_tensor(lin.weight, layer.lora_a, layer.lora_b, 4.0, None)
    np.testing.assert_allclose(np32(x @ wf.T), np32(layer(x)), rtol=1e-5, atol=1e-5)


def test_bf16_single_rounding_vs_double_rounding():
    """fp32 delta added in fp32 and rounded once is the correctly-rounded result; rounding the delta to bf16
    first (double rounding) is measurably worse."""
    n = 64
    a, b = rnd(n, 4, seed=14, scale=0.2), rnd(4, n, seed=15, scale=0.2)
    w = rnd(n, n, seed=16, dtype=mx.bfloat16)
    wf, block = F.fuse_tensor(w, a, b, 1.0, None)
    exact = np32(w) + np32(block)
    err_single = np.abs(np32(wf) - exact).max()
    # correctly rounded <=> error <= half ulp of the bf16 value: |err| <= 2^-8 * |value| (bf16: 8 bits significand)
    assert (np.abs(np32(wf) - exact) <= 2.0 ** -8 * np.abs(exact) + 1e-30).all()
    naive = (w + block.astype(mx.bfloat16)).astype(mx.bfloat16)  # bf16 delta + bf16 add
    err_naive = np.abs(np32(naive) - exact).max()
    assert err_single <= err_naive
    # equals independent numpy reference
    assert np.array_equal(np32(wf), np32(bf16_from_np(exact)))


def test_tiny_delta_is_lost_in_bf16_and_adapter_not():
    """Documented limitation: a delta below half a bf16 ulp vanishes; the unmerged adapter would not lose it."""
    w = mx.full((4, 4), 1.0, dtype=mx.bfloat16)  # ulp at 1.0 is 2^-7
    a, b = mx.full((4, 1), 1e-3), mx.full((1, 4), 1e-3)  # delta 1e-6 << 2^-8
    wf, block = F.fuse_tensor(w, a, b, 1.0, None)
    assert np.array_equal(np32(wf), np32(w)) and float(block.max().item()) > 0


def test_unfuse_error_bounded_and_untouched_exact():
    d0 = 4
    a, b = rnd(8, 3, seed=17, scale=0.3), rnd(3, 8, seed=18, scale=0.3)
    w = rnd(8, 8, seed=19, dtype=mx.bfloat16)
    wf, block = F.fuse_tensor(w, a, b, 2.0, d0)
    rec, _ = F.unfuse_tensor(wf, a, b, 2.0, d0)
    err = np.abs(np32(rec) - np32(w))
    # at most ~1-2 bf16 ulps of the touched values (here |w| < 5 -> ulp <= 2^-6)
    assert err.max() <= 2 ** -5
    mask = np.zeros((8, 8), bool)
    mask[:d0, :d0] = True
    assert (err[~mask] == 0).all()


def test_fuse_weights_errors_on_missing_or_bad_shape():
    adapter = {"language_model.model.layers.0.mlp.up_proj.lora_a": rnd(4, 2), "language_model.model.layers.0.mlp.up_proj.lora_b": rnd(2, 6)}
    with pytest.raises(KeyError):
        F.fuse_weights({}, adapter, 1.0)
    bad = {"model.language_model.layers.0.mlp.up_proj.weight": rnd(5, 4)}
    with pytest.raises(ValueError):
        F.fuse_weights(bad, adapter, 1.0)


def test_hf_weight_name():
    assert F.hf_weight_name("language_model.model.layers.13.mlp.up_proj") == "model.language_model.layers.13.mlp.up_proj.weight"


# ----------------------------------------------------------------------------- directory-level (tiny checkpoint)
def make_tiny_ckpt(root, d0=4, hidden=8):
    root.mkdir(parents=True)
    names = {
        "model.language_model.layers.1.mlp.up_proj.weight": rnd(10, hidden, seed=20, dtype=mx.bfloat16),
        "model.language_model.layers.1.mlp.down_proj.weight": rnd(hidden, 10, seed=21, dtype=mx.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": rnd(hidden, seed=22, dtype=mx.float32),
        "model.language_model.embed_tokens.weight": rnd(12, hidden, seed=23, dtype=mx.bfloat16),
        "model.visual.patch_embed.proj.weight": rnd(3, 3, seed=24, dtype=mx.bfloat16),
    }
    s1 = {k: v for k, v in list(names.items())[:2]}
    s2 = {k: v for k, v in list(names.items())[2:]}
    mx.save_safetensors(str(root / "model-00001-of-00002.safetensors"), s1, metadata={"format": "pt"})
    mx.save_safetensors(str(root / "model-00002-of-00002.safetensors"), s2, metadata={"format": "pt"})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (root / "config.json").write_text(json.dumps({"text_config": {}}))
    (root / "chipformer.json").write_text(json.dumps({"chip_dims_offset": d0}))
    (root / "tokenizer.json").write_text("{}")
    (root / "README.md").write_text("base readme")
    return names


def make_tiny_adapter(root, masked=True, scale=2.0, rank=2, hidden=8):
    root.mkdir(parents=True)
    w = {
        "language_model.model.layers.1.mlp.up_proj.lora_a": rnd(hidden, rank, seed=30, scale=0.5),
        "language_model.model.layers.1.mlp.up_proj.lora_b": rnd(rank, 10, seed=31, scale=0.5),
        "language_model.model.layers.1.mlp.down_proj.lora_a": rnd(10, rank, seed=32, scale=0.5),
        "language_model.model.layers.1.mlp.down_proj.lora_b": rnd(rank, hidden, seed=33, scale=0.5),
    }
    mx.save_safetensors(str(root / "adapters.safetensors"), w)
    (root / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora_masked_chip8" if masked else "lora", "num_layers": 2,
                                                          "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.0}}))
    return w


@pytest.mark.parametrize("masked", [True, False])
def test_fuse_adapter_dir_roundtrip(tmp_path, masked):
    base, ad, out = tmp_path / "base", tmp_path / "ad", tmp_path / "fused"
    names = make_tiny_ckpt(base)
    make_tiny_adapter(ad, masked=masked)
    man = F.fuse_adapter(str(base), str(ad), str(out))
    assert (out / "fuse_manifest.json").exists() and (out / "adapters" / "adapters.safetensors").exists()
    assert (out / "chipformer.json").exists() and (out / "tokenizer.json").exists()
    assert (out / "README.md").read_text() != "base readme"
    assert man["adapter"]["arm"] == ("chip8" if masked else "base")
    assert set(man["tensors"]) == {"model.language_model.layers.1.mlp.up_proj.weight", "model.language_model.layers.1.mlp.down_proj.weight"}
    assert all(t["delta_fro"] > 0 for t in man["tensors"].values())
    w1 = {**mx.load(str(out / "model-00001-of-00002.safetensors")), **mx.load(str(out / "model-00002-of-00002.safetensors"))}
    assert set(w1) == set(names)
    for k, v in names.items():
        assert w1[k].dtype == v.dtype  # never changes dtype / never quantizes
        if k not in man["tensors"]:
            assert np.array_equal(np32(w1[k]), np32(v))
    up = "model.language_model.layers.1.mlp.up_proj.weight"
    blk = man["tensors"][up]["block"]
    assert blk == ([4, 4] if masked else [10, 8])  # masked: out=10>d0 and in=8>d0 -> both truncated to d0
    # unfuse w/o base: approximate; with base: lossless copy and verified
    rep = F.unfuse(str(out), None, str(tmp_path / "u1"))
    assert "touched_block_max_abs_err" not in rep
    rep = F.unfuse(str(out), None, str(tmp_path / "u2"), base_dir=str(base))
    assert rep["lossless_copy"] and rep["base_verified_against_manifest"]
    for f in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        assert (base / f).read_bytes() == (tmp_path / "u2" / f).read_bytes()
    assert rep["touched_block_max_abs_err"] < 0.1


def test_unfuse_rejects_wrong_base(tmp_path):
    base, ad, out = tmp_path / "base", tmp_path / "ad", tmp_path / "fused"
    make_tiny_ckpt(base)
    make_tiny_adapter(ad)
    F.fuse_adapter(str(base), str(ad), str(out))
    other = tmp_path / "other"
    make_tiny_ckpt(other)
    w = mx.load(str(other / "model-00001-of-00002.safetensors"))
    k = next(iter(w))
    w[k] = w[k] + 1
    mx.save_safetensors(str(other / "model-00001-of-00002.safetensors"), w)
    with pytest.raises(ValueError):
        F.unfuse(str(out), None, str(tmp_path / "u"), base_dir=str(other))


def test_refuses_quantized(tmp_path):
    base, ad = tmp_path / "base", tmp_path / "ad"
    make_tiny_ckpt(base)
    make_tiny_adapter(ad)
    (base / "config.json").write_text(json.dumps({"quantization": {"bits": 4}}))
    with pytest.raises(ValueError):
        F.fuse_adapter(str(base), str(ad), str(tmp_path / "o"))


# ----------------------------------------------------------------------------- export (tiny)
def test_convert_weights_relayout_is_bit_exact():
    w = {
        "model.language_model.layers.0.linear_attn.conv1d.weight": rnd(6, 1, 4, seed=40, dtype=mx.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": rnd(8, seed=41, dtype=mx.float32),
        "model.language_model.embed_tokens.weight": rnd(5, 8, seed=42, dtype=mx.bfloat16),
        "model.visual.x.weight": rnd(2, 2),
        "mtp.layers.0.mlp.up_proj.weight": rnd(2, 2),
        "lm_head.weight": rnd(2, 2),
    }
    out = EX.convert_weights(w)
    assert set(out) == {"language_model.model.layers.0.linear_attn.conv1d.weight", "language_model.model.layers.0.input_layernorm.weight",
                        "language_model.model.embed_tokens.weight"}
    c = out["language_model.model.layers.0.linear_attn.conv1d.weight"]
    assert c.shape == (6, 4, 1) and c.dtype == mx.bfloat16
    assert np.array_equal(np32(c)[:, :, 0], np32(w["model.language_model.layers.0.linear_attn.conv1d.weight"])[:, 0, :])
    assert out["language_model.model.layers.0.input_layernorm.weight"].dtype == mx.float32


def test_sanitize_mlx_layout_equals_hf_sanitize():
    """merged_mlx._sanitize(HF) == merged_mlx._sanitize(export(HF), mlx_layout=True) (the loader contract)."""
    from qwenputer_mlx import merged_mlx as MM
    w = {
        "model.language_model.layers.0.linear_attn.conv1d.weight": rnd(6, 1, 4, seed=40, dtype=mx.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": rnd(8, seed=41, dtype=mx.bfloat16),
        "model.language_model.layers.0.linear_attn.A_log": rnd(3, seed=43, dtype=mx.bfloat16),
        "model.language_model.embed_tokens.weight": rnd(5, 8, seed=42, dtype=mx.bfloat16),
        "model.visual.x.weight": rnd(2, 2),
    }
    a = MM._sanitize(w)
    b = MM._sanitize(EX.convert_weights(w), mlx_layout=True)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and bool(mx.array_equal(a[k], b[k]).item()), k


# ----------------------------------------------------------------------------- slow / real checkpoint
CHIP = lambda: Path(MODELS) / "Qwen3.5-0.8B-chip8"
BASE = lambda: Path(MODELS) / "Qwen3.5-0.8B"


@slow
@needs_models
def test_real_export_loads_identically(tmp_path):
    out = tmp_path / "mlx"
    EX.export(CHIP(), out)
    assert (out / "mlx_export.json").exists() and (out / "README.md").exists() and (out / "chipformer.json").exists()
    r = EX.verify(CHIP(), out)
    assert r["params_mismatch"] == [] and r["logits_identical"]


@slow
@needs_adapters
def test_real_chip8_fuse_matches_adapter_logits_and_unfuse(tmp_path):
    from qwenputer_mlx import merged_mlx as MM
    ad = Path(ADAPTERS) / "chip8" / "adapters"
    out = tmp_path / "fused"
    man = F.fuse_adapter(CHIP(), ad, out, hash_files=False)
    assert man["adapter"]["mask_dim_d0"] == 1024 and len(man["tensors"]) == 150
    # untouched outside the masked block
    cfg_base = mx.load(str(CHIP() / "model-00002-of-00002.safetensors"))
    cfg_fused = mx.load(str(out / "model-00002-of-00002.safetensors"))
    for k, v in cfg_base.items():
        if k not in man["tensors"]:
            assert bool(mx.array_equal(v, cfg_fused[k]).item()), k
    # logits vs unmerged adapter on a short text prompt
    m_ad, tok = F.load_with_adapter(CHIP(), ad)
    m_fu, _ = MM.load_merged(out)
    ids = mx.array(tok("What is 12345 + 67890? Answer:")["input_ids"])[None]
    off = m_ad.chip_token_offset
    la, lf = m_ad(ids)[..., :off].astype(mx.float32), m_fu(ids)[..., :off].astype(mx.float32)  # text vocab only
    mx.eval(la, lf)
    pa, pf = mx.softmax(la, -1), mx.softmax(lf, -1)
    assert float(mx.abs(pa - pf).max().item()) < 0.25  # bf16 merge drift, informative bound
    assert float((mx.argmax(la, -1) == mx.argmax(lf, -1)).astype(mx.float32).mean().item()) >= 0.75
    rep = F.unfuse(out, None, tmp_path / "unfused", base_dir=CHIP())
    assert rep["lossless_copy"]
    assert rep["touched_block_max_abs_err"] < 1.0
