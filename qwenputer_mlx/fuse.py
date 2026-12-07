"""Fuse / unfuse a (masked) LoRA adapter into a standard HF-format bf16 safetensors checkpoint.

CLI
    python -m qwenputer_mlx.fuse --model BASE_DIR --adapter ADAPTER_DIR --out OUT_DIR [--arm chip8|base] [--no-hash]
    python -m qwenputer_mlx.fuse unfuse --fused FUSED_DIR --out OUT_DIR [--adapter DIR] [--base BASE_DIR]

Python
    fuse_adapter(model_dir_or_weights, adapter_dir, out_dir, arm=None)  -> manifest dict
    unfuse(fused_dir, adapter_dir, out_dir, base_dir=None)              -> report dict
    load_with_adapter(base_dir, adapter_dir)                            -> (model, tokenizer), LoRA NOT merged

Exact semantics (copied from ``MaskedLoRALinear`` / mlx_lm ``LoRALinear``)
    runtime:  y = x @ W.T + scale * ((x_m @ A) @ B)_m        A: (in, r)   B: (r, out)   W: (out, in)
    so        W' = W + scale * (A @ B).T                     (nn.Linear stores W as (out, in))
    chip8 arm (``fine_tune_type == "lora_masked_chip8"``): the input is masked to dims < d0 when in > d0 and the
    output to dims < d0 when out > d0, d0 = chipformer.json["chip_dims_offset"] (1024).  Hence only the block
    W[:min(out,d0), :min(in,d0)] receives a delta; everything else is bit-untouched.  (Note the mask is by size,
    exactly as in training: it also truncates the *output* rows of e.g. in_proj_qkv (6144 rows) to the first 1024.)
    base arm (stock LoRA): full-matrix delta.

Numerics
    The delta is computed in fp32, added to the fp32 upcast of the stored weight and rounded ONCE to the stored
    dtype (bf16, round-to-nearest-even).  Nothing is ever quantized.  Deltas smaller than half a bf16 ulp of the
    weight are partly or wholly rounded away, so a fused model is *not* bit-equivalent to base + unmerged adapter
    (see the measured drift in the repo notes).  For exact behaviour keep the adapter and use ``load_with_adapter``.

Unfuse is APPROXIMATE
    bf16(bf16(W + d) - d) != W in general: the fused weights lost information when W+d was rounded.  ``unfuse``
    recovers the base to within ~1 bf16 ulp on touched elements and reports max abs error / fraction bit-identical
    when a true base (``--base``) is given.  With ``--base`` it verifies the base against the manifest hashes and
    then *copies* the true base weights (lossless).  The lossless route is always: keep ``adapters/`` (written
    into every fused dir together with ``fuse_manifest.json``) and the original base checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

ADAPTER_FILE = "adapters.safetensors"
ADAPTER_CFG = "adapter_config.json"
MANIFEST = "fuse_manifest.json"
MANIFEST_VERSION = 1
MASKED_TYPE = "lora_masked_chip8"
_SKIP_COPY = {"README.md", MANIFEST}  # README of base would be misleading in the fused repo


# --------------------------------------------------------------------------- pure math
def lora_block(a, b, scale, d0=None):
    """fp32 delta block for one LoRA pair.  a: (in, r), b: (r, out).  d0=None -> unmasked (stock LoRA).
    Returns (block (ro, ci) fp32, ro, ci); the block belongs at W[:ro, :ci] with W of shape (out, in)."""
    n_in, n_out = a.shape[0], b.shape[1]
    ci = d0 if (d0 is not None and n_in > d0) else n_in
    ro = d0 if (d0 is not None and n_out > d0) else n_out
    a32 = a[:ci].astype(mx.float32)
    b32 = b[:, :ro].astype(mx.float32)
    block = float(scale) * (b32.T @ a32.T)  # == (scale * (A @ B).T)[:ro, :ci]
    return block, ro, ci


def apply_block(w, block, sign=1.0):
    """round_to_dtype(fp32(w) + sign*block) into w[:ro,:ci]; one rounding, untouched region bit-identical."""
    ro, ci = block.shape
    # NB: mx `.at[:ro,:ci].add()` mis-scatters 2-D slices in this mlx build; pad the block instead.
    full = mx.pad(block, [(0, w.shape[0] - ro), (0, w.shape[1] - ci)]) if (ro, ci) != tuple(w.shape) else block
    res = (w.astype(mx.float32) + sign * full).astype(w.dtype)
    if (ro, ci) == tuple(w.shape):
        return res
    # keep the untouched region exactly the stored bits
    keep = (mx.arange(w.shape[0])[:, None] < ro) & (mx.arange(w.shape[1])[None, :] < ci)
    return mx.where(keep, res, w)


def fuse_tensor(w, a, b, scale, d0=None):
    block, _, _ = lora_block(a, b, scale, d0)
    return apply_block(w, block, 1.0), block


def unfuse_tensor(w_fused, a, b, scale, d0=None):
    block, _, _ = lora_block(a, b, scale, d0)
    return apply_block(w_fused, block, -1.0), block


# --------------------------------------------------------------------------- adapter io / naming
def read_adapter(adapter_dir):
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / ADAPTER_CFG).read_text())
    w = mx.load(str(adapter_dir / ADAPTER_FILE))
    return cfg, w


def lora_pairs(adapter: dict) -> dict:
    """{module_path: (lora_a, lora_b)} from flat adapter keys '<module>.lora_a' / '.lora_b'."""
    mods = {}
    for k, v in adapter.items():
        if k.endswith(".lora_a"):
            mods.setdefault(k[:-7], {})["a"] = v
        elif k.endswith(".lora_b"):
            mods.setdefault(k[:-7], {})["b"] = v
        else:
            raise ValueError(f"unexpected adapter tensor '{k}' (only lora_a/lora_b supported)")
    for m, d in mods.items():
        if set(d) != {"a", "b"}:
            raise ValueError(f"adapter module '{m}' lacks lora_a or lora_b")
    return {m: (d["a"], d["b"]) for m, d in mods.items()}


def hf_weight_name(module_path: str) -> str:
    """MLX module path ('language_model.model.layers.13.mlp.up_proj') -> HF tensor name."""
    if module_path.startswith("language_model.model."):
        module_path = "language_model." + module_path[len("language_model.model."):]
    if not module_path.startswith("model."):
        module_path = "model." + module_path
    return module_path + ".weight"


def adapter_arm(cfg: dict) -> str:
    return "chip8" if cfg.get("fine_tune_type") == MASKED_TYPE else "base"


def mask_dim(model_dir, arm):
    if arm != "chip8":
        return None
    return int(json.loads((Path(model_dir) / "chipformer.json").read_text())["chip_dims_offset"])


# --------------------------------------------------------------------------- hashing / identity
def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _weight_files(d):
    return sorted(Path(d).glob("*.safetensors"))


def checkpoint_identity(model_dir, hash_files=True):
    """Identity of a weights directory: per-file size (+sha256) and a digest of all (name, shape, dtype)."""
    files, spec = [], []
    for f in _weight_files(model_dir):
        e = {"name": f.name, "size": f.stat().st_size}
        if hash_files:
            e["sha256"] = sha256_file(f)
        files.append(e)
        for k, v in sorted(mx.load(str(f)).items()):
            spec.append(f"{k}|{list(v.shape)}|{v.dtype}")
    return {"files": files, "n_tensors": len(spec),
            "shape_digest": hashlib.sha256("\n".join(sorted(spec)).encode()).hexdigest()}


def identity_matches(a, b):
    """Compare two identities; sha256 compared only when both have it."""
    if a["shape_digest"] != b["shape_digest"]:
        return False
    fa = {f["name"]: f for f in a["files"]}
    fb = {f["name"]: f for f in b["files"]}
    if fa.keys() != fb.keys():
        return False
    for n in fa:
        if fa[n]["size"] != fb[n]["size"]:
            return False
        if "sha256" in fa[n] and "sha256" in fb[n] and fa[n]["sha256"] != fb[n]["sha256"]:
            return False
    return True


# --------------------------------------------------------------------------- stats
def _tensor_diff_stats(x, y):
    """x, y same dtype/shape. max abs diff (fp32) and fraction of bit-identical elements."""
    d = mx.abs(x.astype(mx.float32) - y.astype(mx.float32))
    eq = (x.astype(mx.float32) == y.astype(mx.float32))  # fp32 upcast is exact for bf16
    mx.eval(d, eq)
    return float(d.max().item()), float(eq.astype(mx.float32).mean().item()), int(d.size)


# --------------------------------------------------------------------------- generic dir rewrite
def _copy_aux(src, out):
    for p in Path(src).iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in _SKIP_COPY:
            shutil.copy2(p, Path(out) / p.name)


def _check_not_quantized(model_dir):
    cfg_p = Path(model_dir) / "config.json"
    if cfg_p.exists():
        c = json.loads(cfg_p.read_text())
        if "quantization" in c or "quantization_config" in c:
            raise ValueError("refusing: checkpoint config declares quantization; fuse/unfuse only supports bf16/fp32")


def _process_dir(src, out, tensor_fn):
    """Load each shard of `src`, apply tensor_fn(name, tensor)->tensor, save to `out` with the same shard names."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _copy_aux(src, out)
    for f in _weight_files(src):
        w, meta = mx.load(str(f), return_metadata=True)
        new = {k: tensor_fn(k, v) for k, v in w.items()}
        mx.eval(list(new.values()))
        mx.save_safetensors(str(out / f.name), new, metadata=meta or {"format": "pt"})
        del w, new
        mx.clear_cache()


# --------------------------------------------------------------------------- fuse
def fuse_weights(weights: dict, adapter: dict, scale: float, d0=None, strict=True):
    """Pure in-memory fuse of an {HF name: array} dict.  Returns (new_weights dict (copy), per-tensor stats)."""
    pairs = lora_pairs(adapter)
    new = dict(weights)
    stats = {}
    for mod, (a, b) in pairs.items():
        name = hf_weight_name(mod)
        if name not in weights:
            if strict:
                raise KeyError(f"adapter module '{mod}' -> '{name}' not found in the checkpoint")
            continue
        w = weights[name]
        if w.ndim != 2 or w.shape[1] != a.shape[0] or w.shape[0] != b.shape[1]:
            raise ValueError(f"{name}: weight {tuple(w.shape)} incompatible with lora_a {tuple(a.shape)} / lora_b {tuple(b.shape)}")
        wf, block = fuse_tensor(w, a, b, scale, d0)
        mx.eval(wf, block)
        stats[name] = _delta_stats(w, wf, block)
        new[name] = wf
    return new, stats


def _delta_stats(w, wf, block):
    ro, ci = block.shape
    realised = wf.astype(mx.float32) - w.astype(mx.float32)
    changed = float((wf != w).astype(mx.float32).mean().item())
    return {"shape": list(w.shape), "block": [ro, ci],
            "delta_fro": float(mx.sqrt((block * block).sum()).item()),
            "delta_max_abs": float(mx.abs(block).max().item()),
            "realised_delta_fro": float(mx.sqrt((realised * realised).sum()).item()),
            "frac_elements_changed": changed}


def fuse_adapter(weights_or_model, adapter_dir, out_dir, arm=None, hash_files=True):
    """Fuse `adapter_dir` into a checkpoint.

    weights_or_model: path to an HF-format model dir (shards, config, tokenizer, chipformer.json are written
    to `out_dir` + adapters/ + fuse_manifest.json), OR a dict {HF tensor name: array} (then only
    `out_dir/model.safetensors` + adapters/ + manifest are written and `d0` must come from the adapter config key
    'chip_dims_offset' or 1024).  Returns the manifest dict.  Never quantizes."""
    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    cfg, adapter = read_adapter(adapter_dir)
    arm = arm or adapter_arm(cfg)
    lp = cfg["lora_parameters"]
    scale, rank = float(lp["scale"]), int(lp["rank"])
    for m, (a, b) in lora_pairs(adapter).items():
        if a.shape[1] != rank or b.shape[0] != rank:
            raise ValueError(f"{m}: rank mismatch with adapter_config rank={rank}")
    pairs = lora_pairs(adapter)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(weights_or_model, dict):
        d0 = int(cfg.get("chip_dims_offset", 1024)) if arm == "chip8" else None
        new, stats = fuse_weights(weights_or_model, adapter, scale, d0)
        mx.save_safetensors(str(out_dir / "model.safetensors"), new, metadata={"format": "pt"})
        base_id = {"files": [], "n_tensors": len(weights_or_model), "shape_digest": None, "source": "in-memory weights"}
        model_name = None
    else:
        src = Path(weights_or_model)
        _check_not_quantized(src)
        d0 = mask_dim(src, arm)
        base_id = checkpoint_identity(src, hash_files)
        model_name = src.name
        stats = {}
        targets = {hf_weight_name(m): (a, b) for m, (a, b) in pairs.items()}
        seen = set()

        def fn(name, w):
            if name not in targets:
                return w
            a, b = targets[name]
            if w.ndim != 2 or w.shape[1] != a.shape[0] or w.shape[0] != b.shape[1]:
                raise ValueError(f"{name}: weight {tuple(w.shape)} incompatible with lora_a {tuple(a.shape)} / lora_b {tuple(b.shape)}")
            wf, block = fuse_tensor(w, a, b, scale, d0)
            mx.eval(wf, block)
            stats[name] = _delta_stats(w, wf, block)
            seen.add(name)
            return wf

        _process_dir(src, out_dir, fn)
        missing = set(targets) - seen
        if missing:
            raise KeyError(f"{len(missing)} adapter modules had no matching weight, e.g. {sorted(missing)[:3]}")

    ad_out = out_dir / "adapters"
    ad_out.mkdir(exist_ok=True)
    shutil.copy2(adapter_dir / ADAPTER_FILE, ad_out / ADAPTER_FILE)
    shutil.copy2(adapter_dir / ADAPTER_CFG, ad_out / ADAPTER_CFG)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "tool": "qwenputer_mlx.fuse",
        "base": {"name": model_name, **base_id},
        "adapter": {"config": cfg, "arm": arm, "scale": scale, "rank": rank, "mask_dim_d0": d0,
                    "n_modules": len(pairs), "sha256": sha256_file(adapter_dir / ADAPTER_FILE) if hash_files else None,
                    "convention": "W' = W + scale * (lora_a @ lora_b).T ; masked arm: only W[:min(out,d0), :min(in,d0)]"},
        "numerics": {"delta_dtype": "float32", "add_dtype": "float32", "rounding": "single round-to-nearest-even to the stored dtype",
                     "quantized": False,
                     "note": "unfuse is approximate (bf16 rounding); see qwenputer_mlx/fuse.py docstring"},
        "tensors": stats,
    }
    if not isinstance(weights_or_model, dict):
        manifest["fused_files"] = [{"name": f.name, "size": f.stat().st_size,
                                    **({"sha256": sha256_file(f)} if hash_files else {})} for f in _weight_files(out_dir)]
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
    (out_dir / "README.md").write_text(
        f"# Fused checkpoint\n\nBase: `{model_name}` + {arm} LoRA adapter (rank {rank}, scale {scale}) merged into the weights "
        f"in bf16 (fp32 delta, single rounding). Nothing quantized.\n\n- `adapters/` holds the original unmerged adapter "
        f"(lossless alternative: load base + adapter with `qwenputer_mlx.fuse.load_with_adapter`).\n- `{MANIFEST}` records the base "
        f"checkpoint identity (sizes, sha256), adapter config and per-tensor delta norms.\n- Unfusing is only approximate (bf16 rounding).\n")
    return manifest


# --------------------------------------------------------------------------- unfuse
def unfuse(fused_dir, adapter_dir, out_dir, base_dir=None):
    """Subtract the adapter delta from a fused checkpoint.  APPROXIMATE (bf16 rounding): the recovered base
    is within ~1 bf16 ulp of the true base on touched elements, not bit-identical in general.

    adapter_dir=None -> fused_dir/adapters.  base_dir (optional): the true base; it is checked against the
    manifest, the recovery error vs it is measured and reported, and the TRUE base weight files are copied to
    out_dir (lossless).  Returns a report dict (also written to out_dir/unfuse_report.json)."""
    fused_dir, out_dir = Path(fused_dir), Path(out_dir)
    adapter_dir = Path(adapter_dir) if adapter_dir else fused_dir / "adapters"
    manifest_p = fused_dir / MANIFEST
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else None
    cfg, adapter = read_adapter(adapter_dir)
    arm = adapter_arm(cfg)
    if manifest and manifest["adapter"].get("sha256"):
        got = sha256_file(adapter_dir / ADAPTER_FILE)
        if got != manifest["adapter"]["sha256"]:
            raise ValueError("adapter does not match the one recorded in fuse_manifest.json (sha256 differs)")
    scale = float(cfg["lora_parameters"]["scale"])
    d0 = mask_dim(fused_dir, arm)
    pairs = lora_pairs(adapter)
    targets = {hf_weight_name(m): (a, b) for m, (a, b) in pairs.items()}
    report = {"mode": "approximate-subtract", "per_tensor": {}}
    base_w = None

    if base_dir is not None:
        base_dir = Path(base_dir)
        ident = checkpoint_identity(base_dir, hash_files=bool(manifest and manifest["base"].get("files") and "sha256" in manifest["base"]["files"][0]))
        if manifest is not None:
            if not identity_matches(manifest["base"], ident):
                raise ValueError("--base does not match the base recorded in fuse_manifest.json")
            report["base_verified_against_manifest"] = True
        base_w = {}
        for f in _weight_files(base_dir):
            base_w.update(mx.load(str(f)))

    seen = set()
    tot = {"n": 0, "identical": 0.0, "max_abs": 0.0}

    def fn(name, w):
        if name not in targets:
            return w
        a, b = targets[name]
        rec, block = unfuse_tensor(w, a, b, scale, d0)
        mx.eval(rec)
        seen.add(name)
        if base_w is not None:
            mx_err, frac, n = _tensor_diff_stats(rec, base_w[name])
            ro, ci = block.shape
            # error restricted to the touched block is the interesting number; report both
            blk_err, blk_frac, nb = _tensor_diff_stats(rec[:ro, :ci], base_w[name][:ro, :ci])
            report["per_tensor"][name] = {"max_abs_err": mx_err, "frac_bit_identical": frac,
                                          "block_max_abs_err": blk_err, "block_frac_bit_identical": blk_frac}
            tot["n"] += nb; tot["identical"] += blk_frac * nb; tot["max_abs"] = max(tot["max_abs"], blk_err)
        return rec

    _process_dir(fused_dir, out_dir, fn)
    missing = set(targets) - seen
    if missing:
        raise KeyError(f"{len(missing)} adapter modules had no matching weight, e.g. {sorted(missing)[:3]}")
    if base_w is not None:
        report["touched_block_max_abs_err"] = tot["max_abs"]
        report["touched_block_frac_bit_identical"] = tot["identical"] / max(1, tot["n"])
        report["touched_block_elements"] = tot["n"]
        # lossless: replace the approximate weights by the verified true base weight files
        for f in _weight_files(base_dir):
            shutil.copy2(f, out_dir / f.name)
        report["mode"] = "approximate-subtract measured vs --base, then true base weight files copied (lossless)"
        report["lossless_copy"] = True
    (out_dir / "unfuse_report.json").write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------- lossless alternative
def load_with_adapter(base_dir, adapter_dir, arm=None, lazy=False):
    """Load the base checkpoint and apply the adapter UNMERGED (exactly as in training/eval).
    -> (model, tokenizer).  chip8 -> merged_mlx.load_merged + masked LoRA; base -> mlx_lm.load + stock LoRA."""
    from mlx.utils import tree_flatten

    adapter_dir = Path(adapter_dir)
    cfg, adapter = read_adapter(adapter_dir)
    arm = arm or adapter_arm(cfg)
    lp = cfg["lora_parameters"]
    if arm == "chip8":
        from . import merged_mlx as MM
        model, tok = MM.load_merged(base_dir, lazy=True)
        MM.lora_setup(model, rank=int(lp["rank"]), scale=float(lp["scale"]), dropout=float(lp.get("dropout", 0.0)))
    else:
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers
        model, tok = load(str(base_dir), lazy=True)
        model.freeze()
        linear_to_lora_layers(model, int(cfg.get("num_layers", len(model.layers))),
                              {"rank": int(lp["rank"]), "scale": float(lp["scale"]), "dropout": float(lp.get("dropout", 0.0))})
    want = {k for k, _ in tree_flatten(model.trainable_parameters())}
    if want != set(adapter):
        raise ValueError(f"adapter keys do not match model LoRA layout: missing={sorted(want - set(adapter))[:3]} "
                         f"extra={sorted(set(adapter) - want)[:3]}")
    model.load_weights(list(adapter.items()), strict=False)
    model.eval()
    if not lazy:
        mx.eval(model.parameters())
    return model, tok


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "unfuse":
        ap = argparse.ArgumentParser(prog="python -m qwenputer_mlx.fuse unfuse",
                                     description="Subtract the adapter delta from a fused checkpoint (approximate, see docstring).")
        ap.add_argument("--fused", required=True)
        ap.add_argument("--adapter", default=None, help="default: FUSED/adapters")
        ap.add_argument("--out", required=True)
        ap.add_argument("--base", default=None, help="true base dir: verify vs manifest, measure error, copy true weights")
        a = ap.parse_args(argv[1:])
        rep = unfuse(a.fused, a.adapter, a.out, a.base)
        print(json.dumps({k: v for k, v in rep.items() if k != "per_tensor"}, indent=1))
        return
    if argv and argv[0] == "fuse":
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="python -m qwenputer_mlx.fuse", description="Fuse a LoRA adapter into a bf16 HF checkpoint.")
    ap.add_argument("--model", required=True, help="base HF-format checkpoint dir")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["chip8", "base"], default=None, help="default: from adapter_config.json")
    ap.add_argument("--no-hash", action="store_true", help="skip sha256 of weight files in the manifest")
    a = ap.parse_args(argv)
    cfg, _ = read_adapter(a.adapter)
    if a.arm and a.arm != adapter_arm(cfg):
        print(f"warning: --arm {a.arm} overrides adapter_config ({adapter_arm(cfg)})", file=sys.stderr)
    m = fuse_adapter(a.model, a.adapter, a.out, arm=a.arm, hash_files=not a.no_hash)
    print(f"fused {m['adapter']['n_modules']} modules ({m['adapter']['arm']}, scale {m['adapter']['scale']}) -> {a.out}")


if __name__ == "__main__":
    main()
