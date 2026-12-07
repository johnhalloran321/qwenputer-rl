"""Export a merged Qwen3.5+CHIP-8 HF checkpoint to an MLX-ready directory.

    python -m qwenputer_mlx.export_mlx --src HF_DIR --out OUT_DIR [--shard-gb 2.0] [--no-verify]

Output layout (documented equivalent of what ``merged_mlx.load_merged`` consumes)
  * ``model-0000K-of-0000N.safetensors`` + ``model.safetensors.index.json``: text-only weights in MLX naming
    (``language_model.model.layers.N...``), conv1d in MLX layout (C, K, 1).  Stored dtypes are kept exactly as in
    the source (bf16 matmul weights; the few fp32 tensors stay fp32).  NOTHING is quantized and no value changes.
    Dropped: vision tower, mtp head (neither is used by the text-only runtime), ``lm_head`` (tied to embeddings).
  * norm gains are still stored zero-centred (as in HF); ``load_merged`` adds the +1 in fp32, as for the HF dir.
  * ``mlx_export.json``: marker + provenance; ``load_merged`` sees it and skips the HF->MLX renaming.
  * ``config.json``, tokenizer files, chat template, generation_config, ``chipformer.json`` copied verbatim.
  * ``README.md``: model-card stub incl. chip8 BIOS metadata (placeholders for repo ids).
Note: stock ``mlx_lm.load`` cannot run this model correctly (chip layers + layer-type layout + fp32 GDN numerics);
use ``qwenputer_mlx.merged_mlx.load_merged``.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx

MARKER = "mlx_export.json"
FORMAT = "qwenputer-mlx-v1"


def _to_mlx_name(k):
    if k.startswith("mtp.") or ".mtp." in k or k.startswith("model.visual") or k == "lm_head.weight":
        return None
    return k.replace("model.language_model.", "language_model.model.", 1)


def convert_weights(w: dict) -> dict:
    """HF tensors -> MLX naming/layout, dtype preserved (pure re-layout, bit-exact)."""
    out = {}
    for k, v in w.items():
        nk = _to_mlx_name(k)
        if nk is None:
            continue
        if "conv1d.weight" in nk and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)
        out[nk] = mx.contiguous(v)
    return out


def _bios_section(meta):
    b = meta.get("bios", {})
    lines = [f"- chip token offset: `{meta['chip_token_offset']}` (chip vocab {meta['chip_vocab']}); chip layers: {meta['chip_layers']}; "
             f"hidden {meta['hidden']}; Qwen dims `< {meta['chip_dims_offset']}`, chip/ballast/code dims above",
             f"- circuit: `{json.dumps(meta.get('circuit'))}`; slots {meta.get('slots')}, overlay slots {meta.get('overlay_slots')}",
             f"- overlay: {meta.get('overlay')}; muted: {meta.get('muted')}"]
    if b:
        lines.append(f"- BIOS (CHIP-8 boot record prefixed to every prompt as chip tokens): `{json.dumps(b)[:600]}`")
    return "\n".join(lines)


def write_readme(out, meta, src_name):
    (out / "README.md").write_text(f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
library_name: mlx
tags: [qwen3.5, chip-8, qwenputer, mlx]
---
# <REPO_ID: e.g. YOUR_ORG/Qwen3.5-0.8B-chip8-mlx>

MLX-ready export of the merged "Qwenputer" checkpoint (`{src_name}`): Qwen3.5-0.8B with a compiled CHIP-8
interpreter circuit (13 chip layers) prepended to Qwen's 24 layers. bf16, **not quantized**, text-only.

## Loading
```python
from qwenputer_mlx.merged_mlx import load_merged   # <CODE_REPO_URL>
model, tok = load_merged("<LOCAL_DIR_OR_DOWNLOAD>")
```
Stock `mlx_lm.load` is not sufficient (layer layout and fp32 gated-delta numerics are custom).

## Chip8 / BIOS metadata
Every prompt must be preceded by the BIOS boot record as chip tokens (`bios_prefix_ids` in `merged_mlx.py`,
needs the upstream `chipformer` package: <UPSTREAM_REPO_URL>).
{_bios_section(meta)}

## Files
`model-*.safetensors` (MLX names, conv1d (C,K,1), zero-centred norms), `{MARKER}`, `chipformer.json`, `config.json`, tokenizer files.

## Provenance / limitations
- Derived by `python -m qwenputer_mlx.export_mlx` from the HF-format checkpoint; values are bit-identical to the source (re-layout only).
- Vision tower and mtp head were dropped. Fine-tuned variants: <FUSED_REPO_ID> (see `fuse_manifest.json` there).
""")


def export(src, out, shard_gb=2.0):
    src, out = Path(src), Path(out)
    cfg = json.loads((src / "config.json").read_text())
    if "quantization" in cfg or "quantization_config" in cfg:
        raise ValueError("source checkpoint is quantized; refusing")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "chipformer.json").read_text())
    for p in src.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in {"model.safetensors.index.json", "README.md", "fuse_manifest.json"}:
            shutil.copy2(p, out / p.name)
    # convert source shard by shard (bounded memory), re-bin into ~shard_gb output shards
    tensors_meta, shards = {}, []
    pending, size = {}, 0
    limit = int(shard_gb * 1e9)

    def flush():
        nonlocal pending, size
        if pending:
            name = f"tmp{len(shards)}.safetensors"
            _write_shard(out, name, pending)
            shards.append(name)
            tensors_meta.update({k: name for k in pending})
            pending, size = {}, 0
            mx.clear_cache()

    for f in sorted(src.glob("*.safetensors")):
        for k, v in convert_weights(mx.load(str(f))).items():
            if size + v.nbytes > limit:
                flush()
            pending[k] = v
            size += v.nbytes
    flush()
    # final names
    n = len(shards)
    wmap, total = {}, 0
    for i, t in enumerate(shards):
        final = f"model-{i+1:05d}-of-{n:05d}.safetensors"
        (out / t).rename(out / final)
        for k, tt in tensors_meta.items():
            if tt == t:
                wmap[k] = final
    for f in out.glob("model-*.safetensors"):
        total += f.stat().st_size
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(wmap.items()))}, indent=1))
    (out / MARKER).write_text(json.dumps({"format": FORMAT, "layout": "mlx", "source": src.name, "quantized": False,
                                          "norms": "zero_centred (load_merged adds +1 in fp32)",
                                          "conv1d": "(channels, kernel, 1)", "dropped": ["model.visual.*", "mtp.*", "lm_head.weight"]}, indent=1))
    write_readme(out, meta, src.name)
    return out


def _write_shard(out, name, tensors):
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(out / name), tensors, metadata={"format": "mlx"})


def verify(src, out, n_tokens=48):
    """Load both dirs with load_merged; compare every parameter bit-for-bit and the logits on a fixed prompt."""
    from mlx.utils import tree_flatten
    from . import merged_mlx as MM

    ma, _ = MM.load_merged(src)
    mb, tok = MM.load_merged(out)
    pa, pb = dict(tree_flatten(ma.parameters())), dict(tree_flatten(mb.parameters()))
    assert pa.keys() == pb.keys(), "parameter name sets differ"
    bad = [k for k in pa if pa[k].dtype != pb[k].dtype or pa[k].shape != pb[k].shape or not bool(mx.array_equal(pa[k], pb[k]).item())]
    ids = tok("The quick brown fox jumps over the lazy dog. 12 + 30 = ")["input_ids"][:n_tokens]
    x = mx.array(ids)[None]
    la, lb = ma(x).astype(mx.float32), mb(x).astype(mx.float32)
    mx.eval(la, lb)
    return {"params_compared": len(pa), "params_mismatch": bad, "logits_max_abs_diff": float(mx.abs(la - lb).max().item()),
            "logits_identical": bool(mx.array_equal(la, lb).item())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="HF-format merged checkpoint dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gb", type=float, default=2.0)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    export(a.src, a.out, a.shard_gb)
    print(f"exported -> {a.out}")
    if not a.no_verify:
        r = verify(a.src, a.out)
        print(json.dumps(r, indent=1))
        if r["params_mismatch"] or not r["logits_identical"]:
            raise SystemExit("VERIFY FAILED")


if __name__ == "__main__":
    main()
