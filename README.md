<p align="center"><img src="assets/logo.svg" alt="qwenputer-rl: a smiling retro computer under a synthwave sun" width="900"></p>

# qwenputer-mlx: GRPO on Qwen3.5-0.8B with and without CHIP-8 circuit layers (MLX)

> **Unofficial port and experiments built on [Qwenputer](https://github.com/divagr18/qwenputer) (MIT, Divyansh Agrawal). Not affiliated with or endorsed by the Qwenputer author.**

Blog post: [johnhalloran321.github.io/qwenputer-rl](https://johnhalloran321.github.io/qwenputer-rl/) (source in `docs/`).

A small reinforcement-learning comparison, run on an Apple-silicon Mac with [MLX](https://github.com/ml-explore/mlx):

- **Arm A (`base`)**: plain Qwen3.5-0.8B, LoRA-tuned with GRPO to do multi-digit add / sub / mul.
- **Arm B (`chip8`)**: the same model merged with the CHIP-8 "compiled circuit" layers from [Qwenputer](https://github.com/divagr18/qwenputer) (MIT, Divyansh Agrawal), which can execute arithmetic exactly inside the forward pass; tuned with GRPO using a *masked* LoRA that only touches Qwen's own dimensions.

The repo contains the GRPO trainer, an MLX runtime for the merged model, the evaluation harness, the raw results, and tools to fuse/export adapters. See `NOTICE.md` for credits and licenses.

## Models on Hugging Face

| model | what it is |
|---|---|
| [`johnhalloran/qwenputer-0.8b-chip8-mlx`](https://huggingface.co/johnhalloran/qwenputer-0.8b-chip8-mlx) | Qwen3.5-0.8B merged with the CHIP-8 circuit (MLX layout, bf16), **before RL** |
| [`johnhalloran/qwenputer-0.8b-chip8-mlx-rl`](https://huggingface.co/johnhalloran/qwenputer-0.8b-chip8-mlx-rl) | the same model after **100 GRPO steps**, adapter fused in (original adapter included in `adapters/`) |

Both are bf16 and must not be quantized. They need this repo's `qwenputer_mlx.merged_mlx.load_merged`; stock `mlx_lm.load` will not run them. (Links may not resolve until the repos are made public.)

## Headline results

Copied from [`RESULTS.md`](RESULTS.md) (read its Setup and Caveats sections before quoting any number). One run per arm, single seed 0, 3-op arithmetic task (add / sub / mul, equal mix), exact match on the final integer, greedy eval with 40 problems per digit length 2..12 (440 per run). Lengths 7-12 are unseen in training.

- Before RL: chip arm 88.2% vs plain 31.6% (plain + "be exact" prompt 20.5%). After RL (100 steps): chip arm 100.0% on all lengths 2-12 (440/440), plain 67.7% (plain + exact prompt 65.9%).
- Unseen lengths 7-12: chip 81.2% -> 100%; plain 11.7% -> 60.4%; plain+exact 3.8% -> 60.4%.
- The plain arm's RL gain is mostly learned brevity: it stops writing long-hand chain of thought and answers directly (gen tokens 503 -> 94 per problem). That makes add/sub almost perfect even at 12 digits (90-97%) but multiplication stays at 15% (A) / 8% (A'). Plain overall accuracy is therefore capped around 2/3 (add+sub only).
- The chip arm's pre-RL error was almost entirely subtraction at 10+ digits (sub 64%; add and mul 100%): the model called the wrong tool / copied a wrong result. RL fixed that (sub 100%) at the cost of longer traces (+~35% tokens).
- Cost: the chip arm is ~2.25x the FLOPs per token and emits more tokens per problem. It wins on FLOPs per correct answer before RL, but **after RL it loses on FLOPs and time per problem and per correct answer to the short-answer RL-trained plain model** (209 vs 1059 GFLOPs per correct answer, all lengths), while having higher accuracy.

<p align="center"><img src="assets/results.svg" alt="Accuracy by digit length for plain Qwen and the CHIP-8 model, before and after RL" width="760"></p>

### Caveats (important)

- **This is not a clean test of the compiler alone.** The arms differ in more than the compiler: prompts (neutral vs NUDGE + tool declarations), model size (752M vs 1692M counted params), max tokens, and the chip arm sees ~5.4k BIOS tokens of context. The `base_exact` run controls only for "be exact" wording; it gives arm A no tool.
- **The compiler arm is NOT cheaper per correct answer after RL** (see Cost above).
- **The training task only covers add / sub / mul, which the circuit does exactly** (a separate zero-shot check on div / mod / gcd is in [Generalization check](#generalization-check-held-out-tools)). Chip-arm gains are not arithmetic learning: the circuit already does the arithmetic; RL taught tool selection (sub) and robust copying of the result. Plain-arm gains are brevity plus calibrated direct answering, not new multiplication skill.
- One seed, one run per arm; n=40 per length (2.5-point granularity). Plain-arm "before" accuracy is depressed by truncation at 768 tokens. Chip tokens were never sampled at temperature (greedy where the argmax is a chip token). Exactness was only checked as run on MLX (bf16 weights, fp32 gated-delta state); MLX vs CUDA exactness was not compared. Batch-1 latency set is tiny (n=18).

Full tables (per-length accuracy, FLOPs, training cost) are in [`RESULTS.md`](RESULTS.md); raw eval JSON incl. per-problem rows and train logs are in [`results/`](results/). The trained adapters and run directories are not in this repo.

## Generalization check: held-out tools

RL only ever saw add / sub / mul. I then evaluated the same four runs (greedy, seed 4321, digits 2-8, 98 div / 91 mod / 91 gcd = 280 problems each) on exact integer division, modulo and gcd, which were never trained on. Details, per-problem JSON and extra tables: [`results/heldout/`](results/heldout/README.md). Blog write-up: [johnhalloran321.github.io/qwenputer-rl](https://johnhalloran321.github.io/qwenputer-rl/).

| run | div | mod | gcd | all |
|---|---|---|---|---|
| chip8 before RL | 98/98 | 52/91 | 81/91 | 231/280 (82.5%) |
| chip8 after RL | 98/98 | 91/91 | 68/91 | 257/280 (91.8%) |
| plain before RL (no tools) | 61/98 | 61/91 | 24/91 | 146/280 (52.1%) |
| plain after RL (no tools) | 51/98 | 48/91 | 39/91 | 138/280 (49.3%) |

<p align="center"><img src="assets/heldout.png" alt="chip8 accuracy on div, mod and gcd before and after RL" width="640"></p>

- RL did not add div or gcd ability: the pre-RL chip8 model already called `div` (98/98) and `gcd` (91/91) correctly. The prompt declares all six tools.
- It fixed `mod` tool selection: 52/91 -> 91/91. Every pre-RL mod failure was a wrong-tool call, mostly `div`; the phrasing "What is the remainder when a is divided by b?" went from 7/33 to 33/33.
- It caused a gcd regression, 81/91 -> 68/91, confined to the phrasing "Compute gcd(a, b)." (27/29 -> 14/29): the tool returns the correct value, then the model writes `gcd(a, b) =` again and runs to the token cap.
- 10 identical 7-8 digit gcd problems stall (call made, no tool response, run to the 3000-token cap) in both the before and after runs.
- Plain Qwen (no tools) went 52.1% -> 49.3% on these ops. Control add/sub/mul evals in the same harness reproduce the earlier results exactly.

Caveats: single seed and one adapter; about 30 problems per phrasing, so phrasing-level numbers are small-sample; the chip8 prompt already declares all six tools, so this is not a test of learning a tool never mentioned; the stalls might resolve with a budget above 3000 tokens (untested); the plain arm uses a different prompt and has no tools.

### Accuracy by digit length (greedy, 40 problems per length)

| digits | plain before | plain after RL | chip8 before RL | **chip8 after RL** |
|---|---|---|---|---|
| 2 (seen) | 88% | 92% | 95% | 100% |
| 3 (seen) | 75% | 90% | 95% | 100% |
| 4 (seen) | 55% | 70% | 95% | 100% |
| 5 (seen) | 38% | 68% | 98% | 100% |
| 6 (seen) | 22% | 62% | 100% | 100% |
| 7 (unseen) | 8% | 65% | 90% | 100% |
| 8 (unseen) | 12% | 55% | 95% | 100% |
| 9 (unseen) | 20% | 60% | 92% | 100% |
| 10 (unseen) | 10% | 62% | 75% | 100% |
| 11 (unseen) | 10% | 60% | 68% | 100% |
| 12 (unseen) | 10% | 60% | 68% | 100% |
| **all 440** | 31.6% | 67.7% | 88.2% | **100% (440/440)** |
| unseen 7-12 | 11.7% | 60.4% | 81.2% | 100% |

### Speed and FLOPs (batch-20 greedy, all lengths)
FLOPs = 2 x params x generated tokens (752M params plain, 1692M chip8; every chip token costs a full forward).

| run | tokens/problem | sec/problem | sec per correct | GFLOPs per correct | accuracy |
|---|---|---|---|---|---|
| plain before | 503 | 1.21 | 3.85 | 2394 | 31.6% |
| plain after RL | 94 | 0.44 | 0.65 | 209 | 67.7% |
| chip8 before | 225 | 1.32 | 1.49 | 864 | 88.2% |
| chip8 after RL | 313 | 1.73 | 1.73 | 1059 | 100% |

Batch-1 latency: chip8 after RL 47 tok/s and 7.68 s per correct answer; plain after RL 77 tok/s and 2.14 s.

## Training details
- **Algorithm:** GRPO written from scratch in MLX (no TRL): 8 prompts x 8 samples per step, group-normalised advantages, token-level policy gradient, no KL, one on-policy update per step, zero-variance groups skipped. 100 steps = 800 distinct problems = 6,400 rollouts, seed 0.
- **Data:** synthetic, generated on the fly: `Compute {a} {op} {b}.` with op uniform over add/sub/mul, both operands with the same digit count, digit length uniform over 2-6 (sub ordered so the answer is non-negative). Reward = 1 if the final integer equals the true answer, else 0. Eval set is separate: seeded, 40 problems per length 2-12 (about 13 per op per length).
- **LoRA:** rank 16, scale 4, AdamW lr 1e-5, grad-clip 1.0, temperature 1.0. Chip arm: 11.8M trainable params on Qwen's 24 layers only (chip layers frozen). Plain arm: 10.8M params on all linear layers.
- **Masked LoRA:** plain LoRA destroys the circuit (grads reached about 6e8 via the huge final-norm gains), so the chip arm's LoRA is restricted to Qwen's own dims (`< 1024`). The mask truncates by size, so only the first 1024 output rows of some matrices (e.g. `in_proj_qkv`, `gate_proj`/`up_proj`) were updated.
- **Policy vs environment:** circuit trace tokens are masked from the loss; where the argmax is a chip token it is taken greedily in rollouts.
- **Cost on an M2 Mac:** chip arm 49.6 s/step (about 83 min), peak 11.1 GB rollouts / 9.6 GB training; plain arm 7.7 s/step, peaks 5.0 / 10.4 GB. (The machine reports 32 GB.)
- **Memory tricks:** per-layer gradient checkpointing, BIOS + static-prompt caching (rebuilt after each optimizer step), a chunked differentiable Gated-DeltaNet replacing mlx_lm's per-token loop (matches the ops path to about 1e-5 per layer).

## Model merging
Upstream merge step (`python -m chipformer.q35.merge`, about 1h25 on one CPU thread): 13 compiled CHIP-8 layers placed **before** Qwen's 24 layers, hidden size widened 1024 -> 1664, 8,708 chip tokens added (vocab 257,088, offset 248320), Qwen muted on chip tokens, MTP head dropped; about 1.7B params, 3.4 GB bf16. Every prompt starts with a 5,392-token BIOS boot record as chip tokens (prefilled once and cached). This layout differs from the 0.8B figures in upstream `docs/q35.md` (hidden 2048, 24 + 15 layers); I built from the upstream `main` I downloaded and did not investigate why.

## Coding changes (what this repo adds)
- `merged_mlx.py`: MLX runtime for the merged checkpoint. `MergedRMSNorm` keeps fp32 gains but casts back to bf16 (mx.fast.rms_norm with an fp32 weight silently promotes the residual stream to fp32); `MergedGatedDeltaNet` uses an HF-style L2 norm and fp32 gate/beta/state with the Metal kernel; BIOS/static-prompt caches; masked LoRA; loaders for HF and MLX layouts.
- `grpo.py`, `arms.py`, `tasks.py`: the GRPO trainer, the plain/chip8 arm abstraction, task generator and reward.
- `gdn_chunked.py`: differentiable chunked linear-attention recurrence.
- `eval.py`, `latency.py`: accuracy by digit length, tokens, sec per correct answer, analytic FLOPs.
- `fuse.py`, `export_mlx.py`: fuse the adapter (`W' = W + scale*(A@B).T`, fp32, one bf16 rounding), unfuse, and MLX export (bit-identical re-layout).
- Verification against Hugging Face transformers (bf16, MPS): chip layers match to max diff 4e-4 on values up to 1e12; teacher-forced argmax agreement 99.49% over 6,908 positions with all 3,853 chip-token positions matching; free-running 3-6 digit tool-call problems MLX 32/40 vs HF 34/40 (misses were Qwen choosing the wrong tool, not the circuit). Fused vs unmerged adapter: 100% argmax agreement (chip8, 21 sequences) and the fused chip8 model reproduced 40/40 at lengths 2, 7 and 12.
- Workaround for an mlx 0.31.2 bug: `x.at[:4,:4].add(...)` gives wrong results for 2-D slices.

## Install

Requires Python >= 3.11 and Apple silicon (MLX). The development runs used a 16 GB-class budget (peaks 5-11 GB).

```bash
git clone https://github.com/johnhalloran321/qwenputer-rl && cd qwenputer-rl
pip install -e ".[test]"            # mlx, mlx-lm, numpy, huggingface_hub
pytest                              # fast unit tests, no weights needed
```

Versions used for the results: mlx 0.31.2, mlx-lm 0.31.3 (other versions not tested).

### Models and the upstream dependency

Everything is located through environment variables or CLI flags; nothing is hardcoded.

| what | env var | CLI flag | default |
|---|---|---|---|
| directory with `Qwen3.5-0.8B/` and `Qwen3.5-0.8B-chip8/` | `QWENPUTER_MODELS_DIR` | `--model-dir` | `./models` |
| checkout of the upstream Qwenputer repo | `QWENPUTER_UPSTREAM_DIR` | `--upstream-dir` | `./third_party/qwenputer` |
| explicit checkpoint dir for one run | | `--model` | `<model-dir>/<arm checkpoint>` |

```bash
python scripts/download.py                                   # -> models/Qwen3.5-0.8B (Qwen/Qwen3.5-0.8B, Apache-2.0)
git clone https://github.com/divagr18/qwenputer third_party/qwenputer   # upstream, MIT
```

The `chip8` arm **requires** the upstream checkout: `qwenputer_mlx.merged_mlx` imports its `chipformer` package for the BIOS boot tokens and the NUDGE prompt/tool declarations, and fails with an explicit error if it is not found. I did not pin an upstream commit; the development runs used a source snapshot of the upstream repo (`main` as of the time of download), so for reproducibility pin the commit you test with (`git -C third_party/qwenputer checkout <COMMIT>`).

## Build the merged checkpoint

Either merge yourself with the upstream merge step (about 1.5 h of single-threaded CPU on an M-series Mac; needs `pip install -e ".[merge]"` for torch/transformers):

```bash
scripts/merge.sh                       # models/Qwen3.5-0.8B -> models/Qwen3.5-0.8B-chip8
```

`scripts/merge.sh` wraps `python -m chipformer.q35.merge <base> --out <out>` from the upstream checkout (extra upstream flags via `MERGE_ARGS`). I did not re-run the merge while preparing this repo; the checkpoint used for the results was produced by that upstream step (flags not recorded in this repo).

Or download a prebuilt one once published: `johnhalloran/qwenputer-0.8b-chip8-mlx` (private until released):

```bash
hf download johnhalloran/qwenputer-0.8b-chip8-mlx --local-dir models/Qwen3.5-0.8B-chip8
```

The merged model used here has hidden size 1664, 13 chip layers and 24 Qwen layers (1692M counted params); the checkpoint directory is a few GB (about 3.4 GB on disk in development, bf16).

## Run the two arms

```bash
export QWENPUTER_MODELS_DIR=models QWENPUTER_UPSTREAM_DIR=third_party/qwenputer

# arm A: plain Qwen3.5-0.8B
python -m qwenputer_mlx.run_arm --arm base  --steps 100 --group-size 8 --prompts-per-step 8 \
    --micro-batch 8 --max-new-tokens 256 --eval-max-tokens 768 --eval-n 40 --out runs/base

# arm B: merged CHIP-8 model (masked LoRA)
python -m qwenputer_mlx.run_arm --arm chip8 --steps 100 --group-size 8 --prompts-per-step 8 \
    --micro-batch 2 --rollout-chunk 32 --max-new-tokens 640 --eval-max-tokens 3000 --eval-n 40 --out runs/chip8
```

`scripts/run_all.sh` runs the exact sequence used for the results (base, chip8, base_exact), one heavy MLX job at a time and resumable. Each run writes `train_log.jsonl`, `eval_before.json`, `eval_after.json` and `adapters/` to `--out`. Run `python -m qwenputer_mlx.make_results` to rebuild the tables from `runs/`.

## Evaluate

```bash
python -m qwenputer_mlx.eval --arm base  --lengths 2 3 4 5 6 7 8 9 10 11 12 --n 20 --adapter runs/base/adapters --out res.json
python -m qwenputer_mlx.eval --arm chip8 --n 20 --adapter runs/chip8/adapters --max-tokens 3000 --out res_chip.json
python -m qwenputer_mlx.latency chip8 runs/chip8/adapters latency.json     # batch-1 latency set
```

Greedy decoding; omit `--adapter` for the pre-RL numbers. Problems are deterministic (fixed seed), the same for every run.

Quick smoke test (used while preparing this repo; seconds on an M-series Mac): `python -m qwenputer_mlx.eval --arm base --lengths 3 --n 2 --max-tokens 48`, and the same with `--arm chip8 --max-tokens 600`.

## Fuse / unfuse / export

Written as separate modules; see their `--help` for the authoritative options.

```bash
# fuse a trained LoRA adapter into a bf16 HF-format checkpoint (writes adapters/ + fuse_manifest.json alongside)
python -m qwenputer_mlx.fuse --model BASE_DIR --adapter runs/chip8/adapters --out OUT_DIR [--arm chip8|base] [--no-hash]

# approximate inverse (bf16 rounding makes this lossy; pass --base to verify and copy the true base weights)
python -m qwenputer_mlx.fuse unfuse --fused OUT_DIR --out RECOVERED_DIR [--adapter DIR] [--base BASE_DIR]

# convert a merged HF-format checkpoint to an MLX-ready directory (no quantization, values unchanged)
python -m qwenputer_mlx.export_mlx --src HF_DIR --out OUT_DIR [--shard-gb 2.0] [--no-verify]
```

Per those modules' docstrings: a fused model is not bit-equivalent to base + unmerged adapter (deltas below half a bf16 ulp are partly rounded away), so for exact behaviour keep the adapter and load it unmerged; the lossless way back is to keep the original base checkpoint plus `adapters/`. I only exercised `--help` on these CLIs while writing this README; see `tests/test_fuse_export.py` for what is tested.

## Known limitations

- **Do not quantize the merged model.** The circuit depends on exact bf16 arithmetic (and fp32 gated-delta state). Quantization is not supported and would be expected to break it.
- **Masked LoRA is required for the chip arm.** Plain LoRA on the merged model destroys the circuit (reported in `RESULTS.md`); `--arm chip8` uses a masked LoRA restricted to Qwen-owned dims (< 1024) in the Qwen layers.
- **Stock `mlx_lm.load` will not run the merged model correctly.** Use `qwenputer_mlx.merged_mlx.load_merged` (chip layers, layer-type layout and fp32 GDN numerics are handled there).
- The chip arm needs the upstream `chipformer` package at runtime (see above).
- Adapters are applied unmerged at inference, which depresses batch-1 tokens/s in the "after" runs.
- MLX only (Apple silicon). Results are single-seed; see Caveats.
- The tests in `tests/test_model_smoke.py` need the real weights and are skipped when they are absent (`pytest -m model` to select them).

## Layout

```
qwenputer_mlx/   tasks, grpo, eval, arms, gdn_chunked, merged_mlx, run_arm, make_results, latency, paths, fuse, export_mlx
tests/           fast unit tests + weight-dependent smoke tests (auto-skipped without weights)
results/         eval JSON (per-problem rows), train logs, tables, a post-RL chip trace; results/heldout/ = div/mod/gcd check
scripts/         run_all.sh, merge.sh, download.py, make_art.py (regenerates assets/)
assets/          logo, results chart, held-out chart (SVG + PNG)
docs/            GitHub Pages blog (see docs/README.md)
RESULTS.md       full results and caveats
```

## License

Apache-2.0 for this repo's code (`LICENSE`). Author: John T. Halloran (johnhalloran321@gmail.com). See `NOTICE.md` for upstream Qwenputer (MIT) and Qwen3.5 (Apache-2.0) terms.
