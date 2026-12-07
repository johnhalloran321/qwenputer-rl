#!/bin/bash
# Sequential experiment chain (one heavy MLX job at a time), as used for RESULTS.md:
#   base -> chip8 -> base_exact.   Finished arms (runs/<arm>/eval_after.json) are skipped, so it is resumable.
# Usage (from the repo root):
#   QWENPUTER_MODELS_DIR=models QWENPUTER_UPSTREAM_DIR=third_party/qwenputer caffeinate -i scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p runs
COMMON="--steps 100 --group-size 8 --prompts-per-step 8 --lr 1e-5 --rank 16 --lora-scale 4 --temp 1.0 --seed 0 --eval-n 40 --eval-batch 20 --save-every 10"
RUN="python -m qwenputer_mlx.run_arm"
[ -f runs/base/eval_after.json ] || $RUN --arm base $COMMON --micro-batch 8 --max-new-tokens 256 --eval-max-tokens 768 --out runs/base >> runs/base.log 2>&1
[ -f runs/chip8/eval_after.json ] || $RUN --arm chip8 $COMMON --micro-batch 2 --rollout-chunk 32 --max-new-tokens 640 --eval-max-tokens 3000 --out runs/chip8 >> runs/chip8.log 2>&1
[ -f runs/base_exact/eval_after.json ] || $RUN --arm base $COMMON --system exact --micro-batch 8 --max-new-tokens 256 --eval-max-tokens 768 --out runs/base_exact >> runs/base_exact.log 2>&1
echo ALLDONE >> runs/chain.log
