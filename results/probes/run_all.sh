#!/bin/bash
# Sequential, one model at a time. Run from gh/ with models in ../models and upstream in ../src/qwenputer-main.
cd "$(dirname "$0")/../.."
export QWENPUTER_UPSTREAM_DIR=${QWENPUTER_UPSTREAM_DIR:-../src/qwenputer-main} QWENPUTER_MODELS_DIR=${QWENPUTER_MODELS_DIR:-../models} PYTHONPATH=.
O=results/probes
CH=../models/Qwen3.5-0.8B-chip8-mlx
run() { # name arm extra...
  n=$1; shift
  [ -f $O/$n.done ] || { python -m qwenputer_mlx.probes "$@" --out $O/$n.json > $O/$n.log 2>&1 && touch $O/$n.done; }
}
run chip8_before --arm chip8 --model $CH
run chip8_after  --arm chip8 --model $CH --adapter ../rl/runs/chip8/adapters
run base_before  --arm base
run base_after   --arm base --adapter ../rl/runs/base/adapters
run chip8_before_calc --arm chip8 --model $CH --calc
run chip8_after_calc  --arm chip8 --model $CH --calc --adapter ../rl/runs/chip8/adapters
echo ALLDONE > $O/ALLDONE
