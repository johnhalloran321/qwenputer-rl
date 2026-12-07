#!/bin/bash
# Build the merged Qwen3.5-0.8B + CHIP-8 checkpoint using the UPSTREAM merge step
# (chipformer.q35.merge). Needs: an upstream checkout, torch + transformers + safetensors, and the base model.
# Takes about 1.5 h of single-threaded CPU on an M-series Mac.
#
# Usage: scripts/merge.sh [BASE_MODEL_DIR] [OUT_DIR]
#   defaults: $QWENPUTER_MODELS_DIR/Qwen3.5-0.8B  ->  $QWENPUTER_MODELS_DIR/Qwen3.5-0.8B-chip8
#   upstream checkout: $QWENPUTER_UPSTREAM_DIR (default third_party/qwenputer)
# Extra flags can be passed via MERGE_ARGS (see `python -m chipformer.q35.merge --help` upstream).
set -euo pipefail
MODELS="${QWENPUTER_MODELS_DIR:-models}"
UP="${QWENPUTER_UPSTREAM_DIR:-third_party/qwenputer}"
SRC="${1:-$MODELS/Qwen3.5-0.8B}"
OUT="${2:-$MODELS/Qwen3.5-0.8B-chip8}"
if [ ! -f "$UP/chipformer/__init__.py" ]; then
  echo "upstream checkout not found at $UP (git clone https://github.com/divagr18/qwenputer $UP, or set QWENPUTER_UPSTREAM_DIR)" >&2
  exit 1
fi
[ -f "$SRC/config.json" ] || { echo "base model not found at $SRC (run scripts/download.py)" >&2; exit 1; }
cd "$UP"
# absolute paths so the cd above does not matter
SRC="$(cd "$OLDPWD" && cd "$SRC" && pwd)"
mkdir -p "$(cd "$OLDPWD" && dirname "$OUT")"
OUT="$(cd "$OLDPWD" && cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
# shellcheck disable=SC2086
PYTHONPATH="$PWD" python -m chipformer.q35.merge "$SRC" --out "$OUT" ${MERGE_ARGS:-}
