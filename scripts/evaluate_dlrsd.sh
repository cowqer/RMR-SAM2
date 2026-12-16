#!/usr/bin/env bash
# Evaluate a DLRSD-Mining checkpoint on one fold.
# Usage: bash scripts/evaluate_dlrsd.sh <checkpoint> [fold] [output]
set -euo pipefail

CHECKPOINT="${1:?checkpoint is required}"
FOLD="${2:-0}"
OUTPUT="${3:-runs/eval_dlrsd_fold${FOLD}.json}"
CONFIG="${RMR_CONFIG:-configs/dlrsd_dinov2_small_1shot.yaml}"

python -m rmr_sam2.evaluate \
  --config "${CONFIG}" \
  --checkpoint "${CHECKPOINT}" \
  --split "${FOLD}" --shot 1 \
  --output "${OUTPUT}"
