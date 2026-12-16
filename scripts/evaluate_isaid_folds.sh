#!/usr/bin/env bash
# Evaluate the three iSAID folds with one checkpoint per fold.
# Usage: bash scripts/evaluate_isaid_folds.sh <checkpoint-dir> [output-dir]
# The checkpoint directory defaults to fold0.pth, fold1.pth and fold2.pth.
# Override any individual path with RMR_CKPT_FOLD0, RMR_CKPT_FOLD1 or
# RMR_CKPT_FOLD2 (useful for the archived train_epoch_* checkpoint names).
set -euo pipefail

CHECKPOINT_DIR="${1:?checkpoint directory is required}"
OUTPUT_DIR="${2:-runs/eval_isaid_1shot}"
CONFIG="${RMR_CONFIG:-configs/isaid_dinov3_small_1shot.yaml}"

CKPT0="${RMR_CKPT_FOLD0:-${CHECKPOINT_DIR}/fold0.pth}"
CKPT1="${RMR_CKPT_FOLD1:-${CHECKPOINT_DIR}/fold1.pth}"
CKPT2="${RMR_CKPT_FOLD2:-${CHECKPOINT_DIR}/fold2.pth}"
CHECKPOINTS=("${CKPT0}" "${CKPT1}" "${CKPT2}")

for fold in 0 1 2; do
  python -m rmr_sam2.evaluate \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINTS[${fold}]}" \
    --split "${fold}" --shot 1 \
    --output "${OUTPUT_DIR}/fold${fold}.json"
done
