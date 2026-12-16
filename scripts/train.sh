#!/usr/bin/env bash
# Thin wrapper around the Python training entry point.
# Usage: bash scripts/train.sh <config> [extra train.py arguments...]
set -euo pipefail

CONFIG="${1:-configs/isaid_dinov3_small_1shot.yaml}"
shift || true
python -m rmr_sam2.train --config "${CONFIG}" "$@"
