#!/bin/bash
# Qwen2-VL-2B on the same-image question pairs, real and blank.
set -e
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
.venv/bin/python -u experiments/qwen_qp_blank.py \
  --model models/Qwen2-VL-2B-Instruct \
  --out results/other_vlm/qwen2vl_2b_qp.json
