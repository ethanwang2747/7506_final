#!/bin/bash
# Confirm-set evaluation: base, full, and the QP-trained combo adapter.
set -e
cd "$(dirname "$0")/.."
export SMOLVLM_MODEL="$PWD/models/SmolVLM2-2.2B-Instruct"
export HF_HUB_OFFLINE=1

IMG=data/raw/gqa/train_all_images
SG=data/raw/gqa/train_sceneGraphs.json
PAIRS=data/derived/spatial_pairs_confirm.jsonl
QP=data/derived/spatial_qpairs_confirm.jsonl

echo "=== base ==="
.venv/bin/python -u experiments/eval_qpairs.py --pairs "$QP" --image-dir "$IMG" \
  --tag confirm_base --out results/sft/eval_qpairs_confirm_base.json
.venv/bin/python -u experiments/reference_counterfactual.py --pairs "$PAIRS" \
  --image-dir "$IMG" --scene-graphs "$SG" --tag confirm_base \
  --out results/diagnostics/reference_counterfactual_confirm_base.json

echo "=== full ==="
.venv/bin/python -u experiments/eval_qpairs.py --pairs "$QP" --image-dir "$IMG" \
  --adapter results/sft/adapter_full --tag confirm_full \
  --out results/sft/eval_qpairs_confirm_full.json
.venv/bin/python -u experiments/reference_counterfactual.py --pairs "$PAIRS" \
  --image-dir "$IMG" --scene-graphs "$SG" --adapter results/sft/adapter_full \
  --tag confirm_full --out results/diagnostics/reference_counterfactual_confirm_full.json

echo "=== combo ==="
.venv/bin/python -u experiments/eval_relation.py --pairs "$PAIRS" --image-dir "$IMG" \
  --adapter results/sft/adapter_qp_combo --tag confirm_qp_combo \
  --out results/sft/eval_relation_confirm_qp_combo.json
.venv/bin/python -u experiments/eval_qpairs.py --pairs "$QP" --image-dir "$IMG" \
  --adapter results/sft/adapter_qp_combo --tag confirm_qp_combo \
  --out results/sft/eval_qpairs_confirm_qp_combo.json
.venv/bin/python -u experiments/reference_counterfactual.py --pairs "$PAIRS" \
  --image-dir "$IMG" --scene-graphs "$SG" --adapter results/sft/adapter_qp_combo \
  --tag confirm_qp_combo --out results/diagnostics/reference_counterfactual_confirm_qp_combo.json

echo "=== table ==="
.venv/bin/python experiments/confirm_table.py
