#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${TEST_DIR:=/data/test}"
OUT_DIR=/output
MODEL=/work/voc_dense_model.pkl
PYTHONHASHSEED=0
export PYTHONHASHSEED
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/comp3_det_test_*.txt

if [[ "$TEST_DIR" == "/data/dev/input" || "$TEST_DIR" == "/data/dev" ]]; then
  TRAIN_DIRS="/data/train"
else
  TRAIN_DIRS="/data/train,/data/dev"
fi

python dense_voc.py \
  --fit \
  --train_dirs "$TRAIN_DIRS" \
  --model_path "$MODEL" \
  --anchor_k 8 \
  --stride_frac 0.25 \
  --trees 120 \
  --pos_per_gt 2 \
  --bg_per_image 20

python dense_voc.py \
  --predict \
  --test_dir "$TEST_DIR" \
  --out_dir "$OUT_DIR" \
  --model_path "$MODEL" \
  --jobs 4 \
  --refine_top 0
