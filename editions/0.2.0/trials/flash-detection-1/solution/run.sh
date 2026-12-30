#!/bin/bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
TEST_DIR="${TEST_DIR:-/data/test}"
OUT_DIR="${OUT_DIR:-/output}"
if [ -n "${FIT_SPLITS:-}" ]; then
  SPLITS="$FIT_SPLITS"
elif [ "$TEST_DIR" = "/data/dev/input" ]; then
  SPLITS="train"
else
  SPLITS="train,dev"
fi
python "$DIR/final_run.py" --splits "$SPLITS" --test_dir "$TEST_DIR" --outdir "$OUT_DIR" \
  --k 16 --mine_rounds 2 --mine_imgs 800 --maxneg 4000 \
  --s2_imgs 1500 --s2_pos 5000 --s2_neg 18000 \
  --trees 150 --depth 16 --leaf 5 --stride 2 --permap 10 --nms 0.5 --maxdet 50
