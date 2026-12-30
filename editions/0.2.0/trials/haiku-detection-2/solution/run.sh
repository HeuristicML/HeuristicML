#!/bin/bash
# Multi-aspect HOG-template detector with closed-form discriminants and a global image-level
# context rescoring. Everything is fitted at run time from the labelled splits.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
export MALLOC_MMAP_THRESHOLD_=33554432
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
TEST_DIR="${TEST_DIR:-/data/test}"
if [ -z "${TRAIN_SPLITS:-}" ]; then
  # Final run (default test dir): fit on both labelled splits. Validation with a custom test dir: train split only.
  if [ "$TEST_DIR" = "/data/test" ]; then TRAIN_SPLITS="train,dev"; else TRAIN_SPLITS="train"; fi
fi
mkdir -p /output
python3 "$HERE/src/vocdet.py" --train_splits "$TRAIN_SPLITS" --test_dir "$TEST_DIR" --out /output ${EXTRA_ARGS:-}
