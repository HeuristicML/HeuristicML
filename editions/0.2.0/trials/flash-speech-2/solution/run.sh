#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
TEST_DIR="${TEST_DIR:-/data/test}"
OUT_DIR="${OUT_DIR:-/output}"
export TEST_DIR OUT_DIR
mkdir -p "$OUT_DIR"
python3 "$(dirname "$0")/solution/train_and_run.py"
