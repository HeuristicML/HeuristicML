#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TEST_DIR="${TEST_DIR:-/data/test}"
FIT_DIRS="${FIT_DIRS:-/data/train /data/dev}"
OUT_DIR="${OUT_DIR:-/output}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 src/main.py --fit_dirs ${FIT_DIRS} --test_dir "${TEST_DIR}" --out "${OUT_DIR}" --tmp "${OUT_DIR}/_work" --workers 4
rm -rf "${OUT_DIR}/_work"
