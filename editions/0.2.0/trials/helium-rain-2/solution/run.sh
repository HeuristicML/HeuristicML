#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
python3 "${SCRIPT_DIR}/v2_main.py" --train-dir /data/train --test-dir "${TEST_DIR}" --out-dir /output --n-est 48 --strides 2,2,2,1,1,1
