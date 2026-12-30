#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
export FAST_DSP_SO="${SCRIPT_DIR}/_libfast_dsp.so"
trap 'rm -f "${FAST_DSP_SO}"' EXIT

gcc -O3 -march=native -shared -fPIC "${SCRIPT_DIR}/src/fast_dsp.c" -o "${FAST_DSP_SO}" -lm

python3 "${SCRIPT_DIR}/src/pipeline.py" --test-dir "${TEST_DIR}" --out-dir /output --workers 4
