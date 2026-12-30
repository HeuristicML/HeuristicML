#!/bin/bash
# Libri2Mix 8k single-channel separation: harmonic-comb + local Gaussian model separator
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
python src/separate.py "${TEST_DIR:-/data/test}/input" "${OUT_DIR:-/output}"
