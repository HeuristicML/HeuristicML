#!/usr/bin/env bash
set -e
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
cd "$(dirname "$0")"
python src/main.py
