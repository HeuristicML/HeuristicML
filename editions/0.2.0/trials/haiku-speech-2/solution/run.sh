#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python3 main.py
