#!/bin/bash
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONWARNINGS=ignore
mkdir -p /output
python3 run_main.py
