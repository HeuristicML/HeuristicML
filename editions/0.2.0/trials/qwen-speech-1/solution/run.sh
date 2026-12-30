#!/bin/bash
set -e
cd "$(dirname "$0")/src"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python pipeline.py
