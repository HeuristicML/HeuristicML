#!/bin/bash
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 main.py
