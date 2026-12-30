#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=7
mkdir -p cache /output
g++ -O3 -ffast-math -march=native -shared -fPIC -std=c++17 vision.cpp -o vlib.so
python -u driver.py
