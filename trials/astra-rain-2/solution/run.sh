#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=333
for module in blocks fastlocal libforest; do
    g++ -std=c++17 -O3 -ffast-math -fopenmp-simd -march=native -fPIC -shared -o "$module.so" "$module.cpp"
done
python3 -u forecast.py
