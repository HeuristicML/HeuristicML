#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONHASHSEED=0
g++ -std=c++17 -Ofast -march=native -fPIC -shared -fopenmp flow.cpp match.cpp sample.cpp forest.cpp -o lib.so
python3 -u radar.py
