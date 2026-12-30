#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
export OMP_STACKSIZE=24M
mkdir -p /output
g++ main.cpp -o mix -std=c++17 -O3 -ffast-math -march=native -mprefer-vector-width=512 -fopenmp -lfftw3f
./mix
