#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/cvcore.cpp" -o "${SCRIPT_DIR}/src/libcvcore.so"
python3 "${SCRIPT_DIR}/src/pipeline.py" --mode final --out /output --threads 4
