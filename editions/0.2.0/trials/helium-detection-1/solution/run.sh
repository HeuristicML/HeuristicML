#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$(nproc)}"
mkdir -p "$ROOT/build"
g++ -O3 -march=native -fopenmp -shared -fPIC "$ROOT/src/cpp/proposals.cpp" -o "$ROOT/build/libproposals.so"
g++ -O3 -march=native -fopenmp -shared -fPIC "$ROOT/src/cpp/features.cpp" -o "$ROOT/build/libfeatures.so"
OUT_DIR="/output"
mkdir -p "$OUT_DIR"
python3 "$ROOT/src/baseline.py" --mode final --test-dir "${TEST_DIR:-/data/test}" --out-dir "$OUT_DIR"
