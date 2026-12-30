#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export NUMBA_NUM_THREADS=4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}" /output

g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/proposals.cpp" -o "${BUILD_DIR}/libproposals.so"
g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/features.cpp" -o "${BUILD_DIR}/libfeatures.so"

TEST_INPUT_DIR="${TEST_DIR:-/data/test}"
python3 "${SCRIPT_DIR}/src/detector.py" --test-dir "${TEST_INPUT_DIR}" --output-dir "/output" --build-dir "${BUILD_DIR}"
