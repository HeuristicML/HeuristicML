#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output
mkdir -p "${SCRIPT_DIR}/build"

export OMP_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE

g++ -O3 -march=native -fopenmp -std=c++17 \
    "${SCRIPT_DIR}/src/smt_main.cpp" \
    -o "${SCRIPT_DIR}/build/smt_engine"

"${SCRIPT_DIR}/build/smt_engine" \
    --test-de "${TEST_DIR}/source.de" \
    --out "/output/predictions.en" \
    --threads 4 \
    --mert-rounds 4 \
    --refit-with-dev \
    --mbr
