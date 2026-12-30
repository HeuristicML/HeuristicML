#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export LC_ALL=C.UTF-8

TEST_DIR="${TEST_DIR:-/data/test}"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${WORK_DIR}/build_bin"

mkdir -p "${BUILD_DIR}" /output

g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra \
    "${WORK_DIR}/src/main.cpp" -o "${BUILD_DIR}/smt_engine"

# 1. Fit initial models on /data/train (160,239 pairs)
# 2. Calibrate 23 log-linear feature weights via Exact Och (2003) MERT on /data/dev
# 3. Fold /data/dev bitext into final tables & LMs (--fold-tune 1) with frozen calibrated weights for test inference
"${BUILD_DIR}/smt_engine" \
    --train-src /data/train/source.de \
    --train-tgt /data/train/reference.en \
    --tune-src /data/dev/source.de \
    --tune-tgt /data/dev/reference.en \
    --fold-tune 1 \
    --mbr 0 \
    --test-src "${TEST_DIR}/source.de" \
    --out /output/predictions.en \
    --threads 4 \
    --mert-rounds 5 \
    --tune-beam 26 \
    --tune-nbest 95 \
    --test-beam 52 \
    --test-nbest 1
