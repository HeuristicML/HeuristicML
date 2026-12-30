#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_INPUT_DIR="${TEST_DIR:-/data/test}"
OUT_DIR="${OUT_DIR:-/output}"

REAL_TEST="$(realpath -m "${TEST_INPUT_DIR}")"
if [[ -n "${TRAIN_SPLITS:-}" ]]; then
    SPLITS="${TRAIN_SPLITS}"
elif [[ "${REAL_TEST}" == /data/dev* ]]; then
    SPLITS="train"
else
    SPLITS="train,dev"
fi

BUILD_DIR="${SCRIPT_DIR}/._runtime_build_$$"
mkdir -p "${BUILD_DIR}"
trap 'rm -rf "${BUILD_DIR}"' EXIT

g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/fast_proposals.cpp" -o "${BUILD_DIR}/fast_proposals.so"
g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/fast_hog_roi.cpp" -o "${BUILD_DIR}/fast_hog_roi.so"
g++ -O3 -march=native -fopenmp -shared -fPIC "${SCRIPT_DIR}/src/fast_fv.cpp" -o "${BUILD_DIR}/fast_fv.so"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMBA_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

python3 "${SCRIPT_DIR}/src/detector.py" \
    --data-root /data \
    --train-splits "${SPLITS}" \
    --test-dir "${TEST_INPUT_DIR}" \
    --out-dir "${OUT_DIR}" \
    --lib-dir "${BUILD_DIR}" \
    --workers 4
