#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TEST_DIR="${TEST_DIR:-/data/test}"
export USE_DEV="${USE_DEV:-1}"
mkdir -p /output
TMP_K="$(mktemp -d /output/_tmpk_XXXXXX)"
trap 'rm -rf "${TMP_K}"' EXIT

export PYTHONPATH="${SCRIPT_DIR}/src"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
python3 "${SCRIPT_DIR}/src/stage1_global.py" "${TMP_K}"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
python3 "${SCRIPT_DIR}/src/stage1_v1.py" "${TMP_K}"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
python3 "${SCRIPT_DIR}/src/stage1_v2.py" "${TMP_K}"

OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python3 "${SCRIPT_DIR}/src/stage2_model.py" "${TMP_K}"
