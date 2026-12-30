#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TEST_DIR="${TEST_DIR:-/data/test}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

python3 "$SCRIPT_DIR/src/main.py" --train-dir /data/train --dev-dir /data/dev --test-dir "$TEST_DIR" --output-dir /output
