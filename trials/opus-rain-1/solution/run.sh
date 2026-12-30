#!/bin/bash
set -e
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
python3 main.py
