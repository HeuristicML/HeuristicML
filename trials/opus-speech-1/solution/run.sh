#!/bin/bash
set -e
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
python main.py
