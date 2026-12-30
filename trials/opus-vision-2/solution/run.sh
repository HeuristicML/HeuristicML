#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p /output
export BUILD_DIR=${BUILD_DIR:-/output/.build}
mkdir -p "$BUILD_DIR"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python main.py
rm -rf /output/.build
