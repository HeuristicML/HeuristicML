#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
: "${TEST_DIR:=/data/test}"
export TEST_DIR
mkdir -p /output
rm -f /output/*
python3 /work/detector.py
