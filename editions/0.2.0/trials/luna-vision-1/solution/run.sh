#!/bin/bash
set -euo pipefail
cd /work
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
python3 run.py
