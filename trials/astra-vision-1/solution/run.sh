#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
bash build.sh
python -u run.py
