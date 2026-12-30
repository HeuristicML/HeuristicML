#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
for f in feat prop fast post; do bash build.sh $f; done
python -u detector.py
