#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
export CACHE="$(mktemp -d ./gallery_XXXXXXXX)"
trap 'rm -rf -- "$CACHE"' EXIT
bash compile.sh
python -u pipeline.py
