#!/bin/bash
set -e
export SEP_T0="$(date +%s)"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TEST_DIR="${TEST_DIR:-/data/test}"
if [ -z "$SEP_CACHE" ]; then export SEP_CACHE="$(mktemp -d 2>/dev/null || echo "$PWD/_cache")"; fi
mkdir -p /output
python3 main.py "$@"
