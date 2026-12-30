#!/bin/bash
set -e
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=4
export OMP_NUM_THREADS=4
export NUMBA_CACHE_DIR=/tmp/numba_cache_smt
mkdir -p /output
python3 -u src/main.py --train_dir /data/train --dev_dir /data/dev --test_dir "${TEST_DIR:-/data/test}" \
  --out /output/predictions.en --add_dev 1 --beam 50 --window 1 --maxlen 1 --K 60 --nproc 4
