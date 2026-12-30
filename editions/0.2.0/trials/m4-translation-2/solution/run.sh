#!/bin/bash
set -e
cd "$(dirname "$0")"
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/numba_cache}
export OMP_NUM_THREADS=4
export NUMBA_NUM_THREADS=4
TEST_DIR=${TEST_DIR:-/data/test}
python3 smt.py \
  --train_src /data/train/source.de --train_tgt /data/train/reference.en \
  --extra_src /data/dev/source.de --extra_tgt /data/dev/reference.en \
  --test_src "$TEST_DIR/source.de" --out /output/predictions.en \
  --order 5 --max_len 6 --min_count 2 --max_entries 12 --hmm_iter 5 \
  --beam 150 --max_dist 7 --thresh 25 \
  --weights "0.5448,0.8599,0.1148,0.1302,0.0649,-0.2276,2.5107,-0.1959,-3.3051,-13.0276,-0.0175"
