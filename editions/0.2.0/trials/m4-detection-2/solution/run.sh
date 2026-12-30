#!/bin/bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC="$(cd "$(dirname "$0")" && pwd)"
python3 "$SRC/src/main.py" --train ${TRAIN_DIRS:-/data/train /data/dev} --test "${TEST_DIR:-/data/test}" --out /output --workers ${WORKERS:-4} $EXTRA
