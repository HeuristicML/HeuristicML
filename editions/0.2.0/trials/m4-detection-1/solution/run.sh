#!/bin/bash
# PASCAL VOC 2007 detection: deformable-free HOG template mixture trained by EM-style
# hard-negative mining with direct least-squares solves.
# TRAIN_DIRS: space separated training roots (each with input/ and Annotations/).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
read -r -a TD <<< "${TRAIN_DIRS:-/data/train /data/dev}"
python src/run.py --train "${TD[@]}" --test "${TEST_DIR:-/data/test}" --out /output
