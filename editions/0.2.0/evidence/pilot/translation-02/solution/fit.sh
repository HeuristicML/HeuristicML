#!/bin/bash
# Data preparation, alignments, unsupervised classes, context and permutation models.
set -eu
export OMP_NUM_THREADS=4
python3 prep.py "${TEST_DIR:-/data/test}"
cc='g++ -Ofast -march=native -std=c++17 -fopenmp'
$cc classes.cpp -o classer
./classer &
pid=$!
$cc align.cpp -o aligner
./aligner
wait "$pid"
$cc reorder.cpp -o reorder
./reorder 1560000 32
$cc ctx.cpp -o context
./context 36 1950000
