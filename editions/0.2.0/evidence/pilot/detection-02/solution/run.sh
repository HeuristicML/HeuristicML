#!/bin/bash
set -euo pipefail
export BEGIN_TIME=$(date +%s)
export TEST_DIR=${TEST_DIR:-/data/test}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=3
CXX='g++ -shared -fPIC -O3 -ffast-math -march=native -std=c++17'
$CXX edge.cpp -o edgelib.so &
p1=$!
$CXX proposal.cpp -o proposal.so &
p2=$!
$CXX forest.cpp -o trees.so &
p3=$!
$CXX desc.cpp -o descr.so
wait $p1
wait $p2
wait $p3
$CXX aggregate.cpp -o poollib.so &
p1=$!
$CXX hog.cpp -o shape.so
wait $p1
mkdir -p /output
python main.py
