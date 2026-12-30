#!/bin/bash
# Compile the C++ kernels, fit every model from the mounted labelled data and write detections to /output.
set -e
export START_TIME=$(date +%s)
export TEST_DIR=${TEST_DIR:-/data/test} OUT_DIR=${OUT_DIR:-/output} DATA_DIR=${DATA_DIR:-/data}
SRC="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR"
BUILD="$SRC/build_tmp"
if ! mkdir -p "$BUILD" 2>/dev/null; then BUILD="$OUT_DIR/.build_tmp"; mkdir -p "$BUILD"; fi
trap 'rm -rf "$BUILD"' EXIT
cp "$SRC"/*.py "$SRC"/*.cpp "$BUILD"/
cd "$BUILD"
FL="-O3 -march=native -mprefer-vector-width=512 -ffast-math -shared -fPIC"
g++ $FL -o libss.so ss.cpp & p1=$!
g++ $FL -o libfeats.so feats.cpp & p2=$!
g++ $FL -o libpost.so post.cpp & p3=$!
wait $p1; wait $p2; wait $p3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -u main.py
