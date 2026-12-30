#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
export PIPE_START=$(date +%s)
g++ -std=c++17 -march=native -O3 -ffast-math -mprefer-vector-width=512 -shared -fPIC -o fv.so fv.cpp
g++ -std=c++17 -march=native -O3 -ffast-math -shared -fPIC -o pair.so pair.cpp
rm -f gsi.npy cti.npy hgi.npy opi.npy jhi.npy csi.npy lab.npy hsv.npy mxi.npy hist.npy
python -u visual.py a
python -u visual.py b
python -u visual.py c
python -u ranking.py
