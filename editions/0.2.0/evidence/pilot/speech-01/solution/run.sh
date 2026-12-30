#!/bin/bash
set -euo pipefail
cd /work
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE
export TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output
SECONDS=0
# First model: 41 ms analysis window, 9 ms step.
# Fit and evaluate the two resolutions sequentially to bound memory.
CXXFLAGS=(-std=c++17 -fopenmp -Ofast -march=native -funroll-loops)
g++ "${CXXFLAGS[@]}" -DWIN=328 -DHOP=72 solve.cpp -lfftw3f -lm -o run41
./run41 view1
# Second model: 35 ms window, 8 ms step. Retain the first view alone
# if the second run cannot be completed in the time available.
view=view1
if (( SECONDS < 2050 )); then
  g++ "${CXXFLAGS[@]}" -DWIN=280 -DHOP=64 solve.cpp -lfftw3f -lm -o run35
  if timeout $((3240-SECONDS)) ./run35 view2; then view=view2; fi
fi
# Complex spectrogram regression and waveform synthesis.
g++ -std=c++17 -fopenmp -O3 -march=native -DWIN=432 -DHOP=96 post.cpp -lfftw3f -lm -o synthesis
./synthesis view1 "$view"
