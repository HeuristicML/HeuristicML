#!/bin/bash
set -eu
export OMP_NUM_THREADS=4
mkdir -p /output
bash fit.sh
g++ -Ofast -march=native -std=c++17 -fopenmp support.cpp -o supp
./supp 18000 24
g++ -Ofast -march=native -std=c++17 -fopenmp mt.cpp -o mt
./mt "$SECONDS"
