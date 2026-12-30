#!/bin/bash
set -e
g++ -std=c++17 -O3 -pthread -fopenmp-simd -march=x86-64-v3 -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall "$@" main.cpp -o codec
