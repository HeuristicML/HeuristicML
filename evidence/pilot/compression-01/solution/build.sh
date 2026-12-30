#!/bin/bash
set -eu
if g++ -march=native -dM -E -x c++ /dev/null | grep -q '__AVX512F__'; then
    cpu='-march=x86-64-v4 -mtune=icelake-server -mprefer-vector-width=512'
else
    cpu='-march=x86-64-v3 -mtune=haswell -mprefer-vector-width=256'
fi
g++ -std=c++20 -pthread -O3 -ffast-math -funroll-loops $cpu main.cpp -o codec
