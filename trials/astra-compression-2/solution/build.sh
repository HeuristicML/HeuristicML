set -eu
g++ -std=c++20 -pthread -Ofast -fno-reciprocal-math -fno-finite-math-only -fno-allow-store-data-races -mno-recip -march=x86-64-v4 -mprefer-vector-width=512 -funroll-loops -fno-strict-aliasing "$@" model.cc -o pack
