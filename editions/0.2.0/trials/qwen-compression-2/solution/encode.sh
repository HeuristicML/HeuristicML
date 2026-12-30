#!/bin/bash
# Lossless PPM compressor - encoder. Pure empirical-count statistics; no NN, no gradient descent.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$D/ppm_bin"
if [ ! -x "$BIN" ] || [ "$D/src/ppm.cpp" -nt "$BIN" ]; then
  g++ -O3 -march=native -std=c++17 -o "$BIN" "$D/src/ppm.cpp" 2>/dev/null || \
  g++ -O3 -std=c++17 -o "$BIN" "$D/src/ppm.cpp"
fi
exec "$BIN" e "$1" "$2" -K 6 -u 1 -s 1 -p 64 -r 64 -e 1 -x 1 -m 99999 -W 1 -wp1 99 -w1 6 -I 0
