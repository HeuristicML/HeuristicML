#!/bin/bash
# Lossless PPM compressor - decoder. All parameters are read from the archive header.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$D/ppm_bin"
if [ ! -x "$BIN" ] || [ "$D/src/ppm.cpp" -nt "$BIN" ]; then
  g++ -O3 -march=native -std=c++17 -o "$BIN" "$D/src/ppm.cpp" 2>/dev/null || \
  g++ -O3 -std=c++17 -o "$BIN" "$D/src/ppm.cpp"
fi
exec "$BIN" d "$1" "$2"
