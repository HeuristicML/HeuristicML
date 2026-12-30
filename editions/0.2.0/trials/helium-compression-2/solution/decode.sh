#!/usr/bin/env bash
set -euo pipefail
BIN="./.comp_dec_$$"
trap 'rm -f "$BIN"' EXIT
g++ -O3 -std=c++20 -fno-fast-math src/compressor.cpp -o "$BIN"
"$BIN" d "$1" "$2"
