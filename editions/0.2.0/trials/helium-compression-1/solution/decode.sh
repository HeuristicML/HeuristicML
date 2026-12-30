#!/usr/bin/env bash
set -euo pipefail
IN="$1"
OUT="$2"
TMP=$(mktemp -d ./_build.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
g++ -O3 -std=c++20 -DNDEBUG codec.cpp -o "$TMP/codec"
"$TMP/codec" dec "$IN" "$OUT"
