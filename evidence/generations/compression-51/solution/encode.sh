#!/bin/bash
set -euo pipefail
input="$1"
output="$2"
# Temporary output file to avoid partial archives on failure
tmp="${output}.tmp"
# LZMA2 with custom parameters tuned on dev data: preset 9e (maximum effort),
# literal context bits = 4, position bits = 0, single-threaded for a single
# continuous block and best compression.
/usr/bin/xz --threads=1 --lzma2=preset=9e,lc=4,pb=0 -c --stdout "$input" > "$tmp"
mv "$tmp" "$output"
