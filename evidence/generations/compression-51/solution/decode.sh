#!/bin/bash
set -euo pipefail
input="$1"
output="$2"
# Temporary file to avoid partially written outputs on failure
tmp="${output}.tmp"
/usr/bin/xz -d -c --stdout "$input" > "$tmp"
mv "$tmp" "$output"
