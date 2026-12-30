#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then echo 'usage: decode.sh archive output' >&2; exit 2; fi
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bin="$root/.codec-bin-$$"
trap 'rm -f "$bin"' EXIT HUP INT TERM
g++ -O3 -march=native -std=c++17 "$root/codec.cpp" -o "$bin"
"$bin" d "$1" "$2"
