#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then echo 'usage: encode.sh input output' >&2; exit 2; fi
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bin="$root/.codec-bin-$$"
trap 'rm -f "$bin"' EXIT HUP INT TERM
g++ -O3 -march=native -std=c++17 "$root/codec.cpp" -o "$bin"
"$bin" c "$1" "$2"
