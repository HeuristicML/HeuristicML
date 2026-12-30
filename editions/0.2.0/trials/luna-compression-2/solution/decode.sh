#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then echo "usage: decode.sh ARCHIVE OUTPUT" >&2; exit 2; fi
d=$(mktemp -d /output/.ppm-build.XXXXXX)
trap 'rm -rf "$d"' EXIT HUP INT TERM
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
g++ -O3 -DNDEBUG -std=c++17 -march=native "$src/ppm.cpp" -o "$d/ppm"
"$d/ppm" d "$1" "$2"
