#!/bin/bash
# Usage: bash decode.sh <archive> <output>
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
BUILD="$(mktemp -d "$SRC/.cmbuild.XXXXXX")"
g++ -O3 -std=c++17 -o "$BUILD/cm" "$SRC/cm.cpp"
"$BUILD/cm" d "$1" "$2"
rm -rf "$BUILD"
