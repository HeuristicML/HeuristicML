#!/bin/bash
# Usage: bash encode.sh <input> <archive>
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
BUILD="$(mktemp -d "$SRC/.cmbuild.XXXXXX")"
g++ -O3 -std=c++17 -o "$BUILD/cm" "$SRC/cm.cpp"
"$BUILD/cm" c "$1" "$2"
rm -rf "$BUILD"
