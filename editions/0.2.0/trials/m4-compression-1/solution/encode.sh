#!/bin/sh
# usage: bash encode.sh <input> <archive>
set -e
dir=$(cd "$(dirname "$0")" && pwd)
g++ -O3 -std=c++17 -pthread -o "$dir/cm.bin" "$dir/src/cm.cpp"
exec "$dir/cm.bin" enc "$1" "$2"
