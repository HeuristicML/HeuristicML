#!/bin/sh
# usage: bash decode.sh <archive> <restored>
set -e
dir=$(cd "$(dirname "$0")" && pwd)
g++ -O3 -std=c++17 -pthread -o "$dir/cm.bin" "$dir/src/cm.cpp"
exec "$dir/cm.bin" dec "$1" "$2"
