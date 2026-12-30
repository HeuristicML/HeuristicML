#!/bin/sh
# usage: encode.sh <input> <archive>
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -o wikicomp_bin wikicomp.cpp
./wikicomp_bin c "$1" "$2"
