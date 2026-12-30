#!/bin/sh
# usage: decode.sh <archive> <restored>
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -o wikicomp_bin wikicomp.cpp
./wikicomp_bin d "$1" "$2"
