#!/bin/sh
set -e
g++ -O2 -std=c++17 -o cm_bin cm.cpp
mkdir -p "$(dirname "$2")"
./cm_bin e "$1" "$2"
