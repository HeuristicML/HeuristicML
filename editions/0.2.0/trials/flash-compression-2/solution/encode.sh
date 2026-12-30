#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -march=native -std=c++17 -pipe -o cm_bin cm.cpp
exec ./cm_bin c "$1" "$2"
