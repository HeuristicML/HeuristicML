#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x ./cmain ]; then
  g++ -O3 -march=native -funroll-loops -fno-exceptions -fno-rtti -DNDEBUG -std=c++17 -o ./cmain main.cpp
fi
./cmain d "$1" "$2"
