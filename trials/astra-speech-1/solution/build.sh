#!/bin/bash
set -e
g++ -Wall -Wno-unused-variable -Wno-misleading-indentation -fPIC -shared -std=c++17 -march=native -O3 -ffast-math -o lib.so trees.cpp dsp.cpp
