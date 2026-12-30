#!/bin/bash
set -eu
g++ -std=c++17 -shared -fPIC -Ofast -march=native low.cpp term.cpp perm.cpp chain.cpp rank.cpp partition.cpp -o low.so
