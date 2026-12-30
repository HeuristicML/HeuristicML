#!/bin/bash
set -e
g++ -std=c++20 -fopenmp -O3 -march=native -ffast-math main.cpp -o smt
