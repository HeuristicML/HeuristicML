#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /output
cxx=${CXX:-g++}
bin="$(pwd)/.de_phrase_smt_$$"
trap 'rm -f "$bin"' EXIT
"$cxx" -std=c++17 -O3 -pipe -march=native main.cpp -o "$bin"
"$bin"
