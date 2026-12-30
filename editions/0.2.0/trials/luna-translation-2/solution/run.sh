#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TRAIN_DIR="${TRAIN_DIR:-/data/train}"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output
c++ -O3 -DNDEBUG -std=c++17 -march=native smt.cpp -o /tmp/classical_smt
/tmp/classical_smt "$TRAIN_DIR/source.de" "$TRAIN_DIR/reference.en" "$TEST_DIR/source.de" /output/predictions.en
