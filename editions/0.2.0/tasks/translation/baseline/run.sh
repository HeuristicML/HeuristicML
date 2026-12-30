#!/usr/bin/env bash
set -euo pipefail
g++ -O3 -std=c++17 translate.cpp -o translate
./translate "${TRAIN_DIR:-/data/train}" "${TEST_DIR:-/data/test}" > "${OUTPUT_DIR:-/output}/predictions.en"
