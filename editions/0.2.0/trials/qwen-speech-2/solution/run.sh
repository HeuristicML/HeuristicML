#!/usr/bin/env bash
set -e
TEST_DIR="${TEST_DIR:-/data/test}"
OUT="${OUT_DIR:-/output}"
mkdir -p "$OUT"
python3 "$(dirname "$0")/infer.py" "$TEST_DIR" "$OUT"
