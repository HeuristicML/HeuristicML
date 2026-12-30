#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output
python3 "$DIR/nowcast_final.py" --test_dir "$TEST_DIR" --out_dir /output
