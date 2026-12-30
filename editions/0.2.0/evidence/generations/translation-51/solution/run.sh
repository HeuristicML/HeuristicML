#!/bin/bash
set -euo pipefail

# Entry point. Train models on /data/train and decode $TEST_DIR/source.de
# Usage: TEST_DIR=/data/dev bash run.sh  (for development)

TEST_DIR="${TEST_DIR:-/data/test}"

mkdir -p /output

python3 run.py --test-dir "$TEST_DIR"
