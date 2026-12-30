#!/bin/bash
set -euo pipefail
TEST_DIR="${TEST_DIR:-/data/test}"
# Allow optional args to be passed to main.py
python main.py --test_dir "$TEST_DIR" "$@"
