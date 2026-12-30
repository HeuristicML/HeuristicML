#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
python3 solve.py --test "$TEST_DIR" --fit train+dev --out /output/scores.npy
