#!/bin/bash
set -euo pipefail
export TEST_DIR="${TEST_DIR:-/data/test}"
python3 solution.py
