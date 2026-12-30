#!/bin/bash
set -euo pipefail

TEST_DIR="${TEST_DIR:-/data/test}"
OUTPUT_DIR="/output"

mkdir -p "${OUTPUT_DIR}"

python separate_rf.py --test_dir "${TEST_DIR}" --output_dir "${OUTPUT_DIR}"
