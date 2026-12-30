#!/bin/bash
set -euo pipefail

TEST_DIR="${TEST_DIR:-/data/test}"

python run.py "$TEST_DIR"
