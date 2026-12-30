#!/bin/bash
set -euo pipefail

# Default TEST_DIR is /data/test, which should contain images/ and captions.json
: "${TEST_DIR:=/data/test}"

python3 -u main.py
