#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${TEST_DIR:=/data/test}"
mkdir -p /output
find /output -maxdepth 1 -type f -name '*.npy' -delete
python3 vil_nowcast.py "$TEST_DIR"
