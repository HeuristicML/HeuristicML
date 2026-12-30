#!/bin/bash
set -e
cd "$(dirname "$0")"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output
if ! python3 nowcast.py "$TEST_DIR" /output; then
  echo "main pipeline failed; writing persistence fallback" >&2
  python3 fallback.py "$TEST_DIR" /output
fi
