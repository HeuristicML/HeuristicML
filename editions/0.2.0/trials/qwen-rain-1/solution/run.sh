#!/bin/bash
set -e
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
exec python3 main.py
