#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
export TRAIN_DIR="${TRAIN_DIR:-/data/train}"
export DEV_DIR="${DEV_DIR:-/data/dev}"
export OUT_DIR="${OUT_DIR:-/output}"
python main.py
