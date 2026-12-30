#!/bin/bash
# Two-speaker separation. Pure signal processing (no fitting): reads $TEST_DIR/input/*.wav
# (default /data/test) and writes /output/<id>.f32 for each mixture.
set -e
cd "$(dirname "$0")"
python3 predict.py
