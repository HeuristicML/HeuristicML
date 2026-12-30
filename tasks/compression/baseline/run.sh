#!/usr/bin/env bash
# Local convenience only. The benchmark runs each stage separately.
set -euo pipefail
mkdir -p "${OUTPUT_DIR:=/output}"
bash encode.sh "${TEST_DIR:-/data/test}/input" "$OUTPUT_DIR/archive"
bash decode.sh "$OUTPUT_DIR/archive" "$OUTPUT_DIR/restored"
cmp "${TEST_DIR:-/data/test}/input" "$OUTPUT_DIR/restored"
