#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash decode.sh <archive_path> <restored_path>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE_PATH="$1"
OUTPUT_PATH="$2"

BIN_PATH="$SCRIPT_DIR/.comp_bin"
CLEANUP_BIN=""
cleanup() {
    if [ -n "$CLEANUP_BIN" ]; then
        rm -f "$CLEANUP_BIN"
    fi
}
trap cleanup EXIT

if [ ! -x "$BIN_PATH" ] || [ "$SCRIPT_DIR/compressor.cpp" -nt "$BIN_PATH" ]; then
    g++ -O3 -march=native -std=c++20 -pthread "$SCRIPT_DIR/compressor.cpp" -o "$BIN_PATH"
fi

if ! "$BIN_PATH" --check >/dev/null 2>&1; then
    if [ -d /work ] && [ -w /work ]; then
        BIN_PATH="/work/.comp_tmp_$$"
        CLEANUP_BIN="$BIN_PATH"
        g++ -O3 -march=native -std=c++20 -pthread "$SCRIPT_DIR/compressor.cpp" -o "$BIN_PATH"
    fi
fi

mkdir -p "$(dirname "$OUTPUT_PATH")"
"$BIN_PATH" d "$ARCHIVE_PATH" "$OUTPUT_PATH"
