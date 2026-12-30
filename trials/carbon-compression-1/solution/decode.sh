#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <archive> <restored>" >&2
    exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANUP_DIR=""
trap 'if [ -n "$CLEANUP_DIR" ] && [ -d "$CLEANUP_DIR" ]; then rm -rf "$CLEANUP_DIR"; fi' EXIT

BIN_DIR="$SCRIPT_DIR/.build"
BIN="$BIN_DIR/compressor"
if [ ! -f "$BIN" ] || [ "$SCRIPT_DIR/src/compressor.cpp" -nt "$BIN" ]; then
    mkdir -p "$BIN_DIR"
    g++ -O3 -march=native -DNDEBUG -std=c++17 -pthread "$SCRIPT_DIR/src/compressor.cpp" -o "$BIN"
    chmod +x "$BIN" || true
fi

if ! "$BIN" --check >/dev/null 2>&1; then
    for EXEC_BASE in /work /output; do
        if [ -d "$EXEC_BASE" ] && [ -w "$EXEC_BASE" ]; then
            CLEANUP_DIR="$(mktemp -d -p "$EXEC_BASE" .comp_build_XXXXXX)"
            BIN="$CLEANUP_DIR/compressor"
            g++ -O3 -march=native -DNDEBUG -std=c++17 -pthread "$SCRIPT_DIR/src/compressor.cpp" -o "$BIN"
            chmod +x "$BIN"
            break
        fi
    done
fi

"$BIN" d "$1" "$2"
