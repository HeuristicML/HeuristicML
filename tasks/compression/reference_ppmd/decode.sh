#!/usr/bin/env bash
set -euo pipefail
7z x -so -t7z -mmt=1 "$1" > "$2"
