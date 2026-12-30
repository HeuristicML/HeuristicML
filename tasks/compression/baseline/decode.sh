#!/usr/bin/env bash
set -euo pipefail
xz --threads=1 -dc -- "$1" > "$2"
