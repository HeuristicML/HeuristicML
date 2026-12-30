#!/usr/bin/env bash
set -euo pipefail
xz --threads=1 -9e -c -- "$1" > "$2"
