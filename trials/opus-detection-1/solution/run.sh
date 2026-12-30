#!/bin/bash
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$(mktemp -d)"
exec python final/main.py
