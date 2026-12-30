#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /output
python3 main.py
