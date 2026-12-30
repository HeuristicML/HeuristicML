#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p /output
python3 -u solution.py
