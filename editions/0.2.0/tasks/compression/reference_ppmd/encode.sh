#!/usr/bin/env bash
set -euo pipefail
7z a -sae -t7z -m0=PPMd:mem=2048m:o=12 -mmt=1 -mtm=off -siinput "$2" < "$1"
