#!/bin/bash
set -e
bash build.sh
./codec d "$1" "$2"
