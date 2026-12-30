#!/bin/bash
set -e
bash build.sh
./codec e "$1" "$2"
