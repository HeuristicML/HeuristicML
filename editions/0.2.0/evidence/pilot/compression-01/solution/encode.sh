#!/bin/bash
set -eu
bash build.sh
exec ./codec e "$1" "$2"
