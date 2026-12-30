#!/bin/bash
set -eu
bash build.sh
exec ./codec d "$1" "$2"
