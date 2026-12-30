#!/bin/sh
# Usage: decode.sh ARCHIVE OUTPUT
set -e
here=$(cd "$(dirname "$0")" && pwd)
bin="$here/cmbin_dec_$$"
g++ -O3 -ffp-contract=off -o "$bin" "$here/cm.cpp"
"$bin" d "$1" "$2"
rm -f "$bin"
