#!/bin/sh
# Usage: encode.sh INPUT OUTPUT
set -e
here=$(cd "$(dirname "$0")" && pwd)
bin="$here/cmbin_enc_$$"
g++ -O3 -ffp-contract=off -o "$bin" "$here/cm.cpp"
"$bin" c "$1" "$2"
rm -f "$bin"
