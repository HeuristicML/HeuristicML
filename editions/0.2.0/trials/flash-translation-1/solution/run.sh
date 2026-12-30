#!/usr/bin/env bash
set -euo pipefail
TEST_DIR="${TEST_DIR:-/data/test}"
WORK="${MT_WORK_DIR:-$PWD/mt_work}"
if ! rm -rf "$WORK" 2>/dev/null || ! mkdir -p "$WORK" 2>/dev/null; then
  WORK="/output/mt_work_$$"
  rm -rf "$WORK"
  mkdir -p "$WORK"
fi
mkdir -p /output

g++ -O3 -std=c++17 -fopenmp -o "$WORK/mt" "$(dirname "$0")/mt.cpp"

# For final evaluation (TEST_DIR is not the development set), development labels may be
# included in the final fit. During development against /data/dev, train only on /data/train.
if [ -f /data/dev/source.de ] && [ -f /data/dev/reference.en ] && [ "$(readlink -f "$TEST_DIR")" != "/data/dev" ]; then
  cat /data/train/source.de /data/dev/source.de > "$WORK/source.de"
  cat /data/train/reference.en /data/dev/reference.en > "$WORK/reference.en"
  TRAIN_DIR="$WORK"
  TRAIN_REF="$WORK/reference.en"
else
  TRAIN_DIR="/data/train"
  TRAIN_REF="/data/train/reference.en"
fi

python3 "$(dirname "$0")/align_train.py" \
  --train-dir "$TRAIN_DIR" --out-dir "$WORK/art" \
  --iters 6 --K 32 --sym 0 --hmm 0 --sigma 0.07 --alpha 0.005 --nullmass 0.01

"$WORK/mt" extract "$WORK/art" "$WORK/art/phrases.bin" 5 3 1 1
"$WORK/mt" trainlm "$WORK/art/tgt_vocab.txt" "$TRAIN_REF" "$WORK/art/lm4.bin"
"$WORK/mt" decode "$WORK/art" "$WORK/art/phrases.bin" "$WORK/art/lm4.bin" \
  "$TEST_DIR/source.de" /output/predictions.en \
  beam=80 dist_limit=2 max_opts=8 \
  lm=0.9 ef=0.45 fe=0.9 lexef=0.05 lexfe=0.05 \
  orientm=2.0 orients=3.0 orientd=3.0 dist=-0.4 \
  word=1.5 phrase=0.0 fallback=-3.0 copy=2.0 delete=-15 oov=-2 \
  srccount=0.2 lratio=-0.1 srclen=-0.2 tgtcount=0 count=0 \
  lexefraw=0 lexferaw=0
