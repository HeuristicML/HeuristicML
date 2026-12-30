#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p /output || true
INCLUDE_DEV="${INCLUDE_DEV:-1}"
if [ -w "$DIR" ]; then
  WORK="$(mktemp -d "$DIR"/.mtwork.XXXXXX)"
else
  WORK="$(mktemp -d /output/.mtwork.XXXXXX)"
fi
trap 'rm -rf "$WORK"' EXIT
echo "[run] compiling" >&2
g++ -O3 -std=c++17 -o "$WORK/align" "$DIR/align.cpp"
g++ -O3 -std=c++17 -o "$WORK/extract" "$DIR/extract.cpp"
g++ -O3 -std=c++17 -o "$WORK/lm_train" "$DIR/lm_train.cpp"
g++ -O3 -std=c++17 -pthread -o "$WORK/decode" "$DIR/decode.cpp"
echo "[run] preprocessing" >&2
if [ "$INCLUDE_DEV" = "1" ] && [ -f /data/dev/source.de ] && [ -f /data/dev/reference.en ]; then
  python3 "$DIR/prep.py" "$WORK/data" --include-dev
else
  python3 "$DIR/prep.py" "$WORK/data"
fi
echo "[run] alignment" >&2
"$WORK/align" "$WORK/data/train.src.ids" "$WORK/data/train.tgt.ids" "$WORK/m" 10 4.0
echo "[run] phrase extraction" >&2
"$WORK/extract" "$WORK/data/train.src.ids" "$WORK/data/train.tgt.ids" "$WORK/m.fwd.align" "$WORK/m.bwd.align" "$WORK/m.lex_en_de.bin" "$WORK/m.lex_de_en.bin" "$WORK/pt.bin" 7 7 20 3 1.0 1 0.9
echo "[run] language model" >&2
"$WORK/lm_train" "$WORK/data/train.tgt.ids" "$WORK/lm.bin" 5 0
echo "[run] decoding" >&2
mkdir -p /output
"$WORK/decode" "$WORK/lm.bin" "$WORK/pt.bin" "$WORK/data/src_vocab.txt" "$WORK/data/tgt_vocab.txt" "$WORK/m.lex_en_de.bin" "$TEST_DIR/source.de" /output/predictions.en 800 5 0.75 0.4 0.3 0.05 0.05 2.0 -0.7 -5.0 1.0 0.0 1.6 0.0 0.0 0.0 1.0 0.0 4
echo "[run] done" >&2
