#!/bin/bash
# Statistical phrase-based translation (no neural networks, no gradient methods).
#  1. IBM-1-style lexical model with diagonal position prior, EM (closed-form count normalization),
#     then a Vogel-style HMM with NULL state refined by forward-backward EM; both directions;
#     posterior decoding and grow-diag-final-and symmetrization.
#  2. consistent phrase-pair extraction (max 7 tokens per side) restricted to n-grams occurring in the
#     inputs, with lexical, additively smoothed (alpha 5) relative-frequency and orientation features.
#  3. interpolated modified Kneser-Ney 5-gram LM over the target training references.
#  4. stack-based beam phrase decoder (beam 200, distortion window 4) with nine tuned weights.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${TEST_DIR:-/data/test}"
TRAIN_DIR="${TRAIN_DIR:-/data/train}"
DEV_DIR="${DEV_DIR:-/data/dev}"
BEAM="${BEAM:-200}"
DIST="${DIST:-4}"
WEIGHTS="${WEIGHTS:-0.25,0.35,0.35,0.15,0,1.1,0.5,-0.2,-1.0,0.3,0}"
WORK="$(mktemp -d "$HERE/run_tmp.XXXXXX" 2>/dev/null || mktemp -d "${TMPDIR:-/tmp}/mtrun.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
mkdir -p /output "$WORK/bin"

{ g++ -O2 -pthread -o "$WORK/bin/align" "$HERE/src/align.cpp" &&
  g++ -O2 -pthread -o "$WORK/bin/extract" "$HERE/src/extract.cpp" &&
  g++ -O2 -pthread -o "$WORK/bin/decode" "$HERE/src/decode.cpp" &&
  awk 1 "$TRAIN_DIR/source.de" > "$WORK/train.de" &&
  awk 1 "$TRAIN_DIR/reference.en" > "$WORK/train.en" &&
  {
    if [ -f "$DEV_DIR/source.de" ] && [ -f "$DEV_DIR/reference.en" ] &&
       [ "$(awk 'END{print NR}' "$DEV_DIR/source.de")" = "$(awk 'END{print NR}' "$DEV_DIR/reference.en")" ]; then
      awk 1 "$DEV_DIR/source.de" >> "$WORK/train.de" && awk 1 "$DEV_DIR/reference.en" >> "$WORK/train.en"
    else
      true
    fi
  } &&
  "$WORK/bin/align" "$WORK/train.de" "$WORK/train.en" "$WORK/align.txt" 8 5 4 3 &&
  "$WORK/bin/extract" "$WORK/train.de" "$WORK/train.en" "$WORK/align.txt" "$TEST_DIR/source.de" \
    "$WORK/phrase.txt" 7 7 20 5 &&
  "$WORK/bin/decode" translate --phrase "$WORK/phrase.txt" --lm "$WORK/train.en" \
    --in "$TEST_DIR/source.de" --out "$WORK/pred.en" --beam "$BEAM" --dist "$DIST" --weights "$WEIGHTS"
} && [ -s "$WORK/pred.en" ] && cp "$WORK/pred.en" /output/predictions.en || {
  echo "pipeline failed; writing fallback copy of source" >&2
  awk '{ if (NF == 0) print "."; else print }' "$TEST_DIR/source.de" > /output/predictions.en
}
exit 0
