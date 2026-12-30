#!/bin/bash
# German->English phrase-based SMT built from scratch (no neural nets, no gradient methods).
# 1. frequency-based German compound splitting (counts from training source only)
# 2. IBM-2-style EM word alignment with a diagonal prior, both directions, grow-diag-final-and
# 3. consistent phrase extraction (restricted to n-grams of the inputs), relative-frequency and lexical scores
# 4. interpolated modified Kneser-Ney 5-gram LM built from the target text at run time
# 5. stack beam decoder (beam 200, distortion window 4 from the leftmost uncovered word), n-best output
# 6. MERT-style derivative-free coordinate grid search of log-linear weights on n-best lists (dev subset)
# Final translation: model from training + development bitext, weights tuned in phase A.
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="${TRAIN_DIR:-/data/train}"
DEV_DIR="${DEV_DIR:-/data/dev}"
TEST_DIR="${TEST_DIR:-/data/test}"
OUT_DIR="${OUT_DIR:-/output}"
DEV_EVAL="${DEV_EVAL:-0}"          # 1 = development mode: hold out a dev split and report its BLEU
BEAM="${BEAM:-200}"
DIST="${DIST:-4}"
LAMBDA="${LAMBDA:-8.0}"
TUNE_ITERS="${TUNE_ITERS:-3}"
TUNE_BUDGET="${TUNE_BUDGET:-1500}"   # seconds allowed for tuning iterations
DEFAULT_W="0.531,0.286,0.087,0.431,0.164,0.309,0.744,-0.255,-2.000"
pick_work() {
  # choose a scratch directory where freshly built executables can run
  for base in "${SMT_WORK_BASE:-}" "$SRC_DIR/.smt_work" "/work/.smt_work" "$HOME/.smt_work" "/dev/shm/smt_work" "/tmp/smt_work"; do
    [ -z "$base" ] && continue
    mkdir -p "$base" 2>/dev/null || continue
    d="$(mktemp -d "$base/run.XXXXXX" 2>/dev/null)" || continue
    printf '#!/bin/sh\nexit 0\n' > "$d/probe" && chmod +x "$d/probe" && if "$d/probe" 2>/dev/null; then echo "$d"; return 0; fi
    rm -rf "$d"
  done
  echo "no executable scratch directory found" >&2
  exit 1
}
WORK="$(pick_work)"
trap 'rm -rf "$WORK"' EXIT
log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
mkdir -p "$OUT_DIR"
cd "$WORK"
log "compiling"
g++ -O2 -std=c++17 -o align "$SRC_DIR/src/align.cpp"
g++ -O2 -std=c++17 -o extract "$SRC_DIR/src/extract.cpp"
g++ -O2 -std=c++17 -pthread -o decoder "$SRC_DIR/src/decoder.cpp"
python3 "$SRC_DIR/src/prep.py" --train "$TRAIN_DIR" --dev "$DEV_DIR" --test "$TEST_DIR" --out "$WORK" --dev_eval "$DEV_EVAL"
HAVE_DEV=0
if [ -f "$DEV_DIR/source.de" ] && [ -f "$DEV_DIR/reference.en" ]; then HAVE_DEV=1; fi

# ---- German compound splitting (statistics from training source only) ----
log "splitting compounds"
SPLIT_ARGS=("$TRAIN_DIR/source.de" "$TRAIN_DIR/source.de" "$WORK/train_s.de" "$WORK/test.de" "$WORK/test_s.de")
if [ "$HAVE_DEV" = "1" ]; then
  SPLIT_ARGS+=("$WORK/tune.de" "$WORK/tune_s.de" "$WORK/devall.de" "$WORK/devall_s.de")
  if [ "$DEV_EVAL" = "1" ]; then SPLIT_ARGS+=("$WORK/eval.de" "$WORK/eval_s.de"); fi
fi
python3 "$SRC_DIR/src/split.py" "${SPLIT_ARGS[@]}" 2>&1 | tail -1 >&2

# ---- Phase A: model from training bitext only, weights tuned on a dev subset ----
A="$WORK/A"; mkdir -p "$A"
log "phase A: alignment"
./align "$WORK/train_s.de" "$TRAIN_DIR/reference.en" "$A/fwd.txt" 5 "$LAMBDA" 0.1 2> "$A/align_f.log" &
./align "$TRAIN_DIR/reference.en" "$WORK/train_s.de" "$A/rev.txt" 5 "$LAMBDA" 0.1 2> "$A/align_r.log" &
wait
INPUTS="$WORK/test_s.de"
if [ "$HAVE_DEV" = "1" ]; then
  INPUTS="$WORK/tune_s.de"
  if [ "$DEV_EVAL" = "1" ]; then INPUTS="$INPUTS,$WORK/eval_s.de"; fi
fi
log "phase A: extraction"
./extract "$WORK/train_s.de" "$TRAIN_DIR/reference.en" "$A/fwd.txt" "$A/rev.txt" "$A/table.txt" 7 20 "$INPUTS" 2> "$A/extract.log"
W="$DEFAULT_W"
if [ "$HAVE_DEV" = "1" ]; then
  log "phase A: tuning"
  DEADLINE=$(( $(date +%s) + TUNE_BUDGET ))
  EXTRA=""
  if [ "$DEV_EVAL" = "1" ]; then EXTRA="--eval_src $WORK/eval_s.de --eval_ref $WORK/eval.en"; fi
  python3 "$SRC_DIR/src/tune.py" --decoder ./decoder --table "$A/table.txt" --lm "$TRAIN_DIR/reference.en" \
     --tune_src "$WORK/tune_s.de" --tune_ref "$WORK/tune.en" $EXTRA \
     --iters "$TUNE_ITERS" --beam "$BEAM" --dist "$DIST" --nbest 100 --deadline "$DEADLINE" --workdir "$A/tune" --weights_out "$A/weights.txt" 2> "$A/tune.log" \
     || log "tuning failed, using default weights"
  if [ -f "$A/weights.txt" ]; then W="$(cat "$A/weights.txt")"; fi
  grep -E "EVAL|iter" "$A/tune.log" >&2 || true
fi
log "weights: $W"
if [ "$DEV_EVAL" = "1" ]; then
  exit 0
fi

# ---- Phase B: final model from training + development bitext, test inputs ----
B="$WORK/B"; mkdir -p "$B"
cat "$WORK/train_s.de" > "$B/src.de"
cat "$TRAIN_DIR/reference.en" > "$B/ref.en"
if [ "$HAVE_DEV" = "1" ]; then
  cat "$WORK/devall_s.de" >> "$B/src.de"
  cat "$DEV_DIR/reference.en" >> "$B/ref.en"
fi
log "phase B: alignment"
./align "$B/src.de" "$B/ref.en" "$B/fwd.txt" 5 "$LAMBDA" 0.1 2> "$B/align_f.log" &
./align "$B/ref.en" "$B/src.de" "$B/rev.txt" 5 "$LAMBDA" 0.1 2> "$B/align_r.log" &
wait
log "phase B: extraction"
./extract "$B/src.de" "$B/ref.en" "$B/fwd.txt" "$B/rev.txt" "$B/table.txt" 7 20 "$WORK/test_s.de" 2> "$B/extract.log"
log "phase B: decoding test"
./decoder --table "$B/table.txt" --lm "$B/ref.en" --input "$WORK/test_s.de" --weights "$W" \
   --beam "$BEAM" --nbest 1 --threads 4 --dist "$DIST" --maxlen 7 --topk 20 --out "$WORK/test.out" 2> "$B/decode.log"
NT=$(wc -l < "$WORK/test.de")
NO=$(wc -l < "$WORK/test.out")
if [ "$NT" != "$NO" ]; then log "line count mismatch $NT vs $NO"; exit 1; fi
cp "$WORK/test.out" "$OUT_DIR/predictions.en"
log "done: $OUT_DIR/predictions.en ($NO lines)"
