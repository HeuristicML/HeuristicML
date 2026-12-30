#!/usr/bin/env bash
# German-English statistical translation: fits every model from the mounted bitext, then translates $TEST_DIR/source.de
set -u
export TEST_DIR="${TEST_DIR:-/data/test}" TRAIN_DIR="${TRAIN_DIR:-/data/train}" DEV_DIR="${DEV_DIR:-/data/dev}"
ADDDEV="${ADDDEV:-1}"; OUT="${OUT:-/output}"; POP="${POP:-1000}"; STACK="${STACK:-200}"; DL="${DL:-10}"
HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$OUT"
# scratch space must be writable and allow execution of the freshly compiled programs (/tmp may be mounted noexec)
W="${WORKDIR:-}"
if [ -z "$W" ]; then
  for c in "$HERE" "$OUT" /work /var/tmp /tmp; do
    d="$c/smt_scratch_$$"
    if mkdir -p "$d" 2>/dev/null && printf '#!/bin/sh\nexit 0\n' > "$d/probe" 2>/dev/null && chmod +x "$d/probe" && "$d/probe" 2>/dev/null; then W="$d"; break; fi
    rm -rf "$d" 2>/dev/null
  done
  [ -n "$W" ] || { echo "no writable executable scratch directory" >&2; exit 1; }
  trap 'rm -rf "$W"' EXIT
fi
mkdir -p "$W"; echo "scratch: $W" >&2
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
t() { echo "[$SECONDS s] $*" >&2; }
CXX="g++ -O3 -march=native -ffast-math -std=c++17 -pthread"
t compile
for b in align cluster smt; do $CXX "$HERE/src/$b.cpp" -o "$W/$b" & done; wait
D="$W/f"
t prepare
python3 "$HERE/src/prep.py" --train "$TRAIN_DIR" --dev "$DEV_DIR" --test "$TEST_DIR" --out "$D" --adddev "$ADDDEV"
python3 "$HERE/src/oovfix.py" "$D" test x
t align
"$W/align" "$D/tr.de.st" "$D/tr.en.st" "$D/al.gdfa" 5 6 0.01 1 gdfa
"$W/align" "$D/tr.de.st" "$D/tr.en.st" "$D/al.gdfa0" 5 6 0.01 0 gdfa
t cluster
"$W/cluster" "$D/tr.en" "$D/en.c100" 100 12 & "$W/cluster" "$D/tr.de" "$D/de.c100" 100 12 & "$W/cluster" "$D/tr.en" "$D/en.c400" 400 8 & wait
t lexical regression
python3 "$HERE/src/dwl.py" "$D" testx 12000,4000,8000,40 12000
t decode
"$W/smt" dir="$D" al=al.gdfa,al.gdfa0 tc2=en.c400 cl2o=6 dwl=1 ctx=1 ctxlam=60 swap=1 swtrees=40 decode=testx w="$HERE/src/weights.init" pop="$POP" stack="$STACK" dl="$DL" out="$W/out"
python3 - "$W/out.testx" "$TEST_DIR/source.de" "$OUT/predictions.en" <<'P'
import sys, os
s = open(sys.argv[2], encoding='utf-8', errors='replace', newline='\n').read().split('\n')
if s and s[-1] == '': s.pop()
o = open(sys.argv[1], encoding='utf-8').read().split('\n')[:-1] if os.path.exists(sys.argv[1]) else []
if len(o) != len(s): sys.stderr.write('decoder output incomplete: %d of %d\n' % (len(o), len(s))); o = (o + [''] * len(s))[:len(s)]
with open(sys.argv[3], 'w', encoding='utf-8', newline='\n') as f:
    for a, b in zip(o, s): f.write((' '.join(a.split()) or ' '.join(b.split()) or '.') + '\n')
P
t done
