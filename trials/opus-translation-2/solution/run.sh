#!/bin/bash
# German->English statistical MT. Fits every table from the bitext, then translates $TEST_DIR/source.de.
# Six phrase-based systems (split / unsplit / stemmed / pre-ordered source, left-to-right and right-to-left) + consensus combination.
set -uo pipefail
cd "$(dirname "$0")"
export LC_ALL=C.UTF-8
TEST_DIR=${TEST_DIR:-/data/test}; TRAIN_DIR=${TRAIN_DIR:-/data/train}; DEV_DIR=${DEV_DIR:-/data/dev}; OUT=${OUT:-/output}
mkdir -p $OUT
B=${BUILD:-./build}; if ! { mkdir -p $B && touch $B/.w; } 2>/dev/null; then B=$(mktemp -d $OUT/.build.XXXX); fi
export BIN=$B
say() { echo "[$SECONDS s] $*"; }
for p in align cluster buildlm buildctx extract reorder decode combine; do g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o $B/$p src/$p.cpp & done; wait
say compiled
cat $TRAIN_DIR/source.de > $B/raw.de; cat $TRAIN_DIR/reference.en > $B/raw.en
# development bitext joins the final fit, except when the development set itself is being translated
if [ -s $DEV_DIR/reference.en ] && ! cmp -s $TEST_DIR/source.de $DEV_DIR/source.de; then cat $DEV_DIR/source.de >> $B/raw.de; cat $DEV_DIR/reference.en >> $B/raw.en; say "development bitext added"; fi
python3 src/prep.py $B $B/raw.de $B/raw.en test=$TEST_DIR/source.de
$B/align $B/train.s.de $B/train.s.en $B/al.b 2>&1 | tail -1
$B/align $B/train.us.de $B/train.s.en $B/al.u 2>&1 | tail -1
ln -sf al.b $B/al.s
say aligned
( $B/cluster $B/train.en $B/vocab.en $B/cls.en.400 400 12 2 & $B/cluster $B/train.en $B/vocab.en $B/cls.en.100 100 20 2 & $B/cluster $B/train.b.de $B/vocab.de $B/cls.b.100 100 20 2 &
  { $B/cluster $B/train.b.de $B/vocab.de $B/cls.b.50 50 20 2; $B/cluster $B/train.s.de $B/vocab.de $B/cls.s.100 100 20 2; } & wait %2; $B/cluster $B/train.u.de $B/vocab.de $B/cls.u.100 100 20 2 & wait ) 2>/dev/null
for v in r v vr; do ln -sf cls.b.100 $B/cls.$v.100; done
say clustered
$B/reorder $B/vocab.de $B/train.b.de $B/al.b $B/cls.b.50 $B/cls.b.100 $B ${TREES:-32} ${PAIRS:-2000000} test=$B/test.b.de 2>&1 | grep disc
python3 src/revalign.py $B/al.b $B/train.b.de $B/train.en $B/al.v & python3 src/revalign.py $B/al.r $B/train.r.de $B/train.en $B/al.vr & python3 src/urs.py $B/rs.b.test $B/map.test $B/rs.u.test & wait
ln -sf rs.b.test $B/rs.s.test
say reordered
done_=""; have=
# valid placeholder so that an output file always exists; overwritten by the systems below
python3 src/finish.py $TEST_DIR/source.de $TEST_DIR/source.de $OUT/predictions.en
for v in v b vr r u s; do
  if [ $SECONDS -gt ${LIMIT:-2700} ] && [ $v != v ] && [ $v != b ]; then say "time guard: skipping $v"; continue; fi
  RS=1 INIT=config/w.$v POP=${POP:-1000} bash src/sys.sh $B $v test dl=12
  if [ -s $B/nb.$v.test ]; then done_="$done_ $v"; fi
  if [ $v = b ] || { [ -z "$have" ] && [[ $v != v* ]]; }; then python3 src/finish.py $B/o.$v.test $TEST_DIR/source.de $OUT/predictions.en && have=1; fi
  say "system $v done"
done
LMS="$B/lm.w.bin::0;$B/lm.c.bin:$B/cls.en.100:0;$B/lm.e.bin:$B/cls.en.400:0;$B/lm.w.v.bin::1;$B/lm.c.v.bin:$B/cls.en.100:1;$B/lm.e.v.bin:$B/cls.en.400:1"
L=; U=; i=0; for v in b u s r v vr; do if [ -s $B/nb.$v.test ]; then s=; [[ $v = v* ]] && s=@r; L=$L,$B/nb.$v.test$s; U=$U,$i; fi; i=$((i+1)); done
if $B/combine ve=$B/vocab.en lms="$LMS" use=${U:1} w=config/combine.txt in=${L:1}:$B/final.en && python3 src/finish.py $B/final.en $TEST_DIR/source.de $OUT/predictions.en; then say "combined systems$done_"; else say "fallback: single system"; fi
rm -f $B/lm.*.bin $B/cx.*.bin
case $B in $OUT/*) rm -rf $B;; esac
wc -l $OUT/predictions.en
