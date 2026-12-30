#!/bin/bash
# sys.sh B variant "sets" [extra decode args] ; env: BIN, INIT, TUNE=1, POP, REFS=dir prefix for references
B=$1; v=$2; sets=$3; shift 3; BIN=${BIN:-.}
if [[ $v = v* ]]; then en=$B/train.v.en; sfx=.v; else en=$B/train.en; sfx=; fi
al=$B/al.$v; de=$B/train.$v.de; cd=$B/cls.$v.100; ce=$B/cls.en.100
MG="w:0:5:$B/lm.w$sfx.bin;c:1:7:$B/lm.c$sfx.bin:$ce;e:1:6:$B/lm.e$sfx.bin:$B/cls.en.400"
MS="m:2:5:$B/lm.m.$v.bin;k:3:7:$B/lm.k.$v.bin:$ce:$cd"
C="t:T:$B/cx.t.$v.bin:A,R1,L1,r1,l1::$cd;d:T:$B/cx.d.$v.bin:A,P1,p1,R1,r1:$ce:$cd;s:S:$B/cx.s.$v.bin:A,r1,l1,r2,l2::"
if [ ! -s $B/lm.w$sfx.bin ]; then $BIN/buildlm $B/vocab.de $B/vocab.en $de $en $al "$MG;$MS" 2>/dev/null; else $BIN/buildlm $B/vocab.de $B/vocab.en $de $en $al "$MS" 2>/dev/null & fi
$BIN/buildctx $B/vocab.de $B/vocab.en $de $en $al "$C" 2>/dev/null; wait
in=; for x in $sets; do in=$in,$B/$x.$v.de; done
$BIN/extract $B/vocab.de $B/vocab.en $de $en $al ${in:1} $B/pt.$v 7 30 2>&1 | tail -1
a=(); for x in $sets; do [ $x = "${TUNE:-}" ] && continue; a+=("in=$B/$x.$v.de:$B/o.$v.$x:${REFS:+$REFS.$x$sfx.en}:$B/nb.$v.$x"); done
rs=; [ -n "${TUNE:-}" ] && rs=$B/rs.$v.$TUNE,; for x in $sets; do [ $x = "${TUNE:-}" ] || rs=$rs$B/rs.$v.$x,; done; [ -n "${TUNE:-}" ] && rs=$rs$B/rs.$v.$TUNE,; rs=${rs%,}
[ -n "${TUNE:-}" ] && a+=("tune=$B/$TUNE.$v.de::$REFS.$TUNE$sfx.en" "in=$B/$TUNE.$v.de:$B/o.$v.$TUNE:$REFS.$TUNE$sfx.en:$B/nb.$v.$TUNE" out=$B/w.$v)
$BIN/decode vd=$B/vocab.de ve=$B/vocab.en pt=$B/pt.$v models="$MG;$MS" ctx="$C" init=${INIT:-$B/w.$v} nb=100 pop=${POP:-300} tl=30 ${RS:+rs=$rs} "${a[@]}" "$@" 2>&1 | grep -v -E "^table|^lms"
[ -z "${KEEP:-}" ] && rm -f $B/lm.m.$v.bin $B/lm.k.$v.bin $B/cx.?.$v.bin
true
