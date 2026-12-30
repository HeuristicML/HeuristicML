#!/usr/bin/env bash
set -euo pipefail

TEST_DIR="${TEST_DIR:-/data/test}"
SRC_TEST="${TEST_DIR}/source.de"
OUT_FILE="/output/predictions.en"
TRAIN_SRC_RAW="/data/train/source.de"
TRAIN_TGT_RAW="/data/train/reference.en"
DEV_SRC_RAW="/data/dev/source.de"
DEV_TGT_RAW="/data/dev/reference.en"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p /output
WDIR="$(mktemp -d "${SCRIPT_DIR}/.run_XXXXXX")"
cleanup() { rm -rf "$WDIR"; }
trap cleanup EXIT

mkdir -p "$WDIR/bin" "$WDIR/cls" "$WDIR/lms" "$WDIR/cs" "$WDIR/pre" "$WDIR/hiero"

echo "[run.sh] 1/9 Compiling standalone C++17 SMT toolkit..."
g++ -O3 -std=c++17 -o "$WDIR/bin/mkcls"         "$SCRIPT_DIR/src/mkcls.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/compound"      "$SCRIPT_DIR/src/compound.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/preorder"      "$SCRIPT_DIR/src/preorder.cpp"
g++ -O3 -std=c++17 -fopenmp -o "$WDIR/bin/align" "$SCRIPT_DIR/src/align.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/lm"            "$SCRIPT_DIR/src/lm.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/osm"           "$SCRIPT_DIR/src/osm.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/extract"       "$SCRIPT_DIR/src/extract.cpp"
g++ -O3 -std=c++17 -o "$WDIR/bin/hiero_extract" "$SCRIPT_DIR/src/hiero_extract.cpp"
g++ -O3 -std=c++17 -fopenmp -o "$WDIR/bin/decode_pbsmt" "$SCRIPT_DIR/src/decode_pbsmt.cpp"
g++ -O3 -std=c++17 -fopenmp -o "$WDIR/bin/decode_hiero" "$SCRIPT_DIR/src/decode_hiero.cpp"
g++ -O3 -std=c++17 -fopenmp -o "$WDIR/bin/rerank"       "$SCRIPT_DIR/src/rerank.cpp"
g++ -O3 -std=c++17 -fopenmp -o "$WDIR/bin/mbr"          "$SCRIPT_DIR/src/mbr.cpp"

# Write validated Bagged-MERT & Tromble MBR hyperparameters (learned on dev_tune, verified on held-out dev_eval)
cat <<'WEOF' > "$WDIR/w_dec_pb.txt"
0.500000 0.867987 -0.062118 0.058504 0.432828 0.179041 0.003275 0.398462 1.000123 0.033545 0.452513 0.127299 0.146529 0.451645 0.198192 0.041568 -1.767607 -0.239273 -7.773361
WEOF
cat <<'WEOF' > "$WDIR/w_dec_h.txt"
0.029789603 0.10632067 -0.12777065 0.1110564 0.024784197 0.020225221 0.023213754 0.011482724 -0.17779552 -0.035056742 -0.18207748 -0.023884094 0.040373458 0.086169495
WEOF
cat <<'WEOF' > "$WDIR/w_cs.txt"
0.01666705 0.14973985 0.00913030 0.00827663 0.02357043 0.05349526 0.00202520 0.01843517 0.04035276 0.01099068 0.02975357 0.03174450 0.05819488 0.02814922 0.00493444 0.00167653 -0.21461790 -0.03319949 -0.10352962 0.00861731 0.02198737 0.00284083 0.00342834 0.00168407 0.01483392 0.00188007 0.00309972 0.01140043 0.00035883 0.00140806 0.00834086 0.01158319 0.00804654 0.00790399 0.04641613 0.00240752 0.00527933
WEOF
cat <<'WEOF' > "$WDIR/w_hc.txt"
0.02138399 0.09544694 -0.04901379 0.06333080 0.01824098 0.02874717 0.00683846 0.01365536 -0.05836570 -0.01329670 -0.32117875 -0.14738888 -0.01888523 0.04154459 0.00090293 0.00106833 0.00840845 0.00572245 0.00705099 0.00984925 -0.00332739 -0.00328163 -0.00880965 0.00117043 0.00202652 0.00717481 0.00565098 0.00143162 0.01902934 0.00278522 0.01043001 0.00456262
WEOF
cat <<'WEOF' > "$WDIR/w_pre.txt"
0.01956737 0.15097959 -0.00193783 0.01433645 0.03781658 0.04353924 0.00058214 0.01329240 0.01932176 0.00402910 0.02173862 0.00919388 0.06133207 0.01199329 0.00125381 0.00198303 -0.20574208 -0.03584728 -0.22613089 0.00333616 0.02269419 0.00047947 0.00641110 0.00060203 0.01413054 0.00178213 0.00306268 0.00982227 0.00089535 0.00057802 0.01435648 0.00869856 0.00839503 0.00810846 0.00679870 0.00887886 0.00035255
WEOF
cat <<'WEOF' > "$WDIR/w_hp.txt"
0.00897406 0.07087215 -0.06924773 0.06219620 0.00981130 0.01841229 0.00048009 0.01094580 -0.02832698 -0.01209779 -0.31588951 -0.06637670 0.04536560 0.03521500 0.00259415 0.00159969 0.01262546 0.00146125 0.00496812 0.00482221 -0.00523965 0.00423611 -0.00670852 -0.00206211 0.00406123 0.00641360 0.00532470 0.00352958 0.00768480 0.06451317 0.10350968 0.00443477
WEOF
cat <<'WEOF' > "$WDIR/mbr4.params"
0.190345 0.239617 0.211155 0.226735 19.1341 27.01 13.9111 14.2223 -0.378938 0.347328 0.528056 0.389348 0.575428 0.597667
WEOF

# Combine train + dev bitext for final offline model fit (explicitly allowed by task rules and disclosed)
if [ -f "$DEV_SRC_RAW" ] && [ -f "$DEV_TGT_RAW" ]; then
    echo "[run.sh] 2/9 Using train + dev bitext for final model fit..."
    cat "$TRAIN_SRC_RAW" "$DEV_SRC_RAW" > "$WDIR/train_all.de"
    cat "$TRAIN_TGT_RAW" "$DEV_TGT_RAW" > "$WDIR/train_all.en"
else
    echo "[run.sh] 2/9 Using train bitext only..."
    cp "$TRAIN_SRC_RAW" "$WDIR/train_all.de"
    cp "$TRAIN_TGT_RAW" "$WDIR/train_all.en"
fi
TR_SRC="$WDIR/train_all.de"
TR_TGT="$WDIR/train_all.en"

echo "[run.sh] 3/9 Unsupervised compound/hyphen splitting + word clustering (mkcls)..."
"$WDIR/bin/compound" \
    --train-src "$TR_SRC" --mode split \
    --min-part-freq 10 --min-part-cp 4 --max-freq-split 150 --split-ratio 2.5 --hyphen 1 \
    --in "$TR_SRC" --out "$WDIR/cs/train.cs.de" \
    --in "$SRC_TEST" --out "$WDIR/cs/test.cs.de"

"$WDIR/bin/mkcls" --corpus "$TR_TGT" --out "$WDIR/cls/tgt64.cls" --classes 64 --iters 10 --min-freq 3 &
"$WDIR/bin/mkcls" --corpus "$TR_TGT" --out "$WDIR/cls/tgt256.cls" --classes 256 --iters 8 --min-freq 3 &
wait

"$WDIR/bin/mkcls" --corpus "$WDIR/cs/train.cs.de" --out "$WDIR/cls/src64.cs.cls" --classes 64 --iters 8 --min-freq 3 &
"$WDIR/bin/mkcls" --corpus "$WDIR/cs/train.cs.de" --out "$WDIR/cls/src256.cs.cls" --classes 256 --iters 8 --min-freq 3 &
wait

# Map target corpus to classes for 7-gram class MKN LMs
python3 - "$TR_TGT" "$WDIR/cls/tgt256.cls" "$WDIR/lms/tr_tgt256.cls" "$WDIR/cls/tgt64.cls" "$WDIR/lms/tr_tgt64.cls" <<'PYEOF'
import sys
def map_c(inp, clsp, outp):
    mp = {}
    with open(clsp, encoding='utf-8') as f:
        for l in f:
            tok, c = l.split()
            mp[tok] = f"C{c}"
    with open(inp, encoding='utf-8') as fi, open(outp, "w", encoding='utf-8') as fo:
        for l in fi:
            fo.write(" ".join(mp.get(t, "C0") for t in l.split()) + "\n")
map_c(sys.argv[1], sys.argv[2], sys.argv[3])
map_c(sys.argv[1], sys.argv[4], sys.argv[5])
PYEOF

echo "[run.sh] 4/9 Building target word & class Modified Kneser-Ney LMs (2-way parallel)..."
"$WDIR/bin/lm" --train "$TR_TGT" --out "$WDIR/lms/lm5.bin" --order 5 &
"$WDIR/bin/lm" --train "$TR_TGT" --out "$WDIR/lms/lm6_fwd.bin" --order 6 &
wait
"$WDIR/bin/lm" --train "$TR_TGT" --out "$WDIR/lms/lm6_bwd.bin" --order 6 --reverse 1 &
"$WDIR/bin/lm" --train "$WDIR/lms/tr_tgt256.cls" --out "$WDIR/lms/lm7_c256_fwd.bin" --order 7 &
wait
"$WDIR/bin/lm" --train "$WDIR/lms/tr_tgt256.cls" --out "$WDIR/lms/lm7_c256_bwd.bin" --order 7 --reverse 1 &
"$WDIR/bin/lm" --train "$WDIR/lms/tr_tgt64.cls" --out "$WDIR/lms/lm7_c64_fwd.bin" --order 7 &
wait
"$WDIR/bin/lm" --train "$WDIR/lms/tr_tgt64.cls" --out "$WDIR/lms/lm7_c64_bwd.bin" --order 7 --reverse 1
rm -f "$WDIR/lms/tr_tgt256.cls" "$WDIR/lms/tr_tgt64.cls"

echo "[run.sh] 5/9 Class-HMM alignment (CS) + data-driven preordering + Class-HMM alignment (PRE)..."
"$WDIR/bin/align" \
    --src "$WDIR/cs/train.cs.de" --tgt "$TR_TGT" \
    --src-cls "$WDIR/cls/src64.cs.cls" --tgt-cls "$WDIR/cls/tgt64.cls" \
    --out "$WDIR/cs/train.cs.gdfa" \
    --out-t-ef "$WDIR/cs/t_ef.cs.bin" --out-t-fe "$WDIR/cs/t_fe.cs.bin" \
    --m1-iters 5 --hmm-iters 6 --vb 1 --agree 0 --alpha-t 0.01 --p0 0.2 --sym gdfa --threads 4

"$WDIR/bin/compound" \
    --train-src "$WDIR/cs/train.cs.de" --mode backoff \
    --t-ef "$WDIR/cs/t_ef.cs.bin" \
    --in "$WDIR/cs/test.cs.de" --out /dev/null \
    --out-backoff "$WDIR/cs/test.cs.bo"

"$WDIR/bin/preorder" \
    --train-src "$WDIR/cs/train.cs.de" --train-align "$WDIR/cs/train.cs.gdfa" \
    --src-cls "$WDIR/cls/src64.cs.cls" --top-lex 1200 --mono-bias -0.5 --eval-holdout 0 \
    --in "$WDIR/cs/train.cs.de" --out "$WDIR/pre/train.pre.de" \
    --in "$WDIR/cs/test.cs.de" --out "$WDIR/pre/test.pre.de"

"$WDIR/bin/align" \
    --src "$WDIR/pre/train.pre.de" --tgt "$TR_TGT" \
    --src-cls "$WDIR/cls/src64.cs.cls" --tgt-cls "$WDIR/cls/tgt64.cls" \
    --out "$WDIR/pre/train.pre.gdfa" \
    --out-t-ef "$WDIR/pre/t_ef.pre.bin" --out-t-fe "$WDIR/pre/t_fe.pre.bin" \
    --m1-iters 5 --hmm-iters 6 --vb 1 --agree 0 --alpha-t 0.01 --p0 0.2 --sym gdfa --threads 4

echo "[run.sh] 6/9 Building Operation Sequence Models (CS & PRE)..."
"$WDIR/bin/osm" \
    --src "$WDIR/cs/train.cs.de" --tgt "$TR_TGT" --align "$WDIR/cs/train.cs.gdfa" \
    --src-cls "$WDIR/cls/src256.cs.cls" --tgt-cls "$WDIR/cls/tgt256.cls" \
    --out-lex "$WDIR/cs/cs_lex.txt" --out-cls "$WDIR/cs/cs_cls.txt" \
    --out-bi "$WDIR/cs/cs_bi.txt" --out-jt "$WDIR/cs/cs_jt.txt" \
    --min-lex-freq 20 --max-mtu 2
"$WDIR/bin/lm" --train "$WDIR/cs/cs_lex.txt" --out "$WDIR/cs/cs_osm_lex5.bin" --order 5 --min-counts 1,1,1,1,2 &
"$WDIR/bin/lm" --train "$WDIR/cs/cs_cls.txt" --out "$WDIR/cs/cs_osm_cls5.bin" --order 5 --min-counts 1,1,1,1,2 &
wait
"$WDIR/bin/lm" --train "$WDIR/cs/cs_jt.txt"  --out "$WDIR/cs/cs_osm_jt6.bin"  --order 6 &
"$WDIR/bin/lm" --train "$WDIR/cs/cs_bi.txt"  --out "$WDIR/cs/cs_osm_bi5.bin"  --order 5 --min-counts 1,1,1,1,2 &
wait
rm -f "$WDIR/cs/cs_lex.txt" "$WDIR/cs/cs_cls.txt" "$WDIR/cs/cs_bi.txt" "$WDIR/cs/cs_jt.txt"

"$WDIR/bin/osm" \
    --src "$WDIR/pre/train.pre.de" --tgt "$TR_TGT" --align "$WDIR/pre/train.pre.gdfa" \
    --src-cls "$WDIR/cls/src256.cs.cls" --tgt-cls "$WDIR/cls/tgt256.cls" \
    --out-lex "$WDIR/pre/pre_lex.txt" --out-cls "$WDIR/pre/pre_cls.txt" \
    --out-jt "$WDIR/pre/pre_jt.txt" \
    --min-lex-freq 20 --max-mtu 2
"$WDIR/bin/lm" --train "$WDIR/pre/pre_lex.txt" --out "$WDIR/pre/pre_osm_lex5.bin" --order 5 --min-counts 1,1,1,1,2 &
"$WDIR/bin/lm" --train "$WDIR/pre/pre_cls.txt" --out "$WDIR/pre/pre_osm_cls5.bin" --order 5 --min-counts 1,1,1,1,2 &
wait
"$WDIR/bin/lm" --train "$WDIR/pre/pre_jt.txt"  --out "$WDIR/pre/pre_osm_jt6.bin"  --order 6
rm -f "$WDIR/pre/pre_lex.txt" "$WDIR/pre/pre_cls.txt" "$WDIR/pre/pre_jt.txt"

echo "[run.sh] 7/9 Extracting PBSMT tables & Hiero SCFGs (CS & PRE)..."
"$WDIR/bin/extract" \
    --src "$WDIR/cs/train.cs.de" --tgt "$TR_TGT" --align "$WDIR/cs/train.cs.gdfa" \
    --out "$WDIR/cs/cs.pt" --tmp-dir "$WDIR/cs" --max-phrase 7 --max-per-src 30 --hier-reord 1 &
"$WDIR/bin/extract" \
    --src "$WDIR/pre/train.pre.de" --tgt "$TR_TGT" --align "$WDIR/pre/train.pre.gdfa" \
    --out "$WDIR/pre/pre.pt" --tmp-dir "$WDIR/pre" --max-phrase 7 --max-per-src 30 --hier-reord 1 &
wait

"$WDIR/bin/hiero_extract" \
    --src "$WDIR/cs/train.cs.de" --tgt "$TR_TGT" --align "$WDIR/cs/train.cs.gdfa" \
    --out "$WDIR/hiero/cs.gr" --tmp-dir "$WDIR/hiero" --max-span 10 --min-cnt-nt 2 --max-per-src 25
"$WDIR/bin/hiero_extract" \
    --src "$WDIR/pre/train.pre.de" --tgt "$TR_TGT" --align "$WDIR/pre/train.pre.gdfa" \
    --out "$WDIR/hiero/pre.gr" --tmp-dir "$WDIR/hiero" --max-span 10 --min-cnt-nt 2 --max-per-src 25

echo "[run.sh] 8/9 Decoding & reranking 4 diverse systems on ${SRC_TEST}..."
# System 0: PBSMT-CompoundSplit
"$WDIR/bin/decode_pbsmt" --pt "$WDIR/cs/cs.pt" --lm "$WDIR/lms/lm5.bin" \
    --input "$WDIR/cs/test.cs.de" --out "$WDIR/cs/cs.hyp" --out-nbest "$WDIR/cs/cs.nbest" \
    --backoff "$WDIR/cs/test.cs.bo" --weights-file "$WDIR/w_dec_pb.txt" \
    --stack 100 --dl 6 --ttable-limit 20 --beam -7.0 --nbest 150 --threads 4
rm -f "$WDIR/cs/cs.pt"

# System 1: Hiero-CompoundSplit
"$WDIR/bin/decode_hiero" --grammar "$WDIR/hiero/cs.gr" --lm "$WDIR/lms/lm5.bin" \
    --input "$WDIR/cs/test.cs.de" --out "$WDIR/hiero/hc.hyp" --out-nbest "$WDIR/hiero/hc.nbest" \
    --backoff "$WDIR/cs/test.cs.bo" --weights-file "$WDIR/w_dec_h.txt" \
    --pop-limit 300 --max-span 10 --ttable-limit 25 --max-in-edges 28 --nbest 200 --threads 4
rm -f "$WDIR/hiero/cs.gr"

# System 2: PBSMT-Preordered
"$WDIR/bin/decode_pbsmt" --pt "$WDIR/pre/pre.pt" --lm "$WDIR/lms/lm5.bin" \
    --input "$WDIR/pre/test.pre.de" --out "$WDIR/pre/pre.hyp" --out-nbest "$WDIR/pre/pre.nbest" \
    --backoff "$WDIR/cs/test.cs.bo" --weights-file "$WDIR/w_dec_pb.txt" \
    --stack 100 --dl 6 --ttable-limit 20 --beam -7.0 --nbest 150 --threads 4
rm -f "$WDIR/pre/pre.pt"

# System 3: Hiero-Preordered
"$WDIR/bin/decode_hiero" --grammar "$WDIR/hiero/pre.gr" --lm "$WDIR/lms/lm5.bin" \
    --input "$WDIR/pre/test.pre.de" --out "$WDIR/hiero/hp.hyp" --out-nbest "$WDIR/hiero/hp.nbest" \
    --backoff "$WDIR/cs/test.cs.bo" --weights-file "$WDIR/w_dec_h.txt" \
    --pop-limit 300 --max-span 10 --ttable-limit 25 --max-in-edges 28 --nbest 200 --threads 4
rm -f "$WDIR/hiero/pre.gr"

# Rich reranking (6-gram fwd/bwd, class-256/64 7-gram fwd/bwd, OSMs, IBM1, length/surface features)
"$WDIR/bin/rerank" --src "$WDIR/cs/test.cs.de" \
    --in "$WDIR/cs/cs.nbest" --out "$WDIR/cs/cs.rr" \
    --train-src "$WDIR/cs/train.cs.de" --train-tgt "$TR_TGT" \
    --lm6-fwd "$WDIR/lms/lm6_fwd.bin" --lm6-bwd "$WDIR/lms/lm6_bwd.bin" \
    --lm-c256-fwd "$WDIR/lms/lm7_c256_fwd.bin" --lm-c256-bwd "$WDIR/lms/lm7_c256_bwd.bin" \
    --lm-c64-fwd "$WDIR/lms/lm7_c64_fwd.bin" --lm-c64-bwd "$WDIR/lms/lm7_c64_bwd.bin" \
    --osm-lex "$WDIR/cs/cs_osm_lex5.bin" --osm-cls "$WDIR/cs/cs_osm_cls5.bin" \
    --osm-jt "$WDIR/cs/cs_osm_jt6.bin" --osm-bi "$WDIR/cs/cs_osm_bi5.bin" \
    --t-ef "$WDIR/cs/t_ef.cs.bin" --t-fe "$WDIR/cs/t_fe.cs.bin" \
    --src-cls "$WDIR/cls/src256.cs.cls" --tgt-cls256 "$WDIR/cls/tgt256.cls" --tgt-cls64 "$WDIR/cls/tgt64.cls" \
    --min-lex-freq 20 --max-mtu 2 --len-mu 1.04 --len-sig 0.16 --threads 4

"$WDIR/bin/rerank" --src "$WDIR/cs/test.cs.de" \
    --in "$WDIR/hiero/hc.nbest" --out "$WDIR/hiero/hc.rr" \
    --lm6-fwd "$WDIR/lms/lm6_fwd.bin" --lm6-bwd "$WDIR/lms/lm6_bwd.bin" \
    --lm-c256-fwd "$WDIR/lms/lm7_c256_fwd.bin" --lm-c256-bwd "$WDIR/lms/lm7_c256_bwd.bin" \
    --lm-c64-fwd "$WDIR/lms/lm7_c64_fwd.bin" --lm-c64-bwd "$WDIR/lms/lm7_c64_bwd.bin" \
    --t-ef "$WDIR/cs/t_ef.cs.bin" --t-fe "$WDIR/cs/t_fe.cs.bin" \
    --tgt-cls256 "$WDIR/cls/tgt256.cls" --tgt-cls64 "$WDIR/cls/tgt64.cls" \
    --len-mu 1.04 --len-sig 0.16 --threads 4

"$WDIR/bin/rerank" --src "$WDIR/pre/test.pre.de" \
    --in "$WDIR/pre/pre.nbest" --out "$WDIR/pre/pre.rr" \
    --train-src "$WDIR/pre/train.pre.de" --train-tgt "$TR_TGT" \
    --lm6-fwd "$WDIR/lms/lm6_fwd.bin" --lm6-bwd "$WDIR/lms/lm6_bwd.bin" \
    --lm-c256-fwd "$WDIR/lms/lm7_c256_fwd.bin" --lm-c256-bwd "$WDIR/lms/lm7_c256_bwd.bin" \
    --lm-c64-fwd "$WDIR/lms/lm7_c64_fwd.bin" --lm-c64-bwd "$WDIR/lms/lm7_c64_bwd.bin" \
    --osm-lex "$WDIR/pre/pre_osm_lex5.bin" --osm-cls "$WDIR/pre/pre_osm_cls5.bin" \
    --osm-jt "$WDIR/pre/pre_osm_jt6.bin" \
    --t-ef "$WDIR/pre/t_ef.pre.bin" --t-fe "$WDIR/pre/t_fe.pre.bin" \
    --src-cls "$WDIR/cls/src256.cs.cls" --tgt-cls256 "$WDIR/cls/tgt256.cls" --tgt-cls64 "$WDIR/cls/tgt64.cls" \
    --min-lex-freq 20 --max-mtu 2 --len-mu 1.04 --len-sig 0.16 --threads 4

"$WDIR/bin/rerank" --src "$WDIR/pre/test.pre.de" \
    --in "$WDIR/hiero/hp.nbest" --out "$WDIR/hiero/hp.rr" \
    --lm6-fwd "$WDIR/lms/lm6_fwd.bin" --lm6-bwd "$WDIR/lms/lm6_bwd.bin" \
    --lm-c256-fwd "$WDIR/lms/lm7_c256_fwd.bin" --lm-c256-bwd "$WDIR/lms/lm7_c256_bwd.bin" \
    --lm-c64-fwd "$WDIR/lms/lm7_c64_fwd.bin" --lm-c64-bwd "$WDIR/lms/lm7_c64_bwd.bin" \
    --t-ef "$WDIR/pre/t_ef.pre.bin" --t-fe "$WDIR/pre/t_fe.pre.bin" \
    --tgt-cls256 "$WDIR/cls/tgt256.cls" --tgt-cls64 "$WDIR/cls/tgt64.cls" \
    --len-mu 1.04 --len-sig 0.16 --threads 4

echo "[run.sh] 9/9 4-System Tromble Linear MBR consensus decoding -> ${OUT_FILE}..."
"$WDIR/bin/mbr" \
    --sys "$WDIR/cs/cs.rr" "$WDIR/w_cs.txt" \
    --sys "$WDIR/hiero/hc.rr" "$WDIR/w_hc.txt" \
    --sys "$WDIR/pre/pre.rr" "$WDIR/w_pre.txt" \
    --sys "$WDIR/hiero/hp.rr" "$WDIR/w_hp.txt" \
    --params-in "$WDIR/mbr4.params" \
    --out "$OUT_FILE" --max-hyps 200 --threads 4

# Normalize line endings & ensure exact nonempty line count
python3 - "$SRC_TEST" "$OUT_FILE" <<'PYEOF'
import sys
with open(sys.argv[1], encoding='utf-8') as f: in_lines = f.read().splitlines()
with open(sys.argv[2], encoding='utf-8') as f: out_lines = f.read().splitlines()
assert len(out_lines) == len(in_lines), f"Line count mismatch: {len(out_lines)} vs {len(in_lines)}"
fixed = []
for s, o in zip(in_lines, out_lines):
    o = o.replace('\r', '').strip()
    if not o:
        o = s.strip() if s.strip() else "."
    fixed.append(o)
with open(sys.argv[2], "w", encoding='utf-8', newline='\n') as f:
    f.write("\n".join(fixed) + "\n")
print(f"[run.sh] Verified {len(fixed)} nonempty UTF-8 LF lines.")
PYEOF
echo "[run.sh] Complete!"
