#!/usr/bin/env bash
set -euo pipefail

TEST_DIR="${TEST_DIR:-/data/test}"
TRAIN_DIR="${TRAIN_DIR:-/data/train}"
DEV_DIR="${DEV_DIR:-/data/dev}"
OUT_FILE="/output/predictions.en"
THREADS="${NUM_THREADS:-4}"

WORKDIR="$(mktemp -d ./_smt_run.XXXXXX)"
trap 'rm -rf "$WORKDIR"' EXIT

mkdir -p /output "$WORKDIR/bin" "$WORKDIR/cs" "$WORKDIR/r2l" "$WORKDIR/cls" \
         "$WORKDIR/aln" "$WORKDIR/lm" "$WORKDIR/hiero" "$WORKDIR/pt" \
         "$WORKDIR/tune" "$WORKDIR/ens" "$WORKDIR/tmp"

echo "[run.sh] 1/9 Compiling C++20 tools..."
for prog in align_hmm och_cluster build_lm extract_phrases hiero_extract hiero_decode pb_decode_v2 pool_rerank tune_de; do
    g++ -O3 -pthread -std=c++20 "src/${prog}.cpp" -o "$WORKDIR/bin/${prog}"
done

# Prepare disjoint dev subsets: decoder tune (up to 1500) and pool rerank tune (next up to 2500)
if [[ -f "$DEV_DIR/source.de" && -f "$DEV_DIR/reference.en" ]]; then
    N_DEV=$(wc -l < "$DEV_DIR/source.de")
    if (( N_DEV >= 4000 )); then
        sed -n '1,1500p' "$DEV_DIR/source.de" > "$WORKDIR/tune/dec.de"
        sed -n '1,1500p' "$DEV_DIR/reference.en" > "$WORKDIR/tune/dec.en"
        sed -n '1501,4000p' "$DEV_DIR/source.de" > "$WORKDIR/tune/pool.de"
        sed -n '1501,4000p' "$DEV_DIR/reference.en" > "$WORKDIR/tune/pool.en"
    elif (( N_DEV >= 200 )); then
        HALF=$(( N_DEV / 2 ))
        sed -n "1,${HALF}p" "$DEV_DIR/source.de" > "$WORKDIR/tune/dec.de"
        sed -n "1,${HALF}p" "$DEV_DIR/reference.en" > "$WORKDIR/tune/dec.en"
        sed -n "$((HALF+1)),${N_DEV}p" "$DEV_DIR/source.de" > "$WORKDIR/tune/pool.de"
        sed -n "$((HALF+1)),${N_DEV}p" "$DEV_DIR/reference.en" > "$WORKDIR/tune/pool.en"
    else
        cp "$DEV_DIR/source.de" "$WORKDIR/tune/dec.de"
        cp "$DEV_DIR/reference.en" "$WORKDIR/tune/dec.en"
        cp "$DEV_DIR/source.de" "$WORKDIR/tune/pool.de"
        cp "$DEV_DIR/reference.en" "$WORKDIR/tune/pool.en"
    fi
else
    tail -n 2500 "$TRAIN_DIR/source.de" | head -n 1000 > "$WORKDIR/tune/dec.de"
    tail -n 2500 "$TRAIN_DIR/reference.en" | head -n 1000 > "$WORKDIR/tune/dec.en"
    tail -n 1500 "$TRAIN_DIR/source.de" > "$WORKDIR/tune/pool.de"
    tail -n 1500 "$TRAIN_DIR/reference.en" > "$WORKDIR/tune/pool.en"
fi

echo "[run.sh] 2/9 Data-driven unsupervised German compound splitting..."
python3 src/compound_split.py \
    --train_de "$TRAIN_DIR/source.de" \
    --in_files "$TRAIN_DIR/source.de" "$WORKDIR/tune/dec.de" "$WORKDIR/tune/pool.de" "$TEST_DIR/source.de" \
    --out_files "$WORKDIR/cs/train.de" "$WORKDIR/cs/dec.de" "$WORKDIR/cs/pool.de" "$WORKDIR/cs/test.de" \
    --min_part_len 4 --min_part_freq 5 --min_word_len 8 --max_parts 4 --split_ratio 1.0 --use_bridges 1

# Reverse corpora for Right-to-Left Hiero
python3 - "$WORKDIR" <<'PYEOF'
import sys
wd = sys.argv[1]
def rev_f(src, dst):
    with open(src, "r", encoding="utf-8") as fi, open(dst, "w", encoding="utf-8", newline="\n") as fo:
        for l in fi:
            fo.write(" ".join(reversed(l.split())) + "\n")
rev_f(f"{wd}/cs/train.de", f"{wd}/r2l/train_cs.de")
rev_f(f"{wd}/cs/pool.de", f"{wd}/r2l/pool_cs.de")
rev_f(f"{wd}/cs/test.de", f"{wd}/r2l/test_cs.de")
PYEOF
python3 - "$TRAIN_DIR/reference.en" "$WORKDIR/r2l/train.en" <<'PYEOF'
import sys
with open(sys.argv[1], "r", encoding="utf-8") as fi, open(sys.argv[2], "w", encoding="utf-8", newline="\n") as fo:
    for l in fi:
        fo.write(" ".join(reversed(l.split())) + "\n")
PYEOF

echo "[run.sh] 3/9 Unsupervised Och exchange word clustering (K=64, 128, 512)..."
"$WORKDIR/bin/och_cluster" --in "$TRAIN_DIR/reference.en" \
    --out_map "$WORKDIR/cls/en_64.map" --out_corpus "$WORKDIR/cls/en_64.txt" \
    --k 64 --min_freq 3 --iters 10 --seed 42 &
PID1=$!
"$WORKDIR/bin/och_cluster" --in "$TRAIN_DIR/reference.en" \
    --out_map "$WORKDIR/cls/en_128.map" --out_corpus "$WORKDIR/cls/en_128.txt" \
    --k 128 --min_freq 3 --iters 10 --seed 42 &
PID2=$!
"$WORKDIR/bin/och_cluster" --in "$TRAIN_DIR/reference.en" \
    --out_map "$WORKDIR/cls/en_512.map" --out_corpus "$WORKDIR/cls/en_512.txt" \
    --k 512 --min_freq 3 --iters 8 --seed 42 &
PID3=$!
wait "$PID1" "$PID2" "$PID3"

echo "[run.sh] 4/9 Building MKN word & class LMs (forward + reverse)..."
"$WORKDIR/bin/build_lm" --in "$TRAIN_DIR/reference.en" --out "$WORKDIR/lm/en5.bin" --order 5 &
P1=$!
"$WORKDIR/bin/build_lm" --in "$TRAIN_DIR/reference.en" --out "$WORKDIR/lm/en5_rev.bin" --order 5 --reverse 1 &
P2=$!
"$WORKDIR/bin/build_lm" --in "$TRAIN_DIR/reference.en" --out "$WORKDIR/lm/en6.bin" --order 6 &
P3=$!
"$WORKDIR/bin/build_lm" --in "$TRAIN_DIR/reference.en" --out "$WORKDIR/lm/en6_rev.bin" --order 6 --reverse 1 &
P4=$!
wait "$P1" "$P2" "$P3" "$P4"

"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_64.txt" --out "$WORKDIR/lm/c64_8.bin" --order 8 &
P1=$!
"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_64.txt" --out "$WORKDIR/lm/c64_8_rev.bin" --order 8 --reverse 1 &
P2=$!
"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_128.txt" --out "$WORKDIR/lm/c128_7.bin" --order 7 &
P3=$!
"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_128.txt" --out "$WORKDIR/lm/c128_7_rev.bin" --order 7 --reverse 1 &
P4=$!
wait "$P1" "$P2" "$P3" "$P4"

"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_512.txt" --out "$WORKDIR/lm/c512_7.bin" --order 7 &
P1=$!
"$WORKDIR/bin/build_lm" --in "$WORKDIR/cls/en_512.txt" --out "$WORKDIR/lm/c512_7_rev.bin" --order 7 --reverse 1 &
P2=$!
wait "$P1" "$P2"
rm -f "$WORKDIR/cls/en_64.txt" "$WORKDIR/cls/en_128.txt" "$WORKDIR/cls/en_512.txt"

echo "[run.sh] 5/9 Bidirectional HMM alignments (Agreement + fixed-p0)..."
"$WORKDIR/bin/align_hmm" \
    --src "$WORKDIR/cs/train.de" --tgt "$TRAIN_DIR/reference.en" \
    --out "$WORKDIR/aln/cs_agree" --ibm1_iters 5 --hmm_iters 6 \
    --p0 0.20 --fix_p0 1 --agree_lam 1.0 --save_tables 1 --threads "$THREADS"
rm -f "$WORKDIR/aln/cs_agree.inter" "$WORKDIR/aln/cs_agree.union"

"$WORKDIR/bin/align_hmm" \
    --src "$WORKDIR/cs/train.de" --tgt "$TRAIN_DIR/reference.en" \
    --out "$WORKDIR/aln/cs_fp20" --ibm1_iters 5 --hmm_iters 6 \
    --p0 0.20 --fix_p0 1 --save_tables 1 --threads "$THREADS"
rm -f "$WORKDIR/aln/cs_fp20.inter" "$WORKDIR/aln/cs_fp20.union" "$WORKDIR/aln/cs_fp20.gdfa" "$WORKDIR/aln/cs_fp20.lex.f2e" "$WORKDIR/aln/cs_fp20.lex.e2f"

"$WORKDIR/bin/align_hmm" \
    --src "$TRAIN_DIR/source.de" --tgt "$TRAIN_DIR/reference.en" \
    --out "$WORKDIR/aln/un_agree" --ibm1_iters 5 --hmm_iters 6 \
    --p0 0.20 --fix_p0 1 --agree_lam 1.0 --threads "$THREADS"
rm -f "$WORKDIR/aln/un_agree.inter" "$WORKDIR/aln/un_agree.union"

# Reverse alignment for R2L Hiero
python3 - "$WORKDIR/cs/train.de" "$TRAIN_DIR/reference.en" "$WORKDIR/aln/cs_agree.gdfa" "$WORKDIR/r2l/cs_agree.gdfa" <<'PYEOF'
import sys
with open(sys.argv[1], encoding="utf-8") as fs, open(sys.argv[2], encoding="utf-8") as ft, \
     open(sys.argv[3], encoding="utf-8") as fa, open(sys.argv[4], "w", encoding="utf-8", newline="\n") as fo:
    for ls, lt, la in zip(fs, ft, fa):
        S = len(ls.split())
        T = len(lt.split())
        pts = []
        for p in la.split():
            j, i = map(int, p.split("-"))
            pts.append(f"{S - 1 - j}-{T - 1 - i}")
        fo.write(" ".join(pts) + "\n")
PYEOF

echo "[run.sh] 6/9 Extracting Hiero SCFG grammars & PBSMT phrase table..."
"$WORKDIR/bin/hiero_extract" \
    --src "$WORKDIR/cs/train.de" --tgt "$TRAIN_DIR/reference.en" \
    --aln "$WORKDIR/aln/cs_agree.gdfa" \
    --lex_f2e "$WORKDIR/aln/cs_agree.lex.f2e" --lex_e2f "$WORKDIR/aln/cs_agree.lex.e2f" \
    --out "$WORKDIR/hiero/g_cs_agree.bin" --tmp "$WORKDIR/tmp/h1" \
    --top_k 20 --min_cnt_abs 4 --min_cnt_lex 1 --threads "$THREADS"
rm -rf "$WORKDIR/tmp/h1"

"$WORKDIR/bin/hiero_extract" \
    --src "$WORKDIR/r2l/train_cs.de" --tgt "$WORKDIR/r2l/train.en" \
    --aln "$WORKDIR/r2l/cs_agree.gdfa" \
    --lex_f2e "$WORKDIR/aln/cs_agree.lex.f2e" --lex_e2f "$WORKDIR/aln/cs_agree.lex.e2f" \
    --out "$WORKDIR/hiero/g_cs_agree_r2l.bin" --tmp "$WORKDIR/tmp/h2" \
    --top_k 20 --min_cnt_abs 4 --min_cnt_lex 1 --threads "$THREADS"
rm -rf "$WORKDIR/tmp/h2" "$WORKDIR/r2l/train_cs.de" "$WORKDIR/r2l/train.en" "$WORKDIR/r2l/cs_agree.gdfa"

"$WORKDIR/bin/hiero_extract" \
    --src "$TRAIN_DIR/source.de" --tgt "$TRAIN_DIR/reference.en" \
    --aln "$WORKDIR/aln/un_agree.gdfa" \
    --lex_f2e "$WORKDIR/aln/un_agree.lex.f2e" --lex_e2f "$WORKDIR/aln/un_agree.lex.e2f" \
    --out "$WORKDIR/hiero/g_un_agree.bin" --tmp "$WORKDIR/tmp/h3" \
    --top_k 20 --min_cnt_abs 4 --min_cnt_lex 1 --threads "$THREADS"
rm -rf "$WORKDIR/tmp/h3" "$WORKDIR/aln/un_agree.gdfa" "$WORKDIR/aln/un_agree.lex.f2e" "$WORKDIR/aln/un_agree.lex.e2f"

"$WORKDIR/bin/extract_phrases" \
    --src "$WORKDIR/cs/train.de" --tgt "$TRAIN_DIR/reference.en" \
    --aln "$WORKDIR/aln/cs_agree.gdfa" \
    --lex_f2e "$WORKDIR/aln/cs_agree.lex.f2e" --lex_e2f "$WORKDIR/aln/cs_agree.lex.e2f" \
    --out "$WORKDIR/pt/pt_cs_agree.bin" --tmp "$WORKDIR/tmp/p1" \
    --max_len 7 --top_k 30 --threads "$THREADS"
rm -rf "$WORKDIR/tmp/p1" "$WORKDIR/aln/cs_agree.gdfa" "$WORKDIR/aln/cs_agree.lex.f2e" "$WORKDIR/aln/cs_agree.lex.e2f"

echo "[run.sh] 7/9 Derivative-free tuning of Hiero & PBSMT decoders..."
echo "0.5,2.2,-0.1,-0.25,0.35,0.2,0.35,0.2,0.0,0.0,1.2,3.0,0.4" > "$WORKDIR/tune/wh0.txt"
NB_H=""
for it in 1 2 3; do
    prev=$((it - 1))
    "$WORKDIR/bin/hiero_decode" \
        --gram "$WORKDIR/hiero/g_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
        --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
        --in "$WORKDIR/cs/dec.de" --out "$WORKDIR/tune/h_out_${it}.en" \
        --nbest_out "$WORKDIR/tune/h_nb_${it}.txt" --nbest 80 \
        --weights_file "$WORKDIR/tune/wh${prev}.txt" \
        --max_span 10 --cube_pop 120 --cell_limit 50 --max_rules 15 --threads "$THREADS"
    NB_H="$NB_H --nbest $WORKDIR/tune/h_nb_${it}.txt"
    "$WORKDIR/bin/tune_de" --ref "$WORKDIR/tune/dec.en" $NB_H \
        --init_file "$WORKDIR/tune/wh${prev}.txt" --out "$WORKDIR/tune/wh${it}.txt" \
        --nfeats 13 --lm_idx 0 --wp_idx 1 --pp_idx 2 --pop 36 --gens 80 --dirs 60 --seed $((500 + it))
done

echo "0.5,2.2,0.1,0.12,0.38,0.18,0.28,0.18,0.45,0.2,0.15,0.15,0.9,0.2,0.15,0.2,2.0,2.5,0.55,0.05" > "$WORKDIR/tune/wp0.txt"
NB_P=""
for it in 1 2 3; do
    prev=$((it - 1))
    "$WORKDIR/bin/pb_decode_v2" \
        --pt "$WORKDIR/pt/pt_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
        --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
        --in "$WORKDIR/cs/dec.de" --out "$WORKDIR/tune/p_out_${it}.en" \
        --nbest_out "$WORKDIR/tune/p_nb_${it}.txt" --nbest 80 \
        --weights_file "$WORKDIR/tune/wp${prev}.txt" \
        --stack 100 --dl 10 --max_opts 12 --beam 6.5 --threads "$THREADS"
    NB_P="$NB_P --nbest $WORKDIR/tune/p_nb_${it}.txt"
    "$WORKDIR/bin/tune_de" --ref "$WORKDIR/tune/dec.en" $NB_P \
        --init_file "$WORKDIR/tune/wp${prev}.txt" --out "$WORKDIR/tune/wp${it}.txt" \
        --nfeats 20 --lm_idx 0 --wp_idx 1 --pp_idx 2 --pop 36 --gens 80 --dirs 60 --seed $((300 + it))
done

echo "[run.sh] 8/9 Decoding all 4 diverse systems on pool_tune & test..."
# System 0: Hiero-CS-Agree (Forward)
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/cs/pool.de" --out "$WORKDIR/ens/ha_pool.en" --nbest_out "$WORKDIR/ens/ha_pool.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/cs/test.de" --out "$WORKDIR/ens/ha_test.en" --nbest_out "$WORKDIR/ens/ha_test.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
rm -f "$WORKDIR/hiero/g_cs_agree.bin"

# System 1: Hiero-CS-Agree-R2L (Right-to-Left Reverse)
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_cs_agree_r2l.bin" --lm "$WORKDIR/lm/en5_rev.bin" \
    --cls_lm "$WORKDIR/lm/c128_7_rev.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/r2l/pool_cs.de" --out "$WORKDIR/ens/hr_pool_r.en" --nbest_out "$WORKDIR/ens/hr_pool_r.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_cs_agree_r2l.bin" --lm "$WORKDIR/lm/en5_rev.bin" \
    --cls_lm "$WORKDIR/lm/c128_7_rev.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/r2l/test_cs.de" --out "$WORKDIR/ens/hr_test_r.en" --nbest_out "$WORKDIR/ens/hr_test_r.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
rm -f "$WORKDIR/hiero/g_cs_agree_r2l.bin" "$WORKDIR/lm/en5_rev.bin"

python3 - "$WORKDIR" <<'PYEOF'
import sys
wd = sys.argv[1]
for sp in ["pool", "test"]:
    with open(f"{wd}/ens/hr_{sp}_r.nb", "r", encoding="utf-8") as fi, \
         open(f"{wd}/ens/hr_{sp}.nb", "w", encoding="utf-8", newline="\n") as fo:
        for l in fi:
            p = l.rstrip("\n").split(" ||| ")
            p[1] = " ".join(reversed(p[1].split()))
            fo.write(" ||| ".join(p) + "\n")
PYEOF
rm -f "$WORKDIR/ens/hr_pool_r.nb" "$WORKDIR/ens/hr_test_r.nb"

# System 2: Hiero-Unsplit-Agree
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_un_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/tune/pool.de" --out "$WORKDIR/ens/hu_pool.en" --nbest_out "$WORKDIR/ens/hu_pool.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
"$WORKDIR/bin/hiero_decode" --gram "$WORKDIR/hiero/g_un_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$TEST_DIR/source.de" --out "$WORKDIR/ens/hu_test.en" --nbest_out "$WORKDIR/ens/hu_test.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wh3.txt" --max_span 12 --cube_pop 150 --cell_limit 55 --max_rules 18 --threads "$THREADS"
rm -f "$WORKDIR/hiero/g_un_agree.bin"

# System 3: PBSMT-CS-Agree v2
"$WORKDIR/bin/pb_decode_v2" --pt "$WORKDIR/pt/pt_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/cs/pool.de" --out "$WORKDIR/ens/pa_pool.en" --nbest_out "$WORKDIR/ens/pa_pool.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wp3.txt" --stack 150 --dl 10 --max_opts 15 --beam 7.5 --threads "$THREADS"
"$WORKDIR/bin/pb_decode_v2" --pt "$WORKDIR/pt/pt_cs_agree.bin" --lm "$WORKDIR/lm/en5.bin" \
    --cls_lm "$WORKDIR/lm/c128_7.bin" --cls_map "$WORKDIR/cls/en_128.map" \
    --in "$WORKDIR/cs/test.de" --out "$WORKDIR/ens/pa_test.en" --nbest_out "$WORKDIR/ens/pa_test.nb" --nbest 120 \
    --weights_file "$WORKDIR/tune/wp3.txt" --stack 150 --dl 10 --max_opts 15 --beam 7.5 --threads "$THREADS"
rm -f "$WORKDIR/pt/pt_cs_agree.bin" "$WORKDIR/lm/en5.bin"

echo "[run.sh] 9/9 Pooled 30-feature super-reranking + tuning + final prediction..."
"$WORKDIR/bin/pool_rerank" \
    --src "$WORKDIR/cs/pool.de" \
    --nb0 "$WORKDIR/ens/ha_pool.nb" --nb1 "$WORKDIR/ens/hr_pool.nb" \
    --nb2 "$WORKDIR/ens/hu_pool.nb" --nb3 "$WORKDIR/ens/pa_pool.nb" \
    --lm6 "$WORKDIR/lm/en6.bin" --lm6_rev "$WORKDIR/lm/en6_rev.bin" \
    --c64_map "$WORKDIR/cls/en_64.map" --c64_lm "$WORKDIR/lm/c64_8.bin" --c64_rev "$WORKDIR/lm/c64_8_rev.bin" \
    --c128_map "$WORKDIR/cls/en_128.map" --c128_lm "$WORKDIR/lm/c128_7.bin" --c128_rev "$WORKDIR/lm/c128_7_rev.bin" \
    --c512_map "$WORKDIR/cls/en_512.map" --c512_lm "$WORKDIR/lm/c512_7.bin" --c512_rev "$WORKDIR/lm/c512_7_rev.bin" \
    --ag_ef "$WORKDIR/aln/cs_agree.hmm_t.f2e" --ag_fe "$WORKDIR/aln/cs_agree.hmm_t.e2f" \
    --fp_ef "$WORKDIR/aln/cs_fp20.hmm_t.f2e" --fp_fe "$WORKDIR/aln/cs_fp20.hmm_t.e2f" \
    --out "$WORKDIR/ens/pool_tune.txt" --max_per_sys 80 --max_pool 220 --threads "$THREADS"

"$WORKDIR/bin/pool_rerank" \
    --src "$WORKDIR/cs/test.de" \
    --nb0 "$WORKDIR/ens/ha_test.nb" --nb1 "$WORKDIR/ens/hr_test.nb" \
    --nb2 "$WORKDIR/ens/hu_test.nb" --nb3 "$WORKDIR/ens/pa_test.nb" \
    --lm6 "$WORKDIR/lm/en6.bin" --lm6_rev "$WORKDIR/lm/en6_rev.bin" \
    --c64_map "$WORKDIR/cls/en_64.map" --c64_lm "$WORKDIR/lm/c64_8.bin" --c64_rev "$WORKDIR/lm/c64_8_rev.bin" \
    --c128_map "$WORKDIR/cls/en_128.map" --c128_lm "$WORKDIR/lm/c128_7.bin" --c128_rev "$WORKDIR/lm/c128_7_rev.bin" \
    --c512_map "$WORKDIR/cls/en_512.map" --c512_lm "$WORKDIR/lm/c512_7.bin" --c512_rev "$WORKDIR/lm/c512_7_rev.bin" \
    --ag_ef "$WORKDIR/aln/cs_agree.hmm_t.f2e" --ag_fe "$WORKDIR/aln/cs_agree.hmm_t.e2f" \
    --fp_ef "$WORKDIR/aln/cs_fp20.hmm_t.f2e" --fp_fe "$WORKDIR/aln/cs_fp20.hmm_t.e2f" \
    --out "$WORKDIR/ens/pool_test.txt" --max_per_sys 80 --max_pool 220 --threads "$THREADS"

echo "0.5,0.4,0.3,0.2,1.0,0.8,0.6,0.4,4.0,0.5,0.2,0.2,0.2,0.5,0.2,0.3,0.2,0.5,0.6,0.3,0.3,0.4,0.2,2.0,0.2,2.0,0.2,0.2,0.2,0.2" > "$WORKDIR/tune/wpool0.txt"
"$WORKDIR/bin/tune_de" --ref "$WORKDIR/tune/pool.en" \
    --nbest "$WORKDIR/ens/pool_tune.txt" \
    --init_file "$WORKDIR/tune/wpool0.txt" \
    --out "$WORKDIR/tune/wpool_final.txt" \
    --nfeats 30 --lm_idx 9 --wp_idx 8 --pp_idx 8 --fix_lm 0 \
    --pop 50 --gens 120 --dirs 100 --max_cands 220 --seed 123

# Write final top-1 predictions with strict format validation!
python3 - "$TEST_DIR/source.de" "$WORKDIR/ens/pool_test.txt" "$WORKDIR/tune/wpool_final.txt" "$WORKDIR/ens/ha_test.en" "$OUT_FILE" <<'PYEOF'
import sys
src_p, nb_p, w_p, fb_p, out_p = sys.argv[1:6]
with open(src_p, "r", encoding="utf-8") as f:
    n_src = sum(1 for _ in f)
with open(w_p, "r", encoding="utf-8") as f:
    W = [float(x) for x in f.read().strip().split(",")]
with open(fb_p, "r", encoding="utf-8") as f:
    fb = [l.rstrip("\r\n") for l in f]

best = {}
with open(nb_p, "r", encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split(" ||| ")
        if len(p) < 3:
            continue
        sid = int(p[0])
        fv = [float(x) for x in p[2].split()]
        sc = sum(a * b for a, b in zip(W, fv))
        if sid not in best or sc > best[sid][0]:
            best[sid] = (sc, p[1])

fixed_empty = 0
with open(out_p, "w", encoding="utf-8", newline="\n") as f:
    for i in range(n_src):
        if i in best and best[i][1].strip():
            f.write(best[i][1].strip() + "\n")
        elif i < len(fb) and fb[i].strip():
            f.write(fb[i].strip() + "\n")
            fixed_empty += 1
        else:
            f.write(".\n")
            fixed_empty += 1
print(f"[run.sh] Wrote {n_src} lines to {out_p} (fallback={fixed_empty})")
PYEOF
