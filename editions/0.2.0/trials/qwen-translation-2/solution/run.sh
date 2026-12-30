#!/bin/bash
set -e
cd "$(dirname "$0")"
TEST_DIR="${TEST_DIR:-/data/test}"
mkdir -p model bin /output
CXX="g++ -O3 -march=native -std=c++17 -pthread"
$CXX -o bin/align src/align.cpp
$CXX -o bin/extract src/extract.cpp
$CXX -o bin/lm src/lm.cpp
$CXX -o bin/decode src/decode.cpp
# assemble training data (train + dev labels if available)
cat /data/train/source.de > model/all.de
cat /data/train/reference.en > model/all.en
if [ -f /data/dev/source.de ] && [ -f /data/dev/reference.en ]; then
  cat /data/dev/source.de >> model/all.de
  cat /data/dev/reference.en >> model/all.en
fi
./bin/align model/all.de model/all.en model/deen 5 > logs_a1.txt 2>&1 &
P1=$!
./bin/align model/all.en model/all.de model/ende 5 > logs_a2.txt 2>&1 &
P2=$!
wait $P1 $P2
./bin/extract model/all.de model/all.en model/deen.aln model/ende.aln model/deen.ttable model/ende.ttable model/phrases.bin 7 > logs_ex.txt 2>&1
./bin/lm model/lm5.bin model/deen.tvocab model/all.en > logs_lm.txt 2>&1
cp weights.txt model/weights.txt
./bin/decode "$TEST_DIR/source.de" /output/predictions.en --threads 4 --beam 150 --dl 1 > logs_dec.txt 2>&1
