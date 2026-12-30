#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p /output
g++ -O3 -march=native -std=c++17 -o smt smt.cpp
# Phrase-based SMT: IBM1 EM + HMM (Baum-Welch) alignment, grow-diag symmetrization,
# phrase extraction, 5-gram modified Kneser-Ney LM, stack decoder. Weights tuned on dev BLEU.
USE_DEV="${USE_DEV:-1}" USEHMM="${USEHMM:-1}" HMMITERS="${HMMITERS:-5}" SYM="${SYM:-1}" LEXMODE="${LEXMODE:-0}" \
BEAM="${BEAM:-100}" THRESH="${THRESH:-20}" DISTLIM="${DISTLIM:-0}" TOPK="${TOPK:-20}" MAXSRC="${MAXSRC:-7}" \
./smt
