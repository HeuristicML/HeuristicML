#!/bin/bash
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=4 OMP_STACKSIZE=48M
unset SEG STEMS SECONDARY AUX
IN=${TEST_DIR:-/data/test}
mkdir -p /output
# Shared C++ utilities, no dependencies other than the compiler and OpenMP.
printf '%s\n' align normal cluster lms tm joint tags reorder context decode extract risk | xargs -n1 -P3 bash -c 'g++ -O3 -ffast-math -std=c++17 -fopenmp -march=native "$0.cpp" -o "$0"'
# Global decoder coefficients selected by BLEU line search on development n-best lists
# (see mert.cpp). All word-, sentence- and phrase-specific models are built below.
cat > decoder.weights <<'PARAM'
1 0.476113 0.969109 0.873 0.585919 0.555828 3.06766 1.88674 0.0394527 0.30993 0.259993 -3.45936 -1.62115 0.154786 1.32378 0.220639 0.468057 1.5472 0.427673 0.65895 0.672895 0.221089 0.169826 0.482095 0.244863 0.24673 -0.607518
PARAM
# Risk / model blend chosen on cross-fitted development estimates
cat > risk.weights <<'PARAM'
1 0.035 0.055 9 0 7.35 0 0 0 0.32
PARAM
# First alignment for compound splitting and detection of inflectional analogies.
./align 10
./normal /data/dev "$IN"
export SEG=1
./cluster
./lms
# All translation models use the training parallel corpus. Fit a risk calibrator
# on the development outputs from those models, and apply to the requested input.
function lists {
  local dir=$1 out=$2
  if [ "$out" = "${sys}_dev" ]; then
    ./tags "$dir"
    ./reorder "$trees" "$draws"
  else
    ./tags "$dir"
  fi
  ./context "$dir" "$bag"
  ./decode "$dir" 0 0 "$beam" "$nbest" 15 23 decoder.weights "$out" 8 "$samples" "$temp"
  if [ "$out" = "${sys}_dev" ]; then
    ./extract "$dir" "$out" decoder.weights calibrate
  else
    ./extract "$dir" "$out" decoder.weights
  fi
  rm -f "$out.pool"
}
function system_lists {
  sys=$1
  if [ "$sys" = a ]; then
    export STEMS=1
    ./align 11
    ./joint 4
    trees=62 draws=2050000 bag=72 beam=210 nbest=310 samples=420 temp=.55
  else
    unset STEMS
    export SECONDARY=1
    ./align 10
    ./joint 2
    trees=54 draws=1550000 bag=52 beam=175 nbest=230 samples=320 temp=.52
  fi
  ./tm /data/dev "$IN"
  lists /data/dev "${sys}_dev"
  lists "$IN" "${sys}_in"
  echo "completed $sys after ${SECONDS}s" >&2
}
system_lists a
system_lists b
AUX=b_dev ./risk fit a_dev 92 1220000
AUX=b_in ./risk apply a_in risk.weights /output/predictions.en
echo "finished after ${SECONDS}s" >&2
