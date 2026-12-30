#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TEST_DIR="${TEST_DIR:-/data/test}"
export USE_DEV="${USE_DEV:-1}"
export OUT_DIR="${OUT_DIR:-/output}"
mkdir -p "$OUT_DIR"

if [ -n "${GRAM_DIR:-}" ]; then
  export OPENBLAS_NUM_THREADS=4
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4
  python3 "$SCRIPT_DIR/solve_and_rank.py"
else
  TMP_GRAMS="$(mktemp -d /tmp/flickr_grams.XXXXXX)"
  trap 'rm -rf "$TMP_GRAMS"' EXIT
  export GRAM_DIR="$TMP_GRAMS"
  export GRAM_TE_SUFFIX="te"
  # Phase 1: Parallel visual feature extraction (1 BLAS thread per worker -> zero contention!)
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$SCRIPT_DIR/extract_all.py"
  # Phase 2: Full-rank multi-kernel cross-modal solving & joint inference (4 BLAS threads!)
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 "$SCRIPT_DIR/solve_and_rank.py"
fi
