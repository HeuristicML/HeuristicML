#!/bin/bash
set -euo pipefail
source ./env
export TEST_DIR=${TEST_DIR:-/data/test}
export STOP_TIME=$(( $(date +%s) + 3510 ))
export KF=3 NB=286 HR=3 NR=320 NTEST=340
# Use the shared hard-negative discovery pass to leave time for the new
# solvers. All the final classifiers still get separate out-of-fold fits.
export QUICK=1

prepare() {
  bash bu ss hog rank pack fisher pool regress
  echo "compiled $SECONDS"
  python detect.py
  python hmodel.py
  echo "proposals and HOG models $SECONDS"
  python fvec.py
  echo "codebooks $SECONDS"
}

fit_regions() {
  python bank.py tr
  echo "FV training archive $SECONDS"
  python fmodel.py
  rm -f tr.bin
  echo "FV models $SECONDS"
}

detect() {
  python bank.py te
  python context.py
  echo "detection and scene context $SECONDS"
  python rescore.py
  echo "done $SECONDS"
}

prepare
fit_regions
detect
