#!/bin/bash
set -euo pipefail
source ./env
export TEST_DIR=${TEST_DIR:-/data/test}
export STOP_TIME=$(( $(date +%s) + 3510 ))
export KF=3 NB=286 HR=3 NR=320 NTEST=340
# Always rebuild from the sources and supplied samples.
bash bu ss hog svm pack fisher pool regress
echo "compiled $SECONDS"
python detect.py
python hmodel.py
echo "proposals and HOG models $SECONDS"
python fvec.py
python bank.py tr
echo "FV training archive $SECONDS"
# Training can optionally share a common discovery pass for hard negatives
# if extraction has taken an unusually large fraction of the time budget.
export QUICK=0
if (( SECONDS > 1500 )); then export QUICK=1; fi
python fmodel.py
rm -f tr.bin
echo "FV models $SECONDS"
python bank.py te
python context.py
echo "detection and scene context $SECONDS"
python rescore.py
echo "done $SECONDS"
