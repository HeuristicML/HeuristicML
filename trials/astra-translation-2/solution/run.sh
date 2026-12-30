#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
bash compile.sh

# Scalar hyperparameters chosen on development data. Translation scores
# are log-linear, with f_ overriding a search weight at final rescoring.
./smt test morph sk=96 tk=128 high=1.2 grow=.95 final=.55 fallback \
  rtrees=96 rsamples=900000 rleaf=15 rmtry=18 \
  lplus ltrees=64 lmtry=14 lmin=100 lsamples=125000 \
  analogy delete nullw=-2.5 rare=1 spelling=.25 synth=-1.85 \
  beam=280 d=12 nb=560 nopt=32 \
  ef=.85 fe=.77 lef=.47 lfe=.39 wp=2.87 pp=.76 dist=.085 \
  ob=.36 of=.32 single=-1.77 unk=-3 clm=.38 unig=-.185 \
  cross=1.5 cbias=1.4 icross=.2 sel=1.28 \
  basic reverse bilm=15 adv=5 ops=2058 channel adj gtrees=54 \
  joint=6 jtrees=38 present=110 ptrees=34 topicmodel near topk=600 \
  f_ef=.62 f_fe=.9 f_lef=.65 f_lfe=.48 f_wp=1.81 f_dist=.055 \
  f_ob=.31 f_of=.25 f_single=-2 f_clm=.39 f_unig=-.16 \
  f_cross=1.45 f_cbias=1.65 f_icross=.15 f_sel=1.7 \
  mbr=.04 rev=.04 bi=.16 bc=-.02 bis=.05 bcs=.06 del=.27 ins=-.03 \
  ax=-.02 ay=.20 shape=-.08 f_extra=.05 hxy=.13 gap=.38 \
  f_xmarg=.05 f_discount=-.07 f_rare=1.25 f_synth=-2 f_spelling=.33 \
  osmc=.1 rosmc=.095 backbcs=.06 lmix=.15 fact=.4 clmix=.27 \
  pres=.32 pbase=-.07 jy=.48 jx=.38 assoc=.2 topic2=.075 retrieve=.44 repeat=.18 \
  near1=.10 near2=.36 near3=.03 nearL=.4 nearT=.16
