#!/bin/bash
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
TRAIN_DIRS="/data/train"
if [ -d /data/dev/Annotations ] && [ -d /data/dev/input ]; then
  TRAIN_DIRS="/data/train,/data/dev"
fi
rm -rf /tmp/det_a /tmp/det_b /tmp/model_a.pkl /tmp/model_b.pkl
python fit_v2.py --train_dirs "$TRAIN_DIRS" --out /tmp/model_a.pkl \
  --cache_images 2100 --stage1_images 800 --cand_images 1300 \
  --neg_stage1 500 --cand_neg_fit 4000 --lam_stage1 0.02 --lam_stage2 0.08 --wneg2 2.0 --nproc 4
python fit_v2.py --train_dirs "$TRAIN_DIRS" --out /tmp/model_b.pkl \
  --cache_images 2500 --stage1_images 800 --cand_images 1700 \
  --neg_stage1 500 --cand_neg_fit 4000 --lam_stage1 0.02 --lam_stage2 0.08 --wneg2 2.0 --nproc 4
TEST="${TEST_DIR:-/data/test}"
python predict_cascade.py --model /tmp/model_a.pkl --input_dir "$TEST" --out_dir /tmp/det_a \
  --k_level 30 --cand_keep 80 --cand_nms 0.45 --nms 0.45 --class_cap 50 --use_calib 0 --nproc 4
python predict_cascade.py --model /tmp/model_b.pkl --input_dir "$TEST" --out_dir /tmp/det_b \
  --k_level 30 --cand_keep 80 --cand_nms 0.45 --nms 0.45 --class_cap 50 --use_calib 0 --nproc 4
python fuse_out.py --dirs /tmp/det_a,/tmp/det_b --out_dir /output --nms 0.45 --cap 50 --nproc 4
