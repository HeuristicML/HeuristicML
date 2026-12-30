import os, sys, time, json, argparse, ctypes
import numpy as np
from voc_utils import (
    CLASSES, load_split_labeled, load_split_unlabeled, load_rgb,
    generate_proposals_for_items, fit_fv_codebook, extract_boxes_fv,
    score_boxes_fv, solve_weighted_dual_ridge, iou_matrix,
    nms_greedy, write_voc_predictions, load_feat_lib
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "final"], default="val")
    parser.add_argument("--test-dir", default="/data/dev/input")
    parser.add_argument("--out-dir", default="/output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    rng = np.random.RandomState(args.seed)

    if args.mode == "val":
        train_items = load_split_labeled("/data/train")
        test_items = load_split_labeled("/data/dev")
    else:
        train_items = load_split_labeled("/data/train") + load_split_labeled("/data/dev")
        test_items = load_split_unlabeled(args.test_dir)
    print(f"Loaded train={len(train_items)}, test={len(test_items)} ({time.time()-t_start:.1f}s)", flush=True)

    # 1. Proposals
    t0 = time.time()
    tr_props, tr_pfeats = generate_proposals_for_items(train_items, max_boxes=1000, quality=0, chunk=128)
    te_props, te_pfeats = generate_proposals_for_items(test_items, max_boxes=1000, quality=0, chunk=128)
    print(f"Proposals done in {time.time()-t0:.1f}s (avg tr={np.mean([len(p) for p in tr_props]):.0f}, te={np.mean([len(p) for p in te_props]):.0f})", flush=True)

    # 2. Fit RootSIFT Fisher Vector codebook (K=32, d=48, 1st+2nd => F=3072, spm 1x1+2x2 => D=15360)
    t0 = time.time()
    cb = fit_fv_codebook(
        train_items, stride=8, bin_sizes=[4, 6, 8], desc_type=0, norm_mode=0,
        min_weight=15.0, d_pca=48, K=32, max_imgs=400, max_per_img=250, seed=args.seed
    )
    print(f"FV codebook fit in {time.time()-t0:.1f}s (n_samples={cb['n_samples']}, d_pca={cb['d_pca']}, K={cb['K']})", flush=True)

    use_var = 1; top_m = 5; spm_mode = 1; alpha = 0.5
    D = load_feat_lib().get_spm_blocks(spm_mode) * cb["K"] * cb["d_pca"] * (2 if use_var else 1)
    C = len(CLASSES)
    print(f"FV dim D={D}", flush=True)

    # 3. Round 0 training: shared matrix of all GT boxes + 3 random neg proposals per train image
    t0 = time.time()
    r0_boxes = []
    r0_labels = [] # list of (is_gt, cls_id_or_-1, img_idx)
    for i, it in enumerate(train_items):
        gt_b = it["boxes"][it["diff"] == 0]
        gt_c = it["cls"][it["diff"] == 0]
        p = tr_props[i]
        # pick 3 random low-IoU proposals
        if len(p) > 0:
            if len(gt_b) > 0:
                ious = iou_matrix(p, gt_b).max(axis=1)
                bg_idx = np.where(ious < 0.3)[0]
            else:
                bg_idx = np.arange(len(p))
            take = rng.choice(bg_idx, size=min(3, len(bg_idx)), replace=False) if len(bg_idx) > 0 else np.array([], dtype=int)
            neg_b = p[take]
        else:
            neg_b = np.zeros((0, 4), dtype=np.float32)
        b_i = np.vstack([gt_b, neg_b]) if len(gt_b) or len(neg_b) else np.zeros((0, 4), dtype=np.float32)
        r0_boxes.append(b_i)
        lbls = [(1, int(c), i) for c in gt_c] + [(0, -1, i) for _ in range(len(neg_b))]
        r0_labels.append(lbls)

    # Extract features for Round 0 (original only for fast baseline)
    r0_feats = extract_boxes_fv(train_items, r0_boxes, cb, use_var, top_m, spm_mode, alpha, flip=False, chunk=128)
    X_all = np.vstack([f for f in r0_feats if len(f) > 0]).astype(np.float32)
    meta = [m for sub in r0_labels for m in sub]
    meta_cls = np.array([m[1] for m in meta], dtype=np.int32)
    meta_isgt = np.array([m[0] for m in meta], dtype=np.int32)
    print(f"Round 0 features extracted: X={X_all.shape} in {time.time()-t0:.1f}s", flush=True)

    # One shared Gram matrix solve for ALL 20 classes simultaneously!
    t0 = time.time()
    n0 = len(X_all)
    # Build Y (n0 x 20): +1 for pos of class c, 0 for other
    # Note: fast multi-output dual Ridge with uniform weights!
    Y0 = np.zeros((n0, C), dtype=np.float64)
    for c in range(C):
        Y0[meta_cls == c, c] = 1.0
    mu0 = X_all.mean(axis=0)
    Xc = X_all - mu0
    Kmat = (Xc @ Xc.T).astype(np.float64)
    # Wait: use balanced positive/negative ridge via per-class solve? Actually n0 is ~13800 -> too big!
    # Subsample negatives? No, keep all ~6300 GT + 1500 bg = ~7800!
    print(f"Wait n0={n0}; using exact per-class balanced sub-Gram solve", flush=True)
    del Kmat, Xc
    bg_all = np.where(meta_isgt == 0)[0]
    W0 = np.zeros((C, D), dtype=np.float32)
    b0 = np.zeros(C, dtype=np.float32)
    for c in range(C):
        pos_idx = np.where(meta_cls == c)[0]
        # Negative = random 2000 from other-class GT + bg
        other_idx = np.where(meta_cls != c)[0]
        neg_sel = rng.choice(other_idx, size=min(2500, len(other_idx)), replace=False)
        sel = np.concatenate([pos_idx, neg_sel])
        y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_sel))])
        sw = np.concatenate([np.full(len(pos_idx), 10.0 / max(1, len(pos_idx)) * 100.0),
                             np.ones(len(neg_sel))])
        wc, bc = solve_weighted_dual_ridge(X_all[sel], y, sample_w=sw, lam=1.0)
        W0[c] = wc
        b0[c] = bc
    print(f"Round 0 solved 20 classes in {time.time()-t0:.1f}s", flush=True)

    # 4. Score test images and evaluate
    t0 = time.time()
    te_scores = score_boxes_fv(test_items, te_props, cb, W0, b0, use_var, top_m, spm_mode, alpha, flip=False, chunk=64)
    print(f"Scored {len(test_items)} test images in {time.time()-t0:.1f}s", flush=True)

    dets_by_class = [[] for _ in range(C)]
    for i in range(len(test_items)):
        p = te_props[i]
        sc = te_scores[i]
        for c in range(C):
            keep = nms_greedy(p, sc[:, c], iou_thr=0.35, max_keep=30)
            dets_by_class[c].append((p[keep], sc[keep, c]))

    write_voc_predictions(args.out_dir, test_items, dets_by_class, max_total_per_class=40000)
    print(f"TOTAL TIME: {time.time()-t_start:.1f}s", flush=True)

if __name__ == "__main__":
    main()
