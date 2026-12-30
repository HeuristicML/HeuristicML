import os
import sys
import time
import math
import json
import argparse
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import cv2
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_utils as du
import cvcore as cvc
import features as ft
import models as md


def generate_proposals_img(rgb, ss_dim=280, ss_mode=1, ss_max=900, eb_dim=320, eb_max=400):
    ss = cvc.selective_search(rgb, work_max_dim=ss_dim, mode=ss_mode, max_out=ss_max)
    mag, ori = cvc.compute_color_edge_map(rgb)
    eb = cvc.edge_boxes(mag, ori, work_max_dim=eb_dim, alpha=0.65, beta=0.75, min_score=0.005, max_out=eb_max)
    if len(eb) > 0 and len(ss) > 0:
        eb_pad = np.empty((len(eb), 6), dtype=np.float32)
        eb_pad[:, :5] = eb
        eb_pad[:, 5] = 0.0  # count=0 marks EdgeBoxes origin
        props = np.vstack([ss, eb_pad])
    elif len(ss) > 0:
        props = ss
    elif len(eb) > 0:
        props = np.empty((len(eb), 6), dtype=np.float32)
        props[:, :5] = eb
        props[:, 5] = 0.0
    else:
        H, W, _ = rgb.shape
        props = np.array([[1.0, 1.0, float(W), float(H), 1.0, 1.0]], dtype=np.float32)
    return props, mag, ori


def make_image_folds(records, n_folds=5, seed=42):
    """Stratified-ish fold assignment balancing rare classes across folds."""
    rng = np.random.default_rng(seed)
    N = len(records)
    folds = np.zeros(N, dtype=np.int32)
    cls_counts = np.zeros((n_folds, du.NUM_CLASSES), dtype=np.float64)
    # Assign images sorted by rarest class present
    img_cls_tot = np.zeros(du.NUM_CLASSES, dtype=np.float64)
    for r in records:
        for l, d in zip(r["labels"], r["difficult"]):
            if d == 0:
                img_cls_tot[l] += 1
    order = list(range(N))
    rng.shuffle(order)
    order.sort(key=lambda i: min([img_cls_tot[l] for l, d in zip(records[i]["labels"], records[i]["difficult"]) if d == 0] or [1e9]))
    fold_sizes = np.zeros(n_folds, dtype=np.int32)
    for i in order:
        labs = [l for l, d in zip(records[i]["labels"], records[i]["difficult"]) if d == 0]
        if not labs:
            f = int(np.argmin(fold_sizes))
        else:
            scores = []
            for k in range(n_folds):
                s = sum(cls_counts[k, l] / max(1.0, img_cls_tot[l]) for l in labs) + 0.01 * fold_sizes[k] / N
                scores.append(s)
            f = int(np.argmin(scores))
        folds[i] = f
        fold_sizes[f] += 1
        for l in labs:
            cls_counts[f, l] += 1
    return folds


def fit_vocabs(train_records, cfg, n_threads=4, seed=42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_sample_imgs = min(len(train_records), cfg["vocab_imgs"])
    pick = rng.choice(len(train_records), size=n_sample_imgs, replace=False)
    sample_recs = [train_records[i] for i in pick]

    def _extract_one(rec):
        rgb = du.load_image_rgb(rec["img_path"])
        sd, _ = ft.extract_multiscale_sift(
            rgb, scales=cfg["sift_scales"], bin_size=cfg["sift_bin"], stride=cfg["sift_stride"], max_total=1500
        )
        cd, _ = ft.extract_multiscale_color(
            rgb, scales=cfg["col_scales"], bin_size=cfg["col_bin"], stride=cfg["col_stride"],
            cspace=cfg["col_cspace"], max_total=1000
        )
        if len(sd) > 400:
            idx = np.random.default_rng(hash(rec["id"]) & 0xFFFFFFFF).choice(len(sd), 400, replace=False)
            sd = sd[idx]
        if len(cd) > 250:
            idx = np.random.default_rng((hash(rec["id"]) + 1) & 0xFFFFFFFF).choice(len(cd), 250, replace=False)
            cd = cd[idx]
        return sd, cd

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        res = list(ex.map(_extract_one, sample_recs))
    sift_all = np.vstack([r[0] for r in res if len(r[0]) > 0])
    col_all = np.vstack([r[1] for r in res if len(r[1]) > 0])
    if len(sift_all) > cfg["vocab_pts"]:
        sift_all = sift_all[rng.choice(len(sift_all), cfg["vocab_pts"], replace=False)]
    if len(col_all) > cfg["vocab_pts"]:
        col_all = col_all[rng.choice(len(col_all), cfg["vocab_pts"], replace=False)]

    s_mean, s_proj, _ = ft.fit_pca(sift_all, cfg["sift_d"])
    s_xp = (sift_all - s_mean) @ s_proj
    s_gmm = ft.fit_gmm_diag_em(s_xp, cfg["sift_k"], n_iter=20, seed=seed)

    c_mean, c_proj, _ = ft.fit_pca(col_all, cfg["col_d"])
    c_xp = (col_all - c_mean) @ c_proj
    c_gmm = ft.fit_gmm_diag_em(c_xp, cfg["col_k"], n_iter=20, seed=seed + 1)

    print(f"[vocab] sift={sift_all.shape}->{cfg['sift_d']}d,K={cfg['sift_k']} | "
          f"col={col_all.shape}->{cfg['col_d']}d,K={cfg['col_k']} | {time.time()-t0:.1f}s", flush=True)
    return {
        "sift": {"mean": s_mean, "proj": s_proj, "gmm": s_gmm},
        "col": {"mean": c_mean, "proj": c_proj, "gmm": c_gmm},
    }


def extract_lowlevel_rois(rgb, mag, ori, props, fhog=None, cell=8):
    boxes = props[:, :4]
    H, W, _ = rgb.shape
    ct = cvc.compute_roi_color_texture_features(rgb, boxes)  # (N, 178)
    cov, cmean = cvc.compute_roi_cov_matrices(rgb, boxes)
    o2p = ft.o2p_logm_features(cov, cmean)  # (N, 90)
    ef = cvc.compute_edge_box_features(mag, ori, boxes)  # (N, 10)
    gf = ft.geometry_features(boxes, W, H, props[:, 4], props[:, 5])  # (N, 16)
    # Apply analytic Chi2 map (n_harm=1 -> 3x) on the 146 L1-normalized hist dims!
    hist_chi2 = ft.chi2_homogeneous_map(ct[:, :146], n_harm=1, gamma=1.0)  # (N, 438)
    low = np.hstack([hist_chi2, ct[:, 146:], o2p, ef, gf]).astype(np.float32)
    # Mild row-safe scaling / clipping
    np.clip(low, -5.0, 5.0, out=low)
    return low, ef, gf


def build_training_samples(records, vocabs, cfg, n_threads=4, seed=42):
    """For each train image, generate proposals + extract descriptors + sample pos & initial neg boxes.
    Returns per-image packed dict list? No, extracts feature matrices directly for Stage 1 training!
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    def _proc(idx_rec):
        i, rec = idx_rec
        lrng = np.random.default_rng(seed + i * 1009)
        rgb = du.load_image_rgb(rec["img_path"])
        H, W, _ = rgb.shape
        props, mag, ori = generate_proposals_img(
            rgb, ss_dim=cfg["ss_dim"], ss_mode=cfg["ss_mode"], ss_max=cfg["ss_max"],
            eb_dim=cfg["eb_dim"], eb_max=cfg["eb_max"]
        )
        gt_mask = rec["difficult"] == 0
        gt_b = rec["boxes"][gt_mask]
        gt_l = rec["labels"][gt_mask]
        all_gt_b = rec["boxes"]

        # Select boxes for Round 0 training:
        # 1) All non-diff GT boxes
        # 2) Top-2 overlapping proposals per GT with IoU >= 0.60
        # 3) Random bg proposals with max IoU (against ALL gt incl diff) < 0.30
        sel_boxes = []
        sel_ps = []
        sel_pc = []
        sel_Y = []
        sel_w = []
        sel_is_gt = []
        sel_reg_t = []
        sel_reg_c = []
        sel_reg_w = []

        if len(gt_b) > 0:
            for g in range(len(gt_b)):
                y = np.zeros(du.NUM_CLASSES, dtype=np.float32)
                y[gt_l[g]] = 1.0
                sel_boxes.append(gt_b[g])
                sel_ps.append(1.0)
                sel_pc.append(5.0)
                sel_Y.append(y)
                sel_w.append(1.0)
                sel_is_gt.append(1)

            ious = du.box_iou_matrix(props[:, :4], gt_b)  # (P, G)
            best_g = np.argmax(ious, axis=1)
            best_iou = ious[np.arange(len(props)), best_g]

            # Up to 2 high-IoU proposals per GT
            for g in range(len(gt_b)):
                cand = np.where((ious[:, g] >= 0.60) & (best_g == g))[0]
                if len(cand) > 0:
                    order = cand[np.argsort(-ious[cand, g])[:cfg["pos_props_per_gt"]]]
                    for pi in order:
                        y = np.zeros(du.NUM_CLASSES, dtype=np.float32)
                        # Multi-label if proposal overlaps another class >= 0.5
                        ov_g = np.where(ious[pi] >= 0.50)[0]
                        for og in ov_g:
                            y[gt_l[og]] = 1.0
                        sel_boxes.append(props[pi, :4])
                        sel_ps.append(props[pi, 4])
                        sel_pc.append(props[pi, 5])
                        sel_Y.append(y)
                        sel_w.append(float(ious[pi, g]))
                        sel_is_gt.append(0)

            # BBox regression training proposals (IoU >= 0.55)
            reg_idx = np.where(best_iou >= 0.55)[0]
            if len(reg_idx) > 25:
                reg_idx = lrng.choice(reg_idx, 25, replace=False)
            for pi in reg_idx:
                g = int(best_g[pi])
                sel_reg_t.append((props[pi, :4], gt_b[g], int(gt_l[g]), float(best_iou[pi])))

            # Negatives (IoU against ALL gt incl diff < 0.30)
            ious_all = du.box_iou_matrix(props[:, :4], all_gt_b).max(axis=1)
            neg_idx = np.where(ious_all < 0.30)[0]
        else:
            neg_idx = np.arange(len(props))

        if len(neg_idx) > 0:
            n_neg = min(len(neg_idx), cfg["init_neg_per_img"])
            # Half top-objectness (harder!), half random
            n_hard = n_neg // 2
            hard_cand = neg_idx[np.argsort(-props[neg_idx, 4])[:n_hard * 2]]
            pick_neg = []
            if len(hard_cand) > 0:
                pick_neg.extend(lrng.choice(hard_cand, min(n_hard, len(hard_cand)), replace=False).tolist())
            rem = list(set(neg_idx.tolist()) - set(pick_neg))
            if len(rem) > 0 and len(pick_neg) < n_neg:
                pick_neg.extend(lrng.choice(rem, min(n_neg - len(pick_neg), len(rem)), replace=False).tolist())
            for pi in pick_neg:
                sel_boxes.append(props[pi, :4])
                sel_ps.append(props[pi, 4])
                sel_pc.append(props[pi, 5])
                sel_Y.append(np.zeros(du.NUM_CLASSES, dtype=np.float32))
                sel_w.append(1.0)
                sel_is_gt.append(-1)

        sboxes = np.array(sel_boxes, dtype=np.float32)
        sps = np.array(sel_ps, dtype=np.float32)
        spc = np.array(sel_pc, dtype=np.float32)
        sY = np.array(sel_Y, dtype=np.float32)
        sw = np.array(sel_w, dtype=np.float32)
        s_img = np.full(len(sboxes), i, dtype=np.int32)
        s_props = np.column_stack([sboxes, sps, spc]).astype(np.float32)

        # Extract image-level descriptors
        sd, sxy = ft.extract_multiscale_sift(
            rgb, scales=cfg["sift_scales"], bin_size=cfg["sift_bin"], stride=cfg["sift_stride"]
        )
        s_xy, s_k, s_q, s_xp = ft.encode_fv_image(
            sd, sxy, vocabs["sift"]["mean"], vocabs["sift"]["proj"], vocabs["sift"]["gmm"], top_m=cfg["top_m"]
        )
        cd, cxy = ft.extract_multiscale_color(
            rgb, scales=cfg["col_scales"], bin_size=cfg["col_bin"], stride=cfg["col_stride"], cspace=cfg["col_cspace"]
        )
        c_xy, c_k, c_q, c_xp = ft.encode_fv_image(
            cd, cxy, vocabs["col"]["mean"], vocabs["col"]["proj"], vocabs["col"]["gmm"], top_m=cfg["top_m"]
        )

        # Global image-level FV
        g_sfv = ft.global_fv_vector(s_xy, s_k, s_q, s_xp, vocabs["sift"]["gmm"], W, H, pyr_mode=3, order_mode=1)
        g_cfv = ft.global_fv_vector(c_xy, c_k, c_q, c_xp, vocabs["col"]["gmm"], W, H, pyr_mode=3, order_mode=1)
        g_fv = np.concatenate([g_sfv, g_cfv * 0.8]).astype(np.float32)
        g_fv /= (np.linalg.norm(g_fv) + 1e-8)

        # ROI features for selected boxes
        s_fv = cvc.fv_pool_rois(
            s_xy, s_k, s_q, s_xp,
            vocabs["sift"]["gmm"]["means"], vocabs["sift"]["gmm"]["inv_std"], vocabs["sift"]["gmm"]["sqrt_w"],
            sboxes, pyr_mode=cfg["sift_pyr"], order_mode=cfg["sift_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        c_fv = cvc.fv_pool_rois(
            c_xy, c_k, c_q, c_xp,
            vocabs["col"]["gmm"]["means"], vocabs["col"]["gmm"]["inv_std"], vocabs["col"]["gmm"]["sqrt_w"],
            sboxes, pyr_mode=cfg["col_pyr"], order_mode=cfg["col_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        fhog = cvc.compute_fhog(rgb, cell=8)
        fh_feat = cvc.pool_fhog_rois(fhog, 8, sboxes, gh=8, gw=8, pad_frac=cfg["fhog_pad"])
        low_feat, _, _ = extract_lowlevel_rois(rgb, mag, ori, s_props)

        # Image-level multi-label target
        img_y = np.zeros(du.NUM_CLASSES, dtype=np.float32)
        for l in gt_l:
            img_y[l] = 1.0

        # BBox reg FHOG features
        if sel_reg_t:
            rb = np.array([t[0] for t in sel_reg_t], dtype=np.float32)
            rg = np.array([t[1] for t in sel_reg_t], dtype=np.float32)
            rc = np.array([t[2] for t in sel_reg_t], dtype=np.int32)
            rf = cvc.pool_fhog_rois(fhog, 8, rb, gh=8, gw=8, pad_frac=0.10)
            rt = md.encode_bbox_targets(rb, rg)
        else:
            rf = np.zeros((0, 8 * 8 * 31), dtype=np.float32)
            rt = np.zeros((0, 4), dtype=np.float32)
            rc = np.zeros(0, dtype=np.int32)

        return (s_fv, c_fv, fh_feat, low_feat, sY, sw, s_img, g_fv, img_y, rf, rt, rc, props)

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        results = list(ex.map(_proc, enumerate(records)))

    data = {
        "s_fv": np.vstack([r[0] for r in results]),
        "c_fv": np.vstack([r[1] for r in results]),
        "fh": np.vstack([r[2] for r in results]),
        "low": np.vstack([r[3] for r in results]),
        "Y": np.vstack([r[4] for r in results]),
        "sw": np.concatenate([r[5] for r in results]),
        "img_idx": np.concatenate([r[6] for r in results]),
        "g_fv": np.vstack([r[7] for r in results]),
        "img_Y": np.vstack([r[8] for r in results]),
        "reg_X": np.vstack([r[9] for r in results]),
        "reg_T": np.vstack([r[10] for r in results]),
        "reg_C": np.concatenate([r[11] for r in results]),
    }
    print(f"[train_feat] N_box={len(data['Y'])}, s_fv={data['s_fv'].shape}, c_fv={data['c_fv'].shape}, "
          f"fh={data['fh'].shape}, low={data['low'].shape}, g_fv={data['g_fv'].shape}, "
          f"reg={data['reg_X'].shape} | {time.time()-t0:.1f}s", flush=True)
    return data


def mine_hard_negatives(records, vocabs, mod_models, cfg, n_threads=4):
    """Score ALL proposals on train images using Round-0 models, return top hardest FP (IoU<0.3) features!"""
    t0 = time.time()
    n_per_img = cfg["hnm_per_img"]

    def _mine(idx_rec):
        i, rec = idx_rec
        rgb = du.load_image_rgb(rec["img_path"])
        H, W, _ = rgb.shape
        props, mag, ori = generate_proposals_img(
            rgb, ss_dim=cfg["ss_dim"], ss_mode=cfg["ss_mode"], ss_max=cfg["ss_max"],
            eb_dim=cfg["eb_dim"], eb_max=cfg["eb_max"]
        )
        all_gt = rec["boxes"]
        if len(all_gt) > 0:
            max_iou = du.box_iou_matrix(props[:, :4], all_gt).max(axis=1)
            bg_idx = np.where(max_iou < 0.30)[0]
        else:
            bg_idx = np.arange(len(props))
        if len(bg_idx) == 0:
            return None
        b_props = props[bg_idx]
        boxes = b_props[:, :4]

        sd, sxy = ft.extract_multiscale_sift(
            rgb, scales=cfg["sift_scales"], bin_size=cfg["sift_bin"], stride=cfg["sift_stride"]
        )
        s_xy, s_k, s_q, s_xp = ft.encode_fv_image(
            sd, sxy, vocabs["sift"]["mean"], vocabs["sift"]["proj"], vocabs["sift"]["gmm"], top_m=cfg["top_m"]
        )
        cd, cxy = ft.extract_multiscale_color(
            rgb, scales=cfg["col_scales"], bin_size=cfg["col_bin"], stride=cfg["col_stride"], cspace=cfg["col_cspace"]
        )
        c_xy, c_k, c_q, c_xp = ft.encode_fv_image(
            cd, cxy, vocabs["col"]["mean"], vocabs["col"]["proj"], vocabs["col"]["gmm"], top_m=cfg["top_m"]
        )

        # Score bg proposals fast using fused C++ scorer!
        sc_s = cvc.fv_score_rois_fast(
            s_xy, s_k, s_q, s_xp,
            vocabs["sift"]["gmm"]["means"], vocabs["sift"]["gmm"]["inv_std"], vocabs["sift"]["gmm"]["sqrt_w"],
            boxes, mod_models["sift_WT"], mod_models["sift"][1],
            pyr_mode=cfg["sift_pyr"], order_mode=cfg["sift_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        sc_c = cvc.fv_score_rois_fast(
            c_xy, c_k, c_q, c_xp,
            vocabs["col"]["gmm"]["means"], vocabs["col"]["gmm"]["inv_std"], vocabs["col"]["gmm"]["sqrt_w"],
            boxes, mod_models["col_WT"], mod_models["col"][1],
            pyr_mode=cfg["col_pyr"], order_mode=cfg["col_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        fhog = cvc.compute_fhog(rgb, cell=8)
        fh = cvc.pool_fhog_rois(fhog, 8, boxes, gh=8, gw=8, pad_frac=cfg["fhog_pad"])
        sc_f = fh @ mod_models["fhog"][0].T + mod_models["fhog"][1]

        comb = sc_s + 0.6 * sc_c + 0.6 * sc_f
        # Pick top hardest boxes across classes (max over classes, lightly NMS'd for diversity!)
        max_sc = comb.max(axis=1)
        keep_local = cvc.nms(boxes, max_sc, iou_thresh=0.50, max_keep=n_per_img)
        if len(keep_local) == 0:
            return None
        kb = boxes[keep_local]
        kp = b_props[keep_local]
        s_fv = cvc.fv_pool_rois(
            s_xy, s_k, s_q, s_xp,
            vocabs["sift"]["gmm"]["means"], vocabs["sift"]["gmm"]["inv_std"], vocabs["sift"]["gmm"]["sqrt_w"],
            kb, pyr_mode=cfg["sift_pyr"], order_mode=cfg["sift_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        c_fv = cvc.fv_pool_rois(
            c_xy, c_k, c_q, c_xp,
            vocabs["col"]["gmm"]["means"], vocabs["col"]["gmm"]["inv_std"], vocabs["col"]["gmm"]["sqrt_w"],
            kb, pyr_mode=cfg["col_pyr"], order_mode=cfg["col_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        fh_k = fh[keep_local]
        low_k, _, _ = extract_lowlevel_rois(rgb, mag, ori, kp)
        return (s_fv, c_fv, fh_k, low_k, np.full(len(keep_local), i, dtype=np.int32))

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        res = [r for r in ex.map(_mine, enumerate(records)) if r is not None]
    out = {
        "s_fv": np.vstack([r[0] for r in res]),
        "c_fv": np.vstack([r[1] for r in res]),
        "fh": np.vstack([r[2] for r in res]),
        "low": np.vstack([r[3] for r in res]),
        "img_idx": np.concatenate([r[4] for r in res]),
    }
    print(f"[hnm] mined {len(out['img_idx'])} hard negatives | {time.time()-t0:.1f}s", flush=True)
    return out


def train_models(data, hard_neg, folds, cfg):
    t0 = time.time()
    if hard_neg is not None:
        s_X = np.vstack([data["s_fv"], hard_neg["s_fv"]])
        c_X = np.vstack([data["c_fv"], hard_neg["c_fv"]])
        f_X = np.vstack([data["fh"], hard_neg["fh"]])
        l_X = np.vstack([data["low"], hard_neg["low"]])
        n_hn = len(hard_neg["img_idx"])
        Y = np.vstack([data["Y"], np.zeros((n_hn, du.NUM_CLASSES), dtype=np.float32)])
        sw = np.concatenate([data["sw"], np.full(n_hn, cfg["hnm_weight"], dtype=np.float32)])
        img_idx = np.concatenate([data["img_idx"], hard_neg["img_idx"]])
    else:
        s_X, c_X, f_X, l_X = data["s_fv"], data["c_fv"], data["fh"], data["low"]
        Y, sw, img_idx = data["Y"], data["sw"], data["img_idx"]

    box_folds = folds[img_idx]
    models = {}

    # 1) Global image-level classifier (5-fold OOF Ridge on global FV)
    g_oof, g_mod = md.solve_dual_ridge_oof(data["g_fv"], data["img_Y"], folds, lam=cfg["lam_global"], kernel="hellinger_rbf", gamma=1.2)
    models["global"] = g_mod
    # Report global mAP
    g_aps = []
    for c in range(du.NUM_CLASSES):
        order = np.argsort(-g_oof[:, c])
        yt = data["img_Y"][order, c]
        tp = np.cumsum(yt)
        fp = np.cumsum(1 - yt)
        npos = max(1.0, yt.sum())
        rec = tp / npos
        prec = tp / np.maximum(1.0, tp + fp)
        best = [prec[rec >= lvl * 0.1].max() if np.any(rec >= lvl * 0.1) else 0.0 for lvl in range(11)]
        g_aps.append(100.0 * np.mean(best))
    print(f"  [global_cls] OOF mAP={np.mean(g_aps):.2f}%", flush=True)

    # 2) Modality-specific closed-form Ridge with exact 5-fold OOF (via Gram subtraction!)
    s_oof, s_W, s_b = md.solve_ridge_oof(s_X, Y, box_folds, lam=cfg["lam_sift"], sample_weight=sw)
    models["sift"] = (s_W, s_b)
    models["sift_WT"] = np.ascontiguousarray(s_W.T, dtype=np.float32)
    print(f"  [ridge_sift] D={s_X.shape[1]}, done ({time.time()-t0:.1f}s)", flush=True)

    c_oof, c_W, c_b = md.solve_ridge_oof(c_X, Y, box_folds, lam=cfg["lam_col"], sample_weight=sw)
    models["col"] = (c_W, c_b)
    models["col_WT"] = np.ascontiguousarray(c_W.T, dtype=np.float32)
    print(f"  [ridge_col]  D={c_X.shape[1]}, done ({time.time()-t0:.1f}s)", flush=True)

    f_oof, f_W, f_b = md.solve_ridge_oof(f_X, Y, box_folds, lam=cfg["lam_fhog"], sample_weight=sw)
    models["fhog"] = (f_W, f_b)
    print(f"  [ridge_fhog] D={f_X.shape[1]}, done ({time.time()-t0:.1f}s)", flush=True)

    l_oof, l_W, l_b = md.solve_ridge_oof(l_X, Y, box_folds, lam=cfg["lam_low"], sample_weight=sw)
    models["low"] = (l_W, l_b)
    print(f"  [ridge_low]  D={l_X.shape[1]}, done ({time.time()-t0:.1f}s)", flush=True)

    # 3) Stage-2 Meta-fusion (cleanly trained on 5-fold OOF predictions!)
    # Features per box: s_oof (20), c_oof (20), f_oof (20), l_oof (20), g_oof[img] (20), geom+edge (last 26 of l_X)
    g_box = g_oof[img_idx]
    meta_X = np.hstack([s_oof, c_oof, f_oof, l_oof, g_box, l_X[:, -26:]]).astype(np.float32)
    meta_mean = meta_X.mean(axis=0)
    meta_std = meta_X.std(axis=0) + 1e-5
    meta_Xn = (meta_X - meta_mean) / meta_std
    m_oof, m_W, m_b = md.solve_ridge_oof(meta_Xn, Y, box_folds, lam=cfg["lam_meta"], sample_weight=sw)
    models["meta_ridge"] = (m_W, m_b, meta_mean, meta_std)

    # Also train per-class closed-form Ridge Bounding-Box Regressor on FHOG 8x8!
    reg_models = {}
    # Class-agnostic fallback
    ag_W, ag_b = md.solve_ridge_primal(data["reg_X"], data["reg_T"], lam=cfg["lam_bbox"])
    reg_models["agnostic"] = (ag_W, ag_b)
    for c in range(du.NUM_CLASSES):
        mc = data["reg_C"] == c
        if np.sum(mc) >= 40:
            wc, bc = md.solve_ridge_primal(data["reg_X"][mc], data["reg_T"][mc], lam=cfg["lam_bbox"] * 0.8)
            reg_models[c] = (wc, bc)
        else:
            reg_models[c] = (ag_W, ag_b)
    models["bbox_reg"] = reg_models
    print(f"[train] total training time: {time.time()-t0:.1f}s", flush=True)
    return models


def infer_dataset(records, vocabs, models, cfg, n_threads=4):
    t0 = time.time()
    n_imgs = len(records)
    per_cls_res = [[] for _ in range(du.NUM_CLASSES)]
    per_cls_sift = [[] for _ in range(du.NUM_CLASSES)]
    per_cls_col = [[] for _ in range(du.NUM_CLASSES)]
    per_cls_fhog = [[] for _ in range(du.NUM_CLASSES)]
    per_cls_low = [[] for _ in range(du.NUM_CLASSES)]
    per_cls_nobbox = [[] for _ in range(du.NUM_CLASSES)]
    img_sizes = {}

    m_W, m_b, m_mu, m_sd = models["meta_ridge"]
    g_mod = models["global"]
    bbox_reg = models["bbox_reg"]

    def _infer_one(idx_rec):
        i, rec = idx_rec
        rgb = du.load_image_rgb(rec["img_path"])
        H, W, _ = rgb.shape
        props, mag, ori = generate_proposals_img(
            rgb, ss_dim=cfg["ss_dim"], ss_mode=cfg["ss_mode"], ss_max=cfg["ss_max"],
            eb_dim=cfg["eb_dim"], eb_max=cfg["eb_max"]
        )
        boxes = props[:, :4]
        sd, sxy = ft.extract_multiscale_sift(
            rgb, scales=cfg["sift_scales"], bin_size=cfg["sift_bin"], stride=cfg["sift_stride"]
        )
        s_xy, s_k, s_q, s_xp = ft.encode_fv_image(
            sd, sxy, vocabs["sift"]["mean"], vocabs["sift"]["proj"], vocabs["sift"]["gmm"], top_m=cfg["top_m"]
        )
        cd, cxy = ft.extract_multiscale_color(
            rgb, scales=cfg["col_scales"], bin_size=cfg["col_bin"], stride=cfg["col_stride"], cspace=cfg["col_cspace"]
        )
        c_xy, c_k, c_q, c_xp = ft.encode_fv_image(
            cd, cxy, vocabs["col"]["mean"], vocabs["col"]["proj"], vocabs["col"]["gmm"], top_m=cfg["top_m"]
        )

        # Global image-level score
        g_sfv = ft.global_fv_vector(s_xy, s_k, s_q, s_xp, vocabs["sift"]["gmm"], W, H, pyr_mode=3, order_mode=1)
        g_cfv = ft.global_fv_vector(c_xy, c_k, c_q, c_xp, vocabs["col"]["gmm"], W, H, pyr_mode=3, order_mode=1)
        g_fv = np.concatenate([g_sfv, g_cfv * 0.8]).astype(np.float32)
        g_fv /= (np.linalg.norm(g_fv) + 1e-8)
        g_sc = md.predict_dual_ridge(g_mod, g_fv[None, :])[0]  # (20,)

        # Modality scores
        sc_s = cvc.fv_score_rois_fast(
            s_xy, s_k, s_q, s_xp,
            vocabs["sift"]["gmm"]["means"], vocabs["sift"]["gmm"]["inv_std"], vocabs["sift"]["gmm"]["sqrt_w"],
            boxes, models["sift_WT"], models["sift"][1],
            pyr_mode=cfg["sift_pyr"], order_mode=cfg["sift_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        sc_c = cvc.fv_score_rois_fast(
            c_xy, c_k, c_q, c_xp,
            vocabs["col"]["gmm"]["means"], vocabs["col"]["gmm"]["inv_std"], vocabs["col"]["gmm"]["sqrt_w"],
            boxes, models["col_WT"], models["col"][1],
            pyr_mode=cfg["col_pyr"], order_mode=cfg["col_order"],
            include_ring=cfg["include_ring"], ring_expand=cfg["ring_expand"]
        )
        fhog = cvc.compute_fhog(rgb, cell=8)
        fh = cvc.pool_fhog_rois(fhog, 8, boxes, gh=8, gw=8, pad_frac=cfg["fhog_pad"])
        sc_f = fh @ models["fhog"][0].T + models["fhog"][1]

        low, _, _ = extract_lowlevel_rois(rgb, mag, ori, props)
        sc_l = low @ models["low"][0].T + models["low"][1]

        g_rep = np.broadcast_to(g_sc[None, :], (len(boxes), du.NUM_CLASSES))
        meta_X = np.hstack([sc_s, sc_c, sc_f, sc_l, g_rep, low[:, -26:]]).astype(np.float32)
        meta_Xn = (meta_X - m_mu) / m_sd
        sc_meta = meta_Xn @ m_W.T + m_b

        # Apply NMS per class (also collect top detections per sub-model for diagnostics!)
        out_img = {"id": rec["id"], "w": W, "h": H, "idx": i, "meta": [], "nobbox": [], "s": [], "c": [], "f": [], "l": []}
        # Pool FHOG for bbox reg (reuse fh with pad=0.10 if same pad)
        fh_reg = fh if cfg["fhog_pad"] == 0.10 else cvc.pool_fhog_rois(fhog, 8, boxes, gh=8, gw=8, pad_frac=0.10)
        for c in range(du.NUM_CLASSES):
            # Keep top 80 candidates pre-NMS for speed
            sc = sc_meta[:, c]
            if len(sc) > 100:
                top_idx = np.argpartition(-sc, 100)[:100]
            else:
                top_idx = np.arange(len(sc))
            tb = boxes[top_idx]
            ts = sc[top_idx]

            # Raw (no bbox reg) Soft-NMS
            ki_nb, ks_nb = cvc.soft_nms(tb, ts, sigma=0.45, score_thresh=-2.0, method=1, max_keep=15)
            out_img["nobbox"].append((tb[ki_nb], ks_nb))

            # BBox regression on top candidates, then Soft-NMS!
            rw, rb = bbox_reg[c]
            deltas = fh_reg[top_idx] @ rw.T + rb
            tb_reg = md.decode_bbox_targets(tb, deltas, W, H, clip_delta=0.55)
            ki, ks = cvc.soft_nms(tb_reg, ts, sigma=0.45, score_thresh=-2.0, method=1, max_keep=15)
            out_img["meta"].append((tb_reg[ki], ks))

            # Diagnostics for individual modalities
            for key, arr in (("s", sc_s[:, c]), ("c", sc_c[:, c]), ("f", sc_f[:, c]), ("l", sc_l[:, c])):
                k_i = cvc.nms(boxes, arr, iou_thresh=0.35, max_keep=10)
                out_img[key].append((boxes[k_i], arr[k_i]))
        return out_img

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        results = list(ex.map(_infer_one, enumerate(records)))

    for r in results:
        stem = r["id"]
        idx = r["idx"]
        img_sizes[stem] = (r["w"], r["h"])
        for c in range(du.NUM_CLASSES):
            b, s = r["meta"][c]
            for j in range(len(s)):
                per_cls_res[c].append((stem, float(s[j]), float(b[j, 0]), float(b[j, 1]), float(b[j, 2]), float(b[j, 3])))
            b, s = r["nobbox"][c]
            per_cls_nobbox[c].append((s, np.full(len(s), idx, np.int32), b))
            for lst, key in ((per_cls_sift, "s"), (per_cls_col, "c"), (per_cls_fhog, "f"), (per_cls_low, "l")):
                b, s = r[key][c]
                lst[c].append((s, np.full(len(s), idx, np.int32), b))

    def _pack(lst):
        out = []
        for c in range(du.NUM_CLASSES):
            if lst[c]:
                out.append((np.concatenate([x[0] for x in lst[c]]),
                            np.concatenate([x[1] for x in lst[c]]),
                            np.vstack([x[2] for x in lst[c]])))
            else:
                out.append((np.empty(0), np.empty(0, np.int32), np.empty((0, 4))))
        return out

    diag = {}
    if "labels" in records[0]:
        for name, lst in (("sift_fv", per_cls_sift), ("col_fv", per_cls_col),
                          ("fhog", per_cls_fhog), ("lowlevel", per_cls_low), ("meta_nobbox", per_cls_nobbox)):
            m, aps = du.eval_predictions_fast(_pack(lst), records)
            diag[name] = (m, aps)
            print(f"  [dev {name:12s}] mAP = {m:.2f}%", flush=True)
        # Also final meta_bbox
        packed_meta = []
        for c in range(du.NUM_CLASSES):
            id_map = {r["id"]: r["idx"] for r in results}
            rows = per_cls_res[c]
            if rows:
                packed_meta.append((
                    np.array([x[1] for x in rows], np.float32),
                    np.array([id_map[x[0]] for x in rows], np.int32),
                    np.array([[x[2], x[3], x[4], x[5]] for x in rows], np.float32),
                ))
            else:
                packed_meta.append((np.empty(0), np.empty(0, np.int32), np.empty((0, 4))))
        m, aps = du.eval_predictions_fast(packed_meta, records)
        diag["meta_bbox"] = (m, aps)
        print(f"  [dev {'meta_bbox':12s}] mAP = {m:.2f}%", flush=True)
        print("  per-class AP:", " ".join(f"{du.CLASSES[c][:4]}:{aps[c]:.1f}" for c in range(du.NUM_CLASSES)), flush=True)

    print(f"[infer] {n_imgs} images done in {time.time()-t0:.1f}s", flush=True)
    return per_cls_res, img_sizes, diag


def default_cfg():
    return {
        "ss_dim": 250, "ss_mode": 1, "ss_max": 850, "eb_dim": 300, "eb_max": 350,
        "sift_scales": (1.0, 0.707), "sift_bin": 6, "sift_stride": 8,
        "sift_d": 48, "sift_k": 32, "sift_pyr": 0, "sift_order": 1,
        "col_scales": (1.0, 0.707), "col_bin": 8, "col_stride": 8, "col_cspace": 3,
        "col_d": 32, "col_k": 24, "col_pyr": 0, "col_order": 1,
        "top_m": 2, "include_ring": 1, "ring_expand": 0.25, "fhog_pad": 0.10,
        "vocab_imgs": 400, "vocab_pts": 120000,
        "pos_props_per_gt": 2, "init_neg_per_img": 5, "hnm_per_img": 6, "hnm_weight": 0.8,
        "lam_global": 0.5, "lam_sift": 2.0, "lam_col": 2.0, "lam_fhog": 80.0,
        "lam_low": 80.0, "lam_meta": 300.0, "lam_bbox": 150.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "final"], required=True)
    parser.add_argument("--out", default="/output")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-hnm", action="store_true")
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-dev", type=int, default=0)
    args = parser.parse_args()

    t_start = time.time()
    cfg = default_cfg()

    if args.mode == "val":
        train_recs = du.load_split_records("/data/train", load_seg=True)
        test_recs = du.load_split_records("/data/dev", load_seg=True)
    else:
        train_recs = du.load_split_records("/data/train", load_seg=True) + du.load_split_records("/data/dev", load_seg=True)
        test_dir = os.environ.get("TEST_DIR", "/data/test")
        test_recs = du.load_test_records(test_dir)

    if args.max_train > 0:
        train_recs = train_recs[:args.max_train]
    if args.max_dev > 0:
        test_recs = test_recs[:args.max_dev]

    print(f"=== Pipeline v1 ({args.mode}): train={len(train_recs)}, test={len(test_recs)}, threads={args.threads} ===", flush=True)
    folds = make_image_folds(train_recs, n_folds=5, seed=42)
    vocabs = fit_vocabs(train_recs, cfg, n_threads=args.threads, seed=42)
    data = build_training_samples(train_recs, vocabs, cfg, n_threads=args.threads, seed=42)

    print("--- Round 0 Training ---", flush=True)
    models = train_models(data, None, folds, cfg)

    if not args.no_hnm:
        print("--- Hard Negative Mining Round 1 ---", flush=True)
        hn = mine_hard_negatives(train_recs, vocabs, models, cfg, n_threads=args.threads)
        print("--- Round 1 Retraining (with Hard Negatives) ---", flush=True)
        models = train_models(data, hn, folds, cfg)
        del hn

    del data
    print("--- Inference ---", flush=True)
    per_cls_res, img_sizes, diag = infer_dataset(test_recs, vocabs, models, cfg, n_threads=args.threads)
    du.write_detections(args.out, per_cls_res, img_sizes)
    print(f"=== TOTAL ELAPSED: {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
