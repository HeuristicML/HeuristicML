import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import sys, glob, time, hashlib, argparse
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import numba as nb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (
    THRESHOLDS, tent_blur, upsample_3x, estimate_triple_flow,
    build_t0_cubes, extract_lead_design, step_departure_coords
)

GRID_Y, GRID_X = np.meshgrid(np.arange(384, dtype=np.float32), np.arange(384, dtype=np.float32), indexing='ij')

def lead_to_regime4(t):
    if t == 0:
        return 0
    elif t <= 2:
        return 1
    elif t <= 6:
        return 2
    else:
        return 3

def get_tree_feature_indices(D):
    base_idx = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 17, 18, 19, 20, 22, 24, 25, 26, 27]
    mid_idx = list(range(30, D - 51, 5)) + [D - 55, D - 54, D - 53, D - 52]
    b3 = D - 51
    dyn_idx = (
        [b3, b3+1, b3+2, b3+3, b3+4, b3+5] +
        [b3+6+3*k for k in range(6)] +
        [b3+6+3*k+2 for k in range(3, 6)] +
        list(range(b3+24, b3+40)) +
        [b3+41, b3+42, b3+49]
    )
    cols = sorted(list(set(i for i in (base_idx + mid_idx + dyn_idx) if 0 <= i < D - 1)))
    return np.array(cols, dtype=np.int32)

def build_event_folds(in_files, tg_files, n_folds=4):
    n = len(in_files)
    h_map = defaultdict(list)
    mean_vils = np.zeros(n, dtype=np.float64)
    for w in range(n):
        x = np.load(in_files[w])
        y = np.load(tg_files[w])
        mean_vils[w] = 0.5 * (float(x.mean()) + float(y.mean()))
        for t in range(13):
            arr = x[t]
            if arr.max() > 0:
                h_map[hashlib.md5(arr.tobytes()).digest()].append(w)
        for t in range(12):
            arr = y[t]
            if arr.max() > 0:
                h_map[hashlib.md5(arr.tobytes()).digest()].append(w)
    adj = defaultdict(set)
    for occ in h_map.values():
        if len(occ) > 1:
            for a in occ:
                for b in occ:
                    if a != b:
                        adj[a].add(b)
    visited = set()
    comps = []
    for w in range(n):
        if w not in visited:
            st = [w]
            visited.add(w)
            c = []
            while st:
                u = st.pop()
                c.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        st.append(v)
            comps.append(sorted(c))
    comp_means = [np.mean([mean_vils[w] for w in c]) for c in comps]
    order = np.argsort(comp_means)
    fold_id = np.zeros(n, dtype=np.int32)
    for rank, idx in enumerate(order):
        blk = rank // n_folds
        rem = rank % n_folds
        f = rem if (blk % 2 == 0) else (n_folds - 1 - rem)
        for w in comps[idx]:
            fold_id[w] = f
    return fold_id, len(comps)

def _worker_pass1(args):
    chunk_id, in_files, tg_files, folds_chunk, n_folds, stride, D, tree_cols = args
    rng = np.random.RandomState(4200 + chunk_id)
    G_glob = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    R_glob = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
    G_strm = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    R_strm = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
    G_core = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    R_core = np.zeros((n_folds, 12, D, 7), dtype=np.float64)

    tx_list = [[[] for _ in range(n_folds)] for _ in range(4)]
    ty_list = [[[] for _ in range(n_folds)] for _ in range(4)]
    tw_list = [[[] for _ in range(n_folds)] for _ in range(4)]

    offset = stride // 2
    pix_pf = (384 // stride) * (384 // stride)
    # Target ~90k rows per regime at stride=6 (4096 pix/frame) with exact Horvitz-Thompson inverse weights!
    reg_scales = (2.8, 1.45, 0.72, 0.58)

    for fi, ft, f in zip(in_files, tg_files, folds_chunk):
        x = np.load(fi)
        y = np.load(ft)
        vyc, vxc, vye, vxe, vym, vxm = estimate_triple_flow(x)
        I0, I0_sm2, cr, ce, dm = build_t0_cubes(x, vyc, vxc, vye, vxe, vym, vxm)
        dyc, dxc = GRID_Y.copy(), GRID_X.copy()
        dye, dxe = GRID_Y.copy(), GRID_X.copy()
        dym, dxm = GRID_Y.copy(), GRID_X.copy()

        for t in range(12):
            gam_c = 0.87 ** t
            vyct = gam_c * vyc + (1.0 - gam_c) * vym
            vxct = gam_c * vxc + (1.0 - gam_c) * vxm
            gam_e = 0.84 ** t
            vyet = gam_e * vye + (1.0 - gam_e) * vym
            vxet = gam_e * vxe + (1.0 - gam_e) * vxm

            dyc, dxc = step_departure_coords(dyc, dxc, vyct, vxct)
            dye, dxe = step_departure_coords(dye, dxe, vyet, vxet)
            dym, dxm = step_departure_coords(dym, dxm, vym, vxm)

            Ft, ws, wc = extract_lead_design(I0, I0_sm2, cr, ce, dm, dyc, dxc, dye, dxe, dym, dxm, t, stride)
            yt_sub = y[t, offset::stride, offset::stride].ravel()
            Yt = np.empty((pix_pf, 7), dtype=np.float32)
            for k in range(6):
                Yt[:, k] = (yt_sub >= THRESHOLDS[k]).astype(np.float32)
            Yt[:, 6] = yt_sub.astype(np.float32) / 255.0

            Ft64 = Ft.astype(np.float64)
            Yt64 = Yt.astype(np.float64)
            G_glob[f, t] += Ft64.T @ Ft64
            R_glob[f, t] += Ft64.T @ Yt64

            ws64 = ws.astype(np.float64)[:, None]
            Fws = Ft64 * np.sqrt(ws64)
            G_strm[f, t] += Fws.T @ Fws
            R_strm[f, t] += (Ft64 * ws64).T @ Yt64

            wc64 = wc.astype(np.float64)[:, None]
            Fwc = Ft64 * np.sqrt(wc64)
            G_core[f, t] += Fwc.T @ Fwc
            R_core[f, t] += (Ft64 * wc64).T @ Yt64

            reg_id = lead_to_regime4(t)
            sc = reg_scales[reg_id]
            p_keep = np.minimum(0.95, sc * np.where(wc > 8.0,  0.095,
                                           np.where(wc > 1.0,  0.032,
                                           np.where(ws > 0.35, 0.0085, 0.0014))))
            keep = rng.rand(pix_pf) < p_keep
            nk = int(np.count_nonzero(keep))
            if nk > 0:
                sx = Ft[keep][:, tree_cols]
                lc = np.full((nk, 1), np.float32(t / 11.0), dtype=np.float32)
                tx_list[reg_id][f].append(np.hstack([sx, lc]))
                ty_list[reg_id][f].append(Yt[keep])
                # Exact Horvitz-Thompson inverse sampling probability weight (times moderate storm focus)
                # wait: pure 1/p_keep gives exact population unbiasedness in every leaf!
                tw_list[reg_id][f].append((1.0 / p_keep[keep]).astype(np.float32))

    nc = len(tree_cols) + 1
    tx_out = [[np.vstack(tx_list[r][f]) if tx_list[r][f] else np.empty((0, nc), np.float32) for f in range(n_folds)] for r in range(4)]
    ty_out = [[np.vstack(ty_list[r][f]) if ty_list[r][f] else np.empty((0, 7), np.float32) for f in range(n_folds)] for r in range(4)]
    tw_out = [[np.concatenate(tw_list[r][f]) if tw_list[r][f] else np.empty(0, np.float32) for f in range(n_folds)] for r in range(4)]
    return G_glob, R_glob, G_strm, R_strm, G_core, R_core, tx_out, ty_out, tw_out

def solve_tuned_ridge(G_folds, R_folds, max_lam_high_t=180.0):
    n_folds, _, D, _ = G_folds.shape
    G_all = G_folds.sum(axis=0)
    R_all = R_folds.sum(axis=0)
    lambdas = [8.0, 25.0, 65.0, 160.0, 400.0, 1000.0]

    W_full = np.zeros((12, D, 7), dtype=np.float32)
    W_oof = np.zeros((n_folds, 12, D, 7), dtype=np.float32)

    for t in range(12):
        cand_oof = []
        cand_full = []
        for lam in lambdas:
            reg = lam * np.eye(D, dtype=np.float64)
            reg[-1, -1] = 1e-4
            cf_all = cho_factor(G_all[t] + reg)
            wf = cho_solve(cf_all, R_all[t])
            wo = np.empty((n_folds, D, 7), dtype=np.float64)
            for f in range(n_folds):
                cf_f = cho_factor((G_all[t] - G_folds[f, t]) + reg)
                wo[f] = cho_solve(cf_f, R_all[t] - R_folds[f, t])
            cand_full.append(wf)
            cand_oof.append(wo)

        for k in range(7):
            best_loss = 1e30
            best_idx = 2
            for li, lam in enumerate(lambdas):
                if k >= 4 and lam > max_lam_high_t:
                    continue
                loss = 0.0
                for f in range(n_folds):
                    w_fk = cand_oof[li][f, :, k]
                    loss += float(w_fk @ (G_folds[f, t] @ w_fk) - 2.0 * (w_fk @ R_folds[f, t, :, k]))
                if loss < best_loss:
                    best_loss = loss
                    best_idx = li
            W_full[t, :, k] = cand_full[best_idx][:, k].astype(np.float32)
            for f in range(n_folds):
                W_oof[f, t, :, k] = cand_oof[best_idx][f, :, k].astype(np.float32)
    return W_full, W_oof

class ScaledForest:
    def __init__(self, model, y_scale):
        self.model = model
        self.y_scale = y_scale.astype(np.float32)

    def predict(self, X):
        return self.model.predict(X).astype(np.float32) / self.y_scale[None, :]

def fit_dual_tree_families(tx_rf, ty_rf, tw_rf, n_folds=4):
    et_oof = [[None]*n_folds for _ in range(4)]
    et_full = [None]*4
    rf_oof = [[None]*n_folds for _ in range(4)]
    rf_full = [None]*4

    for reg in range(4):
        Y_all = np.vstack([ty_rf[reg][j] for j in range(n_folds)])
        stds = np.std(Y_all, axis=0)
        y_scale = 1.0 / np.maximum(stds, 0.018)

        et_ests = []
        rf_ests = []
        for f in range(n_folds):
            X_tr = np.vstack([tx_rf[reg][j] for j in range(n_folds) if j != f])
            Y_tr = np.vstack([ty_rf[reg][j] for j in range(n_folds) if j != f]) * y_scale[None, :]
            W_tr = np.concatenate([tw_rf[reg][j] for j in range(n_folds) if j != f])

            et = ExtraTreesRegressor(
                n_estimators=28, max_depth=17, min_samples_leaf=10,
                max_features=24, n_jobs=4, random_state=300 + 20*reg + f
            )
            et.fit(X_tr, Y_tr, sample_weight=W_tr)
            et.n_jobs = 1
            et_oof[reg][f] = ScaledForest(et, y_scale)
            et_ests.extend(et.estimators_)

            rf = RandomForestRegressor(
                n_estimators=22, max_depth=15, min_samples_leaf=14,
                max_features=13, bootstrap=True, max_samples=0.80,
                n_jobs=4, random_state=500 + 20*reg + f
            )
            rf.fit(X_tr, Y_tr, sample_weight=W_tr)
            rf.n_jobs = 1
            rf_oof[reg][f] = ScaledForest(rf, y_scale)
            rf_ests.extend(rf.estimators_)

        fet = ExtraTreesRegressor(n_estimators=len(et_ests), n_jobs=1)
        fet.__dict__.update(et_oof[reg][0].model.__dict__)
        fet.estimators_ = et_ests
        fet.n_estimators = len(et_ests)
        fet.n_jobs = 1
        et_full[reg] = ScaledForest(fet, y_scale)

        frf = RandomForestRegressor(n_estimators=len(rf_ests), n_jobs=1)
        frf.__dict__.update(rf_oof[reg][0].model.__dict__)
        frf.estimators_ = rf_ests
        frf.n_estimators = len(rf_ests)
        frf.n_jobs = 1
        rf_full[reg] = ScaledForest(frf, y_scale)

    return et_oof, et_full, rf_oof, rf_full

_COW_P2 = None
_COW_PRED = None

def _worker_pass2(args):
    w_idx, fi, ft, f, stride = args
    W_glob_oof, W_strm_oof, W_core_oof, et_oof, rf_oof, tree_cols = _COW_P2
    offset = stride // 2
    pix_pf = (384 // stride) * (384 // stride)

    x = np.load(fi)
    y = np.load(ft)
    vyc, vxc, vye, vxe, vym, vxm = estimate_triple_flow(x)
    I0, I0_sm2, cr, ce, dm = build_t0_cubes(x, vyc, vxc, vye, vxe, vym, vxm)
    dyc, dxc = GRID_Y.copy(), GRID_X.copy()
    dye, dxe = GRID_Y.copy(), GRID_X.copy()
    dym, dxm = GRID_Y.copy(), GRID_X.copy()

    p_glob = np.empty((12, pix_pf, 7), dtype=np.float16)
    p_strm = np.empty((12, pix_pf, 7), dtype=np.float16)
    p_core = np.empty((12, pix_pf, 7), dtype=np.float16)
    p_et = np.zeros((12, pix_pf, 7), dtype=np.float16)
    p_rf = np.zeros((12, pix_pf, 7), dtype=np.float16)
    y_w = np.empty((12, pix_pf), dtype=np.uint8)

    batches = [[] for _ in range(4)]
    slots = [[] for _ in range(4)]

    for t in range(12):
        gam_c = 0.87 ** t
        vyct = gam_c * vyc + (1.0 - gam_c) * vym
        vxct = gam_c * vxc + (1.0 - gam_c) * vxm
        gam_e = 0.84 ** t
        vyet = gam_e * vye + (1.0 - gam_e) * vym
        vxet = gam_e * vxe + (1.0 - gam_e) * vxm

        dyc, dxc = step_departure_coords(dyc, dxc, vyct, vxct)
        dye, dxe = step_departure_coords(dye, dxe, vyet, vxet)
        dym, dxm = step_departure_coords(dym, dxm, vym, vxm)

        Ft, ws, _ = extract_lead_design(I0, I0_sm2, cr, ce, dm, dyc, dxc, dye, dxe, dym, dxm, t, stride)
        p_glob[t] = (Ft @ W_glob_oof[f, t]).astype(np.float16)
        p_strm[t] = (Ft @ W_strm_oof[f, t]).astype(np.float16)
        p_core[t] = (Ft @ W_core_oof[f, t]).astype(np.float16)

        reg_id = lead_to_regime4(t)
        act = (ws > 0.22) | (Ft[:, 12] > 0.012)
        n_act = int(np.count_nonzero(act))
        if n_act > 0:
            sx = np.hstack([Ft[act][:, tree_cols], np.full((n_act, 1), np.float32(t / 11.0), dtype=np.float32)])
            batches[reg_id].append(sx)
            slots[reg_id].append((t, act, n_act))

        y_w[t] = y[t, offset::stride, offset::stride].ravel()

    for reg_id in range(4):
        if batches[reg_id]:
            Xb = np.vstack(batches[reg_id])
            Pet = et_oof[reg_id][f].predict(Xb).astype(np.float16)
            Prf = rf_oof[reg_id][f].predict(Xb).astype(np.float16)
            pos = 0
            for t, act, n_act in slots[reg_id]:
                p_et[t, act] = Pet[pos:pos + n_act]
                p_rf[t, act] = Prf[pos:pos + n_act]
                pos += n_act

    return w_idx, p_glob, p_strm, p_core, p_et, p_rf, y_w

def fit_pava_fine(raw_scores, binary_targets, n_bins=1024):
    lo, hi = -0.15, 1.15
    idx = np.clip(((raw_scores - lo) / (hi - lo) * n_bins).astype(np.int32), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(np.float64)
    pos = np.bincount(idx, weights=binary_targets.astype(np.float64), minlength=n_bins)
    base_rate = float(binary_targets.mean())
    cnt_s = cnt + 2.0
    pos_s = pos + 2.0 * base_rate
    blocks_w, blocks_s, blocks_len = [], [], []
    for b in range(n_bins):
        blocks_w.append(cnt_s[b])
        blocks_s.append(pos_s[b])
        blocks_len.append(1)
        while len(blocks_w) >= 2 and (blocks_s[-2] / blocks_w[-2]) > (blocks_s[-1] / blocks_w[-1]):
            w2, s2, l2 = blocks_w.pop(), blocks_s.pop(), blocks_len.pop()
            blocks_w[-1] += w2
            blocks_s[-1] += s2
            blocks_len[-1] += l2
    lut = np.empty(n_bins, dtype=np.float32)
    pos_i = 0
    for w_b, s_b, l_b in zip(blocks_w, blocks_s, blocks_len):
        lut[pos_i:pos_i + l_b] = float(np.clip(s_b / w_b, 0.0, 1.0))
        pos_i += l_b
    return lut

def apply_pava_fine(raw_scores, lut):
    lo, hi = -0.15, 1.15
    n_bins = len(lut)
    pos = (raw_scores - lo) / (hi - lo) * n_bins - 0.5
    i0 = np.clip(np.floor(pos).astype(np.int32), 0, n_bins - 1)
    i1 = np.clip(i0 + 1, 0, n_bins - 1)
    frac = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)
    return (1.0 - frac) * lut[i0] + frac * lut[i1]

def build_meta7(g, s, c, et, rf):
    lin_avg = 0.5 * (s + c)
    tr_avg = 0.5 * (et + rf)
    return np.column_stack([np.ones_like(g), g, s, c, et, rf, lin_avg * tr_avg])

def fit_meta_ensemble(oof_glob, oof_strm, oof_core, oof_et, oof_rf, oof_y, fold_ids, n_folds=4, n_bins=1024):
    n_tr, _, pix_pf, _ = oof_glob.shape
    M_DIM = 7
    meta_w_full = np.zeros((12, 7, M_DIM), dtype=np.float32)
    luts_full = [[None]*6 for _ in range(12)]
    oof_probs_u16 = np.empty((n_tr, 12, pix_pf, 6), dtype=np.uint16)
    oof_mu_mse = 0.0

    for t in range(12):
        yt_all = oof_y[:, t, :]
        for k in range(7):
            g_tk = np.clip(oof_glob[:, t, :, k].astype(np.float32), -0.25, 1.25)
            s_tk = np.clip(oof_strm[:, t, :, k].astype(np.float32), -0.25, 1.25)
            c_tk = np.clip(oof_core[:, t, :, k].astype(np.float32), -0.25, 1.25)
            et_tk = np.clip(oof_et[:, t, :, k].astype(np.float32), 0.0, 1.05)
            rf_tk = np.clip(oof_rf[:, t, :, k].astype(np.float32), 0.0, 1.05)

            if k < 6:
                target = (yt_all >= THRESHOLDS[k]).astype(np.float32)
            else:
                target = yt_all.astype(np.float32) / 255.0

            Gm = np.zeros((n_folds, M_DIM, M_DIM), dtype=np.float64)
            Rm = np.zeros((n_folds, M_DIM), dtype=np.float64)
            for f in range(n_folds):
                m = (fold_ids == f)
                gf, sf, cf, ef, rf_v = g_tk[m].ravel(), s_tk[m].ravel(), c_tk[m].ravel(), et_tk[m].ravel(), rf_tk[m].ravel()
                Mf = build_meta7(gf, sf, cf, ef, rf_v).astype(np.float64)
                tf = target[m].ravel().astype(np.float64)
                # For rare high thresholds k>=3, gently focus meta-weights on active probability region (pure covariate weight!)
                if 3 <= k < 6:
                    mx_p = np.maximum(gf, np.maximum(sf, cf))
                    wm = np.where(mx_p > 0.015, 1.0, 0.08)[:, None]
                    Gm[f] = (Mf * wm).T @ Mf
                    Rm[f] = (Mf * wm).T @ tf
                else:
                    Gm[f] = Mf.T @ Mf
                    Rm[f] = Mf.T @ tf

            reg_m = 25.0 * np.eye(M_DIM, dtype=np.float64)
            reg_m[0, 0] = 1e-4
            G_tot = Gm.sum(axis=0)
            R_tot = Rm.sum(axis=0)
            meta_w_full[t, k] = np.linalg.solve(G_tot + reg_m, R_tot).astype(np.float32)

            oof_blend = np.empty_like(g_tk)
            for f in range(n_folds):
                m = (fold_ids == f)
                wf = np.linalg.solve((G_tot - Gm[f]) + reg_m, R_tot - Rm[f]).astype(np.float32)
                Mf = build_meta7(g_tk[m].ravel(), s_tk[m].ravel(), c_tk[m].ravel(), et_tk[m].ravel(), rf_tk[m].ravel())
                oof_blend[m] = (Mf @ wf).reshape(g_tk[m].shape)

            if k < 6:
                gt_bool = (yt_all >= THRESHOLDS[k])
                luts_full[t][k] = fit_pava_fine(oof_blend.ravel(), gt_bool.ravel(), n_bins=n_bins)
                for f in range(n_folds):
                    tr_m = (fold_ids != f)
                    va_m = (fold_ids == f)
                    lut_f = fit_pava_fine(oof_blend[tr_m].ravel(), gt_bool[tr_m].ravel(), n_bins=n_bins)
                    cal_f = apply_pava_fine(oof_blend[va_m].ravel(), lut_f).reshape(oof_blend[va_m].shape)
                    oof_probs_u16[va_m, t, :, k] = np.clip(np.round(cal_f * 65535.0), 0, 65535).astype(np.uint16)
            else:
                mu_cl = np.clip(oof_blend, 0.0, 254.0 / 255.0)
                oof_mu_mse += float(np.mean((target - mu_cl) ** 2)) / 12.0

        for k in range(1, 6):
            oof_probs_u16[:, t, :, k] = np.minimum(oof_probs_u16[:, t, :, k], oof_probs_u16[:, t, :, k-1])

    print(f'[Meta] 4-fold OOF Blended Mean-Regression MSE = {oof_mu_mse:.6f}', flush=True)
    return meta_w_full, luts_full, oof_probs_u16

@nb.njit(fastmath=True)
def eval_coupled_lead_slice(probs_4d_u16, y_3d_u8, w_start, w_end, taus_2d, weights):
    hits = np.zeros(6, dtype=np.int64)
    misses = np.zeros(6, dtype=np.int64)
    fas = np.zeros(6, dtype=np.int64)
    thresh_u8 = np.array([16, 74, 133, 160, 181, 219], dtype=np.uint8)
    inv_65535 = np.float32(1.0 / 65535.0)
    _, _, P, _ = probs_4d_u16.shape

    for w in range(w_start, w_end):
        for t in range(12):
            for i in range(P):
                best_m = 0
                best_score = 0.0
                cum = 0.0
                for k in range(6):
                    pk = probs_4d_u16[w, t, i, k] * inv_65535
                    cum += weights[k] * (pk - taus_2d[t, k])
                    if cum > best_score:
                        best_score = cum
                        best_m = k + 1
                yt = y_3d_u8[w, t, i]
                for k in range(6):
                    gt = yt >= thresh_u8[k]
                    pr = best_m >= (k + 1)
                    if gt and pr:
                        hits[k] += 1
                    elif gt and not pr:
                        misses[k] += 1
                    elif (not gt) and pr:
                        fas[k] += 1
    return hits, misses, fas

_SH_P4 = None
_SH_Y3 = None
_SH_WB = None

def _worker_lead_slice(args):
    cid, taus_2d, weights = args
    ws, we = _SH_WB[cid]
    return eval_coupled_lead_slice(_SH_P4, _SH_Y3, ws, we, taus_2d, weights)

def eval_coupled_2d(pool, n_workers, taus_2d, weights):
    res = pool.map(_worker_lead_slice, [(cid, taus_2d, weights) for cid in range(n_workers)])
    h = sum(r[0] for r in res)
    m = sum(r[1] for r in res)
    f = sum(r[2] for r in res)
    csis = h / (h + m + f + 1e-4)
    return float(np.mean(csis)), csis, h, m, f

def make_taus_2d(base_taus, slopes):
    t_norm = ((np.arange(12, dtype=np.float64) - 5.5) / 5.5)[:, None]
    return np.clip(base_taus[None, :] + t_norm * slopes[None, :], 0.015, 0.85)

@nb.njit(fastmath=True)
def decode_predictions_frame(probs_6, mu_pred, taus_t, weights):
    N = mu_pred.shape[0]
    out = np.empty(N, dtype=np.float32)
    lows = np.array([0.0, 16.0, 74.0, 133.0, 160.0, 181.0, 219.0], dtype=np.float32)
    highs = np.array([15.9, 73.9, 132.9, 159.9, 180.9, 218.9, 254.0], dtype=np.float32)
    for i in range(N):
        pprev = 1.0
        best_m = 0
        best_score = 0.0
        cum = 0.0
        for k in range(6):
            pk = probs_6[i, k]
            if pk < 0.0: pk = 0.0
            elif pk > pprev: pk = pprev
            pprev = pk
            cum += weights[k] * (pk - taus_t[k])
            if cum > best_score:
                best_score = cum
                best_m = k + 1
        v = mu_pred[i]
        lo = lows[best_m]
        hi = highs[best_m]
        if v < lo: v = lo
        elif v > hi: v = hi
        out[i] = v
    return out

def _worker_predict_save(args):
    fi, out_dir = args
    W_glob, W_strm, W_core, et_full, rf_full, tree_cols, meta_w, luts, taus_2d, weights = _COW_PRED
    x = np.load(fi)
    vyc, vxc, vye, vxe, vym, vxm = estimate_triple_flow(x)
    I0, I0_sm2, cr, ce, dm = build_t0_cubes(x, vyc, vxc, vye, vxe, vym, vxm)
    dyc, dxc = GRID_Y.copy(), GRID_X.copy()
    dye, dxe = GRID_Y.copy(), GRID_X.copy()
    dym, dxm = GRID_Y.copy(), GRID_X.copy()

    pg_all = np.empty((12, 384 * 384, 7), dtype=np.float32)
    ps_all = np.empty((12, 384 * 384, 7), dtype=np.float32)
    pc_all = np.empty((12, 384 * 384, 7), dtype=np.float32)

    batches = [[] for _ in range(4)]
    slots = [[] for _ in range(4)]

    for t in range(12):
        gam_c = 0.87 ** t
        vyct = gam_c * vyc + (1.0 - gam_c) * vym
        vxct = gam_c * vxc + (1.0 - gam_c) * vxm
        gam_e = 0.84 ** t
        vyet = gam_e * vye + (1.0 - gam_e) * vym
        vxet = gam_e * vxe + (1.0 - gam_e) * vxm

        dyc, dxc = step_departure_coords(dyc, dxc, vyct, vxct)
        dye, dxe = step_departure_coords(dye, dxe, vyet, vxet)
        dym, dxm = step_departure_coords(dym, dxm, vym, vxm)

        Ft, ws, _ = extract_lead_design(I0, I0_sm2, cr, ce, dm, dyc, dxc, dye, dxe, dym, dxm, t, 1)
        pg_all[t] = np.clip(Ft @ W_glob[t], -0.25, 1.25)
        ps_all[t] = np.clip(Ft @ W_strm[t], -0.25, 1.25)
        pc_all[t] = np.clip(Ft @ W_core[t], -0.25, 1.25)

        # Evaluate smooth nonlinear tree ensembles at exact 3x3 block centers (1::3 -> 128x128)
        Ft_sub = Ft.reshape(384, 384, -1)[1::3, 1::3, :].reshape(128 * 128, -1)
        ws_sub = ws.reshape(384, 384)[1::3, 1::3].ravel()

        reg_id = lead_to_regime4(t)
        act_sub = (ws_sub > 0.22) | (Ft_sub[:, 12] > 0.012)
        n_act = int(np.count_nonzero(act_sub))
        if n_act > 0:
            sx = np.hstack([Ft_sub[act_sub][:, tree_cols], np.full((n_act, 1), np.float32(t / 11.0), dtype=np.float32)])
            batches[reg_id].append(sx)
            slots[reg_id].append((t, act_sub, n_act))

    pet_sub = np.zeros((12, 128 * 128, 7), dtype=np.float32)
    prf_sub = np.zeros((12, 128 * 128, 7), dtype=np.float32)
    for reg_id in range(4):
        if batches[reg_id]:
            Xb = np.vstack(batches[reg_id])
            Pet = np.clip(et_full[reg_id].predict(Xb), 0.0, 1.05)
            Prf = np.clip(rf_full[reg_id].predict(Xb), 0.0, 1.05)
            pos = 0
            for t, act_sub, n_act in slots[reg_id]:
                pet_sub[t, act_sub] = Pet[pos:pos + n_act]
                prf_sub[t, act_sub] = Prf[pos:pos + n_act]
                pos += n_act

    pred_seq = np.empty((12, 384, 384), dtype=np.float32)
    for t in range(12):
        et_full_t = np.empty((384 * 384, 7), dtype=np.float32)
        rf_full_t = np.empty((384 * 384, 7), dtype=np.float32)
        e2d = pet_sub[t].reshape(128, 128, 7)
        r2d = prf_sub[t].reshape(128, 128, 7)
        for k in range(7):
            et_full_t[:, k] = upsample_3x(np.ascontiguousarray(e2d[:, :, k])).ravel()
            rf_full_t[:, k] = upsample_3x(np.ascontiguousarray(r2d[:, :, k])).ravel()

        probs_t = np.empty((384 * 384, 6), dtype=np.float32)
        beta_t = np.float32(0.15 + 0.30 * (t / 11.0))
        for k in range(6):
            Mf = build_meta7(pg_all[t, :, k], ps_all[t, :, k], pc_all[t, :, k], et_full_t[:, k], rf_full_t[:, k])
            bl = Mf @ meta_w[t, k]
            pk = apply_pava_fine(bl, luts[t][k]).reshape(384, 384)
            pk = (1.0 - beta_t) * pk + beta_t * tent_blur(pk, 1)
            probs_t[:, k] = pk.ravel()

        Mf6 = build_meta7(pg_all[t, :, 6], ps_all[t, :, 6], pc_all[t, :, 6], et_full_t[:, 6], rf_full_t[:, 6])
        mu_t = np.clip((Mf6 @ meta_w[t, 6]) * 255.0, 0.0, 254.0)
        pred_seq[t] = decode_predictions_frame(probs_t, mu_t, taus_2d[t], weights).reshape(384, 384)

    pred_seq = np.nan_to_num(pred_seq, nan=0.0, posinf=254.0, neginf=0.0)
    pred_seq = np.clip(pred_seq, 0.0, 254.0).astype(np.float32)
    out_path = os.path.join(out_dir, os.path.basename(fi))
    np.save(out_path, pred_seq)
    return os.path.basename(fi)

def main():
    global _COW_P2, _COW_PRED, _SH_P4, _SH_Y3, _SH_WB
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', default='/data/train')
    parser.add_argument('--dev-dir', default='/data/dev')
    parser.add_argument('--test-dir', default='/data/test')
    parser.add_argument('--output-dir', default='/output')
    args = parser.parse_args()

    np.random.seed(42)
    t_start = time.time()

    train_in = sorted(glob.glob(os.path.join(args.train_dir, 'input', '*.npy')))
    train_tg = sorted(glob.glob(os.path.join(args.train_dir, 'target', '*.npy')))
    assert len(train_in) > 0 and len(train_in) == len(train_tg)

    use_dev_in_fit = (
        os.path.abspath(args.test_dir) != os.path.abspath(args.dev_dir)
        and os.path.isdir(os.path.join(args.dev_dir, 'target'))
    )
    if use_dev_in_fit:
        dev_in = sorted(glob.glob(os.path.join(args.dev_dir, 'input', '*.npy')))
        dev_tg = sorted(glob.glob(os.path.join(args.dev_dir, 'target', '*.npy')))
        if len(dev_in) > 0 and len(dev_in) == len(dev_tg):
            train_in = train_in + dev_in
            train_tg = train_tg + dev_tg

    n_folds = 4
    fold_ids, n_comps = build_event_folds(train_in, train_tg, n_folds=n_folds)

    # Warmup Numba JIT before fork
    x0 = np.load(train_in[0])
    vy0, vx0, vye0, vxe0, vym0, vxm0 = estimate_triple_flow(x0)
    I0_0, I0_s2, cr0, ce0, dm0 = build_t0_cubes(x0, vy0, vx0, vye0, vxe0, vym0, vxm0)
    F0, _, _ = extract_lead_design(I0_0, I0_s2, cr0, ce0, dm0, GRID_Y, GRID_X, GRID_Y, GRID_X, GRID_Y, GRID_X, 0, 6)
    _ = extract_lead_design(I0_0, I0_s2, cr0, ce0, dm0, GRID_Y, GRID_X, GRID_Y, GRID_X, GRID_Y, GRID_X, 0, 1)
    _ = upsample_3x(np.zeros((128, 128), dtype=np.float32))
    _ = eval_coupled_lead_slice(np.zeros((2, 12, 10, 6), np.uint16), np.zeros((2, 12, 10), np.uint8), 0, 2, np.ones((12, 6))*0.2, np.ones(6))
    _ = decode_predictions_frame(np.zeros((10, 6), np.float32), np.zeros(10, np.float32), np.ones(6)*0.2, np.ones(6))
    D = F0.shape[1]
    tree_cols = get_tree_feature_indices(D)
    print(f'[Fit] {len(train_in)} windows ({n_comps} events, dev_included={use_dev_in_fit}), D={D}, TreeCols={len(tree_cols)+1} ({time.time()-t_start:.1f}s)', flush=True)

    stride = 6
    n_tr = len(train_in)
    pix_pf = (384 // stride) * (384 // stride)
    n_workers = 4

    t1 = time.time()
    idxs = np.array_split(np.arange(n_tr), 16)
    tasks1 = [(cid, [train_in[i] for i in ch], [train_tg[i] for i in ch], fold_ids[ch], n_folds, stride, D, tree_cols)
              for cid, ch in enumerate(idxs)]
    with Pool(n_workers) as pool:
        res1 = pool.map(_worker_pass1, tasks1)

    G_glob = sum(r[0] for r in res1)
    R_glob = sum(r[1] for r in res1)
    G_strm = sum(r[2] for r in res1)
    R_strm = sum(r[3] for r in res1)
    G_core = sum(r[4] for r in res1)
    R_core = sum(r[5] for r in res1)
    tx_rf = [[np.vstack([r[6][reg][f] for r in res1]) for f in range(n_folds)] for reg in range(4)]
    ty_rf = [[np.vstack([r[7][reg][f] for r in res1]) for f in range(n_folds)] for reg in range(4)]
    tw_rf = [[np.concatenate([r[8][reg][f] for r in res1]) for f in range(n_folds)] for reg in range(4)]
    del res1
    print(f'[Fit] Pass 1 done in {time.time()-t1:.1f}s | Tree rows={[sum(len(tx_rf[r][f]) for f in range(n_folds)) for r in range(4)]}', flush=True)

    W_glob_full, W_glob_oof = solve_tuned_ridge(G_glob, R_glob, max_lam_high_t=160.0)
    W_strm_full, W_strm_oof = solve_tuned_ridge(G_strm, R_strm, max_lam_high_t=200.0)
    W_core_full, W_core_oof = solve_tuned_ridge(G_core, R_core, max_lam_high_t=250.0)

    t_tr = time.time()
    et_oof, et_full, rf_oof, rf_full = fit_dual_tree_families(tx_rf, ty_rf, tw_rf, n_folds=n_folds)
    del tx_rf, ty_rf, tw_rf
    print(f'[Fit] Horvitz-Thompson Variance-Equalized ExtraTrees + RandomForest fitted in {time.time()-t_tr:.1f}s', flush=True)

    t2 = time.time()
    _COW_P2 = (W_glob_oof, W_strm_oof, W_core_oof, et_oof, rf_oof, tree_cols)
    oof_glob = np.empty((n_tr, 12, pix_pf, 7), dtype=np.float16)
    oof_strm = np.empty((n_tr, 12, pix_pf, 7), dtype=np.float16)
    oof_core = np.empty((n_tr, 12, pix_pf, 7), dtype=np.float16)
    oof_et = np.empty((n_tr, 12, pix_pf, 7), dtype=np.float16)
    oof_rf = np.empty((n_tr, 12, pix_pf, 7), dtype=np.float16)
    oof_y = np.empty((n_tr, 12, pix_pf), dtype=np.uint8)

    tasks2 = [(w, train_in[w], train_tg[w], int(fold_ids[w]), stride) for w in range(n_tr)]
    with Pool(n_workers) as pool:
        for w_idx, pg, ps, pc, pet, prf, yw in pool.imap_unordered(_worker_pass2, tasks2, chunksize=8):
            oof_glob[w_idx] = pg
            oof_strm[w_idx] = ps
            oof_core[w_idx] = pc
            oof_et[w_idx] = pet
            oof_rf[w_idx] = prf
            oof_y[w_idx] = yw
    _COW_P2 = None
    del et_oof, rf_oof
    print(f'[Fit] Pass 2 5-family OOF collected in {time.time()-t2:.1f}s', flush=True)

    t_m = time.time()
    meta_w_full, luts_full, oof_probs_u16 = fit_meta_ensemble(
        oof_glob, oof_strm, oof_core, oof_et, oof_rf, oof_y, fold_ids, n_folds=n_folds, n_bins=1024
    )
    del oof_glob, oof_strm, oof_core, oof_et, oof_rf

    _SH_P4 = oof_probs_u16
    _SH_Y3 = oof_y
    w_edges = np.linspace(0, n_tr, n_workers + 1, dtype=np.int64)
    _SH_WB = [(int(w_edges[i]), int(w_edges[i+1])) for i in range(n_workers)]
    N_tot = float(oof_y.size)

    base_taus = np.array([0.35, 0.30, 0.22, 0.18, 0.15, 0.10], dtype=np.float64)
    slopes = np.zeros(6, dtype=np.float64)
    weights = np.array([1.0, 2.0, 8.0, 20.0, 45.0, 150.0], dtype=np.float64)
    best_csim = -1.0
    best_taus = base_taus.copy()
    best_slopes = slopes.copy()
    best_weights = weights.copy()

    with Pool(n_workers) as pool:
        for _ in range(12):
            t2d = make_taus_2d(base_taus, slopes)
            csim, csis, h, m, f = eval_coupled_2d(pool, n_workers, t2d, weights)
            if csim > best_csim:
                best_csim, best_taus, best_weights = csim, base_taus.copy(), weights.copy()
            D_bar = (h + m + f + 1e-4) / N_tot
            base_taus = csis / (1.0 + csis)
            weights = (1.0 + csis) / np.maximum(D_bar, 1e-5)
            weights = weights / weights[0]

        t2d = make_taus_2d(base_taus, slopes)
        csim, _, _, _, _ = eval_coupled_2d(pool, n_workers, t2d, weights)
        if csim > best_csim:
            best_csim, best_taus, best_weights = csim, base_taus.copy(), weights.copy()

        base_taus, weights = best_taus.copy(), best_weights.copy()
        for _ in range(2):
            for k in [5, 4, 3, 2, 1, 0]:
                tc = base_taus[k]
                for cand in np.linspace(max(0.02, tc * 0.68), min(0.65, tc * 1.40), 19):
                    old = base_taus[k]
                    base_taus[k] = cand
                    sc, _, _, _, _ = eval_coupled_2d(pool, n_workers, make_taus_2d(base_taus, slopes), weights)
                    if sc > best_csim:
                        best_csim = sc
                        best_taus = base_taus.copy()
                    else:
                        base_taus[k] = old
                base_taus = best_taus.copy()

            for k in [5, 4, 3, 2, 1, 0]:
                sc_c = slopes[k]
                for cand in np.linspace(sc_c - 0.06, sc_c + 0.06, 17):
                    old = slopes[k]
                    slopes[k] = cand
                    sc, _, _, _, _ = eval_coupled_2d(pool, n_workers, make_taus_2d(base_taus, slopes), weights)
                    if sc > best_csim:
                        best_csim = sc
                        best_slopes = slopes.copy()
                    else:
                        slopes[k] = old
                slopes = best_slopes.copy()

            for k in [5, 4, 3, 2, 1]:
                wc = weights[k]
                for cand in wc * np.array([0.7, 0.85, 1.0, 1.18, 1.4]):
                    old = weights[k]
                    weights[k] = cand
                    sc, _, _, _, _ = eval_coupled_2d(pool, n_workers, make_taus_2d(base_taus, slopes), weights)
                    if sc > best_csim:
                        best_csim = sc
                        best_weights = weights.copy()
                    else:
                        weights[k] = old
                weights = best_weights.copy()

        taus_2d_opt = make_taus_2d(best_taus, best_slopes)
        _, best_oof_csis, _, _, _ = eval_coupled_2d(pool, n_workers, taus_2d_opt, best_weights)

    print(f'[Calib] Meta+PAVA+Coupled OOF CSI-M = {best_csim:.5f} ({time.time()-t_m:.1f}s) | per-T = {[round(float(x),4) for x in best_oof_csis]}', flush=True)

    _SH_P4 = None
    _SH_Y3 = None
    del oof_probs_u16, oof_y

    os.makedirs(args.output_dir, exist_ok=True)
    test_in = sorted(glob.glob(os.path.join(args.test_dir, 'input', '*.npy')))
    t3 = time.time()
    _COW_PRED = (W_glob_full, W_strm_full, W_core_full, et_full, rf_full, tree_cols, meta_w_full, luts_full, taus_2d_opt, best_weights)
    pred_tasks = [(fi, args.output_dir) for fi in test_in]
    with Pool(n_workers) as pool:
        done = list(pool.imap_unordered(_worker_predict_save, pred_tasks, chunksize=2))
    _COW_PRED = None
    print(f'[Infer] Wrote {len(done)} predictions to {args.output_dir} in {time.time()-t3:.1f}s (Total: {time.time()-t_start:.1f}s)', flush=True)

if __name__ == '__main__':
    main()
