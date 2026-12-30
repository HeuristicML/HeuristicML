import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit, prange
from PIL import Image
from sklearn.cluster import KMeans

from saliency import compute_saliency_map
from dsift_numba import _dsift_3ch_with_color
from fisher_vector import PCAWhitener, DiagGMMFisher

_G_STATE_V2 = {}


@njit(fastmath=True)
def _sample_rich_patches(rgb_f32: np.ndarray, lab_f32: np.ndarray, hsv_f32: np.ndarray,
                         ycb_f32: np.ndarray, opp_f32: np.ndarray, gmag: np.ndarray,
                         lap_abs: np.ndarray, ori_f32: np.ndarray, lbp_u8: np.ndarray,
                         sal: np.ndarray, patch_sz: int, step: int):
    """Rich multi-channel Color + Gradient + Laplacian + LBP patch descriptor (48 dims)."""
    h, w, _ = rgb_f32.shape
    n_y = (h - patch_sz) // step + 1
    n_x = (w - patch_sz) // step + 1
    if n_y <= 0 or n_x <= 0:
        return np.zeros((0, 48), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
    n = n_y * n_x
    # mean(R,G,B,L,a,b,S,V,O1,O2,Cr,Cb) = 12
    # std(R,G,B,L,a,b,S,V,O1,O2,Cr,Cb) = 12
    # Hue cos/sin (S-weighted) = 2
    # gmag_m, gmag_s, lap_m, edge_frac, lap/gm = 5
    # 4-bin ori hist (sqrt) = 4
    # 10-bin compact uniform LBP hist (sqrt) = 10
    # rg, gg chromaticity mean = 2
    # brightness contrast (max-min gray) = 1
    # TOTAL = 48 dims
    feats = np.zeros((n, 48), dtype=np.float32)
    coords = np.zeros((n, 2), dtype=np.float32)
    sal_w = np.zeros(n, dtype=np.float32)
    st = 2 if patch_sz >= 10 else 1
    idx = 0
    for py in range(n_y):
        y0 = py * step
        cy = (y0 + 0.5 * patch_sz) / h
        for px in range(n_x):
            x0 = px * step
            cx = (x0 + 0.5 * patch_sz) / w
            coords[idx, 0] = cx
            coords[idx, 1] = cy
            cnt = 0.0
            sm = np.zeros(12, dtype=np.float64)
            sq = np.zeros(12, dtype=np.float64)
            hc = 0.0; hs = 0.0; hsw = 0.0
            gm1 = 0.0; gm2 = 0.0; lm1 = 0.0; ef = 0.0; sal_s = 0.0
            oh = np.zeros(4, dtype=np.float64)
            lbph = np.zeros(10, dtype=np.float64)
            rg_s = 0.0; gg_s = 0.0
            gmin = 10.0; gmax = -10.0
            for y in range(y0, y0 + patch_sz, st):
                for x in range(x0, x0 + patch_sz, st):
                    r = rgb_f32[y, x, 0]; g = rgb_f32[y, x, 1]; b = rgb_f32[y, x, 2]
                    vals = (
                        r, g, b,
                        lab_f32[y, x, 0], lab_f32[y, x, 1], lab_f32[y, x, 2],
                        hsv_f32[y, x, 1], hsv_f32[y, x, 2],
                        opp_f32[y, x, 1], opp_f32[y, x, 2],
                        ycb_f32[y, x, 1], ycb_f32[y, x, 2],
                    )
                    for k in range(12):
                        v = vals[k]
                        sm[k] += v
                        sq[k] += v * v
                    lum = r + g + b + 0.05
                    rg_s += r / lum
                    gg_s += g / lum
                    gv = opp_f32[y, x, 0]
                    if gv < gmin: gmin = gv
                    if gv > gmax: gmax = gv
                    hue_rad = hsv_f32[y, x, 0] * (2.0 * np.pi)
                    sat = hsv_f32[y, x, 1]
                    hc += sat * np.cos(hue_rad)
                    hs += sat * np.sin(hue_rad)
                    hsw += sat
                    gm = gmag[y, x]
                    gm1 += gm; gm2 += gm * gm
                    lm1 += lap_abs[y, x]
                    if gm > 0.14: ef += 1.0
                    ob = int(ori_f32[y, x] * 4.0) & 3
                    oh[ob] += gm
                    lb = int(lbp_u8[y, x])
                    if lb >= 10: lb = 9
                    lbph[lb] += 1.0
                    sal_s += sal[y, x]
                    cnt += 1.0
            ic = 1.0 / max(cnt, 1.0)
            for k in range(12):
                m = sm[k] * ic
                feats[idx, k] = m
                feats[idx, 12 + k] = np.sqrt(max(sq[k] * ic - m * m, 0.0))
            if hsw > 1e-6:
                feats[idx, 24] = hc / hsw
                feats[idx, 25] = hs / hsw
            gm_m = gm1 * ic
            feats[idx, 26] = gm_m
            feats[idx, 27] = np.sqrt(max(gm2 * ic - gm_m * gm_m, 0.0))
            feats[idx, 28] = lm1 * ic
            feats[idx, 29] = ef * ic
            feats[idx, 30] = lm1 * ic / (gm_m + 0.05)
            oh_sum = oh[0] + oh[1] + oh[2] + oh[3] + 1e-6
            for k in range(4):
                feats[idx, 31 + k] = np.sqrt(oh[k] / oh_sum)
            for k in range(10):
                feats[idx, 35 + k] = np.sqrt(lbph[k] * ic)
            feats[idx, 45] = rg_s * ic
            feats[idx, 46] = gg_s * ic
            feats[idx, 47] = gmax - gmin
            sal_w[idx] = sal_s * ic
            idx += 1
    return feats, coords, sal_w


@njit(fastmath=True)
def _fast_lbp8_map(gray_u8: np.ndarray) -> np.ndarray:
    """Fast uniform-count LBP (0..9: number of 1-bits for rotation-invariant texture, 9=non-uniform)."""
    h, w = gray_u8.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = int(gray_u8[y, x])
            b0 = 1 if int(gray_u8[y - 1, x - 1]) >= c else 0
            b1 = 1 if int(gray_u8[y - 1, x]) >= c else 0
            b2 = 1 if int(gray_u8[y - 1, x + 1]) >= c else 0
            b3 = 1 if int(gray_u8[y, x + 1]) >= c else 0
            b4 = 1 if int(gray_u8[y + 1, x + 1]) >= c else 0
            b5 = 1 if int(gray_u8[y + 1, x]) >= c else 0
            b6 = 1 if int(gray_u8[y + 1, x - 1]) >= c else 0
            b7 = 1 if int(gray_u8[y, x - 1]) >= c else 0
            trans = (
                (b0 != b1) + (b1 != b2) + (b2 != b3) + (b3 != b4) +
                (b4 != b5) + (b5 != b6) + (b6 != b7) + (b7 != b0)
            )
            if trans <= 2:
                out[y, x] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7
            else:
                out[y, x] = 9
    return out


def _extract_v2_raw(rgb_u8: np.ndarray, sal_map: np.ndarray, max_side: int = 232):
    h0, w0 = rgb_u8.shape[:2]
    sc = max_side / max(h0, w0)
    nh = max(48, int(round(h0 * sc)))
    nw = max(48, int(round(w0 * sc)))
    sm = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    sal_sm = cv2.resize(sal_map, (nw, nh), interpolation=cv2.INTER_LINEAR)

    rf = sm.astype(np.float32) * np.float32(1.0 / 255.0)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32(1.0 / 255.0)
    ycb = cv2.cvtColor(sm, cv2.COLOR_RGB2YCrCb).astype(np.float32) * np.float32(1.0 / 255.0)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] *= np.float32(1.0 / 180.0)
    hsv[:, :, 1] *= np.float32(1.0 / 255.0)
    hsv[:, :, 2] *= np.float32(1.0 / 255.0)

    r, g, b = rf[:, :, 0], rf[:, :, 1], rf[:, :, 2]
    opp = np.empty_like(rf)
    opp[:, :, 0] = (r + g + b) * (1.0 / 3.0)
    opp[:, :, 1] = (r - g) * 0.7071
    opp[:, :, 2] = (r + g - 2.0 * b) * 0.4082

    gray_f = opp[:, :, 0]
    gray_u8 = np.clip(gray_f * 255.0, 0, 255).astype(np.uint8)
    lbp_u8 = _fast_lbp8_map(gray_u8)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.sqrt(gx * gx + gy * gy)
    ori = (np.arctan2(gy, gx) % np.pi) * np.float32(1.0 / np.pi)
    lap_abs = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3))

    # Multi-scale RGB-SIFT + HSV(SV)-mean/std!
    # Also compute dense SIFT on raw RGB channels (distinct from Opponent!)
    d_rgb_list, col_list, xy_list = [], [], []
    for cell_sz, step_c in ((4, 2), (6, 2), (9, 1)):
        d0, d1, d2, col, xy = _dsift_3ch_with_color(rf, hsv, cell_sz, step_c)
        if d0.shape[0] > 0:
            d_rgb_list.append(np.hstack([d0, d1, d2]))
            col_list.append(col)
            xy_list.append(xy)
    drgb = np.vstack(d_rgb_list)
    col_hsv = np.vstack(col_list)
    xy_d = np.vstack(xy_list)
    ix = np.clip((xy_d[:, 0] * (nw - 1)).astype(np.int32), 0, nw - 1)
    iy = np.clip((xy_d[:, 1] * (nh - 1)).astype(np.int32), 0, nh - 1)
    sal_d = sal_sm[iy, ix]

    # Multi-scale Rich Color+LBP+Edge patches (sizes 6, 10, 16, 26)
    p_fs, p_xys, p_sals = [], [], []
    for ps, stp in ((6, 5), (10, 8), (16, 12), (26, 18)):
        pf, pxy, psal = _sample_rich_patches(rf, lab, hsv, ycb, opp, gmag, lap_abs, ori, lbp_u8, sal_sm, ps, stp)
        if pf.shape[0] > 0:
            p_fs.append(pf); p_xys.append(pxy); p_sals.append(psal)
    p_f = np.vstack(p_fs)
    p_xy = np.vstack(p_xys)
    p_sal = np.concatenate(p_sals)

    # Also compute patch_only RGB+Lab color descriptors (pure fine-scale color-SIFT supplement)
    return drgb, col_hsv, xy_d, sal_d, p_f, p_xy, p_sal


def _warmup_v2():
    dummy = np.zeros((96, 96, 3), dtype=np.uint8)
    sal = np.full((96, 96), 0.5, dtype=np.float32)
    _extract_v2_raw(dummy, sal, max_side=96)


def _sample_v2_one(args):
    path, max_d, seed = args
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    sal = compute_saliency_map(arr)
    drgb, col_hsv, xy_d, sal_d, pf, pxy, psal = _extract_v2_raw(arr, sal, max_side=232)

    n = drgb.shape[0]
    m = min(n, max_d)
    id1 = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
    pos_d = np.column_stack([np.abs(xy_d[id1, 0] - 0.5), xy_d[id1, 1] - 0.5]).astype(np.float32)
    sr = np.hstack([drgb[id1], col_hsv[id1]])

    np_ = pf.shape[0]
    mp = min(np_, max_d)
    id2 = rng.choice(np_, size=mp, replace=False) if mp < np_ else np.arange(np_)
    pos_p = np.column_stack([np.abs(pxy[id2, 0] - 0.5), pxy[id2, 1] - 0.5]).astype(np.float32)
    sp = np.hstack([pf[id2], pos_p * 0.6])
    return sr, pos_d, sp


def _spatial_weights_v2(xy: np.ndarray, sal: np.ndarray):
    # 9 regions: full, fg, bg, b0, b1, b2, b3 (4x1 horiz!), ctr, out
    n = xy.shape[0]
    ones = np.ones(n, dtype=np.float32)
    fg = np.clip(sal ** 1.5, 0.0, 1.0).astype(np.float32)
    bg = np.clip((1.0 - sal) ** 1.5, 0.0, 1.0).astype(np.float32)
    y = xy[:, 1]
    ax = np.abs(xy[:, 0] - 0.5)
    b0 = (y < 0.28).astype(np.float32)
    b1 = ((y >= 0.22) & (y < 0.52)).astype(np.float32)
    b2 = ((y >= 0.48) & (y < 0.78)).astype(np.float32)
    b3 = (y >= 0.72).astype(np.float32)
    ctr = ((ax < 0.28) & (y > 0.20) & (y < 0.80)).astype(np.float32)
    out = 1.0 - ctr
    # Also 2x2 symmetric upper/lower inner/outer? Already captured by b0..b3 + ctr/out!
    return [ones, fg, bg, b0, b1, b2, b3, ctr, out]


def _encode_soft_bovw_v2(Z, coords, sal, centers, sigma2, n_top=5):
    zn = np.sum(Z * Z, axis=1, keepdims=True)
    cn = np.sum(centers * centers, axis=1, keepdims=True).T
    d2 = np.maximum(zn + cn - 2.0 * (Z @ centers.T), 0.0)
    K = centers.shape[0]
    idx = np.argpartition(d2, n_top, axis=1)[:, :n_top]
    rows = np.arange(Z.shape[0])[:, None]
    d_top = d2[rows, idx]
    w_top = np.exp(-d_top / (2.0 * sigma2 + 1e-8))
    w_top /= (w_top.sum(axis=1, keepdims=True) + 1e-12)
    wlist = _spatial_weights_v2(coords, sal)
    # full, fg, bg, top(b0), mid(b1+b2), bot(b3), ctr => 7 regions
    regs = [wlist[0], wlist[1], wlist[2], wlist[3], np.maximum(wlist[4], wlist[5]), wlist[6], wlist[7]]
    outs = []
    idx_flat = idx.ravel()
    for rw in regs:
        hw = (w_top * rw[:, None]).ravel()
        h = np.bincount(idx_flat, weights=hw, minlength=K).astype(np.float32)
        h /= (h.sum() + 1e-8)
        outs.append(np.sqrt(h))
    return np.concatenate(outs).astype(np.float32)


def _init_w_v2(state):
    global _G_STATE_V2
    _G_STATE_V2 = state
    cv2.setNumThreads(1)


def _encode_v2_one(path: str):
    st = _G_STATE_V2
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    arr_f = np.ascontiguousarray(arr[:, ::-1, :])
    sal = compute_saliency_map(arr)
    sal_f = np.ascontiguousarray(sal[:, ::-1])

    dr1, ch1, xyd1, sald1, pf1, pxy1, psal1 = _extract_v2_raw(arr, sal, max_side=232)
    dr2, ch2, xyd2, sald2, pf2, pxy2, psal2 = _extract_v2_raw(arr_f, sal_f, max_side=232)

    def pr_d(dr, ch, xyd):
        pos = np.column_stack([np.abs(xyd[:, 0] - 0.5), xyd[:, 1] - 0.5]).astype(np.float32)
        zr = np.hstack([st["pca_rgb"].transform(np.hstack([dr, ch])), pos * st["pos_w_rgb"]])
        return zr

    def pr_p(pf, pxy):
        pos = np.column_stack([np.abs(pxy[:, 0] - 0.5), pxy[:, 1] - 0.5]).astype(np.float32)
        return st["pca_rich"].transform(np.hstack([pf, pos * 0.6]))

    zr1 = pr_d(dr1, ch1, xyd1)
    zr2 = pr_d(dr2, ch2, xyd2)
    zp1 = pr_p(pf1, pxy1)
    zp2 = pr_p(pf2, pxy2)

    Wd1 = _spatial_weights_v2(xyd1, sald1)
    Wd2 = _spatial_weights_v2(xyd2, sald2)
    Wp1 = _spatial_weights_v2(pxy1, psal1)
    Wp2 = _spatial_weights_v2(pxy2, psal2)

    Qr1 = st["gmm_rgb"].posteriors(zr1)
    Qr2 = st["gmm_rgb"].posteriors(zr2)
    fr1 = st["gmm_rgb"].encode_weighted_multi(zr1, Qr1, Wd1, intra_norm=True)
    fr2 = st["gmm_rgb"].encode_weighted_multi(zr2, Qr2, Wd2, intra_norm=True)
    fvs_r = [(a + b) / (np.linalg.norm(a + b) + 1e-8) for a, b in zip(fr1, fr2)]

    Qp1 = st["gmm_rich"].posteriors(zp1)
    Qp2 = st["gmm_rich"].posteriors(zp2)
    fp1 = st["gmm_rich"].encode_weighted_multi(zp1, Qp1, Wp1, intra_norm=True)
    fp2 = st["gmm_rich"].encode_weighted_multi(zp2, Qp2, Wp2, intra_norm=True)
    fvs_p = [(a + b) / (np.linalg.norm(a + b) + 1e-8) for a, b in zip(fp1, fp2)]

    # Rich-patch Soft-BoVW (K=512 -> 7 regions)
    bv_p = 0.5 * (
        _encode_soft_bovw_v2(zp1, pxy1, psal1, st["km_patch"], st["km_patch_s2"], n_top=5)
        + _encode_soft_bovw_v2(zp2, pxy2, psal2, st["km_patch"], st["km_patch_s2"], n_top=5)
    )

    def pack(fvs, idw):
        v = np.concatenate([fvs[i] * w for i, w in idw])
        v /= (np.linalg.norm(v) + 1e-8)
        return v.astype(np.float32)

    # Full + FG/BG + 4x1+Ctr/Out SPM
    r_full = fvs_r[0]
    r_fgbg = pack(fvs_r, [(1, 0.7071), (2, 0.7071)])
    r_spm = pack(fvs_r, [(3, 0.42), (4, 0.42), (5, 0.42), (6, 0.42), (7, 0.42), (8, 0.42)])

    p_full = fvs_p[0]
    p_fgbg = pack(fvs_p, [(1, 0.7071), (2, 0.7071)])
    p_spm = pack(fvs_p, [(3, 0.42), (4, 0.42), (5, 0.42), (6, 0.42), (7, 0.42), (8, 0.42)])

    return r_full, r_fgbg, r_spm, p_full, p_fgbg, p_spm, bv_p


def _fit_gmm_job_v2(args):
    nm, X, K, mi, seed = args
    return nm, DiagGMMFisher(n_components=K, max_iter=mi, seed=seed).fit(X)


def _chunked_gram_parallel(M: np.ndarray, is_f16: bool = False, scale: float = 16.0, blk: int = 1000, workers: int = 4) -> np.ndarray:
    N = M.shape[0]
    G = np.zeros((N, N), dtype=np.float32)
    inv_s2 = np.float32(1.0 / (scale * scale)) if is_f16 else np.float32(1.0)
    ranges = [(i0, min(N, i0 + blk)) for i0 in range(0, N, blk)]
    pairs = [(a, b) for ai, a in enumerate(ranges) for b in ranges[ai:]]

    def do_pair(pb):
        (i0, i1), (j0, j1) = pb
        Bi = M[i0:i1].astype(np.float32) if is_f16 else M[i0:i1]
        Bj = Bi if j0 == i0 else (M[j0:j1].astype(np.float32) if is_f16 else M[j0:j1])
        prod = (Bi @ Bj.T) * inv_s2
        G[i0:i1, j0:j1] = prod
        if j0 != i0:
            G[j0:j1, i0:i1] = prod.T

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(do_pair, pairs))
    return G


@njit(parallel=True, fastmath=True)
def _l1_dist_matrix(X: np.ndarray) -> np.ndarray:
    n, d = X.shape
    D = np.zeros((n, n), dtype=np.float32)
    for i in prange(n):
        for j in range(i + 1, n):
            s = 0.0
            for k in range(d):
                diff = X[i, k] - X[j, k]
                s += diff if diff >= 0.0 else -diff
            D[i, j] = s
            D[j, i] = s
    return D


def fit_and_extract_local_v2_kernels(train_paths: list, test_paths: list, workers: int = 4, seed: int = 123):
    t0 = time.time()
    _warmup_v2()
    rng = np.random.default_rng(seed)
    n_tr = len(train_paths)
    all_paths = list(train_paths) + list(test_paths)
    n_all = len(all_paths)

    n_samp = min(900, n_tr)
    sidx = rng.choice(n_tr, size=n_samp, replace=False)
    sargs = [(train_paths[i], 240, int(seed + i)) for i in sidx]
    print(f"[local_v2] Pass 1 sampling {n_samp} train imgs...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_sample_v2_one, sargs, chunksize=16))
    X_rgb = np.vstack([r[0] for r in rows])
    P_d = np.vstack([r[1] for r in rows])
    X_rich = np.vstack([r[2] for r in rows])
    del rows
    print(f"[local_v2] Sampled rgb={X_rgb.shape}, rich={X_rich.shape} ({time.time()-t0:.1f}s)", flush=True)

    pca_rgb = PCAWhitener(n_components=72, whiten=False).fit(X_rgb)
    pca_rich = PCAWhitener(n_components=36, whiten=False).fit(X_rich)

    Zr_raw = pca_rgb.transform(X_rgb)
    pos_w_rgb = float(np.mean(np.std(Zr_raw, axis=0)) * 0.7)
    Z_rgb = np.hstack([Zr_raw, P_d * pos_w_rgb])
    Z_rich = pca_rich.transform(X_rich)
    del X_rgb, P_d, X_rich, Zr_raw

    def sub(Z, m, s):
        if len(Z) <= m:
            return Z
        r = np.random.default_rng(s)
        return Z[r.choice(len(Z), size=m, replace=False)]

    print("[local_v2] Fitting 2 big GMMs (K=160 RGB-SIFT, K=192 RichColorLBP) + KMeans(512)...", flush=True)
    tg = time.time()
    jobs = [
        ("rgb", sub(Z_rgb, 140000, seed + 1), 160, 45, seed + 1),
        ("rich", sub(Z_rich, 160000, seed + 2), 192, 45, seed + 2),
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        gres = dict(ex.map(_fit_gmm_job_v2, jobs))

    Zp_sub = sub(Z_rich, 80000, seed + 3)
    km = KMeans(n_clusters=512, n_init=1, max_iter=35, random_state=seed + 3, algorithm="lloyd").fit(Zp_sub)
    centers = km.cluster_centers_.astype(np.float32)
    dists = np.sum((Zp_sub[:5000] - centers[km.labels_[:5000]]) ** 2, axis=1)
    km_s2 = float(np.median(dists)) * 0.5
    del Z_rgb, Z_rich, Zp_sub
    print(f"[local_v2] GMMs + KMeans fit in {time.time()-tg:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    state = dict(
        pca_rgb=pca_rgb, pca_rich=pca_rich, pos_w_rgb=pos_w_rgb,
        gmm_rgb=gres["rgb"], gmm_rich=gres["rich"],
        km_patch=centers, km_patch_s2=km_s2,
    )

    d_r = 2 * 160 * 74   # 23680
    d_p = 2 * 192 * 36   # 13824
    # Store SPM as float16, keep peak RAM safe (< 7 GB on 8000 imgs):
    # Wait: 6 * 8000 * 23680 * 2 = 2.2 GB!
    # r_full (float16, 379 MB), r_fgbg (f16, 757 MB), r_spm (f16, 2.27 GB)
    # p_full (f16, 221 MB), p_fgbg (f16, 442 MB), p_spm (f16, 1.32 GB)
    # bv_p (f32, 115 MB) -> total ~5.5 GB for 8k images!
    # Compute rgb Gram matrices first? Actually 5.5 GB fits easily in 16 GB!
    A_r_full = np.empty((n_all, d_r), dtype=np.float16)
    A_r_fgbg = np.empty((n_all, 2 * d_r), dtype=np.float16)
    A_r_spm = np.empty((n_all, 6 * d_r), dtype=np.float16)
    A_p_full = np.empty((n_all, d_p), dtype=np.float16)
    A_p_fgbg = np.empty((n_all, 2 * d_p), dtype=np.float16)
    A_p_spm = np.empty((n_all, 6 * d_p), dtype=np.float16)
    A_bvp = np.empty((n_all, 7 * 512), dtype=np.float32)

    print(f"[local_v2] Pass 2 encoding {n_all} imgs (d_r={d_r}, d_p={d_p})...", flush=True)
    tp = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_w_v2, initargs=(state,)) as ex:
        for i, res in enumerate(ex.map(_encode_v2_one, all_paths, chunksize=8)):
            rf_, rfb, rs, pf_, pfb, ps, bvp = res
            A_r_full[i] = (rf_ * 16.0).astype(np.float16)
            A_r_fgbg[i] = (rfb * 16.0).astype(np.float16)
            A_r_spm[i] = (rs * 16.0).astype(np.float16)
            A_p_full[i] = (pf_ * 16.0).astype(np.float16)
            A_p_fgbg[i] = (pfb * 16.0).astype(np.float16)
            A_p_spm[i] = (ps * 16.0).astype(np.float16)
            A_bvp[i] = bvp
            if (i + 1) % 1000 == 0:
                print(f"  encoded {i+1}/{n_all} ({time.time()-tp:.1f}s)", flush=True)

    print(f"[local_v2] Encoding done in {time.time()-tp:.1f}s. Computing Gram matrices...", flush=True)
    tm = time.time()
    kernels = {}
    kernels["rgb_sift_full"] = _chunked_gram_parallel(A_r_full, True, workers=workers); del A_r_full
    kernels["rgb_sift_fgbg"] = _chunked_gram_parallel(A_r_fgbg, True, workers=workers); del A_r_fgbg
    kernels["rgb_sift_spm"] = _chunked_gram_parallel(A_r_spm, True, workers=workers); del A_r_spm

    kernels["rich_patch_full"] = _chunked_gram_parallel(A_p_full, True, workers=workers); del A_p_full
    kernels["rich_patch_fgbg"] = _chunked_gram_parallel(A_p_fgbg, True, workers=workers); del A_p_fgbg
    kernels["rich_patch_spm"] = _chunked_gram_parallel(A_p_spm, True, workers=workers); del A_p_spm

    bvn = A_bvp / (np.linalg.norm(A_bvp, axis=1, keepdims=True) + 1e-8)
    kernels["bovw_patch_cos"] = _chunked_gram_parallel(bvn, False, workers=workers)
    pp = (A_bvp * A_bvp).astype(np.float32)
    d1 = _l1_dist_matrix(pp)
    med1 = float(np.median(d1[::4, ::4][d1[::4, ::4] > 0]))
    kernels["bovw_patch_l1"] = np.exp(-d1 / (med1 + 1e-8)).astype(np.float32)
    del A_bvp, bvn, pp, d1
    print(f"[local_v2] Done all 8 kernels in {time.time()-tm:.1f}s (TOTAL {time.time()-t0:.1f}s)", flush=True)
    return kernels
