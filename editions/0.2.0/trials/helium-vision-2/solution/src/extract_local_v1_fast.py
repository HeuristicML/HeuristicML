import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit, prange
from PIL import Image
from sklearn.cluster import KMeans

from saliency import compute_saliency_map
from dsift_numba import extract_dsift_and_patches
from fisher_vector import PCAWhitener, DiagGMMFisher

_G_STATE_V1 = {}


def _warmup_numba():
    dummy = np.zeros((96, 96, 3), dtype=np.uint8)
    sal = np.full((96, 96), 0.5, dtype=np.float32)
    extract_dsift_and_patches(dummy, sal, max_side=96)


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


def _sample_one_v1(args):
    path, max_desc_per_img, seed = args
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    sal = compute_saliency_map(arr)
    d0, d1, d2, col, xy, sal_d, pf, pxy, psal = extract_dsift_and_patches(arr, sal, max_side=208)

    n = d0.shape[0]
    m = min(n, max_desc_per_img)
    idx = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
    pos_d = np.column_stack([np.abs(xy[idx, 0] - 0.5), xy[idx, 1] - 0.5]).astype(np.float32)
    s_gray = d0[idx]
    s_opp = np.hstack([d0[idx], d1[idx], d2[idx]])
    s_labc = np.hstack([d0[idx], d1[idx], d2[idx], col[idx]])

    np_ = pf.shape[0]
    mp = min(np_, max_desc_per_img)
    idxp = rng.choice(np_, size=mp, replace=False) if mp < np_ else np.arange(np_)
    pos_p = np.column_stack([np.abs(pxy[idxp, 0] - 0.5), pxy[idxp, 1] - 0.5]).astype(np.float32)
    s_patch = np.hstack([pf[idxp], pos_p * 0.5])
    return s_gray, s_opp, s_labc, pos_d, s_patch


def _init_w_v1(state):
    global _G_STATE_V1
    _G_STATE_V1 = state
    cv2.setNumThreads(1)


def _spatial_weights(xy: np.ndarray, sal: np.ndarray):
    n = xy.shape[0]
    ones = np.ones(n, dtype=np.float32)
    fg = np.clip(sal ** 1.5, 0.0, 1.0).astype(np.float32)
    bg = np.clip((1.0 - sal) ** 1.5, 0.0, 1.0).astype(np.float32)
    y = xy[:, 1]
    ax = np.abs(xy[:, 0] - 0.5)
    top = (y < 0.35).astype(np.float32)
    mid = ((y >= 0.30) & (y <= 0.70)).astype(np.float32)
    bot = (y > 0.65).astype(np.float32)
    ctr = ((ax < 0.28) & (y > 0.20) & (y < 0.80)).astype(np.float32)
    out = 1.0 - ctr
    return [ones, fg, bg, top, mid, bot, ctr, out]


def _encode_fv_pair(gmm, Z1, Q1, W1, Z2, Q2, W2):
    fvs1 = gmm.encode_weighted_multi(Z1, Q1, W1, intra_norm=True)
    fvs2 = gmm.encode_weighted_multi(Z2, Q2, W2, intra_norm=True)
    res = []
    for a, b in zip(fvs1, fvs2):
        v = a + b
        v /= (np.linalg.norm(v) + 1e-8)
        res.append(v.astype(np.float32))
    return res


def _encode_soft_bovw(Z, coords, sal, centers, sigma2, n_top=5):
    zn = np.sum(Z * Z, axis=1, keepdims=True)
    cn = np.sum(centers * centers, axis=1, keepdims=True).T
    d2 = np.maximum(zn + cn - 2.0 * (Z @ centers.T), 0.0)
    K = centers.shape[0]
    idx = np.argpartition(d2, n_top, axis=1)[:, :n_top]
    rows = np.arange(Z.shape[0])[:, None]
    d_top = d2[rows, idx]
    w_top = np.exp(-d_top / (2.0 * sigma2 + 1e-8))
    w_top /= (w_top.sum(axis=1, keepdims=True) + 1e-12)
    weights_list = _spatial_weights(coords, sal)[:7]
    outs = []
    idx_flat = idx.ravel()
    for reg_w in weights_list:
        hw = (w_top * reg_w[:, None]).ravel()
        h = np.bincount(idx_flat, weights=hw, minlength=K).astype(np.float32)
        h /= (h.sum() + 1e-8)
        outs.append(np.sqrt(h))
    return np.concatenate(outs).astype(np.float32)


def _encode_one_v1(path: str):
    st = _G_STATE_V1
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    arr_f = np.ascontiguousarray(arr[:, ::-1, :])
    sal = compute_saliency_map(arr)
    sal_f = np.ascontiguousarray(sal[:, ::-1])

    d0, d1, d2, col, xy, sal_d, pf, pxy, psal = extract_dsift_and_patches(arr, sal, max_side=208)
    d0f, d1f, d2f, colf, xyf, sal_df, pff, pxyf, psalf = extract_dsift_and_patches(arr_f, sal_f, max_side=208)

    def prep_d(a0, a1, a2, ac, axy):
        pos = np.column_stack([np.abs(axy[:, 0] - 0.5), axy[:, 1] - 0.5]).astype(np.float32)
        zg = np.hstack([st["pca_gray"].transform(a0), pos * st["pos_w_gray"]])
        zo = np.hstack([st["pca_opp"].transform(np.hstack([a0, a1, a2, ac])), pos * st["pos_w_opp"]])
        zb = st["pca_bovw"].transform(np.hstack([a0, a1, a2]))
        return zg, zo, zb

    def prep_p(apf, apxy):
        pos = np.column_stack([np.abs(apxy[:, 0] - 0.5), apxy[:, 1] - 0.5]).astype(np.float32)
        return st["pca_patch"].transform(np.hstack([apf, pos * 0.5]))

    zg1, zo1, zb1 = prep_d(d0, d1, d2, col, xy)
    zg2, zo2, zb2 = prep_d(d0f, d1f, d2f, colf, xyf)
    zp1 = prep_p(pf, pxy)
    zp2 = prep_p(pff, pxyf)

    Wd1 = _spatial_weights(xy, sal_d)
    Wd2 = _spatial_weights(xyf, sal_df)
    Wp1 = _spatial_weights(pxy, psal)
    Wp2 = _spatial_weights(pxyf, psalf)

    Qg1 = st["gmm_gray"].posteriors(zg1); Qg2 = st["gmm_gray"].posteriors(zg2)
    fvs_gray = _encode_fv_pair(st["gmm_gray"], zg1, Qg1, Wd1, zg2, Qg2, Wd2)
    Qo1 = st["gmm_opp"].posteriors(zo1); Qo2 = st["gmm_opp"].posteriors(zo2)
    fvs_opp = _encode_fv_pair(st["gmm_opp"], zo1, Qo1, Wd1, zo2, Qo2, Wd2)
    Qp1 = st["gmm_patch"].posteriors(zp1); Qp2 = st["gmm_patch"].posteriors(zp2)
    fvs_patch = _encode_fv_pair(st["gmm_patch"], zp1, Qp1, Wp1, zp2, Qp2, Wp2)

    bv = 0.5 * (
        _encode_soft_bovw(zb1, xy, sal_d, st["km_opp"], st["km_opp_s2"], n_top=5)
        + _encode_soft_bovw(zb2, xyf, sal_df, st["km_opp"], st["km_opp_s2"], n_top=5)
    )

    def pack_reg(fvs, idx_weights):
        v = np.concatenate([fvs[i] * w for i, w in idx_weights])
        v /= (np.linalg.norm(v) + 1e-8)
        return v.astype(np.float32)

    return (
        fvs_gray[0],
        pack_reg(fvs_gray, [(1, 0.7071), (2, 0.7071)]),
        pack_reg(fvs_gray, [(3, 0.45), (4, 0.45), (5, 0.45), (6, 0.45), (7, 0.45)]),
        fvs_opp[0],
        pack_reg(fvs_opp, [(1, 0.7071), (2, 0.7071)]),
        pack_reg(fvs_opp, [(3, 0.45), (4, 0.45), (5, 0.45), (6, 0.45), (7, 0.45)]),
        fvs_patch[0],
        pack_reg(fvs_patch, [(1, 0.7071), (2, 0.7071)]),
        pack_reg(fvs_patch, [(3, 0.45), (4, 0.45), (5, 0.45), (6, 0.45), (7, 0.45)]),
        bv,
    )


def _fit_gmm_job(args):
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


def fit_and_extract_v1_kernels(train_paths: list, test_paths: list, workers: int = 4, seed: int = 42):
    t0 = time.time()
    _warmup_numba()
    rng = np.random.default_rng(seed)
    n_tr = len(train_paths)
    all_paths = list(train_paths) + list(test_paths)
    n_all = len(all_paths)

    n_samp = min(1000, n_tr)
    sidx = rng.choice(n_tr, size=n_samp, replace=False)
    sargs = [(train_paths[i], 220, int(seed + i)) for i in sidx]
    print(f"[v1] Pass 1 sampling {n_samp} train images...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_sample_one_v1, sargs, chunksize=16))

    X_gray = np.vstack([r[0] for r in rows])
    X_opp = np.vstack([r[1] for r in rows])
    X_labc = np.vstack([r[2] for r in rows])
    P_d = np.vstack([r[3] for r in rows])
    X_patch = np.vstack([r[4] for r in rows])
    del rows

    pca_gray = PCAWhitener(48, False).fit(X_gray)
    pca_opp = PCAWhitener(64, False).fit(X_labc)
    pca_bovw = PCAWhitener(48, False).fit(X_opp)
    pca_patch = PCAWhitener(28, False).fit(X_patch)

    Z_gr = pca_gray.transform(X_gray)
    pos_w_gray = float(np.mean(np.std(Z_gr, axis=0)) * 0.7)
    Z_gray = np.hstack([Z_gr, P_d * pos_w_gray])

    Z_or = pca_opp.transform(X_labc)
    pos_w_opp = float(np.mean(np.std(Z_or, axis=0)) * 0.7)
    Z_opp = np.hstack([Z_or, P_d * pos_w_opp])

    Z_bovw = pca_bovw.transform(X_opp)
    Z_patch = pca_patch.transform(X_patch)
    del X_gray, X_opp, X_labc, P_d, X_patch, Z_gr, Z_or

    def sub(Z, m, s):
        if len(Z) <= m: return Z
        r = np.random.default_rng(s)
        return Z[r.choice(len(Z), size=m, replace=False)]

    print("[v1] Fitting 3 diagonal GMMs (EM) + KMeans(512)...", flush=True)
    jobs = [
        ("gray", sub(Z_gray, 150000, seed + 1), 96, 50, seed + 1),
        ("opp", sub(Z_opp, 150000, seed + 2), 96, 50, seed + 2),
        ("patch", sub(Z_patch, 170000, seed + 3), 128, 50, seed + 3),
    ]
    with ProcessPoolExecutor(max_workers=min(workers, 3)) as ex:
        gres = dict(ex.map(_fit_gmm_job, jobs))

    Zb_sub = sub(Z_bovw, 75000, seed + 6)
    km = KMeans(n_clusters=512, n_init=1, max_iter=35, random_state=seed + 6, algorithm="lloyd").fit(Zb_sub)
    centers = km.cluster_centers_.astype(np.float32)
    dists = np.sum((Zb_sub[:5000] - centers[km.labels_[:5000]]) ** 2, axis=1)
    km_s2 = float(np.median(dists)) * 0.5
    del Z_gray, Z_opp, Z_bovw, Z_patch, Zb_sub

    state = dict(
        pca_gray=pca_gray, pca_opp=pca_opp, pca_bovw=pca_bovw, pca_patch=pca_patch,
        pos_w_gray=pos_w_gray, pos_w_opp=pos_w_opp,
        gmm_gray=gres["gray"], gmm_opp=gres["opp"], gmm_patch=gres["patch"],
        km_opp=centers, km_opp_s2=km_s2,
    )

    d_g = 2 * 96 * 50
    d_o = 2 * 96 * 66
    d_p = 2 * 128 * 28
    A_gf = np.empty((n_all, d_g), dtype=np.float32)
    A_gfb = np.empty((n_all, 2 * d_g), dtype=np.float16)
    A_gs = np.empty((n_all, 5 * d_g), dtype=np.float16)
    A_of = np.empty((n_all, d_o), dtype=np.float32)
    A_ofb = np.empty((n_all, 2 * d_o), dtype=np.float16)
    A_os = np.empty((n_all, 5 * d_o), dtype=np.float16)
    A_pf = np.empty((n_all, d_p), dtype=np.float32)
    A_pfb = np.empty((n_all, 2 * d_p), dtype=np.float16)
    A_ps = np.empty((n_all, 5 * d_p), dtype=np.float16)
    A_bv = np.empty((n_all, 7 * 512), dtype=np.float32)

    print(f"[v1] Pass 2 encoding {n_all} images...", flush=True)
    tp = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_w_v1, initargs=(state,)) as ex:
        for i, res in enumerate(ex.map(_encode_one_v1, all_paths, chunksize=8)):
            gf, gfb, gs, of, ofb, os_, pf, pfb, ps, bv = res
            A_gf[i] = gf; A_gfb[i] = (gfb * 16.0).astype(np.float16); A_gs[i] = (gs * 16.0).astype(np.float16)
            A_of[i] = of; A_ofb[i] = (ofb * 16.0).astype(np.float16); A_os[i] = (os_ * 16.0).astype(np.float16)
            A_pf[i] = pf; A_pfb[i] = (pfb * 16.0).astype(np.float16); A_ps[i] = (ps * 16.0).astype(np.float16)
            A_bv[i] = bv
            if (i + 1) % 2000 == 0:
                print(f"  [v1] encoded {i+1}/{n_all} ({time.time()-tp:.1f}s)", flush=True)

    kernels = {}
    kernels["dsift_gray_full"] = _chunked_gram_parallel(A_gf, False, workers=workers); del A_gf
    kernels["dsift_gray_fgbg"] = _chunked_gram_parallel(A_gfb, True, workers=workers); del A_gfb
    kernels["dsift_gray_spm"] = _chunked_gram_parallel(A_gs, True, workers=workers); del A_gs
    kernels["dsift_opp_full"] = _chunked_gram_parallel(A_of, False, workers=workers); del A_of
    kernels["dsift_opp_fgbg"] = _chunked_gram_parallel(A_ofb, True, workers=workers); del A_ofb
    kernels["dsift_opp_spm"] = _chunked_gram_parallel(A_os, True, workers=workers); del A_os
    kernels["patch_full"] = _chunked_gram_parallel(A_pf, False, workers=workers); del A_pf
    kernels["patch_fgbg"] = _chunked_gram_parallel(A_pfb, True, workers=workers); del A_pfb
    kernels["patch_spm"] = _chunked_gram_parallel(A_ps, True, workers=workers); del A_ps

    bvn = A_bv / (np.linalg.norm(A_bv, axis=1, keepdims=True) + 1e-8)
    kernels["bovw_opp_cos"] = _chunked_gram_parallel(bvn, False, workers=workers)
    pbv = (A_bv * A_bv).astype(np.float32)
    d1 = _l1_dist_matrix(pbv)
    med1 = float(np.median(d1[::4, ::4][d1[::4, ::4] > 0]))
    kernels["bovw_opp_l1"] = np.exp(-d1 / (med1 + 1e-8)).astype(np.float32)
    del A_bv, bvn, pbv, d1
    print(f"[v1] Done all 11 kernels in {time.time()-t0:.1f}s", flush=True)
    return kernels
