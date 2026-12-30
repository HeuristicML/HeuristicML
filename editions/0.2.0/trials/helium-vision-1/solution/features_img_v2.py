import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans

from gmm_fv import (
    fit_pca, fit_diag_gmm_em, prepare_gmm_params, power_l2_norm, encode_spm_bovw
)
from features_img import (
    fast_dsift_channel, spectral_residual_saliency, _resize_max, _init_cv,
    _FLIP_128_PERM
)


def encode_fv_regions(X: np.ndarray, p: dict, weights_list: list) -> list:
    """
    Compute Fisher Vectors for multiple region/saliency weight masks in ONE GMM pass!
    weights_list: list of 1D float32 arrays (T,) nonnegative weights (e.g., global=1, sal_fg, top, mid, bot, center).
    Returns list of un-normalized FV vectors (2*K*D,).
    """
    K, D = p["m"].shape
    T = X.shape[0]
    if T == 0:
        return [np.zeros(2 * K * D, dtype=np.float32) for _ in weights_list]
    X = np.ascontiguousarray(X, dtype=np.float32)
    X2 = X * X
    logp = (X @ p["m_inv"]) + (X2 @ p["inv_v_t"]) + p["const"][None, :]
    mx = logp.max(axis=1, keepdims=True)
    ep = np.exp(logp - mx)
    resp = ep / ep.sum(axis=1, keepdims=True)  # (T, K)

    m = p["m"]
    inv_s = p["inv_s"]
    inv_v = p["inv_v"]
    inv_sw = 1.0 / p["sqrt_w"][:, None]
    inv_s2w = 1.0 / p["sqrt_2w"][:, None]

    outs = []
    for wt in weights_list:
        ws = float(wt.sum())
        if ws <= 1e-6:
            outs.append(np.zeros(2 * K * D, dtype=np.float32))
            continue
        rw = resp * wt[:, None]
        inv_ws = 1.0 / ws
        S0 = rw.sum(axis=0)
        S1 = rw.T @ X
        S2 = rw.T @ X2
        g_mu = (S1 - S0[:, None] * m) * inv_s * (inv_ws * inv_sw)
        g_sig = ((S2 - 2.0 * S1 * m + S0[:, None] * (m * m)) * inv_v - S0[:, None]) * (inv_ws * inv_s2w)
        outs.append(np.concatenate([g_mu.ravel(), g_sig.ravel()]).astype(np.float32))
    return outs


def _make_region_weights(coords: np.ndarray, sal_map: np.ndarray):
    H_s, W_s = sal_map.shape
    xi = np.clip((coords[:, 0] * W_s).astype(np.int32), 0, W_s - 1)
    yi = np.clip((coords[:, 1] * H_s).astype(np.int32), 0, H_s - 1)
    sal_w = (sal_map[yi, xi] + 0.05).astype(np.float32)  # smooth saliency fg weight!
    sal_w = sal_w ** 1.5
    sal_bg = np.maximum(0.05, 1.05 - sal_map[yi, xi]).astype(np.float32)
    T = len(coords)
    w_glob = np.ones(T, dtype=np.float32)
    cx = coords[:, 0]
    cy = coords[:, 1]
    w_top = (cy < 0.36).astype(np.float32)
    w_mid = ((cy >= 0.30) & (cy <= 0.70)).astype(np.float32)
    w_bot = (cy > 0.64).astype(np.float32)
    r2 = ((cx - 0.5) / 0.35) ** 2 + ((cy - 0.5) / 0.35) ** 2
    w_cen = (r2 <= 1.0).astype(np.float32)
    w_bor = (r2 > 1.0).astype(np.float32)
    return [w_glob, sal_w, sal_bg, w_top, w_mid, w_bot, w_cen, w_bor]


# ============================================================
# Block A: High-Res Lab-SIFT + HSV local color + multi-region FV + K=1024 BoVW!
# ============================================================

_FLIP_LAB_SIFT_PERM = np.concatenate([
    _FLIP_128_PERM,
    128 + _FLIP_128_PERM,
    256 + _FLIP_128_PERM,
    np.arange(384, 398, dtype=np.int32),
])


def _lab_csift_raw(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 300)
    gray = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    sal = spectral_residual_saliency(gray, 64)
    lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB)
    lab_f = lab.astype(np.float32) * (1.0 / 255.0)
    hsv = cv2.cvtColor(ir, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_r = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
    s_n = hsv[:, :, 1] * (1.0 / 255.0)
    v_n = hsv[:, :, 2] * (1.0 / 255.0)
    hsv4 = np.stack([np.cos(h_r) * s_n, np.sin(h_r) * s_n, s_n, v_n], axis=2).astype(np.float32)
    H, W = gray.shape

    ds, cs, ss = [], [], []
    # 4 scales including fine scale (cell=4)!
    for si, (csz, st) in enumerate([(4, 9), (7, 13), (11, 17), (16, 23)]):
        d0, c0 = fast_dsift_channel(lab[:, :, 0], csz, st)
        if len(d0) == 0:
            continue
        d1, _ = fast_dsift_channel(lab[:, :, 1], csz, st)
        d2, _ = fast_dsift_channel(lab[:, :, 2], csz, st)
        bk = max(3, csz * 2 + 1)
        lm = cv2.blur(lab_f, (bk, bk))
        l2 = cv2.blur(lab_f * lab_f, (bk, bk))
        ls = np.sqrt(np.maximum(0.0, l2 - lm * lm))
        hm = cv2.blur(hsv4, (bk, bk))
        h2 = cv2.blur(hsv4 * hsv4, (bk, bk))
        hs = np.sqrt(np.maximum(0.0, h2 - hm * hm))
        yi = np.clip((c0[:, 1] * H).astype(np.int32), 0, H - 1)
        xi = np.clip((c0[:, 0] * W).astype(np.int32), 0, W - 1)
        # 6 Lab + 8 HSV = 14 local color dims!
        lc = np.hstack([lm[yi, xi], ls[yi, xi], hm[yi, xi], hs[yi, xi]]) * 1.8
        ds.append(np.hstack([d0, d1 * 0.85, d2 * 0.85, lc]).astype(np.float32))
        cs.append(c0)
        ss.append(np.full((len(d0), 1), si / 3.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 398), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32), sal
    return np.vstack(ds), np.vstack(cs), np.vstack(ss), sal


def _lab_csift_sample_w(args):
    path, n_keep, seed = args
    d, c, s, _ = _lab_csift_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _lab_csift_encode_w(args):
    path, pca_mu, pca_W, gmm_p, bovw_c = args
    d, c, s, sal = _lab_csift_raw(path)
    if len(d) == 0:
        D_fv = 2 * gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
        return (
            np.zeros(D_fv, np.float32),
            np.zeros(D_fv, np.float32),
            np.zeros(D_fv, np.float32),
            np.zeros(D_fv // 2, np.float32),
            np.zeros(D_fv // 2, np.float32),
            np.zeros(D_fv // 2, np.float32),
            np.zeros(8 * bovw_c.shape[0], np.float32),
        )
    df = d[:, _FLIP_LAB_SIFT_PERM]
    p_o = (d - pca_mu) @ pca_W
    p_f = (df - pca_mu) @ pca_W
    sp_o = np.hstack([(c[:, 0:1] - 0.5) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    sp_f = np.hstack([(0.5 - c[:, 0:1]) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    xo = np.hstack([p_o, sp_o]).astype(np.float32)
    xf = np.hstack([p_f, sp_f]).astype(np.float32)

    wts = _make_region_weights(c, sal)  # [glob, sal_fg, sal_bg, top, mid, bot, cen, bor]
    # Note: flip saliency horizontally too — since c isn't flipped in wts, wts match xf directly!
    fvs_o = encode_fv_regions(xo, gmm_p, wts)
    fvs_f = encode_fv_regions(xf, gmm_p, wts)
    half_mu = gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
    fv_glob = 0.5 * (fvs_o[0] + fvs_f[0])
    fv_sfg = 0.5 * (fvs_o[1] + fvs_f[1])
    fv_sbg = 0.5 * (fvs_o[2] + fvs_f[2])
    # Top/mid/bot + center/border: keep 1st-order + 2nd-order separately compressed (mu only) to save RAM!
    mu_top = 0.5 * (fvs_o[3][:half_mu] + fvs_f[3][:half_mu])
    mu_mid = 0.5 * (fvs_o[4][:half_mu] + fvs_f[4][:half_mu])
    mu_bot = 0.5 * (fvs_o[5][:half_mu] + fvs_f[5][:half_mu])
    mu_cen = 0.5 * (fvs_o[6][:half_mu] + fvs_f[6][:half_mu])
    mu_bor = 0.5 * (fvs_o[7][:half_mu] + fvs_f[7][:half_mu])
    # Pack spm_3band as concatenated sqrt-power? Return separately or stacked (caller L2-norms each!).
    c_f = c.copy(); c_f[:, 0] = 1.0 - c_f[:, 0]
    bw = 0.5 * (encode_spm_bovw(p_o, c, bovw_c, top_m=3) + encode_spm_bovw(p_f, c_f, bovw_c, top_m=3))
    return (
        fv_glob, fv_sfg, fv_sbg,
        mu_top, mu_mid, mu_bot, mu_cen, mu_bor,
        np.sqrt(np.maximum(bw, 0.0)).astype(np.float32),
    )


def _compute_stream_gram(mats_tr, mats_te):
    """Compute exact linear Gram matrix for each list of arrays and return dicts."""
    K_tr = []
    K_te = []
    for Xtr, Xte in zip(mats_tr, mats_te):
        A = power_l2_norm(Xtr, alpha=0.5)
        B = power_l2_norm(Xte, alpha=0.5)
        mu = A.mean(axis=0, keepdims=True)
        A -= mu
        B -= mu
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        K_tr.append((A @ A.T).astype(np.float32))
        K_te.append((B @ A.T).astype(np.float32))
    return K_tr, K_te


def fit_extract_lab_csift_grams(train_dir: str, other_dirs: list, n_workers: int = 4,
                                pca_dim: int = 64, gmm_k: int = 192, bovw_k: int = 768,
                                seed: int = 505):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 2500), replace=False)
    sample_args = [(tr_paths[i], 140, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_lab_csift_sample_w, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _FLIP_LAB_SIFT_PERM]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[lab_csift] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=False, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.45, (C_s[:, 1:2] - 0.5) * 0.45, (S_s - 0.5) * 0.25])
    gmm = fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)

    km_b = MiniBatchKMeans(n_clusters=bovw_k, batch_size=4096, max_iter=25, n_init=1, random_state=seed)
    km_b.fit(P_s[:min(len(P_s), 220000)])
    bovw_c = km_b.cluster_centers_.astype(np.float32)

    del D_s, C_s, S_s, P_s, sp_s, samp
    print(f"[lab_csift] fit done in {time.time()-t0:.1f}s", flush=True)

    # Encode all directories one by one and keep compact arrays
    # Total regions: glob, sfg, sbg, top_mu, mid_mu, bot_mu, cen_mu, bor_mu, bovw
    n_reg = 9
    all_raw = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p, bovw_c) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_lab_csift_encode_w, enc_args, chunksize=24))
        # Assemble in float16 temporarily? Wait: 6000 * 25728 * 2 = 308MB! float32 is 617MB.
        # Compute 1000-image chunks directly into Gram matrices to stay tiny?
        # Even simpler: keep float32 for the 9 arrays (total ~3.5 GB for 7000 imgs).
        packed = []
        for ri in range(n_reg):
            arr = np.vstack([r[ri] for r in res]).astype(np.float32)
            if ri < 8:
                arr = power_l2_norm(arr, alpha=0.5)
            else:
                arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            packed.append(arr)
        del res
        all_raw.append(packed)
        print(f"[lab_csift] encoded {d_path} ({len(paths)} imgs) in {time.time()-t1:.1f}s", flush=True)

    # Compute centered L2-normed Gram matrices for each region and free!
    reg_names = ["lab_glob", "lab_sfg", "lab_sbg", "lab_top", "lab_mid", "lab_bot", "lab_cen", "lab_bor", "lab_bovw"]
    grams = {}
    for ri, rn in enumerate(reg_names):
        A = all_raw[0][ri]
        mu = A.mean(axis=0, keepdims=True)
        A -= mu
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        K_tr = (A @ A.T).astype(np.float32)
        K_others = []
        for di in range(1, len(all_raw)):
            B = all_raw[di][ri]
            B -= mu
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
            K_others.append((B @ A.T).astype(np.float32))
        grams[rn] = (K_tr, K_others)
        # Free immediately!
        for di in range(len(all_raw)):
            all_raw[di][ri] = None
    print(f"[lab_csift] ALL 9 Gram matrices built in {time.time()-t0:.1f}s", flush=True)
    return grams


# ============================================================
# Block B: Multi-Scale Raw RGB+Lab Patch Fisher Vector (Pixel-Pattern FV!)
# ============================================================

def _build_patch_flip_perm(k: int, C: int):
    perm = []
    for y in range(k):
        for x in range(k):
            fx = k - 1 - x
            base = (y * k + fx) * C
            for c in range(C):
                perm.append(base + c)
    return np.array(perm, dtype=np.int32)


_P6_FLIP = _build_patch_flip_perm(6, 3)  # 108 dims


def _patch_raw(path: str):
    """
    Extract 6x6 RGB patches (contrast-normed + mild local mean Lab!) at 3 image pyramid levels!
    Max side 160 -> 100 -> 60. Stride 4 -> 3 -> 2.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir0 = _resize_max(img, 180)
    gray0 = cv2.cvtColor(ir0, cv2.COLOR_BGR2GRAY)
    sal = spectral_residual_saliency(gray0, 64)
    ds, cs, ss = [], [], []
    k = 6
    for si, (ms, st) in enumerate([(180, 6), (112, 4), (68, 3)]):
        ir = _resize_max(img, ms)
        rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB).astype(np.float32) * (1.0 / 255.0)
        H, W, _ = rgb.shape
        if H < k + 2 or W < k + 2:
            continue
        ys = np.arange(0, H - k + 1, st)
        xs = np.arange(0, W - k + 1, st)
        ny, nx = len(ys), len(xs)
        P = np.empty((ny, nx, k, k, 3), dtype=np.float32)
        PL = np.empty((ny, nx, k, k, 3), dtype=np.float32)
        for dy in range(k):
            for dx in range(k):
                P[:, :, dy, dx, :] = rgb[ys[:, None] + dy, xs[None, :] + dx, :]
                PL[:, :, dy, dx, :] = lab[ys[:, None] + dy, xs[None, :] + dx, :]
        P = P.reshape(ny * nx, 108)
        # Preserve mean color AND contrast-normalized texture pattern!
        lab_mean = PL.mean(axis=(2, 3)).reshape(ny * nx, 3)
        lab_std = PL.std(axis=(2, 3)).reshape(ny * nx, 3)
        mu = P.mean(axis=1, keepdims=True)
        Pc = P - mu
        sd = np.sqrt((Pc * Pc).mean(axis=1, keepdims=True) + 0.02)
        Pn = Pc / sd
        # 108 (normalized RGB texture) + 6 (Lab mean+std) = 114 dims!
        d = np.hstack([Pn, lab_mean * 2.5, lab_std * 2.5]).astype(np.float32)
        yy, xx = np.meshgrid((ys + k * 0.5) / float(H), (xs + k * 0.5) / float(W), indexing="ij")
        c = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        ds.append(d)
        cs.append(c)
        ss.append(np.full((len(d), 1), si / 2.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 114), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32), sal
    return np.vstack(ds), np.vstack(cs), np.vstack(ss), sal


_P114_FLIP = np.concatenate([_P6_FLIP, np.arange(108, 114, dtype=np.int32)])


def _patch_sample_w(args):
    path, n_keep, seed = args
    d, c, s, _ = _patch_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _patch_encode_w(args):
    path, pca_mu, pca_W, gmm_p = args
    d, c, s, sal = _patch_raw(path)
    if len(d) == 0:
        D_fv = 2 * gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
        return np.zeros(D_fv, np.float32), np.zeros(D_fv, np.float32), np.zeros(D_fv // 2, np.float32), np.zeros(D_fv // 2, np.float32), np.zeros(D_fv // 2, np.float32)
    df = d[:, _P114_FLIP]
    p_o = (d - pca_mu) @ pca_W
    p_f = (df - pca_mu) @ pca_W
    sp_o = np.hstack([(c[:, 0:1] - 0.5) * 0.7, (c[:, 1:2] - 0.5) * 0.7, (s - 0.5) * 0.3])
    sp_f = np.hstack([(0.5 - c[:, 0:1]) * 0.7, (c[:, 1:2] - 0.5) * 0.7, (s - 0.5) * 0.3])
    xo = np.hstack([p_o, sp_o]).astype(np.float32)
    xf = np.hstack([p_f, sp_f]).astype(np.float32)
    wts = _make_region_weights(c, sal)  # glob, sfg, sbg, top, mid, bot, cen, bor
    fvs_o = encode_fv_regions(xo, gmm_p, [wts[0], wts[1], wts[3], wts[4], wts[5]])
    fvs_f = encode_fv_regions(xf, gmm_p, [wts[0], wts[1], wts[3], wts[4], wts[5]])
    hm = gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
    return (
        0.5 * (fvs_o[0] + fvs_f[0]),
        0.5 * (fvs_o[1] + fvs_f[1]),
        0.5 * (fvs_o[2][:hm] + fvs_f[2][:hm]),
        0.5 * (fvs_o[3][:hm] + fvs_f[3][:hm]),
        0.5 * (fvs_o[4][:hm] + fvs_f[4][:hm]),
    )


def fit_extract_patch_fv_grams(train_dir: str, other_dirs: list, n_workers: int = 4,
                               pca_dim: int = 44, gmm_k: int = 192, seed: int = 606):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 2200), replace=False)
    sample_args = [(tr_paths[i], 140, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_patch_sample_w, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _P114_FLIP]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[patch_fv] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    # Mildly whitened PCA (preserves variance ranking while balancing color vs high-freq edge dims)
    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=False, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.7, (C_s[:, 1:2] - 0.5) * 0.7, (S_s - 0.5) * 0.3])
    gmm = fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)
    del D_s, C_s, S_s, P_s, sp_s, samp

    all_raw = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_patch_encode_w, enc_args, chunksize=24))
        packed = [power_l2_norm(np.vstack([r[ri] for r in res]).astype(np.float32), alpha=0.5) for ri in range(5)]
        del res
        all_raw.append(packed)
        print(f"[patch_fv] encoded {d_path} ({len(paths)} imgs) in {time.time()-t1:.1f}s", flush=True)

    reg_names = ["pfv_glob", "pfv_sfg", "pfv_top", "pfv_mid", "pfv_bot"]
    grams = {}
    for ri, rn in enumerate(reg_names):
        A = all_raw[0][ri]
        mu = A.mean(axis=0, keepdims=True)
        A -= mu
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        K_tr = (A @ A.T).astype(np.float32)
        K_others = []
        for di in range(1, len(all_raw)):
            B = all_raw[di][ri]
            B -= mu
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
            K_others.append((B @ A.T).astype(np.float32))
        grams[rn] = (K_tr, K_others)
        for di in range(len(all_raw)):
            all_raw[di][ri] = None
    print(f"[patch_fv] ALL 5 Gram matrices built in {time.time()-t0:.1f}s", flush=True)
    return grams


# ============================================================
# Block C: Multi-Scale Color + Gabor Wavelet Jet + Sub-quadrant Contrast FV!
# ============================================================

_GABOR_SMALL = None


def _get_small_gabors():
    global _GABOR_SMALL
    if _GABOR_SMALL is None:
        ks = []
        # 2 scales x 4 orientations (0, pi/4, pi/2, 3pi/4)
        for ksize, sig, lambd in [(7, 1.4, 3.5), (13, 2.8, 7.0)]:
            for ti in range(4):
                th = ti * np.pi / 4.0
                k = cv2.getGaborKernel((ksize, ksize), sig, th, lambd, 0.5, 0.0, ktype=cv2.CV_32F)
                k -= k.mean()
                k /= (np.linalg.norm(k) + 1e-8)
                ks.append(k)
        _GABOR_SMALL = ks
    return _GABOR_SMALL


def _gabor_col_raw(path: str):
    """
    Dense multi-scale Gabor (2 scales x 4 ori on L, plus 1 scale x 4 ori on a, b = 16 dims)
    + local Lab/RGB/HSV mean & std (16 dims) + 4 sub-quadrant Lab mean (12 dims) = 44 dims!
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 240)
    H, W = ir.shape[:2]
    rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB).astype(np.float32) * (1.0 / 255.0)
    hsv = cv2.cvtColor(ir, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_r = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
    s_n = hsv[:, :, 1] * (1.0 / 255.0)
    v_n = hsv[:, :, 2] * (1.0 / 255.0)
    hsv4 = np.stack([np.cos(h_r) * s_n, np.sin(h_r) * s_n, s_n, v_n], axis=2).astype(np.float32)
    gray = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    sal = spectral_residual_saliency(gray, 64)

    gabors = _get_small_gabors()
    # Compute magnitude response maps once
    gmaps = []
    for k in gabors:
        gmaps.append(np.abs(cv2.filter2D(lab[:, :, 0], cv2.CV_32F, k)))
    # Color Gabor (first 4 = finer scale on a and b)
    for ch in (1, 2):
        for k in gabors[:4]:
            gmaps.append(np.abs(cv2.filter2D(lab[:, :, ch], cv2.CV_32F, k)))
    gstack = np.stack(gmaps, axis=2).astype(np.float32)  # (H, W, 16)

    ds, cs, ss = [], [], []
    for si, (ps, st) in enumerate([(8, 8), (16, 12), (28, 18)]):
        half = ps // 2
        ys = np.arange(half, H - half, st)
        xs = np.arange(half, W - half, st)
        if len(ys) == 0 or len(xs) == 0:
            continue
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy = yy.ravel(); xx = xx.ravel()
        lab_q = cv2.blur(lab, (half, half))
        rgb_m = cv2.blur(rgb, (ps, ps))
        rgb_s = np.sqrt(np.maximum(0.0, cv2.blur(rgb * rgb, (ps, ps)) - rgb_m * rgb_m))
        hsv_m = cv2.blur(hsv4, (ps, ps))
        hsv_s = np.sqrt(np.maximum(0.0, cv2.blur(hsv4 * hsv4, (ps, ps)) - hsv_m * hsv_m))
        g_m = cv2.blur(gstack, (ps, ps))
        q = half // 2
        q0 = lab_q[np.clip(yy - q, 0, H - 1), np.clip(xx - q, 0, W - 1)]
        q1 = lab_q[np.clip(yy - q, 0, H - 1), np.clip(xx + q, 0, W - 1)]
        q2 = lab_q[np.clip(yy + q, 0, H - 1), np.clip(xx - q, 0, W - 1)]
        q3 = lab_q[np.clip(yy + q, 0, H - 1), np.clip(xx + q, 0, W - 1)]
        d = np.hstack([q0, q1, q2, q3, rgb_m[yy, xx], rgb_s[yy, xx], hsv_m[yy, xx], hsv_s[yy, xx], g_m[yy, xx]])
        c = np.stack([xx / float(W), yy / float(H)], axis=1).astype(np.float32)
        ds.append(d.astype(np.float32))
        cs.append(c)
        ss.append(np.full((len(d), 1), si / 2.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 42), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32), sal
    return np.vstack(ds), np.vstack(cs), np.vstack(ss), sal


# q0..q3(0:12), rgb_m/s(12:18), hsv_m/s(18:26), gabor(26:42)
# Gabor orientations per 4-block: 0(0)->0, 1(pi/4)->3(3pi/4), 2(pi/2)->2, 3(3pi/4)->1
_GAB_FLIP = (
    [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8] +
    list(range(12, 26)) +
    [26 + 0, 26 + 3, 26 + 2, 26 + 1,
     30 + 0, 30 + 3, 30 + 2, 30 + 1,
     34 + 0, 34 + 3, 34 + 2, 34 + 1,
     38 + 0, 38 + 3, 38 + 2, 38 + 1]
)
_GAB_FLIP = np.array(_GAB_FLIP, dtype=np.int32)


def _gabor_sample_w(args):
    path, n_keep, seed = args
    d, c, s, _ = _gabor_col_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _gabor_encode_w(args):
    path, pca_mu, pca_W, gmm_p = args
    d, c, s, sal = _gabor_col_raw(path)
    if len(d) == 0:
        D_fv = 2 * gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
        return np.zeros(D_fv, np.float32), np.zeros(D_fv, np.float32), np.zeros(D_fv // 2, np.float32), np.zeros(D_fv // 2, np.float32), np.zeros(D_fv // 2, np.float32)
    df = d[:, _GAB_FLIP]
    p_o = (d - pca_mu) @ pca_W
    p_f = (df - pca_mu) @ pca_W
    sp_o = np.hstack([(c[:, 0:1] - 0.5) * 1.1, (c[:, 1:2] - 0.5) * 1.1, (s - 0.5) * 0.45])
    sp_f = np.hstack([(0.5 - c[:, 0:1]) * 1.1, (c[:, 1:2] - 0.5) * 1.1, (s - 0.5) * 0.45])
    xo = np.hstack([p_o, sp_o]).astype(np.float32)
    xf = np.hstack([p_f, sp_f]).astype(np.float32)
    wts = _make_region_weights(c, sal)
    fvs_o = encode_fv_regions(xo, gmm_p, [wts[0], wts[1], wts[3], wts[4], wts[5]])
    fvs_f = encode_fv_regions(xf, gmm_p, [wts[0], wts[1], wts[3], wts[4], wts[5]])
    hm = gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
    return (
        0.5 * (fvs_o[0] + fvs_f[0]),
        0.5 * (fvs_o[1] + fvs_f[1]),
        0.5 * (fvs_o[2][:hm] + fvs_f[2][:hm]),
        0.5 * (fvs_o[3][:hm] + fvs_f[3][:hm]),
        0.5 * (fvs_o[4][:hm] + fvs_f[4][:hm]),
    )


def fit_extract_gabor_col_grams(train_dir: str, other_dirs: list, n_workers: int = 4,
                                pca_dim: int = 36, gmm_k: int = 192, seed: int = 707):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 2200), replace=False)
    sample_args = [(tr_paths[i], 140, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_gabor_sample_w, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _GAB_FLIP]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[gabor_col] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=True, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 1.1, (C_s[:, 1:2] - 0.5) * 1.1, (S_s - 0.5) * 0.45])
    gmm = fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)
    del D_s, C_s, S_s, P_s, sp_s, samp

    all_raw = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_gabor_encode_w, enc_args, chunksize=24))
        packed = [power_l2_norm(np.vstack([r[ri] for r in res]).astype(np.float32), alpha=0.5) for ri in range(5)]
        del res
        all_raw.append(packed)
        print(f"[gabor_col] encoded {d_path} ({len(paths)} imgs) in {time.time()-t1:.1f}s", flush=True)

    reg_names = ["gab_glob", "gab_sfg", "gab_top", "gab_mid", "gab_bot"]
    grams = {}
    for ri, rn in enumerate(reg_names):
        A = all_raw[0][ri]
        mu = A.mean(axis=0, keepdims=True)
        A -= mu
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        K_tr = (A @ A.T).astype(np.float32)
        K_others = []
        for di in range(1, len(all_raw)):
            B = all_raw[di][ri]
            B -= mu
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
            K_others.append((B @ A.T).astype(np.float32))
        grams[rn] = (K_tr, K_others)
        for di in range(len(all_raw)):
            all_raw[di][ri] = None
    print(f"[gabor_col] ALL 5 Gram matrices built in {time.time()-t0:.1f}s", flush=True)
    return grams
