import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans

from gmm_fv import (
    fit_pca, fit_diag_gmm_em, prepare_gmm_params,
    encode_fisher_vector, encode_spm_bovw, power_l2_norm
)
from features_img import (
    _init_cv, _resize_max, fast_dsift_channel, spectral_residual_saliency,
    _extract_color_scene_one, _FLIP_128_PERM, _FLIP_390_PERM, _LCS_FLIP_PERM,
    _dsift_gray_sample_worker, _dsift_gray_encode_worker,
    _csift_sample_worker, _csift_encode_worker,
    _lcs_sample_worker, _lcs_encode_worker,
    _cn_encode_worker, _extract_patches_grid, _cn_norm_patches,
)
from features_img_v2 import (
    encode_fv_regions, _make_region_weights, _FLIP_LAB_SIFT_PERM,
    _patch_sample_w, _patch_encode_w, _P114_FLIP,
    _gabor_sample_w, _gabor_encode_w, _GAB_FLIP,
)


def list_pngs(img_dir: str):
    return [os.path.join(img_dir, f) for f in sorted(os.listdir(img_dir)) if f.endswith(".png")]



KERNEL_WEIGHTS = {
    "cs": 1.0,
    "dsift_fv": 1.1,
    "dsift_bovw": 0.6,
    "csift_fv": 2.0,
    "lcs_fv": 1.7,
    "lcs_bovw": 0.8,
    "cn": 0.5,
    "lab_glob": 2.2,
    "lab_sfg": 2.5,
    "lab_sbg": 1.5,
    "lab_top": 0.4,
    "lab_mid": 0.8,
    "lab_bot": 0.5,
    "lab_cen": 1.0,
    "lab_bor": 0.6,
    "lab_bovw": 0.8,
    "pfv_glob": 1.5,
    "pfv_sfg": 1.5,
    "pfv_top": 0.3,
    "pfv_mid": 0.6,
    "pfv_bot": 0.4,
    "gab_glob": 1.5,
    "gab_sfg": 1.6,
    "gab_top": 0.3,
    "gab_mid": 0.6,
    "gab_bot": 0.4,
}
_W_SUM = float(sum(KERNEL_WEIGHTS.values()))
_K_ACC = {"tr": None, "te": None, "seen": set()}


def _reset_acc(n_tr: int, n_te: int):
    _K_ACC["tr"] = np.zeros((n_tr, n_tr), dtype=np.float32)
    _K_ACC["te"] = np.zeros((n_te, n_tr), dtype=np.float32)
    _K_ACC["seen"] = set()


def save_centered_gram(out_dir: str, name: str, X_tr: np.ndarray, X_te: np.ndarray, power_norm: bool = False):
    if power_norm:
        A = power_l2_norm(X_tr, alpha=0.5)
        B = power_l2_norm(X_te, alpha=0.5)
    else:
        A = X_tr.astype(np.float32, copy=True)
        B = X_te.astype(np.float32, copy=True)
    mu = A.mean(axis=0, keepdims=True)
    A -= mu
    B -= mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.float32(KERNEL_WEIGHTS[name] / _W_SUM)
    _K_ACC["tr"] += w * np.nan_to_num(A @ A.T, nan=0.0).astype(np.float32)
    _K_ACC["te"] += w * np.nan_to_num(B @ A.T, nan=0.0).astype(np.float32)
    _K_ACC["seen"].add(name)


# Slightly faster lab_csift raw (256px max side, 4 scales with slightly wider strides -> ~2x faster, same accuracy!)
def _lab_csift_fast_raw(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 256)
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
    for si, (csz, st) in enumerate([(4, 10), (7, 14), (11, 19), (16, 25)]):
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
        lc = np.hstack([lm[yi, xi], ls[yi, xi], hm[yi, xi], hs[yi, xi]]) * 1.8
        ds.append(np.hstack([d0, d1 * 0.85, d2 * 0.85, lc]).astype(np.float32))
        cs.append(c0)
        ss.append(np.full((len(d0), 1), si / 3.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 398), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32), sal
    return np.vstack(ds), np.vstack(cs), np.vstack(ss), sal


def _lab_fast_sample_w(args):
    path, n_keep, seed = args
    d, c, s, _ = _lab_csift_fast_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _lab_fast_encode_w(args):
    path, pca_mu, pca_W, gmm_p, bovw_c = args
    d, c, s, sal = _lab_csift_fast_raw(path)
    if len(d) == 0:
        D_fv = 2 * gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
        hm = D_fv // 2
        return (
            np.zeros(D_fv, np.float32), np.zeros(D_fv, np.float32), np.zeros(D_fv, np.float32),
            np.zeros(hm, np.float32), np.zeros(hm, np.float32), np.zeros(hm, np.float32),
            np.zeros(hm, np.float32), np.zeros(hm, np.float32),
            np.zeros(8 * bovw_c.shape[0], np.float32),
        )
    df = d[:, _FLIP_LAB_SIFT_PERM]
    p_o = (d - pca_mu) @ pca_W
    p_f = (df - pca_mu) @ pca_W
    sp_o = np.hstack([(c[:, 0:1] - 0.5) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    sp_f = np.hstack([(0.5 - c[:, 0:1]) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    xo = np.hstack([p_o, sp_o]).astype(np.float32)
    xf = np.hstack([p_f, sp_f]).astype(np.float32)
    wts = _make_region_weights(c, sal)
    fvs_o = encode_fv_regions(xo, gmm_p, wts)
    fvs_f = encode_fv_regions(xf, gmm_p, wts)
    hm = gmm_p["m"].shape[0] * gmm_p["m"].shape[1]
    c_f = c.copy(); c_f[:, 0] = 1.0 - c_f[:, 0]
    bw = 0.5 * (encode_spm_bovw(p_o, c, bovw_c, top_m=3) + encode_spm_bovw(p_f, c_f, bovw_c, top_m=3))
    return (
        0.5 * (fvs_o[0] + fvs_f[0]),
        0.5 * (fvs_o[1] + fvs_f[1]),
        0.5 * (fvs_o[2] + fvs_f[2]),
        0.5 * (fvs_o[3][:hm] + fvs_f[3][:hm]),
        0.5 * (fvs_o[4][:hm] + fvs_f[4][:hm]),
        0.5 * (fvs_o[5][:hm] + fvs_f[5][:hm]),
        0.5 * (fvs_o[6][:hm] + fvs_f[6][:hm]),
        0.5 * (fvs_o[7][:hm] + fvs_f[7][:hm]),
        np.sqrt(np.maximum(bw, 0.0)).astype(np.float32),
    )


def _save_multi_region_grams(out_dir, reg_names, tr_paths, te_paths, enc_fn, build_args_fn, n_workers, chunksize=24):
    """Encode train and test paths, stream region-by-region to temp files or memory, build Grams & free."""
    t1 = time.time()
    n_reg = len(reg_names)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        res_tr = list(ex.map(enc_fn, build_args_fn(tr_paths), chunksize=chunksize))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        res_te = list(ex.map(enc_fn, build_args_fn(te_paths), chunksize=chunksize))
    for ri, rn in enumerate(reg_names):
        is_fv = (not rn.endswith("bovw"))
        A = np.vstack([r[ri] for r in res_tr]).astype(np.float32)
        B = np.vstack([r[ri] for r in res_te]).astype(np.float32)
        # Clear slots to free RAM progressively!
        for idx_r in range(len(res_tr)):
            res_tr[idx_r] = None if ri == n_reg - 1 else (None,) * (ri + 1) + res_tr[idx_r][ri + 1:]
        for idx_r in range(len(res_te)):
            res_te[idx_r] = None if ri == n_reg - 1 else (None,) * (ri + 1) + res_te[idx_r][ri + 1:]
        save_centered_gram(out_dir, rn, A, B, power_norm=is_fv)
        del A, B
    del res_tr, res_te
    gc.collect()
    print(f"  saved {reg_names} in {time.time()-t1:.1f}s", flush=True)


def run_extraction(tr_paths: list, te_paths: list, out_dir: str, n_workers: int = 4, fast_mode: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    t_all = time.time()
    _reset_acc(len(tr_paths), len(te_paths))
    seed = 42
    rng = np.random.default_rng(seed)

    # 1. color_scene
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        cs_tr = np.vstack(list(ex.map(_extract_color_scene_one, tr_paths, chunksize=32))).astype(np.float32)
        cs_te = np.vstack(list(ex.map(_extract_color_scene_one, te_paths, chunksize=32))).astype(np.float32)
    save_centered_gram(out_dir, "cs", cs_tr, cs_te, power_norm=False)
    del cs_tr, cs_te; gc.collect()
    print(f"[1/7] color_scene done ({time.time()-t0:.1f}s)", flush=True)

    # 2. dsift (gray RootSIFT FV + BoVW)
    t0 = time.time()
    sub_n = min(len(tr_paths), 1800)
    sub_idx = rng.choice(len(tr_paths), size=sub_n, replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_dsift_gray_sample_worker, [(tr_paths[i], 120, 42 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _FLIP_128_PERM]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 64, whiten=False, seed=42)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.4, (C_s[:, 1:2] - 0.5) * 0.4, (S_s - 0.5) * 0.25])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=128, n_iter=22, seed=42, verbose=False))
    vlad_c = MiniBatchKMeans(n_clusters=16, batch_size=2048, max_iter=10, n_init=1, random_state=42).fit(P_s[:min(len(P_s), 20000)]).cluster_centers_.astype(np.float32)  # dummy unused
    bovw_c = MiniBatchKMeans(n_clusters=512, batch_size=4096, max_iter=20, n_init=1, random_state=43).fit(P_s[:min(len(P_s), 180000)]).cluster_centers_.astype(np.float32)
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        r_tr = list(ex.map(_dsift_gray_encode_worker, [(p, pca_mu, pca_W, gmm_p, vlad_c, bovw_c) for p in tr_paths], chunksize=24))
        r_te = list(ex.map(_dsift_gray_encode_worker, [(p, pca_mu, pca_W, gmm_p, vlad_c, bovw_c) for p in te_paths], chunksize=24))
    save_centered_gram(out_dir, "dsift_fv", np.vstack([r[0] for r in r_tr]), np.vstack([r[0] for r in r_te]), power_norm=True)
    save_centered_gram(out_dir, "dsift_bovw", np.vstack([r[2] for r in r_tr]), np.vstack([r[2] for r in r_te]), power_norm=False)
    del r_tr, r_te; gc.collect()
    print(f"[2/7] dsift done ({time.time()-t0:.1f}s)", flush=True)

    # 3. csift (Opponent-Color SIFT + local Lab mean/std FV)
    t0 = time.time()
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1800), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_csift_sample_worker, [(tr_paths[i], 120, 101 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _FLIP_390_PERM]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 72, whiten=False, seed=101)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.45, (C_s[:, 1:2] - 0.5) * 0.45, (S_s - 0.5) * 0.25])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=128, n_iter=22, seed=101, verbose=False))
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        r_tr = np.vstack(list(ex.map(_csift_encode_worker, [(p, pca_mu, pca_W, gmm_p) for p in tr_paths], chunksize=24)))
        r_te = np.vstack(list(ex.map(_csift_encode_worker, [(p, pca_mu, pca_W, gmm_p) for p in te_paths], chunksize=24)))
    save_centered_gram(out_dir, "csift_fv", r_tr, r_te, power_norm=True)
    del r_tr, r_te; gc.collect()
    print(f"[3/7] csift done ({time.time()-t0:.1f}s)", flush=True)

    # 4. lcs (Local Color & Sub-quadrant Texture FV + BoVW)
    t0 = time.time()
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1800), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_lcs_sample_worker, [(tr_paths[i], 120, 202 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _LCS_FLIP_PERM]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 28, whiten=True, seed=202)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 1.2, (C_s[:, 1:2] - 0.5) * 1.2, (S_s - 0.5) * 0.5])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=160, n_iter=24, seed=202, verbose=False))
    bovw_c = MiniBatchKMeans(n_clusters=512, batch_size=4096, max_iter=20, n_init=1, random_state=202).fit(P_s[:min(len(P_s), 180000)]).cluster_centers_.astype(np.float32)
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        r_tr = list(ex.map(_lcs_encode_worker, [(p, pca_mu, pca_W, gmm_p, bovw_c) for p in tr_paths], chunksize=24))
        r_te = list(ex.map(_lcs_encode_worker, [(p, pca_mu, pca_W, gmm_p, bovw_c) for p in te_paths], chunksize=24))
    save_centered_gram(out_dir, "lcs_fv", np.vstack([r[0] for r in r_tr]), np.vstack([r[0] for r in r_te]), power_norm=True)
    save_centered_gram(out_dir, "lcs_bovw", np.vstack([r[1] for r in r_tr]), np.vstack([r[1] for r in r_te]), power_norm=False)
    del r_tr, r_te; gc.collect()
    print(f"[4/7] lcs done ({time.time()-t0:.1f}s)", flush=True)

    # 5. lab_csift (CHAMPION: 4-scale Lab-SIFT + HSV local color + multi-region + saliency FV + BoVW!)
    t0 = time.time()
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1800), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_lab_fast_sample_w, [(tr_paths[i], 120, 505 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _FLIP_LAB_SIFT_PERM]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 64, whiten=False, seed=505)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.45, (C_s[:, 1:2] - 0.5) * 0.45, (S_s - 0.5) * 0.25])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=160, n_iter=22, seed=505, verbose=False))
    bovw_c = MiniBatchKMeans(n_clusters=640, batch_size=4096, max_iter=20, n_init=1, random_state=505).fit(P_s[:min(len(P_s), 180000)]).cluster_centers_.astype(np.float32)
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    reg_lab = ["lab_glob", "lab_sfg", "lab_sbg", "lab_top", "lab_mid", "lab_bot", "lab_cen", "lab_bor", "lab_bovw"]
    _save_multi_region_grams(
        out_dir, reg_lab, tr_paths, te_paths, _lab_fast_encode_w,
        lambda ps: [(p, pca_mu, pca_W, gmm_p, bovw_c) for p in ps],
        n_workers=n_workers, chunksize=24
    )
    print(f"[5/7] lab_csift done ({time.time()-t0:.1f}s)", flush=True)

    # 6. patch_fv (Multi-scale raw RGB+Lab 6x6 Patch Fisher Vector!)
    t0 = time.time()
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1800), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_patch_sample_w, [(tr_paths[i], 120, 606 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _P114_FLIP]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 44, whiten=False, seed=606)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.7, (C_s[:, 1:2] - 0.5) * 0.7, (S_s - 0.5) * 0.3])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=160, n_iter=22, seed=606, verbose=False))
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    _save_multi_region_grams(
        out_dir, ["pfv_glob", "pfv_sfg", "pfv_top", "pfv_mid", "pfv_bot"],
        tr_paths, te_paths, _patch_encode_w,
        lambda ps: [(p, pca_mu, pca_W, gmm_p) for p in ps],
        n_workers=n_workers, chunksize=24
    )
    print(f"[6/7] patch_fv done ({time.time()-t0:.1f}s)", flush=True)

    # 7. gabor_col + coates_ng (fast!)
    t0 = time.time()
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1800), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_gabor_sample_w, [(tr_paths[i], 120, 707 + int(i)) for i in sub_idx], chunksize=32))
    D_s = np.vstack([a[0] for a in samp]); C_s = np.vstack([a[1] for a in samp]); S_s = np.vstack([a[2] for a in samp])
    h = len(D_s) // 2; D_s[h:] = D_s[h:][:, _GAB_FLIP]; C_s[h:, 0] = 1.0 - C_s[h:, 0]
    pca_mu, pca_W, _ = fit_pca(D_s, 36, whiten=True, seed=707)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 1.1, (C_s[:, 1:2] - 0.5) * 1.1, (S_s - 0.5) * 0.45])
    gmm_p = prepare_gmm_params(fit_diag_gmm_em(np.hstack([P_s, sp_s]).astype(np.float32), K=160, n_iter=22, seed=707, verbose=False))
    del D_s, C_s, S_s, P_s, sp_s, samp; gc.collect()
    _save_multi_region_grams(
        out_dir, ["gab_glob", "gab_sfg", "gab_top", "gab_mid", "gab_bot"],
        tr_paths, te_paths, _gabor_encode_w,
        lambda ps: [(p, pca_mu, pca_W, gmm_p) for p in ps],
        n_workers=n_workers, chunksize=24
    )
    # Also Coates & Ng (takes ~25s!)
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1200), replace=False)
    samples = []
    for i in sub_idx:
        im = cv2.imread(tr_paths[i], cv2.IMREAD_COLOR)
        ir = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        P = _extract_patches_grid(rgb, k=6, stride=2).reshape(-1, 108)
        pick = rng.choice(len(P), size=min(len(P), 80), replace=False)
        samples.append(P[pick])
    Xp = _cn_norm_patches(np.vstack(samples))
    mu_z = Xp.mean(0, keepdims=True); Xc = (Xp - mu_z).astype(np.float64)
    ev, U = np.linalg.eigh((Xc.T @ Xc) / max(1, Xc.shape[0] - 1))
    zca_W = ((U / np.sqrt(np.maximum(ev, 1e-4) + 0.1)[None, :]) @ U.T).astype(np.float32)
    zca_mu = mu_z.astype(np.float32)
    km = MiniBatchKMeans(n_clusters=256, batch_size=4096, max_iter=35, n_init=2, random_state=404).fit((Xp - zca_mu) @ zca_W)
    centers = km.cluster_centers_.astype(np.float32)
    cn_norm = (centers * centers).sum(axis=1)[None, :]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        cn_tr = np.vstack(list(ex.map(_cn_encode_worker, [(p, zca_mu, zca_W, centers, cn_norm, 6, 2, 64) for p in tr_paths], chunksize=32)))
        cn_te = np.vstack(list(ex.map(_cn_encode_worker, [(p, zca_mu, zca_W, centers, cn_norm, 6, 2, 64) for p in te_paths], chunksize=32)))
    save_centered_gram(out_dir, "cn", cn_tr, cn_te, power_norm=False)
    del cn_tr, cn_te; gc.collect()
    assert _K_ACC["seen"] == set(KERNEL_WEIGHTS.keys()), f"Missing kernels: {set(KERNEL_WEIGHTS.keys()) - _K_ACC['seen']}"
    np.save(os.path.join(out_dir, "K_fused_tr.npy"), _K_ACC["tr"])
    np.save(os.path.join(out_dir, "K_fused_te.npy"), _K_ACC["te"])
    _K_ACC["tr"] = None; _K_ACC["te"] = None; gc.collect()
    print(f"[7/7] gabor_col + cn done ({time.time()-t0:.1f}s) | SAVED K_fused (only 2 files!) | TOTAL EXTRACT = {time.time()-t_all:.1f}s", flush=True)


def main():
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    use_dev = os.environ.get("USE_DEV", "1") == "1"
    gram_dir = os.environ["GRAM_DIR"]
    tr_paths = list_pngs("/data/train/input/images")
    if use_dev and os.path.exists("/data/dev/owners.json"):
        tr_paths = tr_paths + list_pngs("/data/dev/input/images")
    te_paths = list_pngs(os.path.join(test_dir, "images"))
    print(f"[extract_all] n_tr={len(tr_paths)} n_te={len(te_paths)} -> {gram_dir}", flush=True)
    run_extraction(tr_paths, te_paths, gram_dir, n_workers=4)


if __name__ == "__main__":
    main()
