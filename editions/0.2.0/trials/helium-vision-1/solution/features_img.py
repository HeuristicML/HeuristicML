import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import scipy.linalg
from skimage.feature import local_binary_pattern
from sklearn.cluster import MiniBatchKMeans, KMeans

from gmm_fv import (
    fit_pca, fit_diag_gmm_em, prepare_gmm_params,
    encode_fisher_vector, encode_vlad, encode_spm_bovw, power_l2_norm
)

# Exact orientation permutation when flipping image horizontally (x -> W-1-x)
# For ang_bin = floor(((atan2(gy, gx) + pi) % 2pi) * 8 / (2pi)):
_FLIP_ORI_PERM = np.array([4, 3, 2, 1, 0, 7, 6, 5], dtype=np.int32)
_FLIP_CELL_IDX = np.array([
    3, 2, 1, 0,
    7, 6, 5, 4,
    11, 10, 9, 8,
    15, 14, 13, 12,
], dtype=np.int32)
_FLIP_128_PERM = np.empty(128, dtype=np.int32)
for _c in range(16):
    _fc = _FLIP_CELL_IDX[_c]
    for _o in range(8):
        _FLIP_128_PERM[_c * 8 + _o] = _fc * 8 + _FLIP_ORI_PERM[_o]


def _init_cv():
    cv2.setNumThreads(1)


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    sc = max_side / float(m)
    nh = max(16, int(round(h * sc)))
    nw = max(16, int(round(w * sc)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def fast_dsift_channel(ch_u8: np.ndarray, cell_size: int, step: int, n_ori: int = 8):
    """
    Fast vectorized VLFeat-style dense RootSIFT on a single uint8 channel.
    Returns (desc (T, 128) float32, coords (T, 2) float32 in [0, 1]).
    """
    im = ch_u8.astype(np.float32)
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx) + np.pi, 2.0 * np.pi) * (n_ori / (2.0 * np.pi))
    b0 = np.floor(ang).astype(np.int32) % n_ori
    frac = ang - np.floor(ang)
    b1 = (b0 + 1) % n_ori
    H, W = im.shape
    k = max(3, (cell_size // 2) * 2 + 1)
    sig = cell_size * 0.55
    ori = np.empty((H, W, n_ori), dtype=np.float32)
    for o in range(n_ori):
        w = np.where(b0 == o, mag * (1.0 - frac), 0.0) + np.where(b1 == o, mag * frac, 0.0)
        ori[:, :, o] = cv2.GaussianBlur(w, (k, k), sig)

    # Allow grid points slightly closer to border using clamped indices
    half_span = int(round(1.5 * cell_size))
    ys = np.arange(max(2, cell_size), H - max(2, cell_size), step)
    xs = np.arange(max(2, cell_size), W - max(2, cell_size), step)
    if len(ys) == 0 or len(xs) == 0:
        return np.zeros((0, 128), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    ny, nx = len(ys), len(xs)
    offs = [
        -int(round(1.5 * cell_size)),
        -int(round(0.5 * cell_size)),
        int(round(0.5 * cell_size)),
        int(round(1.5 * cell_size)),
    ]
    desc = np.empty((ny, nx, 4, 4, n_ori), dtype=np.float32)
    for ci, dy in enumerate(offs):
        yi = np.clip(ys + dy, 0, H - 1)
        for cj, dx in enumerate(offs):
            xi = np.clip(xs + dx, 0, W - 1)
            desc[:, :, ci, cj, :] = ori[np.ix_(yi, xi)]
    desc = desc.reshape(ny * nx, 128)
    # RootSIFT: L1 normalize + sqrt (add tiny epsilon so flat regions go ~0 nicely)
    l1 = desc.sum(axis=1, keepdims=True)
    desc = np.sqrt(desc / np.maximum(l1, 1e-4))
    yy, xx = np.meshgrid(ys / float(H), xs / float(W), indexing="ij")
    coords = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    return desc, coords


def spectral_residual_saliency(gray_u8: np.ndarray, size: int = 64) -> np.ndarray:
    """Classical Hou & Zhang (2007) spectral residual saliency map in [0, 1]."""
    small = cv2.resize(gray_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    fft = np.fft.fft2(small)
    amp = np.abs(fft) + 1e-8
    phase = np.angle(fft)
    log_amp = np.log(amp)
    avg_log = cv2.blur(log_amp, (3, 3))
    residual = log_amp - avg_log
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (9, 9), 2.5)
    mx = float(sal.max())
    if mx > 1e-8:
        sal /= mx
    return sal


def _build_gabor_kernels():
    kernels = []
    for ksize, sig, lambd in [(9, 1.8, 4.0), (15, 3.0, 7.0), (21, 4.5, 11.0), (31, 6.5, 16.0)]:
        for ti in range(6):
            theta = ti * np.pi / 6.0
            k = cv2.getGaborKernel((ksize, ksize), sig, theta, lambd, 0.5, 0.0, ktype=cv2.CV_32F)
            k -= k.mean()
            k /= (np.linalg.norm(k) + 1e-8)
            kernels.append((ti, k))
    return kernels


_GABOR_KERNELS = None


def _get_gabor():
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        _GABOR_KERNELS = _build_gabor_kernels()
    return _GABOR_KERNELS


def _cv_hist_sqrt(arr: np.ndarray, ch: int, nb: int, max_val: int, mask=None) -> np.ndarray:
    h = cv2.calcHist([arr], [ch], mask, [nb], [0, max_val]).ravel()
    s = h.sum()
    if s > 0:
        h *= (1.0 / s)
    return np.sqrt(h)


def _cv_hist3d_sqrt(arr: np.ndarray, bins, ranges, mask=None) -> np.ndarray:
    h = cv2.calcHist([arr], [0, 1, 2], mask, list(bins), ranges).ravel()
    s = h.sum()
    if s > 0:
        h *= (1.0 / s)
    return np.sqrt(h)


def _region_cov_log(feat_map: np.ndarray, mask: np.ndarray = None, eps: float = 1e-3) -> np.ndarray:
    """Log-Euclidean covariance descriptor (upper triangle + mean)."""
    D = feat_map.shape[2]
    if mask is None:
        X = feat_map.reshape(-1, D)
    else:
        X = feat_map[mask]
    if X.shape[0] < 16:
        return np.zeros(D + D * (D + 1) // 2, dtype=np.float32)
    mu = X.mean(axis=0)
    Xc = X - mu[None, :]
    C = (Xc.T @ Xc) / float(max(1, X.shape[0] - 1))
    C[np.diag_indices(D)] += eps
    # Fast symmetric matrix log via eigh
    evals, evecs = np.linalg.eigh(C.astype(np.float64))
    evals = np.maximum(evals, 1e-6)
    logC = (evecs * np.log(evals)[None, :]) @ evecs.T
    iu = np.triu_indices(D)
    vals = logC[iu].astype(np.float32)
    # Weight off-diagonals by sqrt(2) for Frobenius norm preservation
    diag_mask = (iu[0] == iu[1])
    vals[~diag_mask] *= 1.4142135
    return np.concatenate([mu.astype(np.float32), vals * 0.2])


def _extract_color_scene_one(path: str) -> np.ndarray:
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read {path}")
    h0, w0 = img_bgr.shape[:2]
    aspect = np.array([
        w0 / max(1.0, h0),
        np.log((w0 + 1e-3) / (h0 + 1e-3)),
        float(w0 > h0),
        (w0 * h0) / 200000.0,
    ], dtype=np.float32)

    img_r = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_r, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img_r, cv2.COLOR_BGR2LAB)
    img_ycrcb = cv2.cvtColor(img_r, cv2.COLOR_BGR2YCrCb)
    gray = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    feats = []

    # Masks: center ellipse, border, high-gradient, low-gradient, saliency fg/bg
    yy, xx = np.ogrid[:256, :256]
    center_mask = ((((yy - 128) / 80.0) ** 2 + ((xx - 128) / 80.0) ** 2) <= 1.0).astype(np.uint8)
    border_mask = (1 - center_mask).astype(np.uint8)

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    med_mag = float(np.median(mag))
    hi_grad = (mag >= med_mag).astype(np.uint8)
    lo_grad = (1 - hi_grad).astype(np.uint8)

    sal_64 = spectral_residual_saliency(gray, 64)
    sal = cv2.resize(sal_64, (256, 256), interpolation=cv2.INTER_LINEAR)
    sal_thr = float(np.percentile(sal, 70))
    sal_fg = (sal >= sal_thr).astype(np.uint8)
    sal_bg = (1 - sal_fg).astype(np.uint8)
    # Saliency spatial summary (flip-symmetrized)
    s_sum = float(sal_64.sum()) + 1e-6
    gy64, gx64 = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
    sal_cx = float((np.abs(gx64 - 0.5) * sal_64).sum() / s_sum)
    sal_cy = float((gy64 * sal_64).sum() / s_sum)
    sal_std = float(np.sqrt((((gx64 - 0.5) ** 2 + (gy64 - 0.5) ** 2) * sal_64).sum() / s_sum))
    feats.append(np.array([sal_cx, sal_cy, sal_std, float(sal_64.mean()), float(sal_64.std())], dtype=np.float32))

    # 1. Joint 3D Color Histograms (HSV 8x4x4=128, Lab 6x6x6=216, RGB 6x6x6=216)
    def add_3d_set(mask=None, arr_list=None):
        for arr, bins, rngs in arr_list:
            feats.append(_cv_hist3d_sqrt(arr, bins, rngs, mask=mask))

    a3d = [
        (img_hsv, (8, 4, 4), [0, 180, 0, 256, 0, 256]),
        (img_lab, (5, 6, 6), [0, 256, 0, 256, 0, 256]),
        (img_rgb, (6, 6, 6), [0, 256, 0, 256, 0, 256]),
    ]
    # Global + 3x1 horizontal bands + center + border + saliency fg/bg + hi/lo grad
    add_3d_set(None, a3d)
    for b in range(3):
        y0, y1 = b * 256 // 3, (b + 1) * 256 // 3
        sub = [(a[y0:y1, :], bins, rngs) for a, bins, rngs in a3d]
        add_3d_set(None, sub)
    for m in [center_mask, border_mask, sal_fg, sal_bg, hi_grad, lo_grad]:
        feats.append(_cv_hist3d_sqrt(img_hsv, (8, 4, 4), [0, 180, 0, 256, 0, 256], mask=m))
        feats.append(_cv_hist3d_sqrt(img_lab, (5, 6, 6), [0, 256, 0, 256, 0, 256], mask=m))

    # 2. Marginal fine color histograms + moments (mean, std, quantiles) on 1x1, 3x1, 2x2 (flip-sym)
    def grid_hists_sym(arr, bins_list, max_vals, grid):
        gh, gw = grid
        rh, rw = arr.shape[0] // gh, arr.shape[1] // gw
        cells = []
        for gi in range(gh):
            row_c = []
            for gj in range(gw):
                patch = np.ascontiguousarray(arr[gi * rh:(gi + 1) * rh, gj * rw:(gj + 1) * rw])
                parts = [_cv_hist_sqrt(patch, c, nb, mv) for c, (nb, mv) in enumerate(zip(bins_list, max_vals))]
                mu, sd = cv2.meanStdDev(patch)
                parts.append(mu.ravel().astype(np.float32) * (1.0 / 255.0))
                parts.append(sd.ravel().astype(np.float32) * (1.0 / 255.0))
                row_c.append(np.concatenate(parts))
            for gj in range((gw + 1) // 2):
                opp = gw - 1 - gj
                cells.append(row_c[gj] if gj == opp else 0.5 * (row_c[gj] + row_c[opp]))
        return np.concatenate(cells)

    for grid in [(1, 1), (3, 1), (2, 2)]:
        feats.append(grid_hists_sym(img_rgb, [16, 16, 16], [256, 256, 256], grid))
        feats.append(grid_hists_sym(img_hsv, [18, 12, 12], [180, 256, 256], grid))
        feats.append(grid_hists_sym(img_lab, [12, 16, 16], [256, 256, 256], grid))
    feats.append(grid_hists_sym(img_ycrcb, [12, 12, 12], [256, 256, 256], (1, 1)))
    feats.append(grid_hists_sym(img_ycrcb, [12, 12, 12], [256, 256, 256], (3, 1)))

    # 3. Color moments + HSV/Lab percentiles + color entropy globally
    for arr in (img_rgb, img_lab, img_hsv):
        qs = np.percentile(arr.reshape(-1, 3), [10, 25, 50, 75, 90], axis=0).astype(np.float32).ravel() / 255.0
        feats.append(qs)
    # Entropy per RGB/Lab channel
    ents = []
    for arr in (img_rgb, img_lab):
        for c in range(3):
            h = cv2.calcHist([arr], [c], None, [32], [0, 256]).ravel()
            h = h / (h.sum() + 1e-8)
            ents.append(-float(np.sum(h * np.log(h + 1e-8))))
    feats.append(np.array(ents, dtype=np.float32) * 0.2)

    # 4. Spatial GIST (Gabor 4 scales x 6 orientations pooled on 4x4 grid, flip-symmetrized!)
    gray_128 = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    gray_128f = gray_128.astype(np.float32) * (1.0 / 255.0)
    # Normalize illumination slightly
    g_mean, g_std = gray_128f.mean(), gray_128f.std() + 1e-4
    gray_gn = (gray_128f - g_mean) / g_std
    gabor_kernels = _get_gabor()
    # Map orientation index ti (theta = ti*pi/6) under horizontal flip (theta -> pi - theta)
    # ti=0(0)->0(pi), ti=1->5, ti=2->4, ti=3->3, ti=4->2, ti=5->1
    g_flip = {0: 0, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}
    g_resp = []
    for _, k in gabor_kernels:
        r = np.abs(cv2.filter2D(gray_gn, cv2.CV_32F, k))
        # Pool to 4x4
        p4 = cv2.resize(r, (4, 4), interpolation=cv2.INTER_AREA)
        g_resp.append(p4)
    # Symmetrize across 4 scales x 6 ori
    gist_parts = []
    for sc in range(4):
        base = sc * 6
        for ti in range(6):
            p1 = g_resp[base + ti]
            p2 = g_resp[base + g_flip[ti]][:, ::-1]
            ps = 0.5 * (p1 + p2)
            gist_parts.append(ps[:, :2].ravel())  # left-right symmetrized -> 8 values per filter!
    gist_v = np.concatenate(gist_parts).astype(np.float32)
    gist_v /= (np.linalg.norm(gist_v) + 1e-6)
    feats.append(gist_v * 3.0)

    # 5. Multi-scale HOG-like orientation histograms (1x1, 2x2, 4x4, 3x1, 6x4?) + Canny edge density
    ang = np.mod(np.arctan2(gy, gx), np.pi) * (9.0 / np.pi)
    ang_bin = np.clip(ang.astype(np.int32), 0, 8)
    edges = (cv2.Canny(gray, 80, 180) > 0).astype(np.float32)
    for grid in [(1, 1), (3, 1), (2, 2), (4, 4)]:
        gh, gw = grid
        rh, rw = 256 // gh, 256 // gw
        for gi in range(gh):
            row_h = []
            for gj in range(gw):
                pm = mag[gi * rh:(gi + 1) * rh, gj * rw:(gj + 1) * rw].ravel()
                pa = ang_bin[gi * rh:(gi + 1) * rh, gj * rw:(gj + 1) * rw].ravel()
                pe = edges[gi * rh:(gi + 1) * rh, gj * rw:(gj + 1) * rw].mean()
                hist = np.bincount(pa, weights=pm, minlength=9).astype(np.float32)
                s = hist.sum()
                if s > 0:
                    hist *= (1.0 / s)
                row_h.append((np.sqrt(hist), np.array([pm.mean() * 0.01, pm.std() * 0.01, pe], dtype=np.float32)))
            for gj in range((gw + 1) // 2):
                opp = gw - 1 - gj
                h1, m1 = row_h[gj]
                h2, m2 = row_h[opp]
                feats.append(0.5 * (h1 + h2[::-1]))
                feats.append(0.5 * (m1 + m2))

    # 6. Blur / sharpness / Laplacian focus map (center vs border, 3x1!)
    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3))
    lap_stats = []
    for m in [None, center_mask, border_mask, sal_fg, sal_bg]:
        if m is None:
            v = lap.ravel()
        else:
            v = lap[m > 0]
        lap_stats.append(np.array([v.mean() * 0.02, v.std() * 0.02, float(np.percentile(v, 90)) * 0.02], dtype=np.float32))
    for b in range(3):
        v = lap[b * 256 // 3:(b + 1) * 256 // 3, :].ravel()
        lap_stats.append(np.array([v.mean() * 0.02, v.std() * 0.02], dtype=np.float32))
    feats.append(np.concatenate(lap_stats))

    # 7. Color-LBP (uniform) on gray (r=1,2), Lab a, b, HSV S (r=1) on 1x1 + 2x2 (flip-sym)
    lab_128 = cv2.resize(img_lab, (128, 128), interpolation=cv2.INTER_AREA)
    sat_128 = cv2.resize(img_hsv[:, :, 1], (128, 128), interpolation=cv2.INTER_AREA)
    for ch_arr, r, p, nb, grids in [
        (gray_128, 1, 8, 10, [(1, 1), (2, 2), (3, 1)]),
        (gray_128, 2, 16, 18, [(1, 1), (2, 2)]),
        (lab_128[:, :, 1], 1, 8, 10, [(1, 1), (3, 1)]),
        (lab_128[:, :, 2], 1, 8, 10, [(1, 1), (3, 1)]),
        (sat_128, 1, 8, 10, [(1, 1), (3, 1)]),
    ]:
        lbp = local_binary_pattern(ch_arr, p, r, method="uniform").astype(np.int32)
        for grid in grids:
            gh, gw = grid
            rh, rw = 128 // gh, 128 // gw
            for gi in range(gh):
                rl = []
                for gj in range(gw):
                    patch = lbp[gi * rh:(gi + 1) * rh, gj * rw:(gj + 1) * rw].ravel()
                    hist = np.bincount(patch, minlength=nb)[:nb].astype(np.float32)
                    s = hist.sum()
                    if s > 0:
                        hist *= (1.0 / s)
                    rl.append(np.sqrt(hist))
                for gj in range((gw + 1) // 2):
                    opp = gw - 1 - gj
                    feats.append(0.5 * (rl[gj] + rl[opp]))

    # 8. Log-Euclidean Region Covariance Descriptors (12-dim per pixel -> 90 dims per region!)
    rgb_64 = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    lab_64 = cv2.resize(img_lab, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    gx64_d = np.abs(cv2.Sobel(g64, cv2.CV_32F, 1, 0, ksize=3))
    gy64_d = np.abs(cv2.Sobel(g64, cv2.CV_32F, 0, 1, ksize=3))
    lap64_d = np.abs(cv2.Laplacian(g64, cv2.CV_32F, ksize=3))
    mag64_d = np.sqrt(gx64_d * gx64_d + gy64_d * gy64_d)
    fmap = np.concatenate([
        rgb_64, lab_64,
        gx64_d[:, :, None], gy64_d[:, :, None], mag64_d[:, :, None], lap64_d[:, :, None],
        np.abs(gx64 - 0.5)[:, :, None], gy64[:, :, None],
    ], axis=2)  # (64, 64, 12)
    yy64, xx64 = np.ogrid[:64, :64]
    cm64 = (((yy64 - 32) / 20.0) ** 2 + ((xx64 - 32) / 20.0) ** 2) <= 1.0
    bm64 = ~cm64
    sfg64 = sal_64 >= float(np.percentile(sal_64, 70))
    sbg64 = ~sfg64
    for m in [None, cm64, bm64, sfg64, sbg64]:
        feats.append(_region_cov_log(fmap, m, eps=1e-3))
    for b in range(3):
        feats.append(_region_cov_log(fmap[b * 64 // 3:(b + 1) * 64 // 3, :, :], None, eps=1e-3))

    # 9. Radial FFT spectral power (frequency texture signature) on 1x1 + 3x1
    def fft_radial(patch_g):
        f = np.abs(np.fft.fftshift(np.fft.fft2(patch_g - patch_g.mean())))
        h, w = f.shape
        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        rb = np.clip((r / (max(h, w) * 0.5) * 10).astype(np.int32), 0, 9)
        pw = np.bincount(rb.ravel(), weights=(f * f).ravel(), minlength=10)[:10].astype(np.float32)
        pw = np.log1p(pw)
        pw /= (np.linalg.norm(pw) + 1e-6)
        return pw

    feats.append(fft_radial(gray_128f))
    for b in range(3):
        feats.append(fft_radial(gray_128f[b * 128 // 3:(b + 1) * 128 // 3, :]))

    # 10. Tiny 12x12 Lab & HSV flip-symmetrized
    for arr in (img_lab, img_hsv):
        t = cv2.resize(arr, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        ts = 0.5 * (t[:, :6, :] + t[:, 6:, :][:, ::-1, :])
        feats.append(ts.ravel())

    feats.append(aspect)
    out = np.concatenate(feats).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_color_scene_dir(img_dir: str, n_workers: int = 4) -> np.ndarray:
    names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    paths = [os.path.join(img_dir, n) for n in names]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        res = list(ex.map(_extract_color_scene_one, paths, chunksize=32))
    X = np.vstack(res).astype(np.float32)
    print(f"[color_scene] {X.shape} from {img_dir} in {time.time()-t0:.1f}s", flush=True)
    return X


# ============================================================
# Descriptor extractors for Fisher Vector / VLAD / SPM-BoVW
# ============================================================

def _dsift_gray_raw(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 260)
    gray = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    ds, cs, ss = [], [], []
    scales = [(4, 8), (7, 11), (11, 16), (16, 22)]
    for si, (csz, st) in enumerate(scales):
        d, c = fast_dsift_channel(gray, csz, st)
        if len(d) > 0:
            ds.append(d)
            cs.append(c)
            ss.append(np.full((len(d), 1), si / 3.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 128), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32)
    return np.vstack(ds), np.vstack(cs), np.vstack(ss)


def _dsift_gray_sample_worker(args):
    path, n_keep, seed = args
    d, c, s = _dsift_gray_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _dsift_gray_encode_worker(args):
    path, pca_mu, pca_W, gmm_p, vlad_c, bovw_c = args
    d, c, s = _dsift_gray_raw(path)
    if len(d) == 0:
        K_g, D_g = gmm_p["m"].shape
        return (
            np.zeros(2 * K_g * D_g, np.float32),
            np.zeros(vlad_c.shape[0] * vlad_c.shape[1], np.float32),
            np.zeros(8 * bovw_c.shape[0], np.float32),
        )
    # Original descriptors + exact horizontal flip descriptors!
    df = d[:, _FLIP_128_PERM]
    p_orig = (d - pca_mu) @ pca_W
    p_flip = (df - pca_mu) @ pca_W
    # Spatial + scale augmentation: (x - 0.5, y - 0.5, s - 0.5) weighted
    sp_orig = np.hstack([(c[:, 0:1] - 0.5) * 0.4, (c[:, 1:2] - 0.5) * 0.4, (s - 0.5) * 0.25])
    sp_flip = np.hstack([(0.5 - c[:, 0:1]) * 0.4, (c[:, 1:2] - 0.5) * 0.4, (s - 0.5) * 0.25])
    x_orig = np.hstack([p_orig, sp_orig]).astype(np.float32)
    x_flip = np.hstack([p_flip, sp_flip]).astype(np.float32)

    fv = 0.5 * (encode_fisher_vector(x_orig, gmm_p) + encode_fisher_vector(x_flip, gmm_p))
    vl = 0.5 * (encode_vlad(p_orig, vlad_c) + encode_vlad(p_flip, vlad_c))
    # SPM BoVW averaged across orig + flip coordinates
    c_flip = c.copy(); c_flip[:, 0] = 1.0 - c_flip[:, 0]
    bw = 0.5 * (encode_spm_bovw(p_orig, c, bovw_c, top_m=3) + encode_spm_bovw(p_flip, c_flip, bovw_c, top_m=3))
    return fv, vl, np.sqrt(np.maximum(bw, 0.0))


def fit_and_extract_dsift(train_dir: str, other_dirs: list, n_workers: int = 4,
                          pca_dim: int = 64, gmm_k: int = 128, vlad_k: int = 96, bovw_k: int = 512,
                          seed: int = 42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_names = sorted(f for f in os.listdir(train_dir) if f.endswith(".png"))
    tr_paths = [os.path.join(train_dir, n) for n in tr_names]

    # Sample ~350k descriptors from ~2500 random train images (incl. horizontal flips!)
    sub_n = min(len(tr_paths), 2500)
    sub_idx = rng.choice(len(tr_paths), size=sub_n, replace=False)
    sample_args = [(tr_paths[i], 140, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_dsift_gray_sample_worker, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    # Include horizontal flip of half the samples for exact symmetric PCA & GMM!
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _FLIP_128_PERM]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[dsift] sampled {D_s.shape} descriptors in {time.time()-t0:.1f}s", flush=True)

    # Fit PCA
    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=False, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.4, (C_s[:, 1:2] - 0.5) * 0.4, (S_s - 0.5) * 0.25])
    X_s = np.hstack([P_s, sp_s]).astype(np.float32)

    # Fit GMM EM (diagonal)
    gmm = fit_diag_gmm_em(X_s, K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)

    # Fit VLAD & BoVW codebooks (exact Lloyd KMeans on subsets)
    km_v = MiniBatchKMeans(n_clusters=vlad_k, batch_size=4096, max_iter=30, n_init=3, random_state=seed)
    km_v.fit(P_s[:min(len(P_s), 150000)])
    vlad_c = km_v.cluster_centers_.astype(np.float32)

    km_b = MiniBatchKMeans(n_clusters=bovw_k, batch_size=4096, max_iter=25, n_init=1, random_state=seed + 1)
    km_b.fit(P_s[:min(len(P_s), 200000)])
    bovw_c = km_b.cluster_centers_.astype(np.float32)
    print(f"[dsift] codebooks fit done in {time.time()-t0:.1f}s", flush=True)

    # Encode all directories
    all_out = []
    for d_path in [train_dir] + list(other_dirs):
        names = sorted(f for f in os.listdir(d_path) if f.endswith(".png"))
        paths = [os.path.join(d_path, n) for n in names]
        enc_args = [(p, pca_mu, pca_W, gmm_p, vlad_c, bovw_c) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_dsift_gray_encode_worker, enc_args, chunksize=24))
        FV = power_l2_norm(np.vstack([r[0] for r in res]), alpha=0.5)
        VL = power_l2_norm(np.vstack([r[1] for r in res]), alpha=0.5)
        BW = np.vstack([r[2] for r in res]).astype(np.float32)
        BW /= np.maximum(np.linalg.norm(BW, axis=1, keepdims=True), 1e-12)
        print(f"[dsift] encoded {d_path}: FV={FV.shape} VL={VL.shape} BW={BW.shape} in {time.time()-t1:.1f}s", flush=True)
        all_out.append({"fv": FV, "vlad": VL, "bovw": BW})
    return all_out


# ============================================================
# Opponent Color SIFT + Local Lab Patch Color Statistics!
# ============================================================

def _csift_raw(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 240)
    b, g, r = cv2.split(ir.astype(np.float32))
    # Opponent color channels scaled to [0, 255]
    o1 = np.clip((r - g) * 0.7071 + 127.5, 0, 255).astype(np.uint8)
    o2 = np.clip((r + g - 2.0 * b) * 0.4082 + 127.5, 0, 255).astype(np.uint8)
    o3 = np.clip((r + g + b) * 0.3333, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB).astype(np.float32) * (1.0 / 255.0)
    H, W = o3.shape
    ds, cs, ss = [], [], []
    scales = [(5, 10), (9, 14), (14, 20)]
    for si, (csz, st) in enumerate(scales):
        d3, c3 = fast_dsift_channel(o3, csz, st)
        if len(d3) == 0:
            continue
        d1, _ = fast_dsift_channel(o1, csz, st)
        d2, _ = fast_dsift_channel(o2, csz, st)
        # Local color mean & std around each grid point (via box blur of Lab!)
        bk = max(3, csz * 2 + 1)
        lm = cv2.blur(lab, (bk, bk))
        l2 = cv2.blur(lab * lab, (bk, bk))
        ls = np.sqrt(np.maximum(0.0, l2 - lm * lm))
        yi = np.clip((c3[:, 1] * H).astype(np.int32), 0, H - 1)
        xi = np.clip((c3[:, 0] * W).astype(np.int32), 0, W - 1)
        lc = np.hstack([lm[yi, xi], ls[yi, xi]]) * 2.0  # (T, 6)
        # Concatenate [O3(128), O1(128), O2(128), Lab_mean_std(6)] = 390
        ds.append(np.hstack([d3, d1 * 0.8, d2 * 0.8, lc]).astype(np.float32))
        cs.append(c3)
        ss.append(np.full((len(d3), 1), si / 2.0, dtype=np.float32))
    if not ds:
        return np.zeros((0, 390), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32)
    return np.vstack(ds), np.vstack(cs), np.vstack(ss)


_FLIP_390_PERM = np.concatenate([
    _FLIP_128_PERM,
    128 + _FLIP_128_PERM,
    256 + _FLIP_128_PERM,
    np.arange(384, 390, dtype=np.int32),
])


def _csift_sample_worker(args):
    path, n_keep, seed = args
    d, c, s = _csift_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _csift_encode_worker(args):
    path, pca_mu, pca_W, gmm_p = args
    d, c, s = _csift_raw(path)
    if len(d) == 0:
        K_g, D_g = gmm_p["m"].shape
        return np.zeros(2 * K_g * D_g, np.float32)
    df = d[:, _FLIP_390_PERM]
    p_orig = (d - pca_mu) @ pca_W
    p_flip = (df - pca_mu) @ pca_W
    sp_orig = np.hstack([(c[:, 0:1] - 0.5) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    sp_flip = np.hstack([(0.5 - c[:, 0:1]) * 0.45, (c[:, 1:2] - 0.5) * 0.45, (s - 0.5) * 0.25])
    x_orig = np.hstack([p_orig, sp_orig]).astype(np.float32)
    x_flip = np.hstack([p_flip, sp_flip]).astype(np.float32)
    return 0.5 * (encode_fisher_vector(x_orig, gmm_p) + encode_fisher_vector(x_flip, gmm_p))


def fit_and_extract_csift(train_dir: str, other_dirs: list, n_workers: int = 4,
                          pca_dim: int = 72, gmm_k: int = 128, seed: int = 101):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 2200), replace=False)
    sample_args = [(tr_paths[i], 130, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_csift_sample_worker, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _FLIP_390_PERM]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[csift] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=False, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.45, (C_s[:, 1:2] - 0.5) * 0.45, (S_s - 0.5) * 0.25])
    X_s = np.hstack([P_s, sp_s]).astype(np.float32)
    gmm = fit_diag_gmm_em(X_s, K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)

    all_out = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_csift_encode_worker, enc_args, chunksize=24))
        FV = power_l2_norm(np.vstack(res), alpha=0.5)
        print(f"[csift] encoded {d_path}: FV={FV.shape} in {time.time()-t1:.1f}s", flush=True)
        all_out.append(FV)
    return all_out


# ============================================================
# Dense Local Color & Texture Patch Fisher Vector + SPM-BoVW
# ============================================================

def _lcs_raw(path: str):
    """
    For each multi-scale patch (8, 16, 28): 4 sub-quadrant mean Lab (12) +
    mean/std RGB (6) + mean/std HSV-encoded [cosH*S, sinH*S, S, V] (8) +
    grad stats [|gx|, |gy|, mag, |lap|] (4) => 30 dims (flip-friendly!).
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 240)
    rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB).astype(np.float32) * (1.0 / 255.0)
    hsv = cv2.cvtColor(ir, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_rad = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
    s_n = hsv[:, :, 1] * (1.0 / 255.0)
    v_n = hsv[:, :, 2] * (1.0 / 255.0)
    hsv4 = np.stack([np.cos(h_rad) * s_n, np.sin(h_rad) * s_n, s_n, v_n], axis=2).astype(np.float32)
    gray = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mag = np.sqrt(gx * gx + gy * gy)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    g4 = np.stack([gx, gy, mag, lap], axis=2).astype(np.float32)
    H, W = gray.shape

    ds, cs, ss = [], [], []
    for si, (ps, st) in enumerate([(8, 8), (16, 12), (28, 18)]):
        half = ps // 2
        ys = np.arange(half, H - half, st)
        xs = np.arange(half, W - half, st)
        if len(ys) == 0 or len(xs) == 0:
            continue
        # Box blurs of size half (for sub-quadrants) and ps (for patch)
        lab_q = cv2.blur(lab, (half, half))
        rgb_m = cv2.blur(rgb, (ps, ps))
        rgb_s = np.sqrt(np.maximum(0.0, cv2.blur(rgb * rgb, (ps, ps)) - rgb_m * rgb_m))
        hsv_m = cv2.blur(hsv4, (ps, ps))
        hsv_s = np.sqrt(np.maximum(0.0, cv2.blur(hsv4 * hsv4, (ps, ps)) - hsv_m * hsv_m))
        g_m = cv2.blur(g4, (ps, ps))

        q = half // 2
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy = yy.ravel(); xx = xx.ravel()
        # 4 sub-quadrants: TL(0), TR(1), BL(2), BR(3)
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
        return np.zeros((0, 30), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 1), np.float32)
    return np.vstack(ds), np.vstack(cs), np.vstack(ss)


# Flip swaps TL(0:3)<->TR(3:6) and BL(6:9)<->BR(9:12), rest unchanged!
_LCS_FLIP_PERM = np.array(
    [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8] + list(range(12, 30)), dtype=np.int32
)


def _lcs_sample_worker(args):
    path, n_keep, seed = args
    d, c, s = _lcs_raw(path)
    if len(d) <= n_keep:
        return d, c, s
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n_keep, replace=False)
    return d[idx], c[idx], s[idx]


def _lcs_encode_worker(args):
    path, pca_mu, pca_W, gmm_p, bovw_c = args
    d, c, s = _lcs_raw(path)
    if len(d) == 0:
        K_g, D_g = gmm_p["m"].shape
        return np.zeros(2 * K_g * D_g, np.float32), np.zeros(8 * bovw_c.shape[0], np.float32)
    df = d[:, _LCS_FLIP_PERM]
    p_orig = (d - pca_mu) @ pca_W
    p_flip = (df - pca_mu) @ pca_W
    sp_orig = np.hstack([(c[:, 0:1] - 0.5) * 1.2, (c[:, 1:2] - 0.5) * 1.2, (s - 0.5) * 0.5])
    sp_flip = np.hstack([(0.5 - c[:, 0:1]) * 1.2, (c[:, 1:2] - 0.5) * 1.2, (s - 0.5) * 0.5])
    x_orig = np.hstack([p_orig, sp_orig]).astype(np.float32)
    x_flip = np.hstack([p_flip, sp_flip]).astype(np.float32)
    fv = 0.5 * (encode_fisher_vector(x_orig, gmm_p) + encode_fisher_vector(x_flip, gmm_p))
    c_flip = c.copy(); c_flip[:, 0] = 1.0 - c_flip[:, 0]
    bw = 0.5 * (encode_spm_bovw(p_orig, c, bovw_c, top_m=3) + encode_spm_bovw(p_flip, c_flip, bovw_c, top_m=3))
    return fv, np.sqrt(np.maximum(bw, 0.0))


def fit_and_extract_lcs(train_dir: str, other_dirs: list, n_workers: int = 4,
                        pca_dim: int = 28, gmm_k: int = 192, bovw_k: int = 512, seed: int = 202):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 2500), replace=False)
    sample_args = [(tr_paths[i], 140, seed + int(i)) for i in sub_idx]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_lcs_sample_worker, sample_args, chunksize=32))
    D_s = np.vstack([a[0] for a in samp])
    C_s = np.vstack([a[1] for a in samp])
    S_s = np.vstack([a[2] for a in samp])
    half = len(D_s) // 2
    D_s[half:] = D_s[half:][:, _LCS_FLIP_PERM]
    C_s[half:, 0] = 1.0 - C_s[half:, 0]
    print(f"[lcs] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    # PCA with whitening (since Lab, RGB, grad have different scales!)
    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=True, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 1.2, (C_s[:, 1:2] - 0.5) * 1.2, (S_s - 0.5) * 0.5])
    X_s = np.hstack([P_s, sp_s]).astype(np.float32)
    gmm = fit_diag_gmm_em(X_s, K=gmm_k, n_iter=35, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm)

    km_b = MiniBatchKMeans(n_clusters=bovw_k, batch_size=4096, max_iter=25, n_init=1, random_state=seed)
    km_b.fit(P_s[:min(len(P_s), 200000)])
    bovw_c = km_b.cluster_centers_.astype(np.float32)

    all_out = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p, bovw_c) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_lcs_encode_worker, enc_args, chunksize=24))
        FV = power_l2_norm(np.vstack([r[0] for r in res]), alpha=0.5)
        BW = np.vstack([r[1] for r in res]).astype(np.float32)
        BW /= np.maximum(np.linalg.norm(BW, axis=1, keepdims=True), 1e-12)
        print(f"[lcs] encoded {d_path}: FV={FV.shape} BW={BW.shape} in {time.time()-t1:.1f}s", flush=True)
        all_out.append({"fv": FV, "bovw": BW})
    return all_out


# ============================================================
# Sparse Keypoint RootSIFT + Local Lab Color Fisher Vector
# ============================================================

def _sparse_sift_raw(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = _resize_max(img, 360)
    gray = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(ir, cv2.COLOR_BGR2LAB).astype(np.float32) * (1.0 / 255.0)
    H, W = gray.shape
    sift = cv2.SIFT_create(nfeatures=300)
    kps, desc = sift.detectAndCompute(gray, None)
    if kps is None or desc is None or len(kps) == 0:
        return np.zeros((0, 128), np.float32), np.zeros((0, 6), np.float32), np.zeros((0, 3), np.float32)
    # RootSIFT
    desc = desc.astype(np.float32)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-6))
    # Sample local color mean/std around each keypoint
    coords = np.empty((len(kps), 3), dtype=np.float32)
    colors = np.empty((len(kps), 6), dtype=np.float32)
    for i, kp in enumerate(kps):
        x, y = kp.pt
        sz = max(4.0, kp.size * 0.75)
        x0 = max(0, int(x - sz)); x1 = min(W, int(x + sz) + 1)
        y0 = max(0, int(y - sz)); y1 = min(H, int(y + sz) + 1)
        patch = lab[y0:y1, x0:x1]
        if patch.size > 0:
            pf = patch.reshape(-1, 3)
            colors[i, :3] = pf.mean(axis=0)
            colors[i, 3:] = pf.std(axis=0)
        else:
            colors[i] = 0.0
        coords[i, 0] = x / float(W)
        coords[i, 1] = y / float(H)
        coords[i, 2] = np.clip(np.log1p(kp.size) / 4.5, 0.0, 1.0)
    return desc, colors, coords


def _sparse_sample_worker(path: str):
    return _sparse_sift_raw(path)


def _sparse_encode_worker(args):
    path, pca_mu, pca_W, gmm_p, pca_c_mu, pca_c_W, gmm_cp = args
    d, col, c = _sparse_sift_raw(path)
    if len(d) == 0:
        return (
            np.zeros(2 * gmm_p["m"].shape[0] * gmm_p["m"].shape[1], np.float32),
            np.zeros(2 * gmm_cp["m"].shape[0] * gmm_cp["m"].shape[1], np.float32),
        )
    # Grayscale sparse RootSIFT FV
    p = (d - pca_mu) @ pca_W
    sp_a = np.hstack([(c[:, 0:1] - 0.5) * 0.35, (c[:, 1:2] - 0.5) * 0.35, (c[:, 2:3] - 0.5) * 0.2])
    sp_f = np.hstack([(0.5 - c[:, 0:1]) * 0.35, (c[:, 1:2] - 0.5) * 0.35, (c[:, 2:3] - 0.5) * 0.2])
    fv1 = 0.5 * (encode_fisher_vector(np.hstack([p, sp_a]), gmm_p) + encode_fisher_vector(np.hstack([p, sp_f]), gmm_p))
    # Color-augmented sparse SIFT FV
    dc = np.hstack([d, col * 1.5])
    pc = (dc - pca_c_mu) @ pca_c_W
    fv2 = 0.5 * (encode_fisher_vector(np.hstack([pc, sp_a]), gmm_cp) + encode_fisher_vector(np.hstack([pc, sp_f]), gmm_cp))
    return fv1, fv2


def fit_and_extract_sparse_sift(train_dir: str, other_dirs: list, n_workers: int = 4,
                                pca_dim: int = 64, gmm_k: int = 96, seed: int = 303):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1200), replace=False)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
        samp = list(ex.map(_sparse_sample_worker, [tr_paths[i] for i in sub_idx], chunksize=24))
    D_s = np.vstack([a[0] for a in samp if len(a[0]) > 0])
    Col_s = np.vstack([a[1] for a in samp if len(a[0]) > 0])
    C_s = np.vstack([a[2] for a in samp if len(a[0]) > 0])
    if len(D_s) > 250000:
        idx = rng.choice(len(D_s), size=250000, replace=False)
        D_s, Col_s, C_s = D_s[idx], Col_s[idx], C_s[idx]
    print(f"[sparse_sift] sampled {D_s.shape} in {time.time()-t0:.1f}s", flush=True)

    pca_mu, pca_W, _ = fit_pca(D_s, pca_dim, whiten=False, seed=seed)
    P_s = (D_s - pca_mu) @ pca_W
    sp_s = np.hstack([(C_s[:, 0:1] - 0.5) * 0.35, (C_s[:, 1:2] - 0.5) * 0.35, (C_s[:, 2:3] - 0.5) * 0.2])
    gmm1 = fit_diag_gmm_em(np.hstack([P_s, sp_s]), K=gmm_k, n_iter=30, seed=seed, verbose=True)
    gmm_p = prepare_gmm_params(gmm1)

    DC_s = np.hstack([D_s, Col_s * 1.5])
    pca_c_mu, pca_c_W, _ = fit_pca(DC_s, pca_dim + 8, whiten=False, seed=seed + 1)
    PC_s = (DC_s - pca_c_mu) @ pca_c_W
    gmm2 = fit_diag_gmm_em(np.hstack([PC_s, sp_s]), K=gmm_k, n_iter=30, seed=seed + 1, verbose=True)
    gmm_cp = prepare_gmm_params(gmm2)

    all_out = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, pca_mu, pca_W, gmm_p, pca_c_mu, pca_c_W, gmm_cp) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_sparse_encode_worker, enc_args, chunksize=24))
        FV1 = power_l2_norm(np.vstack([r[0] for r in res]), alpha=0.5)
        FV2 = power_l2_norm(np.vstack([r[1] for r in res]), alpha=0.5)
        print(f"[sparse_sift] encoded {d_path}: FV1={FV1.shape} FV2={FV2.shape} in {time.time()-t1:.1f}s", flush=True)
        all_out.append({"fv_gray": FV1, "fv_col": FV2})
    return all_out


# ============================================================
# Coates & Ng Single-Layer K-Means Whitened Patch Codes
# ============================================================

def _extract_patches_grid(img_rgb_f: np.ndarray, k: int = 6, stride: int = 2):
    """Extract (ny, nx, k*k*3) patches quickly via numpy stride tricks."""
    H, W, C = img_rgb_f.shape
    ys = np.arange(0, H - k + 1, stride)
    xs = np.arange(0, W - k + 1, stride)
    ny, nx = len(ys), len(xs)
    patches = np.empty((ny, nx, k, k, C), dtype=np.float32)
    for dy in range(k):
        for dx in range(k):
            patches[:, :, dy, dx, :] = img_rgb_f[ys[:, None] + dy, xs[None, :] + dx, :]
    return patches.reshape(ny, nx, k * k * C)


def _cn_norm_patches(P: np.ndarray, eps: float = 0.05) -> np.ndarray:
    """Per-patch contrast normalization (zero mean, unit-ish std)."""
    mu = P.mean(axis=-1, keepdims=True)
    Pc = P - mu
    sd = np.sqrt((Pc * Pc).mean(axis=-1, keepdims=True) + eps)
    return Pc / sd


def _cn_encode_worker(args):
    path, zca_mu, zca_W, centers, c_norm, k, stride, size_hw = args
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ir = cv2.resize(img, (size_hw, size_hw), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    # Average orig + horizontal flip codes!
    pooled_list = []
    for arr in (rgb, rgb[:, ::-1, :]):
        P = _extract_patches_grid(arr, k=k, stride=stride)
        ny, nx, D = P.shape
        Pf = _cn_norm_patches(P.reshape(-1, D))
        Pw = (Pf - zca_mu) @ zca_W
        # Soft triangle activation: max(0, mean_dist - dist_k)
        p_n = (Pw * Pw).sum(axis=1, keepdims=True)
        dist = np.sqrt(np.maximum(0.0, p_n + c_norm - 2.0 * (Pw @ centers.T)))
        act = np.maximum(0.0, dist.mean(axis=1, keepdims=True) - dist).reshape(ny, nx, -1)
        # Pool on 1x1 + 3x1 + 2x2 + center
        my0, my1 = ny // 4, 3 * ny // 4
        mx0, mx1 = nx // 4, 3 * nx // 4
        cells = [
            act.mean(axis=(0, 1)),
            act[:ny // 3, :, :].mean(axis=(0, 1)),
            act[ny // 3:2 * ny // 3, :, :].mean(axis=(0, 1)),
            act[2 * ny // 3:, :, :].mean(axis=(0, 1)),
            act[:ny // 2, :nx // 2, :].mean(axis=(0, 1)),
            act[:ny // 2, nx // 2:, :].mean(axis=(0, 1)),
            act[ny // 2:, :nx // 2, :].mean(axis=(0, 1)),
            act[ny // 2:, nx // 2:, :].mean(axis=(0, 1)),
            act[my0:my1, mx0:mx1, :].mean(axis=(0, 1)),
        ]
        pooled_list.append(np.concatenate(cells))
    out = 0.5 * (pooled_list[0] + pooled_list[1])
    return np.sqrt(np.maximum(out, 0.0)).astype(np.float32)


def fit_and_extract_coates_ng(train_dir: str, other_dirs: list, n_workers: int = 4,
                              K: int = 256, patch_k: int = 6, size_hw: int = 64, stride: int = 2,
                              seed: int = 404):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr_paths = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".png")]
    sub_idx = rng.choice(len(tr_paths), size=min(len(tr_paths), 1500), replace=False)
    samples = []
    for i in sub_idx:
        img = cv2.imread(tr_paths[i], cv2.IMREAD_COLOR)
        ir = cv2.resize(img, (size_hw, size_hw), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        P = _extract_patches_grid(rgb, k=patch_k, stride=stride).reshape(-1, patch_k * patch_k * 3)
        pick = rng.choice(len(P), size=min(len(P), 80), replace=False)
        samples.append(P[pick])
    X_p = _cn_norm_patches(np.vstack(samples))
    # ZCA whitening (exact eigenproblem)
    mu = X_p.mean(axis=0, keepdims=True)
    Xc = (X_p - mu).astype(np.float64)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-4)
    zca_W = ((evecs / np.sqrt(evals + 0.1)[None, :]) @ evecs.T).astype(np.float32)
    zca_mu = mu.astype(np.float32)
    X_w = (X_p - zca_mu) @ zca_W
    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, max_iter=40, n_init=3, random_state=seed)
    km.fit(X_w)
    centers = km.cluster_centers_.astype(np.float32)
    c_norm = (centers * centers).sum(axis=1)[None, :]
    print(f"[coates_ng] ZCA + K={K} fit on {X_p.shape} in {time.time()-t0:.1f}s", flush=True)

    all_out = []
    for d_path in [train_dir] + list(other_dirs):
        paths = [os.path.join(d_path, f) for f in sorted(os.listdir(d_path)) if f.endswith(".png")]
        enc_args = [(p, zca_mu, zca_W, centers, c_norm, patch_k, stride, size_hw) for p in paths]
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cv) as ex:
            res = list(ex.map(_cn_encode_worker, enc_args, chunksize=32))
        M = np.vstack(res).astype(np.float32)
        M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        print(f"[coates_ng] encoded {d_path}: {M.shape} in {time.time()-t1:.1f}s", flush=True)
        all_out.append(M)
    return all_out
