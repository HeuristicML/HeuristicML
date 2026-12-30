import os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pywt
from numba import njit
from PIL import Image
from skimage.feature import hog, local_binary_pattern

from saliency import compute_saliency_map

# Precompute Gabor bank once at import
_GABOR_KERNELS = []
for _sc in [0.05, 0.10, 0.18, 0.32]:
    for _th in np.linspace(0.0, np.pi, 8, endpoint=False):
        _k = cv2.getGaborKernel((13, 13), 1.0 / (_sc * 2.5), _th, 1.0 / _sc, 0.5, 0.0, ktype=cv2.CV_32F)
        _k /= (np.abs(_k).sum() + 1e-8)
        _GABOR_KERNELS.append(_k)

_YY, _XX = np.mgrid[-64:64, -64:64]
_R_BINS = np.clip((np.sqrt(_XX * _XX + _YY * _YY) / 64.0 * 12).astype(np.int32), 0, 11).ravel()
_A_BINS = np.clip(((np.arctan2(_YY, _XX) % np.pi) / np.pi * 12).astype(np.int32), 0, 11).ravel()
_GY, _GX = np.mgrid[0:128, 0:128].astype(np.float32) / 127.0


@njit(fastmath=True)
def _hist3d_moments_fast(arr_u8: np.ndarray, w: np.ndarray, has_w: bool, b0: int, b1: int, b2: int, r0: int, r1: int, r2: int):
    h, ww, _ = arr_u8.shape
    nh = b0 * b1 * b2
    hist = np.zeros(nh, dtype=np.float32)
    s1 = np.zeros(3, dtype=np.float64)
    s2 = np.zeros(3, dtype=np.float64)
    s3 = np.zeros(3, dtype=np.float64)
    ws = 0.0
    inv255 = 1.0 / 255.0
    for y in range(h):
        for x in range(ww):
            wt = w[y, x] if has_w else 1.0
            if wt <= 0.0:
                continue
            c0 = arr_u8[y, x, 0]
            c1 = arr_u8[y, x, 1]
            c2 = arr_u8[y, x, 2]
            i0 = (int(c0) * b0) // r0
            i1 = (int(c1) * b1) // r1
            i2 = (int(c2) * b2) // r2
            if i0 >= b0:
                i0 = b0 - 1
            if i1 >= b1:
                i1 = b1 - 1
            if i2 >= b2:
                i2 = b2 - 1
            hist[(i0 * b1 + i1) * b2 + i2] += wt
            f0 = c0 * inv255
            f1 = c1 * inv255
            f2 = c2 * inv255
            s1[0] += wt * f0; s1[1] += wt * f1; s1[2] += wt * f2
            s2[0] += wt * f0 * f0; s2[1] += wt * f1 * f1; s2[2] += wt * f2 * f2
            s3[0] += wt * f0 * f0 * f0; s3[1] += wt * f1 * f1 * f1; s3[2] += wt * f2 * f2 * f2
            ws += wt
    if ws > 1e-8:
        inv_w = 1.0 / ws
        for i in range(nh):
            hist[i] = np.sqrt(hist[i] * inv_w)
    mom = np.zeros(9, dtype=np.float32)
    if ws > 1e-8:
        for c in range(3):
            mu = s1[c] / ws
            var = s2[c] / ws - mu * mu
            if var < 1e-8:
                var = 1e-8
            sd = np.sqrt(var)
            m3 = s3[c] / ws - 3.0 * mu * (s2[c] / ws) + 2.0 * mu * mu * mu
            sk = m3 / (sd * sd * sd)
            mom[c] = mu
            mom[3 + c] = sd
            mom[6 + c] = np.sign(sk) * (np.abs(sk) ** (1.0 / 3.0))
    return hist, mom


@njit(fastmath=True)
def _hue_hist_fast(hsv_u8: np.ndarray, w: np.ndarray, has_w: bool):
    h, ww, _ = hsv_u8.shape
    hist = np.zeros(18, dtype=np.float32)
    ws = 0.0
    inv255 = 1.0 / 255.0
    for y in range(h):
        for x in range(ww):
            wt = (hsv_u8[y, x, 1] * inv255) * (w[y, x] if has_w else 1.0)
            if wt <= 0.0:
                continue
            b = (int(hsv_u8[y, x, 0]) * 18) // 180
            if b >= 18:
                b = 17
            hist[b] += wt
            ws += wt
    if ws > 1e-8:
        inv_w = 1.0 / ws
        for i in range(18):
            hist[i] = np.sqrt(hist[i] * inv_w)
    return hist


_DUMMY_W = np.empty((1, 1), dtype=np.float32)


def _region_color_vec(rgb, lab, hsv, opp, w=None):
    has_w = w is not None
    wm = w if has_w else _DUMMY_W
    hr, mr = _hist3d_moments_fast(rgb, wm, has_w, 6, 6, 6, 256, 256, 256)
    hl, ml = _hist3d_moments_fast(lab, wm, has_w, 6, 6, 6, 256, 256, 256)
    ho, _ = _hist3d_moments_fast(opp, wm, has_w, 6, 6, 6, 256, 256, 256)
    hh, mh = _hist3d_moments_fast(hsv, wm, has_w, 12, 4, 4, 180, 256, 256)
    hue = _hue_hist_fast(hsv, wm, has_w)
    return np.concatenate([hr, hl, ho, hh, hue, mr, ml, mh]).astype(np.float32)


def extract_global_from_rgb(arr: np.ndarray):
    """Extract (color_vec, texture_vec, hog_vec) from an RGB uint8 image array."""
    h0, w0 = arr.shape[:2]
    meta = np.array([
        np.log1p(w0), np.log1p(h0), w0 / max(h0, 1.0), np.log(w0 / max(h0, 1.0)),
        float(h0 > w0), float(w0 > h0), np.log1p(w0 * h0),
    ], dtype=np.float32)

    rgb = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ycb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    rf = rgb.astype(np.float32)
    o1 = np.clip((rf[:, :, 0] - rf[:, :, 1]) * 0.5 + 128.0, 0, 255).astype(np.uint8)
    o2 = np.clip((rf[:, :, 0] + rf[:, :, 1] - 2.0 * rf[:, :, 2]) * 0.25 + 128.0, 0, 255).astype(np.uint8)
    o3 = np.clip((rf[:, :, 0] + rf[:, :, 1] + rf[:, :, 2]) * (1.0 / 3.0), 0, 255).astype(np.uint8)
    opp = np.stack([o1, o2, o3], axis=2)

    sal = compute_saliency_map(rgb, lab.astype(np.float32))
    fg_w = (sal ** 1.5).astype(np.float32)
    bg_w = ((1.0 - sal) ** 1.5).astype(np.float32)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gf = gray.astype(np.float32) * np.float32(1.0 / 255.0)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edge_w = np.clip(gmag / (gmag.mean() + 1e-6), 0.0, 4.0).astype(np.float32)
    smooth_w = (1.0 / (1.0 + edge_w)).astype(np.float32)

    # ===== COLOR VIEW =====
    c_parts = [meta]
    for img_u, b0, b1, b2, r0 in [
        (rgb, 8, 8, 8, 256), (lab, 8, 8, 8, 256), (opp, 8, 8, 8, 256),
        (ycb, 6, 8, 8, 256), (hsv, 16, 5, 5, 180),
    ]:
        hh, _ = _hist3d_moments_fast(img_u, _DUMMY_W, False, b0, b1, b2, r0, 256, 256)
        c_parts.append(hh)
    # Global quantiles on subsampled pixels
    for img_u in (rgb, lab, hsv):
        q = np.quantile(img_u[::4, ::4].reshape(-1, 3).astype(np.float32) * (1.0 / 255.0), [0.1, 0.5, 0.9], axis=0).ravel()
        c_parts.append(q.astype(np.float32))
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, None))
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, fg_w))
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, bg_w))
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, edge_w))
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, smooth_w))
    for b in range(3):
        y0, y1 = b * 42, (b + 1) * 42 if b < 2 else 128
        c_parts.append(_region_color_vec(rgb[y0:y1], lab[y0:y1], hsv[y0:y1], opp[y0:y1], None))
    for r in range(2):
        y0, y1 = r * 64, (r + 1) * 64
        fl = _region_color_vec(rgb[y0:y1, :64], lab[y0:y1, :64], hsv[y0:y1, :64], opp[y0:y1, :64], None)
        fr = _region_color_vec(rgb[y0:y1, 64:], lab[y0:y1, 64:], hsv[y0:y1, 64:], opp[y0:y1, 64:], None)
        c_parts.append(0.5 * (fl + fr))
    c_parts.append(_region_color_vec(rgb[28:100, 28:100], lab[28:100, 28:100], hsv[28:100, 28:100], opp[28:100, 28:100], None))
    c_mask = np.ones((128, 128), np.float32)
    c_mask[28:100, 28:100] = 0.0
    c_parts.append(_region_color_vec(rgb, lab, hsv, opp, c_mask))
    for s in range(8):
        y0, y1 = s * 16, (s + 1) * 16
        c_parts.append(rgb[y0:y1].astype(np.float32).mean(axis=(0, 1)) / 255.0)
        lf = lab[y0:y1].astype(np.float32) / 255.0
        c_parts.append(lf.mean(axis=(0, 1)))
        c_parts.append(lf.std(axis=(0, 1)))
    th_rgb = cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    th_lab = cv2.resize(lab, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    c_parts.append((0.5 * (th_rgb + th_rgb[:, ::-1, :])).ravel())
    c_parts.append((0.5 * (th_lab + th_lab[:, ::-1, :])).ravel())
    sw = float(sal.sum()) + 1e-8
    sal_stats = np.array([
        sal.mean(), sal.std(), (sal > 0.5).mean(), (sal > 0.7).mean(),
        (sal * _GY).sum() / sw,
        (sal * np.abs(_GX - 0.5)).sum() / sw,
        gmag.mean(), gmag.std(), (gmag > 0.25).mean(), (gmag > 0.5).mean(),
        float(np.abs(cv2.Laplacian(gf, cv2.CV_32F)).mean()),
        float(np.percentile(gmag[::4, ::4], 90)),
    ], dtype=np.float32)
    c_parts.append(sal_stats)
    fg_mu = (lab.astype(np.float32) * fg_w[:, :, None]).sum(axis=(0, 1)) / (fg_w.sum() + 1e-8)
    bg_mu = (lab.astype(np.float32) * bg_w[:, :, None]).sum(axis=(0, 1)) / (bg_w.sum() + 1e-8)
    c_parts.append((fg_mu - bg_mu) / 255.0)
    color_vec = np.concatenate(c_parts).astype(np.float32)

    # ===== TEXTURE & GIST VIEW =====
    t_parts = []
    for k in _GABOR_KERNELS:
        r1 = cv2.resize(np.abs(cv2.filter2D(gf, cv2.CV_32F, k)), (4, 4), interpolation=cv2.INTER_AREA)
        t_parts.append(r1.mean(axis=1))
        t_parts.append(r1.std(axis=1))
        t_parts.append(0.5 * (r1 + r1[:, ::-1]).ravel()[:8])
    for ch in (lab[:, :, 1], lab[:, :, 2]):
        cf = (ch.astype(np.float32) - 128.0) * (1.0 / 128.0)
        for k in _GABOR_KERNELS[::4]:
            resp = cv2.resize(np.abs(cv2.filter2D(cf, cv2.CV_32F, k)), (3, 2), interpolation=cv2.INTER_AREA)
            t_parts.append(0.5 * (resp + resp[:, ::-1]).ravel())

    fg_flat = fg_w.ravel()
    bg_flat = bg_w.ravel()
    for img_c, P, R, n_bins in [
        (gray, 8, 1, 10), (gray, 8, 2, 10), (gray, 16, 2, 18),
        (lab[:, :, 1], 8, 1, 10), (lab[:, :, 2], 8, 1, 10),
    ]:
        lbp = local_binary_pattern(img_c, P, R, method="uniform").astype(np.int32)
        lf = lbp.ravel()
        for ww in (None, fg_flat, bg_flat):
            h = np.bincount(lf, weights=ww, minlength=n_bins).astype(np.float32)
            t_parts.append(np.sqrt(h / (h.sum() + 1e-8)))
        for b in range(3):
            y0, y1 = b * 42, (b + 1) * 42 if b < 2 else 128
            h = np.bincount(lbp[y0:y1].ravel(), minlength=n_bins).astype(np.float32)
            t_parts.append(np.sqrt(h / (h.sum() + 1e-8)))
        hc = np.bincount(lbp[32:96, 32:96].ravel(), minlength=n_bins).astype(np.float32)
        t_parts.append(np.sqrt(hc / (hc.sum() + 1e-8)))

    coeffs = pywt.wavedec2(gf, "db2", level=3)
    for lvl in coeffs[1:]:
        for sub in lvl:
            asub = np.abs(sub)
            t_parts.append(np.array([asub.mean(), asub.std(), (asub * asub).mean(), np.percentile(asub, 90)], np.float32))
            sh = sub.shape[0]
            for b in range(3):
                y0 = (b * sh) // 3
                y1 = ((b + 1) * sh) // 3 if b < 2 else sh
                t_parts.append(np.array([asub[y0:y1].mean(), asub[y0:y1].std()], np.float32))

    F = np.fft.fftshift(np.abs(np.fft.fft2(gf - gf.mean())))
    logF = np.log1p(F).ravel()
    r_cnt = np.bincount(_R_BINS, minlength=12).astype(np.float32) + 1e-8
    a_cnt = np.bincount(_A_BINS, minlength=12).astype(np.float32) + 1e-8
    r_m = np.bincount(_R_BINS, weights=logF, minlength=12).astype(np.float32) / r_cnt
    r_s = np.sqrt(np.maximum(np.bincount(_R_BINS, weights=logF * logF, minlength=12).astype(np.float32) / r_cnt - r_m * r_m, 0.0))
    a_m = np.bincount(_A_BINS, weights=logF, minlength=12).astype(np.float32) / a_cnt
    a_s = np.sqrt(np.maximum(np.bincount(_A_BINS, weights=logF * logF, minlength=12).astype(np.float32) / a_cnt - a_m * a_m, 0.0))
    t_parts.extend([r_m, r_s, a_m, a_s])

    ori = (np.arctan2(gy, gx) % np.pi) * (16.0 / np.pi)
    ob = np.clip(ori.astype(np.int32), 0, 15)
    ob_f = ob.ravel()
    gm_f = gmag.ravel()
    for wm in (None, fg_flat, bg_flat):
        ww = gm_f if wm is None else (gm_f * wm)
        eh = np.bincount(ob_f, weights=ww, minlength=16).astype(np.float32)
        t_parts.append(np.sqrt(eh / (eh.sum() + 1e-8)))
    for b in range(3):
        y0, y1 = b * 42, (b + 1) * 42 if b < 2 else 128
        eh = np.bincount(ob[y0:y1].ravel(), weights=gmag[y0:y1].ravel(), minlength=16).astype(np.float32)
        t_parts.append(np.sqrt(eh / (eh.sum() + 1e-8)))
    ed = cv2.resize(gmag, (8, 8), interpolation=cv2.INTER_AREA)
    t_parts.append((0.5 * (ed + ed[:, ::-1])).ravel())
    texture_vec = np.concatenate(t_parts).astype(np.float32)

    # ===== HOG VIEW =====
    h16 = 0.5 * (
        hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        + hog(gray[:, ::-1], orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    )
    h8_a = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=False)[:, :, 0, 0, :]
    h8_b = hog(gray[:, ::-1], orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=False)[:, :, 0, 0, :]
    h8 = 0.5 * (h8_a + h8_b)
    h8_4x4 = cv2.resize(h8, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    h8_8x8 = cv2.resize(h8, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    ha = 0.5 * (
        hog(lab[:, :, 1], orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        + hog(lab[:, ::-1, 1], orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    )
    hb = 0.5 * (
        hog(lab[:, :, 2], orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        + hog(lab[:, ::-1, 2], orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    )
    hog_vec = np.concatenate([
        np.sqrt(np.maximum(h16, 0.0)),
        np.sqrt(np.maximum(h8_8x8, 0.0)),
        np.sqrt(np.maximum(h8_4x4, 0.0)),
        0.5 * np.sqrt(np.maximum(ha, 0.0)),
        0.5 * np.sqrt(np.maximum(hb, 0.0)),
    ]).astype(np.float32)

    return color_vec, texture_vec, hog_vec


def _extract_global_one(path: str):
    cv2.setNumThreads(1)
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    return extract_global_from_rgb(arr)


def extract_global_dir(img_dir: str, workers: int = 4):
    fns = sorted(os.listdir(img_dir))
    paths = [os.path.join(img_dir, fn) for fn in fns]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_extract_global_one, paths, chunksize=32))
    color = np.vstack([r[0] for r in res]).astype(np.float32)
    texture = np.vstack([r[1] for r in res]).astype(np.float32)
    hog_f = np.vstack([r[2] for r in res]).astype(np.float32)
    return color, texture, hog_f
