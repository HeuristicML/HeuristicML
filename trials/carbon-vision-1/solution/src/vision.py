import os
import cv2
import pywt
import numpy as np
import scipy.linalg
from concurrent.futures import ProcessPoolExecutor


def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.full(256, 58, dtype=np.int32)
    idx = 0
    for v in range(256):
        bits = [(v >> b) & 1 for b in range(8)]
        transitions = sum(bits[b] != bits[(b + 1) % 8] for b in range(8))
        if transitions <= 2:
            lut[v] = idx
            idx += 1
    assert idx == 58
    return lut


_LBP_LUT = _build_uniform_lbp_lut()


def _build_gabor_fft_bank(size: int = 128, n_scales: int = 4, n_orient: int = 8) -> np.ndarray:
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1.0
    theta = np.arctan2(fy, fx)

    freqs = [0.04, 0.09, 0.18, 0.32][:n_scales]
    sigma_r = 0.55
    sigma_th = np.pi / (n_orient * 1.15)

    bank = []
    for f0 in freqs:
        radial = np.exp(-(np.log(radius / f0) ** 2) / (2.0 * sigma_r ** 2))
        radial[0, 0] = 0.0
        for o in range(n_orient):
            ang0 = o * np.pi / n_orient
            d1 = np.angle(np.exp(1j * (theta - ang0)))
            d2 = np.angle(np.exp(1j * (theta - (ang0 + np.pi))))
            angular = np.exp(-(d1 ** 2) / (2.0 * sigma_th ** 2)) + np.exp(
                -(d2 ** 2) / (2.0 * sigma_th ** 2)
            )
            filt = (radial * angular).astype(np.float32)
            filt /= (np.linalg.norm(filt) + 1e-8)
            bank.append(filt)
    return np.stack(bank, axis=0)


# Precompute 48x48 -> 1176 symmetric unordered pair LUT for Color Auto-Correlogram
def _build_sym_pair_lut(n_bins: int = 48) -> np.ndarray:
    lut = np.zeros((n_bins, n_bins), dtype=np.int32)
    idx = 0
    for i in range(n_bins):
        for j in range(i, n_bins):
            lut[i, j] = idx
            lut[j, i] = idx
            idx += 1
    assert idx == (n_bins * (n_bins + 1)) // 2
    return lut


_PAIR48_LUT = _build_sym_pair_lut(48)

_W_GABOR32 = None
_W_GABOR16 = None
_W_HOG_COARSE = None
_W_HOG_FINE = None
_W_SIFT = None
_W_SIFT_KPS = None
_W_SIFT_PIX_14 = None
_W_SIFT_PIX_24 = None
_W_USE_SIFT = False


def _init_vision_worker(use_sift: bool):
    global _W_GABOR32, _W_GABOR16, _W_HOG_COARSE, _W_HOG_FINE
    global _W_SIFT, _W_SIFT_KPS, _W_SIFT_PIX_14, _W_SIFT_PIX_24, _W_USE_SIFT
    cv2.setNumThreads(1)
    _W_GABOR32 = _build_gabor_fft_bank(128, 4, 8)
    _W_GABOR16 = _build_gabor_fft_bank(128, 4, 4)
    _W_HOG_COARSE = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)
    _W_HOG_FINE = cv2.HOGDescriptor((128, 128), (16, 16), (16, 16), (8, 8), 9)
    _W_USE_SIFT = use_sift
    if use_sift:
        _W_SIFT = cv2.SIFT_create()
        kps = []
        pix14 = []
        pix24 = []
        # Dense 2-scale grid on 176x176: 16x16 (256) at scale 14 + 11x11 (121) at scale 24 = 377 keypoints
        for y in range(10, 166, 10):
            for x in range(10, 166, 10):
                kps.append(cv2.KeyPoint(float(x), float(y), 14.0))
                pix14.append((y, x))
        for y in range(18, 159, 14):
            for x in range(18, 159, 14):
                kps.append(cv2.KeyPoint(float(x), float(y), 24.0))
                pix24.append((y, x))
        _W_SIFT_KPS = kps
        _W_SIFT_PIX_14 = np.asarray(pix14, dtype=np.int32)
        _W_SIFT_PIX_24 = np.asarray(pix24, dtype=np.int32)


def _hellinger_norm(vec: np.ndarray) -> np.ndarray:
    s = float(np.sum(vec))
    if s > 1e-12:
        vec = vec / s
    return np.sqrt(np.maximum(vec, 0.0)).astype(np.float32)


def _signed_sqrt_l2(vec: np.ndarray) -> np.ndarray:
    out = np.sign(vec) * np.sqrt(np.abs(vec))
    nrm = float(np.linalg.norm(out))
    if nrm > 1e-12:
        out /= nrm
    return out.astype(np.float32)


def _compute_lbp_codes(arr: np.ndarray, r: int = 1) -> np.ndarray:
    c = arr[r:-r, r:-r]
    h, w = c.shape
    code = np.zeros((h, w), dtype=np.uint8)
    offsets = [
        (-r, -r), (-r, 0), (-r, r), (0, r),
        (r, r), (r, 0), (r, -r), (0, -r),
    ]
    for bit, (dy, dx) in enumerate(offsets):
        nb = arr[r + dy : r + dy + h, r + dx : r + dx + w]
        code |= ((nb >= c).astype(np.uint8) << bit)
    return _LBP_LUT[code]


def _extract_box_patches(ch_stack: np.ndarray, ksize: int, centers: np.ndarray) -> np.ndarray:
    """
    Fast multi-channel patch mean + std + top/bot & left/right Lab contrast at specified grid centers.
    ch_stack: (H, W, C) float32; first 3 channels are L, a, b.
    """
    C = ch_stack.shape[2]
    mean_map = np.concatenate([np.atleast_3d(cv2.boxFilter(ch_stack[:, :, i:i+4], cv2.CV_32F, (ksize, ksize), normalize=True, borderType=cv2.BORDER_REFLECT)) for i in range(0, C, 4)], axis=2)
    ch_sq = ch_stack * ch_stack
    sq_map = np.concatenate([np.atleast_3d(cv2.boxFilter(ch_sq[:, :, i:i+4], cv2.CV_32F, (ksize, ksize), normalize=True, borderType=cv2.BORDER_REFLECT)) for i in range(0, C, 4)], axis=2)
    std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 0.0) + 1e-6)

    half = max(2, ksize // 2)
    q = max(1, ksize // 4)
    lab_half = cv2.boxFilter(ch_stack[:, :, :3], cv2.CV_32F, (half, half), normalize=True, borderType=cv2.BORDER_REFLECT)

    ys = centers[:, 0]
    xs = centers[:, 1]
    H, W = ch_stack.shape[:2]
    y_up = np.clip(ys - q, 0, H - 1)
    y_dn = np.clip(ys + q, 0, H - 1)
    x_lt = np.clip(xs - q, 0, W - 1)
    x_rt = np.clip(xs + q, 0, W - 1)

    m_pts = mean_map[ys, xs]  # (P, C)
    s_pts = std_map[ys, xs]   # (P, C)
    tb_diff = lab_half[y_up, xs] - lab_half[y_dn, xs]  # (P, 3)
    lr_diff = lab_half[ys, x_lt] - lab_half[ys, x_rt]  # (P, 3)
    return np.concatenate([m_pts, s_pts, tb_diff, lr_diff], axis=1).astype(np.float32)


def _extract_single_image(path: str):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    orig_h, orig_w = img_bgr.shape[:2]

    # 1. Color Spatial Pyramid (240x240, 10 regions, Lab + HSV = 4,370 dims)
    im240 = cv2.resize(img_bgr, (240, 240), interpolation=cv2.INTER_AREA)
    lab240 = cv2.cvtColor(im240, cv2.COLOR_BGR2LAB)
    hsv240 = cv2.cvtColor(im240, cv2.COLOR_BGR2HSV)
    gray240 = cv2.cvtColor(im240, cv2.COLOR_BGR2GRAY)

    inner_mask = np.zeros((240, 240), dtype=np.uint8)
    inner_mask[48:192, 48:192] = 255
    outer_mask = 255 - inner_mask

    region_slices = [
        (slice(0, 240), slice(0, 240), None),
        (slice(0, 80), slice(0, 240), None),
        (slice(80, 160), slice(0, 240), None),
        (slice(160, 240), slice(0, 240), None),
        (slice(0, 120), slice(0, 120), None),
        (slice(0, 120), slice(120, 240), None),
        (slice(120, 240), slice(0, 120), None),
        (slice(120, 240), slice(120, 240), None),
        (slice(48, 192), slice(48, 192), None),
        (slice(0, 240), slice(0, 240), outer_mask),
    ]

    color_hists = []
    for sy, sx, msk in region_slices:
        sub_lab = lab240[sy, sx]
        sub_hsv = hsv240[sy, sx]
        h_lab = cv2.calcHist([sub_lab], [0, 1, 2], msk, [5, 7, 7], [0, 256, 0, 256, 0, 256]).ravel()
        h_hsv = cv2.calcHist([sub_hsv], [0, 1, 2], msk, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        color_hists.append(_hellinger_norm(h_lab))
        color_hists.append(_hellinger_norm(h_hsv))
    feat_color = np.concatenate(color_hists, axis=0)  # 4,370 dims

    # 2. Multi-Distance Spatial Color Auto-Correlogram (d=2 pattern & d=8 boundary, 2 * 1176 = 2,352 Hellinger dims)
    lab80 = cv2.resize(lab240, (80, 80), interpolation=cv2.INTER_AREA).astype(np.int32)
    qL = np.clip((lab80[:, :, 0] * 3) // 256, 0, 2)
    qa = np.clip((lab80[:, :, 1] * 4) // 256, 0, 3)
    qb = np.clip((lab80[:, :, 2] * 4) // 256, 0, 3)
    q_idx = qL * 16 + qa * 4 + qb  # (80, 80) in 0..47

    corr_parts = []
    for d in (2, 8):
        p_h = _PAIR48_LUT[q_idx[:, :-d], q_idx[:, d:]].ravel()
        p_v = _PAIR48_LUT[q_idx[:-d, :], q_idx[d:, :]].ravel()
        bc = np.bincount(p_h, minlength=1176) + np.bincount(p_v, minlength=1176)
        corr_parts.append(_hellinger_norm(bc.astype(np.float32)))
    feat_correlogram = np.concatenate(corr_parts, axis=0)  # 2,352 dims

    # 3. PHOG / Multi-Scale HOG (2,772 dims)
    im128 = cv2.resize(im240, (128, 128), interpolation=cv2.INTER_AREA)
    gray128 = cv2.cvtColor(im128, cv2.COLOR_BGR2GRAY)
    lab128 = cv2.cvtColor(im128, cv2.COLOR_BGR2LAB)

    hog_c = _W_HOG_COARSE.compute(gray128).ravel()
    hog_f = _W_HOG_FINE.compute(gray128).reshape(8, 8, 36)
    hog_f4 = hog_f.reshape(4, 2, 4, 2, 36).mean(axis=(1, 3)).ravel()
    hog_a = _W_HOG_COARSE.compute(lab128[:, :, 1]).reshape(7, 7, 36).mean(axis=(0, 1))
    hog_b = _W_HOG_COARSE.compute(lab128[:, :, 2]).reshape(7, 7, 36).mean(axis=(0, 1))

    scale = 128.0 / max(orig_h, orig_w)
    nh, nw = max(8, int(round(orig_h * scale))), max(8, int(round(orig_w * scale)))
    im_ar = cv2.resize(gray240, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((128, 128), float(np.median(gray240)), dtype=np.uint8)
    y0, x0 = (128 - nh) // 2, (128 - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = im_ar
    hog_ar = _W_HOG_COARSE.compute(canvas).reshape(7, 7, 36)
    hog_ar_g = hog_ar.mean(axis=(0, 1))
    hog_ar_3x3 = np.concatenate([
        hog_ar[0:3, 0:3].mean(axis=(0, 1)), hog_ar[0:3, 2:5].mean(axis=(0, 1)), hog_ar[0:3, 4:7].mean(axis=(0, 1)),
        hog_ar[2:5, 0:3].mean(axis=(0, 1)), hog_ar[2:5, 2:5].mean(axis=(0, 1)), hog_ar[2:5, 4:7].mean(axis=(0, 1)),
        hog_ar[4:7, 0:3].mean(axis=(0, 1)), hog_ar[4:7, 2:5].mean(axis=(0, 1)), hog_ar[4:7, 4:7].mean(axis=(0, 1)),
    ])
    feat_hog = np.concatenate([
        _signed_sqrt_l2(hog_c),
        _signed_sqrt_l2(hog_f4),
        _signed_sqrt_l2(np.concatenate([hog_a, hog_b, hog_ar_g, hog_ar_3x3])),
    ]).astype(np.float32)

    # 4. Luminance + Chromatic GIST + 3-level Lab Wavelet Pyramid (1,132 dims)
    gf = gray128.astype(np.float32)
    local_mean = cv2.GaussianBlur(gf, (9, 9), 2.0)
    local_var = cv2.GaussianBlur((gf - local_mean) ** 2, (9, 9), 2.0)
    gf_norm = (gf - local_mean) / (np.sqrt(np.maximum(local_var, 0.0)) + 10.0)
    F_img = np.fft.fft2(gf_norm)
    resp_L = np.abs(np.fft.ifft2(_W_GABOR32 * F_img[None, :, :]))
    gist_L = resp_L.reshape(32, 4, 32, 4, 32).mean(axis=(2, 4)).ravel()  # 512

    af_c = lab128[:, :, 1].astype(np.float32) - 128.0
    bf_c = lab128[:, :, 2].astype(np.float32) - 128.0
    resp_a = np.abs(np.fft.ifft2(_W_GABOR16 * np.fft.fft2(af_c)[None, :, :]))
    resp_b = np.abs(np.fft.ifft2(_W_GABOR16 * np.fft.fft2(bf_c)[None, :, :]))
    gist_ab = np.concatenate([
        resp_a.reshape(16, 4, 32, 4, 32).mean(axis=(2, 4)).ravel(),
        resp_b.reshape(16, 4, 32, 4, 32).mean(axis=(2, 4)).ravel(),
    ])  # 512

    wav_feats = []
    for ch in range(3):
        ch_arr = lab128[:, :, ch].astype(np.float32) / 255.0
        coeffs = pywt.wavedec2(ch_arr, "db2", level=3)
        for lvl in range(1, 4):
            cH, cV, cD = coeffs[lvl]
            for sub in (cH, cV, cD):
                ab = np.abs(sub)
                mid = sub.shape[0] // 2
                wav_feats.extend([
                    float(np.mean(ab)),
                    float(np.std(sub)),
                    float(np.mean(ab[:mid])),
                    float(np.mean(ab[mid:])),
                ])
    feat_gist = np.concatenate([
        _signed_sqrt_l2(gist_L),
        0.70 * _signed_sqrt_l2(gist_ab),
        0.85 * _signed_sqrt_l2(np.asarray(wav_feats, dtype=np.float32)),
    ]).astype(np.float32)

    # 5A. Multi-Radius (R=1,2,4) + Chromatic Opponent Uniform LBP Pyramid (22 * 59 = 1,298 Hellinger dims)
    lbp_feats = []
    for rad in (1, 2, 4):
        lbp_map = _compute_lbp_codes(gray240, r=rad)
        lh, lw = lbp_map.shape
        t1, t2 = lh // 3, (2 * lh) // 3
        b0, b1 = lh // 5, (4 * lh) // 5
        center_box = np.zeros((lh, lw), dtype=bool)
        center_box[b0:b1, b0:b1] = True
        regions = [
            lbp_map.ravel(),
            lbp_map[:t1, :].ravel(),
            lbp_map[t1:t2, :].ravel(),
            lbp_map[t2:, :].ravel(),
            lbp_map[center_box],
            lbp_map[~center_box],
        ]
        for reg in regions:
            lbp_feats.append(_hellinger_norm(np.bincount(reg, minlength=59).astype(np.float32)))

    # Chromatic LBP on 128x128 a* and b* channels (Global + Center)
    for ch_idx in (1, 2):
        clbp = _compute_lbp_codes(lab128[:, :, ch_idx], r=1)
        ch_h = clbp.shape[0]
        cb0, cb1 = ch_h // 5, (4 * ch_h) // 5
        lbp_feats.append(_hellinger_norm(np.bincount(clbp.ravel(), minlength=59).astype(np.float32)))
        lbp_feats.append(_hellinger_norm(np.bincount(clbp[cb0:cb1, cb0:cb1].ravel(), minlength=59).astype(np.float32)))
    feat_lbp = np.concatenate(lbp_feats, axis=0)  # 22 * 59 = 1,298 dims

    # 5B. Continuous Composition, Structure Tensor, Saliency, Regional Color Quantiles & 10x10 Layout Template
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(gf, cv2.CV_32F))

    # Harris/Forstner Structure Tensor (4x4 grid of log-energy, coherence, cos2theta, sin2theta = 64 dims)
    j11 = cv2.GaussianBlur(gx * gx, (9, 9), 2.2)
    j22 = cv2.GaussianBlur(gy * gy, (9, 9), 2.2)
    j12 = cv2.GaussianBlur(gx * gy, (9, 9), 2.2)
    tr_st = j11 + j22 + 1e-4
    diff_st = j11 - j22
    rad_st = np.hypot(diff_st, 2.0 * j12)
    coh_st = (rad_st / tr_st)  # in [0, 1]: 1 = straight line/edge, 0 = isotropic texture
    cos2_st = diff_st / (rad_st + 1e-4)
    sin2_st = (2.0 * j12) / (rad_st + 1e-4)
    st_stack = np.stack([np.log(tr_st + 1.0), coh_st, cos2_st * coh_st, sin2_st * coh_st], axis=-1)
    st_4x4 = st_stack.reshape(4, 32, 4, 32, 4).mean(axis=(1, 3)).ravel()  # 64

    # Spectral Residual Visual Saliency
    im64 = cv2.resize(gf, (64, 64), interpolation=cv2.INTER_AREA)
    fft64 = np.fft.fft2(im64)
    log_amp = np.log(np.abs(fft64) + 1e-6)
    phase = np.angle(fft64)
    spec_res = log_amp - cv2.boxFilter(log_amp.astype(np.float32), -1, (3, 3))
    sal = cv2.GaussianBlur((np.abs(np.fft.ifft2(np.exp(spec_res + 1j * phase))) ** 2).astype(np.float32), (7, 7), 2.0)
    sal_prob = sal / (float(np.sum(sal)) + 1e-8)
    sal_4x4 = sal_prob.reshape(4, 16, 4, 16).sum(axis=(1, 3)).ravel()
    sal_ent = float(-np.sum(sal_prob * np.log(sal_prob + 1e-10)))
    gy_grid, gx_grid = np.mgrid[0:64, 0:64].astype(np.float32) / 64.0
    sal_cy = float(np.sum(sal_prob * gy_grid))
    sal_cx = float(np.sum(sal_prob * gx_grid))
    sal_sy = float(np.sqrt(np.sum(sal_prob * (gy_grid - sal_cy) ** 2)))
    sal_sx = float(np.sqrt(np.sum(sal_prob * (gx_grid - sal_cx) ** 2)))

    lab64 = cv2.resize(lab240, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fg_w = sal_prob[:, :, None]
    bg_raw = np.maximum(np.max(sal_prob) - sal_prob, 0.0)
    bg_w = (bg_raw / (float(np.sum(bg_raw)) + 1e-8))[:, :, None]
    fg_mean = np.sum(fg_w * lab64, axis=(0, 1))
    bg_mean = np.sum(bg_w * lab64, axis=(0, 1))
    fg_std = np.sqrt(np.sum(fg_w * (lab64 - fg_mean) ** 2, axis=(0, 1)) + 1e-8)
    bg_std = np.sqrt(np.sum(bg_w * (lab64 - bg_mean) ** 2, axis=(0, 1)) + 1e-8)

    c_lap = float(np.mean(lap[32:96, 32:96]))
    all_lap = float(np.mean(lap)) + 1e-5
    b_lap = float((np.sum(lap) - np.sum(lap[32:96, 32:96])) / (128 * 128 - 64 * 64)) + 1e-5
    c_gmag = float(np.mean(gmag[32:96, 32:96]))
    b_gmag = float((np.sum(gmag) - np.sum(gmag[32:96, 32:96])) / (128 * 128 - 64 * 64)) + 1e-5

    hsv_f = hsv240.astype(np.float32)
    sat_n = hsv_f[:, :, 1] / 255.0
    val_n = hsv_f[:, :, 2] / 255.0
    aspect = float(orig_w) / float(orig_h)

    # Regional Lab+Sat quantiles (20%, 50%, 80%) over Top, Mid, Bot, Inner
    labsat64 = np.concatenate([lab64, cv2.resize(sat_n, (64, 64), interpolation=cv2.INTER_AREA)[:, :, None]], axis=-1)
    q_parts = []
    for reg_arr in (labsat64[:21], labsat64[21:43], labsat64[43:], labsat64[13:51, 13:51]):
        q_parts.append(np.percentile(reg_arr.reshape(-1, 4), [20, 50, 80], axis=0).ravel().astype(np.float32))

    meta_stats = np.array([
        np.log(aspect), aspect, 1.0 / aspect,
        float(orig_h > orig_w), float(abs(orig_w - orig_h) < 20),
        float(orig_w * orig_h) / (500.0 * 500.0),
        sal_cy, sal_cx, sal_sy, sal_sx, sal_ent,
        c_lap / all_lap,
        np.log((c_lap + 1.0) / (b_lap + 1.0)),
        np.log((c_gmag + 1.0) / (b_gmag + 1.0)),
        float(np.mean(gmag[:42])) / (float(np.mean(gmag)) + 1e-5),
        float(np.mean(gmag[42:86])) / (float(np.mean(gmag)) + 1e-5),
        float(np.mean(gmag[86:])) / (float(np.mean(gmag)) + 1e-5),
        float(np.mean(val_n)), float(np.std(val_n)),
        float(np.mean(sat_n)), float(np.std(sat_n)),
        float(np.mean(val_n < 0.18)),
        float(np.mean(val_n > 0.85)),
        float(np.mean((val_n > 0.80) & (sat_n < 0.18))),
        float(np.mean(sat_n > 0.55)),
    ], dtype=np.float32)

    # 6. Rich 12-Channel Pixel Map on 192x192 -> BOTH 10x10 Spatial Layout Template AND Two-Scale Patch Fisher Descriptors!
    im192 = cv2.resize(im240, (192, 192), interpolation=cv2.INTER_AREA)
    lab192 = cv2.cvtColor(im192, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    hsv192 = cv2.cvtColor(im192, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue_rad = hsv192[:, :, 0] * (2.0 * np.pi / 180.0)
    sat192 = hsv192[:, :, 1] / 255.0
    cos_h = np.cos(hue_rad) * sat192
    sin_h = np.sin(hue_rad) * sat192

    L_ch = lab192[:, :, 0]
    a_ch = lab192[:, :, 1]
    b_ch = lab192[:, :, 2]
    dx192 = cv2.Sobel(L_ch, cv2.CV_32F, 1, 0, ksize=3)
    dy192 = cv2.Sobel(L_ch, cv2.CV_32F, 0, 1, ksize=3)
    inv_rt2 = 0.70710678
    dd1 = np.abs(dx192 + dy192) * inv_rt2
    dd2 = np.abs(dx192 - dy192) * inv_rt2
    dxa = cv2.Sobel(a_ch, cv2.CV_32F, 1, 0, ksize=3)
    dya = cv2.Sobel(a_ch, cv2.CV_32F, 0, 1, ksize=3)
    dxb = cv2.Sobel(b_ch, cv2.CV_32F, 1, 0, ksize=3)
    dyb = cv2.Sobel(b_ch, cv2.CV_32F, 0, 1, ksize=3)
    chrom_edge = 0.5 * (np.hypot(dxa, dya) + np.hypot(dxb, dyb))
    lap192 = np.abs(cv2.Laplacian(L_ch, cv2.CV_32F))

    ch12 = np.stack([
        L_ch, a_ch, b_ch, cos_h, sin_h, sat192,
        np.abs(dx192), np.abs(dy192), dd1, dd2, chrom_edge, lap192
    ], axis=-1)  # (192, 192, 12)

    # 9x9 Spatial Layout Template (9 * 9 * 12 = 972 exact divisibility on 180 center or cv2.resize to 9x9!)
    tmpl_9x9 = ch12.reshape(8, 24, 8, 24, 12).mean(axis=(1, 3)).ravel().astype(np.float32)  # 768 dims
    feat_comp_meta = np.concatenate(
        [st_4x4, sal_4x4, fg_mean, bg_mean, fg_mean - bg_mean, fg_std, bg_std] + q_parts + [meta_stats]
    ).astype(np.float32)  # 173 continuous composition dims

    # Two-Scale Dense Patches: Fine 12x12 (23x23 = 529 centers) + Medium 28x28 (13x13 = 169 centers) = 698 patches x 30 dims
    c23 = np.arange(8, 185, 8, dtype=np.int32)
    yy1, xx1 = np.meshgrid(c23, c23, indexing="ij")
    pts_fine = np.stack([yy1.ravel(), xx1.ravel()], axis=1)

    c13 = np.arange(12, 181, 14, dtype=np.int32)
    yy2, xx2 = np.meshgrid(c13, c13, indexing="ij")
    pts_med = np.stack([yy2.ravel(), xx2.ravel()], axis=1)

    p_fine = _extract_box_patches(ch12, 12, pts_fine)  # (529, 30)
    p_med = _extract_box_patches(ch12, 28, pts_med)    # (169, 30)
    patch_desc = np.concatenate([p_fine, p_med], axis=0).astype(np.float16)  # (698, 30)

    sift_desc = None
    if _W_USE_SIFT:
        im176 = cv2.resize(gray240, (176, 176), interpolation=cv2.INTER_AREA)
        _, desc = _W_SIFT.compute(im176, _W_SIFT_KPS)  # (377, 128)
        desc /= (np.sum(desc, axis=1, keepdims=True) + 1e-7)
        root_sift = np.sqrt(desc)  # L2 norm == 1.0

        # Bind local Lab + Hue-Chroma color context directly to each keypoint!
        im176_bgr = cv2.resize(im240, (176, 176), interpolation=cv2.INTER_AREA)
        lab176 = cv2.cvtColor(im176_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
        hsv176 = cv2.cvtColor(im176_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hr176 = hsv176[:, :, 0] * (2.0 * np.pi / 180.0)
        s176 = hsv176[:, :, 1] / 255.0
        col_ch5 = np.stack([
            lab176[:, :, 0], lab176[:, :, 1], lab176[:, :, 2],
            np.cos(hr176) * s176, np.sin(hr176) * s176
        ], axis=-1)  # (176, 176, 5) -> _extract_box_patches returns 5+5+3+3 = 16 local color dims!

        c_s14 = _extract_box_patches(col_ch5, 14, _W_SIFT_PIX_14)  # (256, 16)
        c_s24 = _extract_box_patches(col_ch5, 24, _W_SIFT_PIX_24)  # (121, 16)
        col_kp = np.concatenate([c_s14, c_s24], axis=0)
        # Center & L2-normalize local color descriptor per patch, weight 0.45 relative to unit-L2 RootSIFT
        col_kp_n = col_kp / (np.linalg.norm(col_kp, axis=1, keepdims=True) + 1e-6)
        sift_desc = np.concatenate([root_sift, 0.45 * col_kp_n], axis=1).astype(np.float16)  # (377, 144)

    return (
        feat_color,
        feat_correlogram,
        feat_hog,
        feat_gist,
        feat_lbp,
        feat_comp_meta,
        tmpl_9x9,
        patch_desc,
        sift_desc,
    )


def extract_raw_visual_features(image_dir: str, n_images: int, use_sift: bool = True, n_workers: int = 4) -> dict:
    paths = [os.path.join(image_dir, f"{i:04d}.png") for i in range(n_images)]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_vision_worker, initargs=(use_sift,)) as ex:
        results = list(ex.map(_extract_single_image, paths, chunksize=40))

    out = {
        "color": np.stack([r[0] for r in results], axis=0),
        "correlogram": np.stack([r[1] for r in results], axis=0),
        "hog": np.stack([r[2] for r in results], axis=0),
        "gist": np.stack([r[3] for r in results], axis=0),
        "lbp": np.stack([r[4] for r in results], axis=0),
        "comp_meta": np.stack([r[5] for r in results], axis=0),
        "spatial_tmpl": np.stack([r[6] for r in results], axis=0),
        "patches": np.stack([r[7] for r in results], axis=0),
    }
    if use_sift:
        out["sift"] = np.stack([r[8] for r in results], axis=0)
    return out


def _fit_single_diag_gmm(Z: np.ndarray, K: int, n_kmeans_iter: int, n_em_iter: int, rng) -> tuple:
    m_pts, d_dim = Z.shape
    centers = np.empty((K, d_dim), dtype=np.float32)
    centers[0] = Z[int(rng.integers(0, m_pts))]
    z_norm2 = np.sum(Z * Z, axis=1)
    min_dist2 = np.maximum(z_norm2 + float(np.sum(centers[0] ** 2)) - 2.0 * (Z @ centers[0]), 0.0)

    for k in range(1, K):
        prob_sum = float(np.sum(min_dist2))
        if prob_sum > 1e-12:
            cid = int(rng.choice(m_pts, p=min_dist2 / prob_sum))
        else:
            cid = int(rng.integers(0, m_pts))
        centers[k] = Z[cid]
        d2_new = np.maximum(z_norm2 + float(np.sum(centers[k] ** 2)) - 2.0 * (Z @ centers[k]), 0.0)
        min_dist2 = np.minimum(min_dist2, d2_new)

    labels = np.zeros(m_pts, dtype=np.int32)
    for _ in range(n_kmeans_iter):
        c_norm2 = np.sum(centers * centers, axis=1)
        dist2 = z_norm2[:, None] + c_norm2[None, :] - 2.0 * (Z @ centers.T)
        labels = np.argmin(dist2, axis=1)
        counts = np.bincount(labels, minlength=K)
        for k in range(K):
            if counts[k] >= 8:
                centers[k] = Z[labels == k].mean(axis=0)
            else:
                far_id = int(np.argmax(dist2[np.arange(m_pts), labels]))
                centers[k] = Z[far_id]
                dist2[far_id, labels[far_id]] = 0.0

    global_var = np.var(Z, axis=0) + 1e-5
    var_floor = 0.02 * global_var
    mu = centers.copy()
    var = np.empty((K, d_dim), dtype=np.float32)
    pi = np.empty(K, dtype=np.float32)
    counts = np.bincount(labels, minlength=K)
    for k in range(K):
        if counts[k] >= 8:
            zk = Z[labels == k]
            var[k] = np.maximum(np.var(zk, axis=0), var_floor)
            pi[k] = float(counts[k]) / float(m_pts)
        else:
            var[k] = global_var
            pi[k] = 1.0 / float(K)
    pi /= np.sum(pi)

    Z2 = Z * Z
    batch = 40000
    for _ in range(n_em_iter):
        inv_var = 1.0 / var
        mu_inv_var = mu * inv_var
        const_term = (
            np.log(np.maximum(pi, 1e-10))
            - 0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)
            - 0.5 * np.sum(mu * mu_inv_var, axis=1)
        ).astype(np.float32)

        nk_acc = np.zeros(K, dtype=np.float64)
        s1_acc = np.zeros((K, d_dim), dtype=np.float64)
        s2_acc = np.zeros((K, d_dim), dtype=np.float64)

        for start in range(0, m_pts, batch):
            zb = Z[start : start + batch]
            z2b = Z2[start : start + batch]
            log_p = const_term[None, :] - 0.5 * (z2b @ inv_var.T) + (zb @ mu_inv_var.T)
            max_lp = np.max(log_p, axis=1, keepdims=True)
            resp = np.exp(log_p - max_lp)
            resp /= np.sum(resp, axis=1, keepdims=True)
            resp64 = resp.astype(np.float64)

            nk_acc += np.sum(resp64, axis=0)
            s1_acc += resp64.T @ zb.astype(np.float64)
            s2_acc += resp64.T @ z2b.astype(np.float64)

        nk_safe = np.maximum(nk_acc, 1e-4)
        pi = np.maximum(nk_acc / float(m_pts), 1.0 / (10.0 * K)).astype(np.float32)
        pi /= np.sum(pi)
        for k in range(K):
            if nk_acc[k] >= 5.0:
                mu_k = s1_acc[k] / nk_safe[k]
                var_k = s2_acc[k] / nk_safe[k] - mu_k * mu_k
                mu[k] = mu_k.astype(np.float32)
                var[k] = np.maximum(var_k.astype(np.float32), var_floor)

    return pi, mu, var


class DualFisherEncoderModel:
    """
    Dual-Granularity Improved Fisher Vector Encoder:
    - Fine Global GMM (n_gmm_global=64, 1st + 2nd order moments) over full image
    - Compact Spatial GMM (n_gmm_spatial=22, 1st + 2nd/1st order moments) over 5 semantic regions
      (Top, Mid, Bot, InnerSubject, OuterBackground) to eliminate sparse-region cluster noise!
    """

    def __init__(
        self,
        pca_dim: int = 22,
        n_gmm_global: int = 64,
        n_gmm_spatial: int = 22,
        spatial_second_order: bool = True,
        whiten_power: float = 0.35,
        n_kmeans_iter: int = 10,
        n_em_iter: int = 14,
        seed: int = 42,
    ):
        self.pca_dim = pca_dim
        self.n_gmm_global = n_gmm_global
        self.n_gmm_spatial = n_gmm_spatial
        self.spatial_second_order = spatial_second_order
        self.whiten_power = whiten_power
        self.n_kmeans_iter = n_kmeans_iter
        self.n_em_iter = n_em_iter
        self.seed = seed

        self.pca_mean = None
        self.pca_proj = None
        self.gmm_glob = None
        self.gmm_sp = None

    def fit(self, patches_3d: np.ndarray, max_samples: int = 240000):
        rng = np.random.default_rng(self.seed)
        n_img, n_p, raw_d = patches_3d.shape
        total_p = n_img * n_p
        flat = patches_3d.reshape(total_p, raw_d)
        if total_p > max_samples:
            idx = rng.choice(total_p, size=max_samples, replace=False)
            idx.sort()
            X = flat[idx].astype(np.float32)
        else:
            X = flat.astype(np.float32)

        self.pca_mean = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
        Xc = X - self.pca_mean
        cov = (Xc.T @ Xc) / float(len(Xc))
        eigvals, eigvecs = scipy.linalg.eigh(cov.astype(np.float64), driver="evd")
        order = np.argsort(eigvals)[::-1][: self.pca_dim]
        vals = np.maximum(eigvals[order], 1e-8)
        vecs = eigvecs[:, order]
        reg = 1e-3 * vals[0]
        scale = (vals + reg) ** (-self.whiten_power)
        self.pca_proj = (vecs * scale[None, :]).astype(np.float32)

        Z = Xc @ self.pca_proj
        self.gmm_glob = _fit_single_diag_gmm(Z, self.n_gmm_global, self.n_kmeans_iter, self.n_em_iter, rng)
        self.gmm_sp = _fit_single_diag_gmm(Z, self.n_gmm_spatial, self.n_kmeans_iter, self.n_em_iter, rng)
        return self

    def transform(self, patches_3d: np.ndarray, coords_yx: np.ndarray) -> np.ndarray:
        n_img, n_p, raw_d = patches_3d.shape
        D = self.pca_dim

        pi_g, mu_g, var_g = self.gmm_glob
        Kg = len(pi_g)
        iv_g = 1.0 / var_g
        istd_g = np.sqrt(iv_g)
        miv_g = mu_g * iv_g
        const_g = (
            np.log(np.maximum(pi_g, 1e-10))
            - 0.5 * np.sum(np.log(2.0 * np.pi * var_g), axis=1)
            - 0.5 * np.sum(mu_g * miv_g, axis=1)
        ).astype(np.float32)
        isp_g = (1.0 / np.sqrt(np.maximum(pi_g, 1e-8)))[:, None]
        is2p_g = (1.0 / np.sqrt(2.0 * np.maximum(pi_g, 1e-8)))[:, None]
        m2v_g = mu_g ** 2 - var_g

        pi_s, mu_s, var_s = self.gmm_sp
        Ks = len(pi_s)
        iv_s = 1.0 / var_s
        istd_s = np.sqrt(iv_s)
        miv_s = mu_s * iv_s
        const_s = (
            np.log(np.maximum(pi_s, 1e-10))
            - 0.5 * np.sum(np.log(2.0 * np.pi * var_s), axis=1)
            - 0.5 * np.sum(mu_s * miv_s, axis=1)
        ).astype(np.float32)
        isp_s = (1.0 / np.sqrt(np.maximum(pi_s, 1e-8)))[:, None]
        is2p_s = (1.0 / np.sqrt(2.0 * np.maximum(pi_s, 1e-8)))[:, None]
        m2v_s = mu_s ** 2 - var_s

        cy, cx = coords_yx[:, 0], coords_yx[:, 1]
        inner = (cy >= 0.20) & (cy <= 0.80) & (cx >= 0.20) & (cx <= 0.80)
        sp_masks = [
            cy < (1.0 / 3.0),
            (cy >= (1.0 / 3.0)) & (cy < (2.0 / 3.0)),
            cy >= (2.0 / 3.0),
            inner,
            ~inner,
        ]
        sp_counts = [max(1, int(np.sum(m))) for m in sp_masks]

        sp_mult = 2 if self.spatial_second_order else 1
        out_dim = 2 * Kg * D + len(sp_masks) * sp_mult * Ks * D
        out = np.empty((n_img, out_dim), dtype=np.float32)

        chunk = 200
        for start in range(0, n_img, chunk):
            end = min(n_img, start + chunk)
            b_sz = end - start
            P_flat = patches_3d[start:end].astype(np.float32).reshape(b_sz * n_p, raw_d)
            Z_flat = (P_flat - self.pca_mean) @ self.pca_proj
            Z2_flat = Z_flat * Z_flat

            lp_g = const_g[None, :] - 0.5 * (Z2_flat @ iv_g.T) + (Z_flat @ miv_g.T)
            rg = np.exp(lp_g - np.max(lp_g, axis=1, keepdims=True))
            rg /= np.sum(rg, axis=1, keepdims=True)

            lp_s = const_s[None, :] - 0.5 * (Z2_flat @ iv_s.T) + (Z_flat @ miv_s.T)
            rs = np.exp(lp_s - np.max(lp_s, axis=1, keepdims=True))
            rs /= np.sum(rs, axis=1, keepdims=True)

            Z_b = Z_flat.reshape(b_sz, n_p, D)
            Z2_b = Z2_flat.reshape(b_sz, n_p, D)
            Rg_b = rg.reshape(b_sz, n_p, Kg)
            Rs_b = rs.reshape(b_sz, n_p, Ks)

            for bi in range(b_sz):
                z = Z_b[bi]
                z2 = Z2_b[bi]

                gam_g = Rg_b[bi]
                gs_g = np.sum(gam_g, axis=0)[:, None]
                g1_g = gam_g.T @ z
                g2_g = gam_g.T @ z2
                u_g = (isp_g / float(n_p)) * ((g1_g - gs_g * mu_g) * istd_g)
                v_g = (is2p_g / float(n_p)) * ((g2_g - 2.0 * mu_g * g1_g + gs_g * m2v_g) * iv_g)
                parts = [_signed_sqrt_l2(np.concatenate([u_g.ravel(), v_g.ravel()]))]

                gam_s = Rs_b[bi]
                for msk, cnt in zip(sp_masks, sp_counts):
                    gm = gam_s[msk]
                    zm = z[msk]
                    gsm = np.sum(gm, axis=0)[:, None]
                    g1m = gm.T @ zm
                    um = (isp_s / float(cnt)) * ((g1m - gsm * mu_s) * istd_s)
                    if self.spatial_second_order:
                        z2m = z2[msk]
                        g2m = gm.T @ z2m
                        vm = (is2p_s / float(cnt)) * ((g2m - 2.0 * mu_s * g1m + gsm * m2v_s) * iv_s)
                        parts.append(0.38 * _signed_sqrt_l2(np.concatenate([um.ravel(), vm.ravel()])))
                    else:
                        parts.append(0.38 * _signed_sqrt_l2(um.ravel()))

                out[start + bi] = np.concatenate(parts)

        return out


# Backwards-compatible alias
FisherEncoderModel = DualFisherEncoderModel


def get_patch_grid_coords() -> np.ndarray:
    c23 = np.arange(8, 185, 8, dtype=np.float32) / 192.0
    yy1, xx1 = np.meshgrid(c23, c23, indexing="ij")
    c13 = np.arange(12, 181, 14, dtype=np.float32) / 192.0
    yy2, xx2 = np.meshgrid(c13, c13, indexing="ij")
    return np.concatenate([
        np.stack([yy1.ravel(), xx1.ravel()], axis=1),
        np.stack([yy2.ravel(), xx2.ravel()], axis=1),
    ], axis=0)


def get_sift_grid_coords() -> np.ndarray:
    coords = []
    for y in range(10, 166, 10):
        for x in range(10, 166, 10):
            coords.append((y / 176.0, x / 176.0))
    for y in range(18, 159, 14):
        for x in range(18, 159, 14):
            coords.append((y / 176.0, x / 176.0))
    return np.asarray(coords, dtype=np.float32)
