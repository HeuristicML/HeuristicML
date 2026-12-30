import cv2
import pywt
import numpy as np
from scipy import linalg
from scipy.special import logsumexp
from numpy.lib.stride_tricks import sliding_window_view
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits


def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.full(256, 58, dtype=np.int32)
    idx = 0
    for val in range(256):
        bits = [(val >> b) & 1 for b in range(8)]
        transitions = sum(bits[b] != bits[(b + 1) & 7] for b in range(8))
        if transitions <= 2:
            lut[val] = idx
            idx += 1
    return lut


_LBP_LUT = _build_uniform_lbp_lut()

_HOG_128_MED = cv2.HOGDescriptor(
    _winSize=(128, 128),
    _blockSize=(32, 32),
    _blockStride=(16, 16),
    _cellSize=(16, 16),
    _nbins=9,
)
_HOG_64_COARSE = cv2.HOGDescriptor(
    _winSize=(64, 64),
    _blockSize=(32, 32),
    _blockStride=(16, 16),
    _cellSize=(16, 16),
    _nbins=9,
)


def _hellinger_l2(vec: np.ndarray) -> np.ndarray:
    v = np.sign(vec) * np.sqrt(np.abs(vec))
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def _l2(vec: np.ndarray) -> np.ndarray:
    return (vec / (np.linalg.norm(vec) + 1e-8)).astype(np.float32)


def _resize_multichannel(arr: np.ndarray, gw: int, gh: int) -> np.ndarray:
    c = arr.shape[2]
    parts = [
        cv2.resize(arr[:, :, i:i + 4], (gw, gh), interpolation=cv2.INTER_AREA)
        for i in range(0, c, 4)
    ]
    parts = [p[:, :, None] if p.ndim == 2 else p for p in parts]
    return np.concatenate(parts, axis=2)


def _compute_ori_map(ch: np.ndarray, sigma: float, n_bins: int = 8) -> np.ndarray:
    nh, nw = ch.shape
    g_sm = cv2.GaussianBlur(ch, (0, 0), sigma) if sigma > 0 else ch
    gx = cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % (2.0 * np.pi)) * (float(n_bins) / (2.0 * np.pi))
    b0 = np.floor(ang).astype(np.int32) % n_bins
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1
    b1 = (b0 + 1) % n_bins
    ori = np.empty((nh, nw, n_bins), dtype=np.float32)
    for b in range(n_bins):
        ori[:, :, b] = mag * ((b0 == b) * w0 + (b1 == b) * w1)
    return ori


def _rootsift_from_cells(cells: np.ndarray, win_sz: int = 4, step_c: int = 1) -> tuple[np.ndarray, int, int]:
    win = sliding_window_view(cells, (win_sz, win_sz), axis=(0, 1))[::step_c, ::step_c]
    sh, sw = win.shape[0], win.shape[1]
    dim = win.shape[2] * win_sz * win_sz
    desc = win.reshape(-1, dim).copy()
    l2 = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = np.minimum(desc / (l2 + 1e-4), 0.2)
    desc /= (np.sum(desc, axis=1, keepdims=True) + 1e-5)
    desc = np.sqrt(desc)
    return desc, sh, sw


def _uniform_lbp_hist(gray_u8: np.ndarray) -> np.ndarray:
    c = gray_u8[1:-1, 1:-1]
    code = (
        ((gray_u8[0:-2, 0:-2] >= c).astype(np.int32) << 0)
        | ((gray_u8[0:-2, 1:-1] >= c).astype(np.int32) << 1)
        | ((gray_u8[0:-2, 2:] >= c).astype(np.int32) << 2)
        | ((gray_u8[1:-1, 2:] >= c).astype(np.int32) << 3)
        | ((gray_u8[2:, 2:] >= c).astype(np.int32) << 4)
        | ((gray_u8[2:, 1:-1] >= c).astype(np.int32) << 5)
        | ((gray_u8[2:, 0:-2] >= c).astype(np.int32) << 6)
        | ((gray_u8[1:-1, 0:-2] >= c).astype(np.int32) << 7)
    )
    mapped = _LBP_LUT[code]
    h, w = mapped.shape
    parts = [np.bincount(mapped.ravel(), minlength=59).astype(np.float32) / (h * w + 1e-8)]
    for y0, y1, x0, x1 in [
        (0, h // 3, 0, w),
        (h // 3, (2 * h) // 3, 0, w),
        ((2 * h) // 3, h, 0, w),
        (h // 4, (3 * h) // 4, w // 4, (3 * w) // 4),
    ]:
        sub = mapped[y0:y1, x0:x1]
        parts.append(np.bincount(sub.ravel(), minlength=59).astype(np.float32) / (sub.size + 1e-8))
    return np.concatenate(parts)


def _wavelet_lab_flip_inv(lab_128: np.ndarray) -> np.ndarray:
    feats = []
    for ch in range(3):
        arr = lab_128[:, :, ch].astype(np.float32) / 255.0
        coeffs = pywt.wavedec2(arr, "sym4", level=3)
        for lvl_c in coeffs[1:]:
            for sub in lvl_c:
                ab = np.abs(sub)
                sh, sw = ab.shape
                mh = sh // 2
                top_h = ab[:mh, :]
                bot_h = ab[mh:, :]
                mid_w = ab[:, sw // 4:(3 * sw) // 4]
                feats.extend([
                    float(np.mean(top_h)), float(np.std(top_h)),
                    float(np.mean(bot_h)), float(np.std(bot_h)),
                    float(np.mean(mid_w)), float(np.std(mid_w)),
                ])
    return np.asarray(feats, dtype=np.float32)


def _flip_inv_color_and_saliency(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    orig_h, orig_w, _ = bgr.shape
    aspect = float(orig_w) / float(max(orig_h, 1))
    log_aspect = np.log(aspect + 1e-6)
    b_ch, g_ch, r_ch = (
        bgr[:, :, 0].astype(np.float32),
        bgr[:, :, 1].astype(np.float32),
        bgr[:, :, 2].astype(np.float32),
    )
    colorfulness = float(
        np.mean(np.abs(r_ch - g_ch) + np.abs(0.5 * (r_ch + g_ch) - b_ch)) / 255.0
    )

    bgr_160 = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr_160, cv2.COLOR_BGR2Lab)
    hsv = cv2.cvtColor(bgr_160, cv2.COLOR_BGR2HSV)
    h, w = 160, 160

    def reg_hist_mom(y0, y1, x0, x1):
        sub_l = lab[y0:y1, x0:x1]
        sub_h = hsv[y0:y1, x0:x1]
        area = float(sub_l.shape[0] * sub_l.shape[1] + 1e-8)
        hh = cv2.calcHist([sub_h], [0, 1, 2], None, [10, 4, 4], [0, 180, 0, 256, 0, 256]).ravel() / area
        hl = cv2.calcHist([sub_l], [0, 1, 2], None, [4, 7, 7], [0, 256, 0, 256, 0, 256]).ravel() / area
        fl = sub_l.reshape(-1, 3).astype(np.float32) / 255.0
        fs = sub_h[:, :, 1:3].reshape(-1, 2).astype(np.float32) / 255.0
        cb = np.hstack([fl, fs])
        mu = cb.mean(axis=0)
        sd = cb.std(axis=0)
        sk = np.cbrt(np.mean((cb - mu) ** 3, axis=0))
        return np.concatenate([hh, hl]), np.concatenate([mu, sd, sk])

    h_full, m_full = reg_hist_mom(0, h, 0, w)
    h_top, m_top = reg_hist_mom(0, h // 3, 0, w)
    h_mid, m_mid = reg_hist_mom(h // 3, (2 * h) // 3, 0, w)
    h_bot, m_bot = reg_hist_mom((2 * h) // 3, h, 0, w)
    h_tl, m_tl = reg_hist_mom(0, h // 2, 0, w // 2)
    h_tr, m_tr = reg_hist_mom(0, h // 2, w // 2, w)
    h_bl, m_bl = reg_hist_mom(h // 2, h, 0, w // 2)
    h_br, m_br = reg_hist_mom(h // 2, h, w // 2, w)
    h_cen, m_cen = reg_hist_mom(h // 4, (3 * h) // 4, w // 4, (3 * w) // 4)
    h_core, m_core = reg_hist_mom((3 * h) // 10, (7 * h) // 10, (3 * w) // 10, (7 * w) // 10)

    hists = [
        h_full, h_top, h_mid, h_bot,
        0.5 * (h_tl + h_tr), 0.5 * (h_bl + h_br),
        h_cen, h_core,
    ]
    moms = [
        m_full, m_top, m_mid, m_bot,
        0.5 * (m_tl + m_tr), 0.5 * (m_bl + m_br),
        m_cen, m_core, m_cen - m_full, np.abs(m_tl - m_tr),
    ]

    lab_blur = cv2.GaussianBlur(lab.astype(np.float32), (7, 7), 1.5)
    sal_ft = np.sum((lab_blur - np.mean(lab_blur, axis=(0, 1), keepdims=True)) ** 2, axis=2)

    gray_64 = cv2.cvtColor(cv2.resize(bgr_160, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    fft = np.fft.fft2(gray_64)
    log_amp = np.log(np.abs(fft) + 1e-5)
    spec_res = log_amp - cv2.boxFilter(log_amp, cv2.CV_32F, (3, 3))
    sal_sr = np.abs(np.fft.ifft2(np.exp(spec_res + 1j * np.angle(fft)))) ** 2
    sal_sr_160 = cv2.resize(cv2.GaussianBlur(sal_sr.astype(np.float32), (5, 5), 1.5), (160, 160))

    sal_comb = (sal_ft / (sal_ft.std() + 1e-6)) + (sal_sr_160 / (sal_sr_160.std() + 1e-6))
    fg_mask = sal_comb >= np.percentile(sal_comb, 70.0)
    bg_mask = ~fg_mask

    if np.any(fg_mask) and np.any(bg_mask):
        ys, xs = np.where(fg_mask)
        fg_geom = np.array([
            abs(float(xs.mean()) / 160.0 - 0.5),
            float(ys.mean()) / 160.0 - 0.5,
            float(xs.std()) / 160.0,
            float(ys.std()) / 160.0,
        ], dtype=np.float32)
        fg_h = cv2.calcHist([hsv], [0, 1, 2], fg_mask.astype(np.uint8), [10, 4, 3], [0, 180, 0, 256, 0, 256]).ravel() / (fg_mask.sum() + 1e-8)
        bg_h = cv2.calcHist([hsv], [0, 1, 2], bg_mask.astype(np.uint8), [10, 4, 3], [0, 180, 0, 256, 0, 256]).ravel() / (bg_mask.sum() + 1e-8)
        fg_l = lab[fg_mask].astype(np.float32).mean(axis=0) / 255.0
        bg_l = lab[bg_mask].astype(np.float32).mean(axis=0) / 255.0
    else:
        fg_geom = np.zeros(4, dtype=np.float32)
        fg_h = bg_h = np.zeros(120, dtype=np.float32)
        fg_l = bg_l = np.zeros(3, dtype=np.float32)

    # Include sharpness bokeh contrast inside sal_meta
    gray_96 = cv2.cvtColor(cv2.resize(bgr_160, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray_96, cv2.CV_32F, ksize=3))
    c_sharp = float(lap[24:72, 24:72].mean())
    b_sharp = float(lap.mean()) + 1e-6

    color_pyr = _hellinger_l2(np.concatenate(hists))
    sal_meta = _l2(np.concatenate([
        np.concatenate(moms),
        _hellinger_l2(np.concatenate([fg_h, bg_h])),
        fg_geom, fg_l, bg_l, fg_l - bg_l,
        np.array([
            aspect, 1.0 / aspect, log_aspect,
            float(orig_w > orig_h), float(orig_h > orig_w),
            colorfulness, float(colorfulness < 0.03),
            c_sharp / b_sharp, c_sharp - b_sharp,
        ], dtype=np.float32),
    ]))
    return color_pyr, sal_meta


def _compute_saliency_fg_crop(bgr: np.ndarray) -> np.ndarray:
    orig_h, orig_w, _ = bgr.shape
    bgr_128 = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab_blur = cv2.GaussianBlur(lab, (7, 7), 1.5)
    sal_ft = np.sum((lab_blur - np.mean(lab_blur, axis=(0, 1), keepdims=True)) ** 2, axis=2)

    gray_64 = cv2.cvtColor(cv2.resize(bgr_128, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    fft = np.fft.fft2(gray_64)
    log_amp = np.log(np.abs(fft) + 1e-5)
    spec_res = log_amp - cv2.boxFilter(log_amp, cv2.CV_32F, (3, 3))
    sal_sr = np.abs(np.fft.ifft2(np.exp(spec_res + 1j * np.angle(fft)))) ** 2
    sal_sr_128 = cv2.resize(cv2.GaussianBlur(sal_sr.astype(np.float32), (5, 5), 1.5), (128, 128))

    sal = (sal_ft / (sal_ft.std() + 1e-6)) + (sal_sr_128 / (sal_sr_128.std() + 1e-6))
    fg_true = sal >= np.percentile(sal, 72.0)
    yt, xt = np.where(fg_true)
    if len(xt) >= 30:
        xt_sorted = np.sort(xt)
        yt_sorted = np.sort(yt)
        k_lo = int(0.08 * (len(xt_sorted) - 1))
        k_hi = (len(xt_sorted) - 1) - k_lo
        x0_f = max(0.0, (float(xt_sorted[k_lo]) / 127.0) - 0.14)
        x1_f = min(1.0, (float(xt_sorted[k_hi]) / 127.0) + 0.14)
        y0_f = max(0.0, (float(yt_sorted[k_lo]) / 127.0) - 0.14)
        y1_f = min(1.0, (float(yt_sorted[k_hi]) / 127.0) + 0.14)
    else:
        x0_f, x1_f = 0.15, 0.85
        y0_f, y1_f = 0.15, 0.85

    if (x1_f - x0_f) < 0.52:
        cx = 0.5 * (x0_f + x1_f)
        x0_f = max(0.0, min(0.48, cx - 0.26))
        x1_f = min(1.0, x0_f + 0.52)
    if (y1_f - y0_f) < 0.52:
        cy = 0.5 * (y0_f + y1_f)
        y0_f = max(0.0, min(0.48, cy - 0.26))
        y1_f = min(1.0, y0_f + 0.52)

    px0 = int(round(x0_f * orig_w))
    px1 = max(px0 + 32, int(round(x1_f * orig_w)))
    py0 = int(round(y0_f * orig_h))
    py1 = max(py0 + 32, int(round(y1_f * orig_h)))
    return bgr[py0:min(orig_h, py1), px0:min(orig_w, px1)]


def _extract_joint_patches_only(bgr_crop: np.ndarray, max_side: int = 200):
    h, w, _ = bgr_crop.shape
    scale = float(max_side) / max(h, w)
    nh = max(48, int(round(h * scale)))
    nw = max(48, int(round(w * scale)))
    bgr_s = cv2.resize(bgr_crop, (nw, nh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray_flip = gray[:, ::-1].copy()

    lab = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2Lab).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2HSV).astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    b_f, g_f, r_f = bgr_s[:, :, 0].astype(np.float32) / 255.0, bgr_s[:, :, 1].astype(np.float32) / 255.0, bgr_s[:, :, 2].astype(np.float32) / 255.0
    opp1 = (r_f - g_f) * 0.5 + 0.5
    opp2 = (0.5 * (r_f + g_f) - b_f) * 0.5 + 0.5
    hue_rad = hsv[:, :, 0] * (2.0 * np.pi)
    sat = hsv[:, :, 1]
    gx0 = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    pix_feat = np.dstack([lab, sat * np.cos(hue_rad), sat * np.sin(hue_rad), sat, opp1, opp2, np.sqrt(gx0 * gx0 + gy0 * gy0)]).astype(np.float32)
    pix_sq = pix_feat * pix_feat

    js_list, jc_list, jxy_list = [], [], []
    for sigma, cell_px, step_c in [(1.0, 8, 1), (1.8, 13, 1)]:
        gh, gw = max(5, nh // cell_px), max(5, nw // cell_px)
        d_orig, sh, sw = _rootsift_from_cells(_resize_multichannel(_compute_ori_map(gray, sigma, 8), gw, gh), 4, step_c)
        d_flip, _, _ = _rootsift_from_cells(_resize_multichannel(_compute_ori_map(gray_flip, sigma, 8), gw, gh), 4, step_c)

        ys = (np.arange(0, gh - 3, step_c, dtype=np.float32)[:sh] + 2.0) / gh - 0.5
        xs = (np.arange(0, gw - 3, step_c, dtype=np.float32)[:sw] + 2.0) / gw - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sym_xy = np.stack([np.abs(xx.ravel()) * 2.0 - 0.5, yy.ravel()], axis=1)

        cm1 = _resize_multichannel(pix_feat, gw, gh)
        cm2 = _resize_multichannel(pix_sq, gw, gh)
        csd = np.sqrt(np.maximum(0.0, cm2 - cm1 * cm1))
        c_win_m = sliding_window_view(cm1, (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_win_s = sliding_window_view(csd, (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_co = np.hstack([c_win_m.reshape(sh, sw, 9, 2, 2, 2, 2).mean(axis=(4, 6)).reshape(-1, 36), c_win_s.mean(axis=(3, 4)).reshape(-1, 9)]).astype(np.float32)

        c_win_mf = sliding_window_view(cm1[:, ::-1], (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_win_sf = sliding_window_view(csd[:, ::-1], (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_co_flip = np.hstack([c_win_mf.reshape(sh, sw, 9, 2, 2, 2, 2).mean(axis=(4, 6)).reshape(-1, 36), c_win_sf.mean(axis=(3, 4)).reshape(-1, 9)]).astype(np.float32)

        js_list.extend([d_orig, d_flip])
        jc_list.extend([c_co, c_co_flip])
        jxy_list.extend([sym_xy, sym_xy])

    return np.vstack(js_list), np.vstack(jc_list), np.vstack(jxy_list)


def extract_all_local_patches(bgr: np.ndarray):
    h, w, _ = bgr.shape
    scale = 256.0 / max(h, w)
    nh = max(56, int(round(h * scale)))
    nw = max(56, int(round(w * scale)))
    bgr_s = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray_flip = gray[:, ::-1].copy()

    lab = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2Lab).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2HSV).astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    b_f = bgr_s[:, :, 0].astype(np.float32) / 255.0
    g_f = bgr_s[:, :, 1].astype(np.float32) / 255.0
    r_f = bgr_s[:, :, 2].astype(np.float32) / 255.0
    opp1 = (r_f - g_f) * 0.5 + 0.5
    opp2 = (0.5 * (r_f + g_f) - b_f) * 0.5 + 0.5

    hue_rad = hsv[:, :, 0] * (2.0 * np.pi)
    sat = hsv[:, :, 1]
    gx0 = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_m = np.sqrt(gx0 * gx0 + gy0 * gy0)

    pix_feat = np.dstack([lab, sat * np.cos(hue_rad), sat * np.sin(hue_rad), sat, opp1, opp2, edge_m]).astype(np.float32)
    pix_sq = pix_feat * pix_feat

    sift_list, sift_xy_list = [], []
    js_list, jc_list, jxy_list = [], [], []

    for sigma, cell_px, step_c in [(0.8, 6, 2), (1.25, 9, 1), (2.0, 15, 1)]:
        gh = max(5, nh // cell_px)
        gw = max(5, nw // cell_px)

        ori = _compute_ori_map(gray, sigma, 8)
        d_orig, sh, sw = _rootsift_from_cells(_resize_multichannel(ori, gw, gh), 4, step_c)

        ori_f = _compute_ori_map(gray_flip, sigma, 8)
        d_flip, _, _ = _rootsift_from_cells(_resize_multichannel(ori_f, gw, gh), 4, step_c)

        ys = (np.arange(0, gh - 3, step_c, dtype=np.float32)[:sh] + 2.0) / gh - 0.5
        xs = (np.arange(0, gw - 3, step_c, dtype=np.float32)[:sw] + 2.0) / gw - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sym_xy = np.stack([np.abs(xx.ravel()) * 2.0 - 0.5, yy.ravel()], axis=1)

        sift_list.extend([d_orig, d_flip])
        sift_xy_list.extend([sym_xy, sym_xy])

        cm1 = _resize_multichannel(pix_feat, gw, gh)
        cm2 = _resize_multichannel(pix_sq, gw, gh)
        csd = np.sqrt(np.maximum(0.0, cm2 - cm1 * cm1))
        c_win_m = sliding_window_view(cm1, (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_win_s = sliding_window_view(csd, (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_co = np.hstack([c_win_m.reshape(sh, sw, 9, 2, 2, 2, 2).mean(axis=(4, 6)).reshape(-1, 36), c_win_s.mean(axis=(3, 4)).reshape(-1, 9)]).astype(np.float32)

        c_win_mf = sliding_window_view(cm1[:, ::-1], (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_win_sf = sliding_window_view(csd[:, ::-1], (4, 4), axis=(0, 1))[::step_c, ::step_c]
        c_co_flip = np.hstack([c_win_mf.reshape(sh, sw, 9, 2, 2, 2, 2).mean(axis=(4, 6)).reshape(-1, 36), c_win_sf.mean(axis=(3, 4)).reshape(-1, 9)]).astype(np.float32)

        js_list.extend([d_orig, d_flip])
        jc_list.extend([c_co, c_co_flip])
        jxy_list.extend([sym_xy, sym_xy])

    csift_list, csift_xy_list = [], []
    ch_l, ch_a, ch_b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    ch_lf, ch_af, ch_bf = ch_l[:, ::-1].copy(), ch_a[:, ::-1].copy(), ch_b[:, ::-1].copy()
    for sigma, cell_px, step_c in [(1.0, 8, 2), (1.8, 13, 1)]:
        gh, gw = max(5, nh // cell_px), max(5, nw // cell_px)
        ori_c = np.concatenate([
            _compute_ori_map(ch_l, sigma, 4),
            1.8 * _compute_ori_map(ch_a, sigma, 4),
            1.8 * _compute_ori_map(ch_b, sigma, 4),
        ], axis=2)
        dc_orig, sh, sw = _rootsift_from_cells(_resize_multichannel(ori_c, gw, gh), 3, step_c)

        ori_cf = np.concatenate([
            _compute_ori_map(ch_lf, sigma, 4),
            1.8 * _compute_ori_map(ch_af, sigma, 4),
            1.8 * _compute_ori_map(ch_bf, sigma, 4),
        ], axis=2)
        dc_flip, _, _ = _rootsift_from_cells(_resize_multichannel(ori_cf, gw, gh), 3, step_c)

        ys = (np.arange(0, gh - 2, step_c, dtype=np.float32)[:sh] + 1.5) / gh - 0.5
        xs = (np.arange(0, gw - 2, step_c, dtype=np.float32)[:sw] + 1.5) / gw - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sym_xy = np.stack([np.abs(xx.ravel()) * 2.0 - 0.5, yy.ravel()], axis=1)
        csift_list.extend([dc_orig, dc_flip])
        csift_xy_list.extend([sym_xy, sym_xy])

    c_list, c_xy_list = [], []
    for gh, gw in [(24, 24), (13, 13)]:
        m1 = _resize_multichannel(pix_feat, gw, gh)
        m2 = _resize_multichannel(pix_sq, gw, gh)
        sd = np.sqrt(np.maximum(0.0, m2 - m1 * m1))
        win_c = sliding_window_view(np.concatenate([m1, sd], axis=2), (2, 2), axis=(0, 1))
        c_orig = win_c.reshape(-1, 72).copy()
        c_flip = win_c[:, :, :, :, ::-1].reshape(-1, 72).copy()
        ys = (np.arange(gh - 1, dtype=np.float32) + 1.0) / gh - 0.5
        xs = (np.arange(gw - 1, dtype=np.float32) + 1.0) / gw - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        sym_xy_c = np.stack([np.abs(xx.ravel()) * 2.0 - 0.5, yy.ravel()], axis=1)
        c_list.extend([c_orig, c_flip])
        c_xy_list.extend([sym_xy_c, sym_xy_c])

    return (
        np.vstack(sift_list),
        np.vstack(sift_xy_list),
        np.vstack(c_list),
        np.vstack(c_xy_list),
        np.vstack(js_list),
        np.vstack(jc_list),
        np.vstack(jxy_list),
        np.vstack(csift_list),
        np.vstack(csift_xy_list),
    )


class PCADiagGMMFisherBook:
    """Closed-form PCA whitening (eigh) + Diagonal-GMM (exact EM without gradient updates) + Improved Fisher Vector."""

    def __init__(self, pca_dim: int, n_components: int, n_em_iters: int = 18, seed: int = 42):
        self.pca_dim = pca_dim
        self.n_components = n_components
        self.n_em_iters = n_em_iters
        self.seed = seed

    def _fit_pca(self, desc: np.ndarray, d_keep: int) -> tuple[np.ndarray, np.ndarray]:
        mu = desc.mean(axis=0, keepdims=True).astype(np.float64)
        xc = desc.astype(np.float64) - mu
        cov = (xc.T @ xc) / xc.shape[0]
        evals, evecs = linalg.eigh(cov)
        dk = min(d_keep, desc.shape[1])
        evals = np.maximum(evals[::-1][:dk], 1e-5)
        evecs = evecs[:, ::-1][:, :dk]
        proj = (evecs / np.sqrt(evals)[None, :]).astype(np.float32)
        return mu.astype(np.float32), proj

    def fit(self, desc: np.ndarray, xy: np.ndarray, desc2: np.ndarray | None = None, pca_dim2: int = 24):
        rng = np.random.default_rng(self.seed)
        n = desc.shape[0]
        max_pts = 200000
        if n > max_pts:
            idx = rng.choice(n, size=max_pts, replace=False)
            desc = desc[idx]
            xy = xy[idx]
            if desc2 is not None:
                desc2 = desc2[idx]

        self.is_joint_ = (desc2 is not None)
        self.mean1_, self.proj1_ = self._fit_pca(desc, self.pca_dim)
        x1 = (desc - self.mean1_) @ self.proj1_
        if self.is_joint_:
            self.mean2_, self.proj2_ = self._fit_pca(desc2, pca_dim2)
            x2 = (desc2 - self.mean2_) @ self.proj2_
            z = np.hstack([0.75 * x1, 0.75 * x2, 1.15 * xy.astype(np.float32)])
        else:
            z = np.hstack([x1, 1.15 * xy.astype(np.float32)])

        self._fit_gmm_on_z(z, rng)
        return self

    def _project_z(self, desc: np.ndarray, xy: np.ndarray, desc2: np.ndarray | None = None) -> np.ndarray:
        x1 = (desc - self.mean1_) @ self.proj1_
        if self.is_joint_:
            x2 = (desc2 - self.mean2_) @ self.proj2_
            return np.hstack([0.75 * x1, 0.75 * x2, 1.15 * xy.astype(np.float32)])
        return np.hstack([x1, 1.15 * xy.astype(np.float32)])

    def _fit_gmm_on_z(self, z: np.ndarray, rng):
        n_sub, d_tot = z.shape
        k = self.n_components
        centers = np.empty((k, d_tot), dtype=np.float32)
        centers[0] = z[rng.integers(0, n_sub)]
        z_norm2 = np.sum(z * z, axis=1)
        min_d2 = np.maximum(0.0, z_norm2 - 2.0 * (z @ centers[0]) + np.sum(centers[0] ** 2))
        for c_i in range(1, k):
            probs = min_d2 / (np.sum(min_d2) + 1e-12)
            centers[c_i] = z[rng.choice(n_sub, p=probs)]
            d2_new = np.maximum(0.0, z_norm2 - 2.0 * (z @ centers[c_i]) + np.sum(centers[c_i] ** 2))
            min_d2 = np.minimum(min_d2, d2_new)

        for _ in range(8):
            c_norm2 = np.sum(centers * centers, axis=1)
            labels = np.argmin(z_norm2[:, None] - 2.0 * (z @ centers.T) + c_norm2[None, :], axis=1)
            for c_i in range(k):
                mask = (labels == c_i)
                if np.any(mask):
                    centers[c_i] = z[mask].mean(axis=0)

        weights = np.full(k, 1.0 / k, dtype=np.float32)
        vars_diag = np.empty((k, d_tot), dtype=np.float32)
        global_var = np.maximum(np.var(z, axis=0), 1e-2).astype(np.float32)
        for c_i in range(k):
            mask = (labels == c_i)
            if np.sum(mask) > 10:
                weights[c_i] = np.mean(mask)
                vars_diag[c_i] = np.maximum(np.var(z[mask], axis=0), 0.02)
            else:
                vars_diag[c_i] = global_var
        weights /= weights.sum()

        z_sq = z * z
        batch_sz = 30000
        for _ in range(self.n_em_iters):
            inv_var = 1.0 / np.maximum(vars_diag, 1e-3)
            mu_inv = centers * inv_var
            const_k = (
                np.log(np.maximum(weights, 1e-6))
                - 0.5 * np.sum(np.log(2.0 * np.pi * np.maximum(vars_diag, 1e-3)), axis=1)
                - 0.5 * np.sum(centers * mu_inv, axis=1)
            )
            nk_acc = np.zeros(k, dtype=np.float64)
            s1_acc = np.zeros((k, d_tot), dtype=np.float64)
            s2_acc = np.zeros((k, d_tot), dtype=np.float64)

            for s0 in range(0, n_sub, batch_sz):
                zb = z[s0:s0 + batch_sz]
                zb2 = z_sq[s0:s0 + batch_sz]
                log_p = const_k[None, :] - 0.5 * (zb2 @ inv_var.T) + (zb @ mu_inv.T)
                gamma = np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True))
                nk_acc += gamma.sum(axis=0)
                s1_acc += gamma.T @ zb
                s2_acc += gamma.T @ zb2

            weights = np.maximum(nk_acc / n_sub, 1e-5).astype(np.float32)
            weights /= weights.sum()
            denom = np.maximum(nk_acc[:, None], 1e-4)
            new_mu = (s1_acc / denom).astype(np.float32)
            vars_diag = np.maximum((s2_acc / denom) - (new_mu.astype(np.float64) ** 2), 0.015).astype(np.float32)
            centers = new_mu

        self.weights_ = weights
        self.means_ = centers
        self.vars_ = vars_diag
        self.stds_ = np.sqrt(vars_diag)
        self.inv_var_ = 1.0 / vars_diag
        self.mu_inv_ = centers * self.inv_var_
        self.const_k_ = (
            np.log(np.maximum(weights, 1e-6))
            - 0.5 * np.sum(np.log(2.0 * np.pi * vars_diag), axis=1)
            - 0.5 * np.sum(centers * self.mu_inv_, axis=1)
        )

    def encode_ifv(self, desc: np.ndarray, xy: np.ndarray, desc2: np.ndarray | None = None) -> np.ndarray:
        z = self._project_z(desc, xy, desc2)
        z2 = z * z
        t_len = max(z.shape[0], 1)

        log_p = self.const_k_[None, :] - 0.5 * (z2 @ self.inv_var_.T) + (z @ self.mu_inv_.T)
        gamma = np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True)).astype(np.float32)

        q0 = gamma.sum(axis=0)
        q1 = gamma.T @ z
        q2 = gamma.T @ z2

        inv_sqrt_w = 1.0 / (t_len * np.sqrt(self.weights_ + 1e-8))
        g_pi = inv_sqrt_w * (q0 - t_len * self.weights_)
        g_mu = (inv_sqrt_w[:, None]) * ((q1 - q0[:, None] * self.means_) / self.stds_)
        var_term = (q2 - 2.0 * self.means_ * q1 + (q0[:, None]) * (self.means_ ** 2)) / self.vars_ - q0[:, None]
        g_sig = (inv_sqrt_w[:, None] / np.sqrt(2.0)) * var_term

        k_sp = self.n_components // 2
        sp_parts = [g_pi, g_mu.ravel(), g_sig.ravel()]
        sym_x, y_c = xy[:, 0], xy[:, 1]
        masks = [
            (y_c < -0.16),
            (y_c >= -0.16) & (y_c < 0.17),
            (y_c >= 0.17),
            (sym_x < 0.05) & (np.abs(y_c) < 0.28),
        ]
        for mask in masks:
            if np.any(mask):
                gm = gamma[mask, :k_sp]
                zm = z[mask]
                tm = max(zm.shape[0], 1)
                q0_m = gm.sum(axis=0)
                q1_m = gm.T @ zm
                scale_m = 1.0 / (tm * np.sqrt(self.weights_[:k_sp] + 1e-8))
                g_mu_m = (scale_m[:, None]) * ((q1_m - q0_m[:, None] * self.means_[:k_sp]) / self.stds_[:k_sp])
                sp_parts.append(0.45 * g_mu_m.ravel())
            else:
                sp_parts.append(np.zeros(k_sp * z.shape[1], dtype=np.float32))

        return _hellinger_l2(np.concatenate(sp_parts))


_W_SIFT_B = None
_W_COL_B = None
_W_JOINT_B = None
_W_CSIFT_B = None


def _init_worker(sb, cb, jb, csb):
    global _W_SIFT_B, _W_COL_B, _W_JOINT_B, _W_CSIFT_B
    threadpool_limits(limits=1)
    cv2.setNumThreads(1)
    _W_SIFT_B = sb
    _W_COL_B = cb
    _W_JOINT_B = jb
    _W_CSIFT_B = csb


def _sample_worker(path: str):
    threadpool_limits(limits=1)
    cv2.setNumThreads(1)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    sd, sxy, cd, cxy, js, jc, jxy, csd, csxy = extract_all_local_patches(bgr)
    return sd[::4], sxy[::4], cd[::3], cxy[::3], js[::4], jc[::4], jxy[::4], csd[::3], csxy[::3]


def _encode_worker(path: str):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    orig_h, orig_w, _ = bgr.shape

    sd, sxy, cd, cxy, js, jc, jxy, csd, csxy = extract_all_local_patches(bgr)
    f_sift_ifv = _W_SIFT_B.encode_ifv(sd, sxy)
    f_col_ifv = _W_COL_B.encode_ifv(cd, cxy)
    f_joint_ifv = _W_JOINT_B.encode_ifv(js, jxy, jc)
    f_csift_ifv = _W_CSIFT_B.encode_ifv(csd, csxy)

    fg_crop = _compute_saliency_fg_crop(bgr)
    fjs, fjc, fjxy = _extract_joint_patches_only(fg_crop, max_side=200)
    f_fg_zoom_ifv = _W_JOINT_B.encode_ifv(fjs, fjxy, fjc)

    bgr_128 = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    gray_128 = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2GRAY)
    gray_128_f = gray_128[:, ::-1]
    gray_64 = cv2.resize(gray_128, (64, 64), interpolation=cv2.INTER_AREA)
    gray_64_f = gray_64[:, ::-1]

    min_s = min(orig_h, orig_w)
    cy0, cx0 = (orig_h - min_s) // 2, (orig_w - min_s) // 2
    gray_crop = cv2.cvtColor(
        cv2.resize(bgr[cy0:cy0 + min_s, cx0:cx0 + min_s], (128, 128), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    gray_crop_f = gray_crop[:, ::-1]

    h_med = 0.5 * (_hellinger_l2(_HOG_128_MED.compute(gray_128).ravel()) + _hellinger_l2(_HOG_128_MED.compute(gray_128_f).ravel()))
    h_crs = 0.5 * (_hellinger_l2(_HOG_64_COARSE.compute(gray_64).ravel()) + _hellinger_l2(_HOG_64_COARSE.compute(gray_64_f).ravel()))
    h_crp = 0.5 * (_hellinger_l2(_HOG_128_MED.compute(gray_crop).ravel()) + _hellinger_l2(_HOG_128_MED.compute(gray_crop_f).ravel()))
    f_hog_pyr = _l2(np.concatenate([h_med, h_crs, h_crp]))

    f_col_pyr, f_sal_meta = _flip_inv_color_and_saliency(bgr)

    lbp_128 = 0.5 * (_uniform_lbp_hist(gray_128) + _uniform_lbp_hist(gray_128_f))
    lbp_64 = 0.5 * (_uniform_lbp_hist(gray_64) + _uniform_lbp_hist(gray_64_f))
    lab_128 = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2Lab)
    wav_vec = _wavelet_lab_flip_inv(lab_128)
    f_tex = _l2(np.concatenate([_hellinger_l2(np.concatenate([lbp_128, lbp_64])), _hellinger_l2(wav_vec)]))

    return (
        f_joint_ifv,
        f_fg_zoom_ifv,
        f_csift_ifv,
        f_col_ifv,
        f_sift_ifv,
        f_hog_pyr,
        f_col_pyr,
        f_sal_meta,
        f_tex,
    )


def fit_and_compute_visual_grams(
    train_paths: list[str],
    test_paths: list[str],
    n_sample_imgs: int = 900,
    joint_k: int = 160,
    csift_k: int = 128,
    col_k: int = 128,
    sift_k: int = 128,
    n_workers: int = 4,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_pick = min(n_sample_imgs, len(train_paths))
    pick_idx = np.sort(rng.choice(len(train_paths), size=n_pick, replace=False))
    sub_paths = [train_paths[i] for i in pick_idx]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sampled = list(ex.map(_sample_worker, sub_paths, chunksize=32))

    sd = np.vstack([x[0] for x in sampled])
    sxy = np.vstack([x[1] for x in sampled])
    cd = np.vstack([x[2] for x in sampled])
    cxy = np.vstack([x[3] for x in sampled])
    js = np.vstack([x[4] for x in sampled])
    jc = np.vstack([x[5] for x in sampled])
    jxy = np.vstack([x[6] for x in sampled])
    csd = np.vstack([x[7] for x in sampled])
    csxy = np.vstack([x[8] for x in sampled])
    del sampled

    sift_book = PCADiagGMMFisherBook(pca_dim=50, n_components=sift_k, n_em_iters=18, seed=seed).fit(sd, sxy)
    del sd, sxy
    col_book = PCADiagGMMFisherBook(pca_dim=34, n_components=col_k, n_em_iters=18, seed=seed + 1).fit(cd, cxy)
    del cd, cxy
    joint_book = PCADiagGMMFisherBook(pca_dim=30, n_components=joint_k, n_em_iters=18, seed=seed + 2).fit(
        js, jxy, desc2=jc, pca_dim2=24
    )
    del js, jc, jxy
    csift_book = PCADiagGMMFisherBook(pca_dim=44, n_components=csift_k, n_em_iters=18, seed=seed + 3).fit(csd, csxy)
    del csd, csxy

    names = [
        "joint_ifv",
        "fg_zoom_ifv",
        "csift_ifv",
        "col_ifv",
        "sift_ifv",
        "hog_pyr",
        "col_pyr",
        "sal_meta",
        "tex",
    ]
    n_tr = len(train_paths)
    n_te = len(test_paths)

    tr_streams = {}
    te_streams = {}

    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_worker, initargs=(sift_book, col_book, joint_book, csift_book)
    ) as ex:
        for i, res in enumerate(ex.map(_encode_worker, train_paths, chunksize=24)):
            if i == 0:
                for idx, name in enumerate(names):
                    tr_streams[name] = np.empty((n_tr, len(res[idx])), dtype=np.float32)
            for idx, name in enumerate(names):
                tr_streams[name][i] = res[idx]

        for i, res in enumerate(ex.map(_encode_worker, test_paths, chunksize=24)):
            if i == 0:
                for idx, name in enumerate(names):
                    te_streams[name] = np.empty((n_te, len(res[idx])), dtype=np.float32)
            for idx, name in enumerate(names):
                te_streams[name][i] = res[idx]

    kc_tr_d = {}
    kc_te_d = {}
    off_mask = ~np.eye(n_tr, dtype=bool)
    for k in names:
        x_tr = tr_streams.pop(k)
        x_te = te_streams.pop(k)
        mu = x_tr.mean(axis=0, keepdims=True)
        x_tr -= mu
        x_te -= mu
        x_tr /= (np.linalg.norm(x_tr, axis=1, keepdims=True) + 1e-8)
        x_te /= (np.linalg.norm(x_te, axis=1, keepdims=True) + 1e-8)
        ktr = (x_tr @ x_tr.T).astype(np.float32)
        kte = (x_te @ x_tr.T).astype(np.float32)
        del x_tr, x_te

        cm = ktr.mean(axis=0, keepdims=True)
        rm = ktr.mean(axis=1, keepdims=True)
        gm = np.float32(ktr.mean())
        ktr_c = ktr - cm - rm + gm
        kte_c = kte - cm - kte.mean(axis=1, keepdims=True) + gm
        rms = float(np.sqrt(np.mean(ktr_c[off_mask] ** 2))) + 1e-8
        scale = np.float32(rms * np.sqrt(n_tr))
        kc_tr_d[k] = ktr_c / scale
        kc_te_d[k] = kte_c / scale

    return kc_tr_d, kc_te_d
