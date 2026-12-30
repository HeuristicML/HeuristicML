import numpy as np
import cv2
from numba import njit
from utils import THRESHOLDS, H, W, T_OUT
from flow import compute_flow_bundle_v2, compute_rk2_back_maps, remap_rep

# Rich physical feature vector per threshold k (0..5) -> 66 features!
FEATURE_NAMES = [
    "lead",           # 0
    "i_m", "i_s", "i_c", "i_sh", "i_fb",  # 1..5
    "i_b1", "i_b2", "i_b4", "i_b8", "i_b16",  # 6..10
    "i_sharp",        # 11: i_b2 - i_b16
    "i_std4", "i_std12",  # 12..13
    "bk_0", "bk_1", "bk_2", "bk_4", "bk_8", "bk_16",  # 14..19
    "bk_s0", "bk_s2", "bk_s6",  # 20..22
    "bk_c0", "bk_c2", "bk_c6",  # 23..25
    "bk_sh2", "bk_fb2",         # 26..27
    "bk_ahead", "bk_behind", "bk_cross_mean", "bk_cross_max",  # 28..31
    "bk_dyn1", "bk_dyn2",       # 32..33
    "bkm_1", "bkm_4", "bkm_12", # 34..36
    "bkp_1", "bkp_4", "bkp_12", # 37..39
    "d_in_k", "d_out_k",        # 40..41
    "cc_area_k", "cc_peak_k",   # 42..43
    "max3", "max7", "max15", "max25", "min3",  # 44..48
    "di_1", "di_2", "di_4", "di_6", "dacc", "dmax7_2",  # 49..54
    "err_1", "err_4", "persist_k", "i_sprog",  # 55..58
    "spd", "conf", "fstd", "fdis_cs", "fdis_sh", "fdis_fb", "acc_along",  # 59..65
    "div_2", "div_8", "vort_4", "jac_det",  # 66..69
    "oob", "dist_bdr",          # 70..71
    "dom_frac_k", "dom_trd6_k", "dom_trd12_k",  # 72..74
    "dom_frac_16", "dom_frac_133", "dom_spd",   # 75..77
]
N_FEATS = len(FEATURE_NAMES)  # 78

_LOG_SIGMAS = np.log(np.array([0.3, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32))


def fast_blur(arr, sigma):
    if sigma <= 0.0:
        return arr
    if sigma <= 2.5:
        return cv2.GaussianBlur(arr, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    if sigma <= 6.0:
        sm = cv2.resize(arr, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), sigma * 0.5, borderType=cv2.BORDER_REPLICATE)
        return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
    sm = cv2.resize(arr, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), sigma * 0.25, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)


def fast_dilate(arr, r):
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 1))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * r + 1))
    return cv2.dilate(cv2.dilate(arr, k1), k2)


def fast_erode(arr, r):
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 1))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * r + 1))
    return cv2.erode(cv2.erode(arr, k1), k2)


def _compute_oob(mx, my):
    ox = np.maximum(np.maximum(-mx, mx - (W - 1.0)), 0.0)
    oy = np.maximum(np.maximum(-my, my - (H - 1.0)), 0.0)
    return np.sqrt(ox * ox + oy * oy).astype(np.float32)


def _compute_dist_bdr(mx, my):
    dx = np.minimum(mx, (W - 1.0) - mx)
    dy = np.minimum(my, (H - 1.0) - my)
    return np.clip(np.minimum(dx, dy), -60.0, 120.0).astype(np.float32)


@njit(cache=True)
def _sample_pts_nb(arr, cxs, cys):
    h, w = arr.shape
    n = cxs.shape[0]
    out = np.empty(n, dtype=np.float32)
    hmax = h - 1.0001
    wmax = w - 1.0001
    for i in range(n):
        x = cxs[i]
        y = cys[i]
        if x < 0.0:
            x = 0.0
        elif x > wmax:
            x = wmax
        if y < 0.0:
            y = 0.0
        elif y > hmax:
            y = hmax
        x0 = int(x)
        y0 = int(y)
        dx = x - x0
        dy = y - y0
        v00 = arr[y0, x0]
        v01 = arr[y0, x0 + 1]
        v10 = arr[y0 + 1, x0]
        v11 = arr[y0 + 1, x0 + 1]
        out[i] = (v00 * (1.0 - dx) + v01 * dx) * (1.0 - dy) + (v10 * (1.0 - dx) + v11 * dx) * dy
    return out


@njit(cache=True)
def _interp_scales_nb(b0, b1, b2, b4, b8, b16, target_sig):
    ls = np.array([-1.2039728, 0.0, 0.6931472, 1.3862944, 2.0794415, 2.7725887], dtype=np.float32)
    n = b0.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = target_sig[i]
        if s < 0.3:
            s = 0.3
        elif s > 16.0:
            s = 16.0
        lg = np.log(s)
        if lg <= ls[1]:
            a = (lg - ls[0]) / (ls[1] - ls[0])
            out[i] = b0[i] * (1.0 - a) + b1[i] * a
        elif lg <= ls[2]:
            a = (lg - ls[1]) / (ls[2] - ls[1])
            out[i] = b1[i] * (1.0 - a) + b2[i] * a
        elif lg <= ls[3]:
            a = (lg - ls[2]) / (ls[3] - ls[2])
            out[i] = b2[i] * (1.0 - a) + b4[i] * a
        elif lg <= ls[4]:
            a = (lg - ls[3]) / (ls[4] - ls[3])
            out[i] = b4[i] * (1.0 - a) + b8[i] * a
        else:
            a = (lg - ls[4]) / (ls[5] - ls[4])
            out[i] = b8[i] * (1.0 - a) + b16[i] * a
    return out


def _cc_features(mask_u8, i12_f32):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        z = np.zeros((H, W), dtype=np.float32)
        return z, z
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    log_areas = np.log1p(areas)
    log_areas[0] = 0.0
    # Max intensity per connected component via numpy maximum.at (exact, instant!)
    peaks = np.zeros(num, dtype=np.float32)
    nz = labels > 0
    if nz.any():
        np.maximum.at(peaks, labels[nz], i12_f32[nz])
    peaks[0] = 0.0
    return log_areas[labels], peaks[labels]


def _bandpass_ar_corr(curr, past, lag):
    """Per-event lag-1 equivalent autocorrelation of a bandpass level, safely clamped."""
    num = float((curr * past).mean())
    den = float(np.sqrt((curr * curr).mean() * (past * past).mean())) + 1e-4
    r = float(np.clip(num / den, 0.05, 0.999))
    return float(np.clip(r ** (1.0 / lag), 0.25, 0.995))


def prepare_window(x, flow_bundle=None):
    if flow_bundle is None:
        flow_bundle = compute_flow_bundle_v2(x)

    u_m = flow_bundle["u_mid"].astype(np.float32)
    v_m = flow_bundle["v_mid"].astype(np.float32)
    u_s = flow_bundle["u_strat"].astype(np.float32)
    v_s = flow_bundle["v_strat"].astype(np.float32)
    u_c = flow_bundle["u_core"].astype(np.float32)
    v_c = flow_bundle["v_core"].astype(np.float32)
    u_sh = flow_bundle["u_short"].astype(np.float32)
    v_sh = flow_bundle["v_short"].astype(np.float32)
    u_fb = flow_bundle["u_fb"].astype(np.float32)
    v_fb = flow_bundle["v_fb"].astype(np.float32)
    conf = flow_bundle["conf"].astype(np.float32)
    ustd = flow_bundle["ustd"].astype(np.float32)
    vstd = flow_bundle["vstd"].astype(np.float32)

    mxs_m, mys_m = compute_rk2_back_maps(u_m, v_m, T_OUT)
    mxs_s, mys_s = compute_rk2_back_maps(u_s, v_s, T_OUT)
    mxs_c, mys_c = compute_rk2_back_maps(u_c, v_c, T_OUT)
    # Fast linear backward maps for short and fb (saves 2x RK2 time, minimal diff at 32km scale)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Keep RK2 for primary 3 flows; compute 1-step-fast linear for short/fb!

    i12 = x[12].astype(np.float32)
    i11a = remap_rep(x[11].astype(np.float32), mxs_m[0], mys_m[0])
    i10a = remap_rep(x[10].astype(np.float32), mxs_m[1], mys_m[1])
    i8a = remap_rep(x[8].astype(np.float32), mxs_m[3], mys_m[3])
    i6a = remap_rep(x[6].astype(np.float32), mxs_m[5], mys_m[5])

    di1 = fast_blur(i12 - i11a, 2.0)
    di2 = fast_blur(i12 - i10a, 3.0)
    di4 = fast_blur(i12 - i8a, 4.0)
    di6 = fast_blur(i12 - i6a, 6.0)
    dacc = di2 - fast_blur(i10a - i8a, 4.0)
    err1 = fast_blur(np.abs(i12 - i11a), 4.0)
    err4 = fast_blur(np.abs(i12 - i8a), 6.0)

    i_b1 = fast_blur(i12, 1.0)
    i_b2 = fast_blur(i12, 2.0)
    i_b4 = fast_blur(i12, 4.0)
    i_b8 = fast_blur(i12, 8.0)
    i_b16 = fast_blur(i12, 16.0)
    i_sharp = i_b2 - i_b16

    i_sq = i12 * i12
    i_std4 = np.sqrt(np.maximum(fast_blur(i_sq, 4.0) - i_b4 * i_b4, 0.0)).astype(np.float32)
    i_b12 = fast_blur(i12, 12.0)
    i_std12 = np.sqrt(np.maximum(fast_blur(i_sq, 12.0) - i_b12 * i_b12, 0.0)).astype(np.float32)

    # S-PROG 4-band spatial cascade decomposition (aligned t=12 vs t=10!)
    L3 = i_b12
    L2 = i_b4 - i_b12
    L1 = i_b1 - i_b4
    L0 = i12 - i_b1
    p1 = fast_blur(i10a, 1.0)
    p4 = fast_blur(i10a, 4.0)
    p12 = fast_blur(i10a, 12.0)
    r0 = _bandpass_ar_corr(L0, i10a - p1, 2.0)
    r1 = _bandpass_ar_corr(L1, p1 - p4, 2.0)
    r2 = _bandpass_ar_corr(L2, p4 - p12, 2.0)
    r3 = _bandpass_ar_corr(L3, p12, 2.0)

    max3 = fast_dilate(i12, 1)
    max7 = fast_dilate(i12, 3)
    max15 = fast_dilate(i12, 7)
    max25 = fast_dilate(i12, 12)
    min3 = fast_erode(i12, 1)
    dmax7_2 = max7 - fast_dilate(i10a, 3)

    # Kinematics
    spd = np.sqrt(u_m * u_m + v_m * v_m)
    ux_unit = u_m / (spd + 1e-4)
    uy_unit = v_m / (spd + 1e-4)
    fstd = np.sqrt(ustd * ustd + vstd * vstd)
    fdis_cs = np.sqrt((u_c - u_s) ** 2 + (v_c - v_s) ** 2)
    fdis_sh = np.sqrt((u_sh - u_m) ** 2 + (v_sh - v_m) ** 2)
    fdis_fb = np.sqrt((u_fb - u_m) ** 2 + (v_fb - v_m) ** 2)
    acc_along = (u_sh - u_m) * ux_unit + (v_sh - v_m) * uy_unit

    dux = cv2.Sobel(u_m, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    duy = cv2.Sobel(u_m, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    dvx = cv2.Sobel(v_m, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    dvy = cv2.Sobel(v_m, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    div_raw = np.clip(dux + dvy, -2.0, 2.0).astype(np.float32)
    div_2 = fast_blur(div_raw, 2.0)
    div_8 = fast_blur(div_raw, 8.0)
    vort_4 = fast_blur(np.clip(dvx - duy, -2.0, 2.0).astype(np.float32), 4.0)

    # Threshold multi-scale maps, distance transforms, connected components, persistence age
    b_raw, b_1, b_2, b_4, b_6, b_8, b_12, b_16 = [], [], [], [], [], [], [], []
    d_in, d_out, cc_area, cc_peak, persist = [], [], [], [], []
    dom_frac = np.zeros(6, dtype=np.float32)
    dom_trd6 = np.zeros(6, dtype=np.float32)
    dom_trd12 = np.zeros(6, dtype=np.float32)
    x6 = x[6]
    x0 = x[0]
    for k, th in enumerate(THRESHOLDS):
        bm = (x[12] >= th).astype(np.uint8)
        br = bm.astype(np.float32)
        b_raw.append(br)
        b_1.append(fast_blur(br, 1.0))
        b_2.append(fast_blur(br, 2.0))
        b_4.append(fast_blur(br, 4.0))
        b_6.append(fast_blur(br, 6.0))
        b_8.append(fast_blur(br, 8.0))
        b_12.append(fast_blur(br, 12.0))
        b_16.append(fast_blur(br, 16.0))
        # Exact Euclidean distance transforms (capped)
        if bm.any():
            di = np.minimum(cv2.distanceTransform(bm, cv2.DIST_L2, 3), 40.0).astype(np.float32)
            do = np.minimum(cv2.distanceTransform(1 - bm, cv2.DIST_L2, 3), 60.0).astype(np.float32)
            ca, cp = _cc_features(bm, i12)
        else:
            di = np.zeros((H, W), dtype=np.float32)
            do = np.full((H, W), 60.0, dtype=np.float32)
            ca = np.zeros((H, W), dtype=np.float32)
            cp = np.zeros((H, W), dtype=np.float32)
        d_in.append(di)
        d_out.append(do)
        cc_area.append(ca)
        cc_peak.append(cp)
        # Weighted Lagrangian persistence across t=12,11,10,8,6
        pk = (br * 1.0 +
              (i11a >= th).astype(np.float32) * 0.9 +
              (i10a >= th).astype(np.float32) * 0.8 +
              (i8a >= th).astype(np.float32) * 0.65 +
              (i6a >= th).astype(np.float32) * 0.5) / 3.85
        persist.append(fast_blur(pk, 1.0))

        c12 = float(br.sum())
        c6 = float((x6 >= th).sum())
        c0 = float((x0 >= th).sum())
        dom_frac[k] = c12 / (H * W)
        dom_trd6[k] = np.log((c12 + 20.0) / (c6 + 20.0))
        dom_trd12[k] = np.log((c12 + 20.0) / (c0 + 20.0))

    act_m = x[12] >= 16
    dom_spd = float(np.median(spd[act_m])) if act_m.any() else float(np.median(spd))

    return {
        "mxs_m": mxs_m, "mys_m": mys_m,
        "mxs_s": mxs_s, "mys_s": mys_s,
        "mxs_c": mxs_c, "mys_c": mys_c,
        "u_sh": u_sh, "v_sh": v_sh, "u_fb": u_fb, "v_fb": v_fb,
        "gx": gx, "gy": gy, "ux_unit": ux_unit, "uy_unit": uy_unit,
        "i12": i12, "i_b1": i_b1, "i_b2": i_b2, "i_b4": i_b4, "i_b8": i_b8, "i_b16": i_b16,
        "i_sharp": i_sharp, "i_std4": i_std4, "i_std12": i_std12,
        "L0": L0, "L1": L1, "L2": L2, "L3": L3, "r": (r0, r1, r2, r3),
        "max3": max3, "max7": max7, "max15": max15, "max25": max25, "min3": min3,
        "di1": di1, "di2": di2, "di4": di4, "di6": di6, "dacc": dacc, "dmax7_2": dmax7_2,
        "err1": err1, "err4": err4, "persist": persist,
        "spd": spd, "conf": conf, "fstd": fstd,
        "fdis_cs": fdis_cs, "fdis_sh": fdis_sh, "fdis_fb": fdis_fb, "acc_along": acc_along,
        "dux": dux, "duy": duy, "dvx": dvx, "dvy": dvy,
        "div_2": div_2, "div_8": div_8, "vort_4": vort_4,
        "b_raw": b_raw, "b_1": b_1, "b_2": b_2, "b_4": b_4, "b_6": b_6, "b_8": b_8, "b_12": b_12, "b_16": b_16,
        "d_in": d_in, "d_out": d_out, "cc_area": cc_area, "cc_peak": cc_peak,
        "dom_frac": dom_frac, "dom_trd6": dom_trd6, "dom_trd12": dom_trd12, "dom_spd": dom_spd,
    }


def _sprog_map(prep, t):
    lead = float(t + 1)
    r0, r1, r2, r3 = prep["r"]
    s = (prep["L3"] * (r3 ** lead) +
         prep["L2"] * (r2 ** lead) +
         prep["L1"] * (r1 ** lead) +
         prep["L0"] * (r0 ** lead))
    return np.clip(s, 0.0, 254.0).astype(np.float32)


def extract_rows_for_indices(prep, t, k, idx):
    """Build (len(idx), N_FEATS) float32 matrix purely via fast point sampling — zero wasted work!"""
    m = len(idx)
    lead = float(t + 1)
    mx = prep["mxs_m"][t].ravel()[idx]
    my = prep["mys_m"][t].ravel()[idx]
    mxs = prep["mxs_s"][t].ravel()[idx]
    mys = prep["mys_s"][t].ravel()[idx]
    mxc = prep["mxs_c"][t].ravel()[idx]
    myc = prep["mys_c"][t].ravel()[idx]
    gx_i = prep["gx"].ravel()[idx]
    gy_i = prep["gy"].ravel()[idx]
    mx_sh = gx_i - lead * prep["u_sh"].ravel()[idx]
    my_sh = gy_i - lead * prep["v_sh"].ravel()[idx]
    mx_fb = gx_i - lead * prep["u_fb"].ravel()[idx]
    my_fb = gy_i - lead * prep["v_fb"].ravel()[idx]

    spd = _sample_pts_nb(prep["spd"], mx, my)
    ux = _sample_pts_nb(prep["ux_unit"], mx, my)
    uy = _sample_pts_nb(prep["uy_unit"], mx, my)
    step = np.clip(0.22 * lead * (spd + 1.0), 2.0, 22.0).astype(np.float32)

    bk0 = _sample_pts_nb(prep["b_raw"][k], mx, my)
    bk1 = _sample_pts_nb(prep["b_1"][k], mx, my)
    bk2 = _sample_pts_nb(prep["b_2"][k], mx, my)
    bk4 = _sample_pts_nb(prep["b_4"][k], mx, my)
    bk8 = _sample_pts_nb(prep["b_8"][k], mx, my)
    bk16 = _sample_pts_nb(prep["b_16"][k], mx, my)

    bk_left = _sample_pts_nb(prep["b_2"][k], mx - step * uy, my + step * ux)
    bk_right = _sample_pts_nb(prep["b_2"][k], mx + step * uy, my - step * ux)

    km = k - 1 if k > 0 else 0
    dux = _sample_pts_nb(prep["dux"], mx, my)
    duy = _sample_pts_nb(prep["duy"], mx, my)
    dvx = _sample_pts_nb(prep["dvx"], mx, my)
    dvy = _sample_pts_nb(prep["dvy"], mx, my)
    jac = np.clip((1.0 - lead * dux) * (1.0 - lead * dvy) - (lead * lead) * duy * dvx, 0.2, 3.0)

    r0, r1, r2, r3 = prep["r"]
    i_sprog = (_sample_pts_nb(prep["L3"], mx, my) * (r3 ** lead) +
               _sample_pts_nb(prep["L2"], mx, my) * (r2 ** lead) +
               _sample_pts_nb(prep["L1"], mx, my) * (r1 ** lead) +
               _sample_pts_nb(prep["L0"], mx, my) * (r0 ** lead))

    X = np.empty((m, N_FEATS), dtype=np.float32)
    X[:, 0] = lead
    X[:, 1] = _sample_pts_nb(prep["i12"], mx, my)
    X[:, 2] = _sample_pts_nb(prep["i12"], mxs, mys)
    X[:, 3] = _sample_pts_nb(prep["i12"], mxc, myc)
    X[:, 4] = _sample_pts_nb(prep["i12"], mx_sh, my_sh)
    X[:, 5] = _sample_pts_nb(prep["i12"], mx_fb, my_fb)
    X[:, 6] = _sample_pts_nb(prep["i_b1"], mx, my)
    X[:, 7] = _sample_pts_nb(prep["i_b2"], mx, my)
    X[:, 8] = _sample_pts_nb(prep["i_b4"], mx, my)
    X[:, 9] = _sample_pts_nb(prep["i_b8"], mx, my)
    X[:, 10] = _sample_pts_nb(prep["i_b16"], mx, my)
    X[:, 11] = _sample_pts_nb(prep["i_sharp"], mx, my)
    X[:, 12] = _sample_pts_nb(prep["i_std4"], mx, my)
    X[:, 13] = _sample_pts_nb(prep["i_std12"], mx, my)
    X[:, 14] = bk0
    X[:, 15] = bk1
    X[:, 16] = bk2
    X[:, 17] = bk4
    X[:, 18] = bk8
    X[:, 19] = bk16
    X[:, 20] = _sample_pts_nb(prep["b_raw"][k], mxs, mys)
    X[:, 21] = _sample_pts_nb(prep["b_2"][k], mxs, mys)
    X[:, 22] = _sample_pts_nb(prep["b_6"][k], mxs, mys)
    X[:, 23] = _sample_pts_nb(prep["b_raw"][k], mxc, myc)
    X[:, 24] = _sample_pts_nb(prep["b_2"][k], mxc, myc)
    X[:, 25] = _sample_pts_nb(prep["b_6"][k], mxc, myc)
    X[:, 26] = _sample_pts_nb(prep["b_2"][k], mx_sh, my_sh)
    X[:, 27] = _sample_pts_nb(prep["b_2"][k], mx_fb, my_fb)
    X[:, 28] = _sample_pts_nb(prep["b_2"][k], mx + step * ux, my + step * uy)
    X[:, 29] = _sample_pts_nb(prep["b_2"][k], mx - step * ux, my - step * uy)
    X[:, 30] = 0.5 * (bk_left + bk_right)
    X[:, 31] = np.maximum(bk_left, bk_right)
    X[:, 32] = _interp_scales_nb(bk0, bk1, bk2, bk4, bk8, bk16, (0.35 * lead * (0.6 + 0.15 * spd)).astype(np.float32))
    X[:, 33] = _interp_scales_nb(bk0, bk1, bk2, bk4, bk8, bk16, (0.85 * lead * (0.6 + 0.15 * spd)).astype(np.float32))
    X[:, 34] = _sample_pts_nb(prep["b_1"][km], mx, my)
    X[:, 35] = _sample_pts_nb(prep["b_4"][km], mx, my)
    X[:, 36] = _sample_pts_nb(prep["b_12"][km], mx, my)
    if k < 5:
        X[:, 37] = _sample_pts_nb(prep["b_1"][k + 1], mx, my)
        X[:, 38] = _sample_pts_nb(prep["b_4"][k + 1], mx, my)
        X[:, 39] = _sample_pts_nb(prep["b_12"][k + 1], mx, my)
    else:
        X[:, 37] = 0.0
        X[:, 38] = 0.0
        X[:, 39] = 0.0
    X[:, 40] = _sample_pts_nb(prep["d_in"][k], mx, my)
    X[:, 41] = _sample_pts_nb(prep["d_out"][k], mx, my)
    X[:, 42] = _sample_pts_nb(prep["cc_area"][k], mx, my)
    X[:, 43] = _sample_pts_nb(prep["cc_peak"][k], mx, my)
    X[:, 44] = _sample_pts_nb(prep["max3"], mx, my)
    X[:, 45] = _sample_pts_nb(prep["max7"], mx, my)
    X[:, 46] = _sample_pts_nb(prep["max15"], mx, my)
    X[:, 47] = _sample_pts_nb(prep["max25"], mx, my)
    X[:, 48] = _sample_pts_nb(prep["min3"], mx, my)
    X[:, 49] = _sample_pts_nb(prep["di1"], mx, my)
    X[:, 50] = _sample_pts_nb(prep["di2"], mx, my)
    X[:, 51] = _sample_pts_nb(prep["di4"], mx, my)
    X[:, 52] = _sample_pts_nb(prep["di6"], mx, my)
    X[:, 53] = _sample_pts_nb(prep["dacc"], mx, my)
    X[:, 54] = _sample_pts_nb(prep["dmax7_2"], mx, my)
    X[:, 55] = _sample_pts_nb(prep["err1"], mx, my)
    X[:, 56] = _sample_pts_nb(prep["err4"], mx, my)
    X[:, 57] = _sample_pts_nb(prep["persist"][k], mx, my)
    X[:, 58] = i_sprog
    X[:, 59] = spd
    X[:, 60] = _sample_pts_nb(prep["conf"], mx, my)
    X[:, 61] = _sample_pts_nb(prep["fstd"], mx, my)
    X[:, 62] = _sample_pts_nb(prep["fdis_cs"], mx, my)
    X[:, 63] = _sample_pts_nb(prep["fdis_sh"], mx, my)
    X[:, 64] = _sample_pts_nb(prep["fdis_fb"], mx, my)
    X[:, 65] = _sample_pts_nb(prep["acc_along"], mx, my)
    X[:, 66] = _sample_pts_nb(prep["div_2"], mx, my)
    X[:, 67] = _sample_pts_nb(prep["div_8"], mx, my)
    X[:, 68] = _sample_pts_nb(prep["vort_4"], mx, my)
    X[:, 69] = jac
    X[:, 70] = _compute_oob(mx, my)
    X[:, 71] = _compute_dist_bdr(mx, my)
    X[:, 72] = prep["dom_frac"][k]
    X[:, 73] = prep["dom_trd6"][k]
    X[:, 74] = prep["dom_trd12"][k]
    X[:, 75] = prep["dom_frac"][0]
    X[:, 76] = prep["dom_frac"][2]
    X[:, 77] = prep["dom_spd"]
    return X


def sample_window_v2(x, y, flow_bundle, rng, hot_per_lead=(72, 72, 84, 84, 84, 96), bg_per_lead=(18, 18, 14, 14, 12, 10)):
    prep = prepare_window(x, flow_bundle)
    Xs = [[] for _ in range(6)]
    ys = [[] for _ in range(6)]
    ws = [[] for _ in range(6)]
    for t in range(T_OUT):
        yt = y[t].ravel()
        mx_q = prep["mxs_m"][t][::4, ::4]
        my_q = prep["mys_m"][t][::4, ::4]
        b8_all = [remap_rep(prep["b_8"][k], mx_q, my_q) for k in range(6)]
        max15_q = remap_rep(prep["max15"], mx_q, my_q)
        oob_q = _compute_oob(mx_q, my_q)
        for k, th in enumerate(THRESHOLDS):
            if k == 0:
                hq = (b8_all[0] > 0.001) | (max15_q >= 8.0) | (oob_q > 0.0)
            elif k == 1:
                hq = (b8_all[1] > 0.001) | (b8_all[0] > 0.04) | (max15_q >= 50.0)
            else:
                hq = (b8_all[k] > 0.0003) | (b8_all[k - 1] > 0.004) | (max15_q >= th - 45.0)
            qh_y, qh_x = np.nonzero(hq)
            qb_y, qb_x = np.nonzero(~hq)
            sel_l, w_l = [], []
            if len(qh_y) > 0:
                nh = min(hot_per_lead[k], len(qh_y) * 16)
                pick = rng.integers(0, len(qh_y), size=nh)
                cy = qh_y[pick] * 4 + rng.integers(0, 4, size=nh)
                cx = qh_x[pick] * 4 + rng.integers(0, 4, size=nh)
                sel_l.append(cy * W + cx)
                w_l.append(np.full(nh, float(len(qh_y) * 16) / nh, dtype=np.float32))
            if len(qb_y) > 0:
                nb = min(bg_per_lead[k], len(qb_y) * 16)
                pick = rng.integers(0, len(qb_y), size=nb)
                cy = qb_y[pick] * 4 + rng.integers(0, 4, size=nb)
                cx = qb_x[pick] * 4 + rng.integers(0, 4, size=nb)
                sel_l.append(cy * W + cx)
                w_l.append(np.full(nb, float(len(qb_y) * 16) / nb, dtype=np.float32))
            idx = np.concatenate(sel_l)
            w = np.concatenate(w_l)
            Xk = extract_rows_for_indices(prep, t, k, idx)
            Xs[k].append(Xk)
            ys[k].append((yt[idx] >= th).astype(np.uint8))
            ws[k].append(w)
    return ([np.concatenate(a, 0) for a in Xs],
            [np.concatenate(a, 0) for a in ys],
            [np.concatenate(a, 0) for a in ws])
