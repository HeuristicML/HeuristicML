import numpy as np
import cv2
import flow
import flow_v2
from utils import THRS_INT, N_THRS, H, W

# Static radial / boundary geometry maps (384, 384)
_YY, _XX = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing='ij')
_R_CENTER = (np.hypot(_XX - 191.5, _YY - 191.5) / 270.8).astype(np.float32)
_R_CENTER2 = (_R_CENTER * _R_CENTER).astype(np.float32)
_EDGE_DIST = (np.minimum(np.minimum(_XX, W - 1.0 - _XX), np.minimum(_YY, H - 1.0 - _YY)) / 192.0).astype(np.float32)


def _blur(img, sigma):
    if sigma <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def _dilate_disk(img, r):
    k = 2 * r + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(img, ker, borderType=cv2.BORDER_REPLICATE)


def _erode_disk(img, r):
    k = 2 * r + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.erode(img, ker, borderType=cv2.BORDER_REPLICATE)


def _warp_rep(img, px, py):
    return cv2.remap(img, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _warp_const(img, px, py, val=0.0):
    return cv2.remap(img, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=val)


def prepare_t0_state(x_raw, bundle=None):
    """
    Given input sequence x_raw (13, 384, 384) uint8 (already zero-frame repaired),
    compute optical flow bundle and precompute ALL rich t=0 Lagrangian feature planes
    plus per-event global statistics and backtest skill diagnostics.
    """
    x = x_raw.astype(np.float32)
    if bundle is None:
        bundle = flow_v2.estimate_flow_bundle(x_raw)

    f_main = bundle['flow_main']
    f_lag2 = bundle['flow_lag2']
    f_lag4 = bundle['flow_lag4']
    f_core = bundle['flow_core']
    f_steer = bundle['flow_steer']
    f_prev = bundle['flow_prev']
    gx, gy, gconf = bundle['global_v']

    # Align historical frames forward onto the t=0 coordinate frame:
    # I_{-k} at t=0: sample x[-1-k] at (x - k*u, y - k*v) using RK2
    # Use f_lag2 for k=1,2; f_main for k=3,4,6; chained f_main + f_prev for k=8,10,12
    px_h, py_h = flow.compute_rk2_maps(f_main, max_steps=6, substeps_per_step=1)
    # Chain past frames for lags 8, 10, 12 using f_prev from t=-4 back
    px_p, py_p = flow.compute_rk2_maps(f_prev, max_steps=8, substeps_per_step=1)

    I0 = x[-1]
    Im1 = _warp_rep(x[-2], px_h[0], py_h[0])
    Im2 = _warp_rep(x[-3], px_h[1], py_h[1])
    Im3 = _warp_rep(x[-4], px_h[2], py_h[2])
    Im4 = _warp_rep(x[-5], px_h[3], py_h[3])
    Im6 = _warp_rep(x[-7], px_h[5], py_h[5])
    # Compose t=0 -> t=-4 (px_h[3], py_h[3]) with t=-4 -> t=-8/-10/-12
    px8 = _warp_rep(px_p[3], px_h[3], py_h[3])
    py8 = _warp_rep(py_p[3], px_h[3], py_h[3])
    px12 = _warp_rep(px_p[7], px_h[3], py_h[3])
    py12 = _warp_rep(py_p[7], px_h[3], py_h[3])
    Im8 = _warp_rep(x[-9], px8, py8)
    Im12 = _warp_rep(x[-13], px12, py12)

    # Also compute un-replicated OOB mask? For history tendency, mask OOB pixels to 0 weight
    valid_m2 = ((px_h[1] >= 0) & (px_h[1] <= W - 1) & (py_h[1] >= 0) & (py_h[1] <= H - 1)).astype(np.float32)
    valid_m4 = ((px_h[3] >= 0) & (px_h[3] <= W - 1) & (py_h[3] >= 0) & (py_h[3] <= H - 1)).astype(np.float32)
    valid_m6 = ((px_h[5] >= 0) & (px_h[5] <= W - 1) & (py_h[5] >= 0) & (py_h[5] <= H - 1)).astype(np.float32)
    valid_m8 = ((px8 >= 0) & (px8 <= W - 1) & (py8 >= 0) & (py8 <= H - 1)).astype(np.float32)

    # Multi-scale Gaussian blurs of I0 (scaled to [0, 1] by /255)
    I0n = I0 * (1.0 / 255.0)
    I0_s1 = _blur(I0n, 1.0)
    I0_s2 = _blur(I0n, 2.0)
    I0_s4 = _blur(I0n, 4.0)
    I0_s8 = _blur(I0n, 8.0)
    I0_s16 = _blur(I0n, 16.0)
    I0_s32 = _blur(I0n, 32.0)

    # Local max / min (morphological) of I0n
    I0_max3 = _dilate_disk(I0n, 3)
    I0_max7 = _dilate_disk(I0n, 7)
    I0_max15 = _dilate_disk(I0n, 15)
    I0_min3 = _erode_disk(I0n, 3)

    # Local spatial std & gradient magnitude
    I0_sq_s4 = _blur(I0n * I0n, 4.0)
    I0_std4 = np.sqrt(np.maximum(I0_sq_s4 - I0_s4 * I0_s4, 0.0)).astype(np.float32)
    I0_sq_s12 = _blur(I0n * I0n, 12.0)
    I0_s12 = _blur(I0n, 12.0)
    I0_std12 = np.sqrt(np.maximum(I0_sq_s12 - I0_s12 * I0_s12, 0.0)).astype(np.float32)
    gx_i = cv2.Sobel(I0_s1, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_i = cv2.Sobel(I0_s1, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    I0_grad = np.hypot(gx_i, gy_i).astype(np.float32)

    # Binary exceedance indicators for all 6 thresholds + multi-scale blurs
    # Shape: list of 6 dicts or compact arrays
    B0 = np.stack([(I0 >= t).astype(np.float32) for t in THRS_INT], axis=0)   # (6, H, W)
    Bm2 = np.stack([(Im2 >= t).astype(np.float32) for t in THRS_INT], axis=0)
    Bm4 = np.stack([(Im4 >= t).astype(np.float32) for t in THRS_INT], axis=0)
    Bm6 = np.stack([(Im6 >= t).astype(np.float32) for t in THRS_INT], axis=0)

    # Multi-scale smoothed probabilities at t=0: sigmas [1.5, 3.0, 6.0, 12.0, 24.0]
    B_sigmas = [1.5, 3.0, 6.0, 12.0, 24.0]
    B_blurs = np.empty((N_THRS, len(B_sigmas), H, W), dtype=np.float32)
    for k in range(N_THRS):
        bk = B0[k]
        for si, s in enumerate(B_sigmas):
            B_blurs[k, si] = _blur(bk, s)

    # Exceedance tendencies (smoothed, masked for valid history)
    dB_2 = np.empty((N_THRS, H, W), dtype=np.float32)
    dB_4 = np.empty((N_THRS, H, W), dtype=np.float32)
    for k in range(N_THRS):
        dB_2[k] = _blur((B0[k] - Bm2[k]) * valid_m2, 4.0)
        dB_4[k] = _blur((B0[k] - Bm4[k]) * valid_m4, 6.0)

    # Cell age / persistence indicator: weighted sum over past aligned frames
    B_age = np.empty((N_THRS, H, W), dtype=np.float32)
    for k, t in enumerate(THRS_INT):
        age = (B0[k] + (Im1 >= t) + Bm2[k] + (Im3 >= t) + Bm4[k] + Bm6[k]) * (1.0 / 6.0)
        B_age[k] = _blur(age, 2.0)

    # Intensity Lagrangian tendencies (zero out OOB history)
    dI_1 = ((I0 - Im1) * (1.0 / 255.0))
    dI_2 = ((I0 - Im2) * (1.0 / 255.0)) * valid_m2
    dI_4 = ((I0 - Im4) * (1.0 / 255.0)) * valid_m4
    dI_6 = ((I0 - Im6) * (1.0 / 255.0)) * valid_m6
    dI_8 = ((I0 - Im8) * (1.0 / 255.0)) * valid_m8
    dI_2_s2 = _blur(dI_2, 2.0)
    dI_2_s6 = _blur(dI_2, 6.0)
    dI_4_s4 = _blur(dI_4, 4.0)
    dI_4_s12 = _blur(dI_4, 12.0)
    dI_6_s8 = _blur(dI_6, 8.0)
    dI_8_s12 = _blur(dI_8, 12.0)
    # Tendency of local peak (max3) -> detects intensifying cores!
    dMax_4 = _blur((I0_max3 - _dilate_disk(Im4 * (1.0 / 255.0), 3)) * valid_m4, 3.0)
    dMax_2 = _blur((I0_max3 - _dilate_disk(Im2 * (1.0 / 255.0), 3)) * valid_m2, 2.0)
    # Curvature / acceleration of intensity: (I0 - Im2) - (Im2 - Im4)
    ddI_2 = _blur((I0 - 2.0 * Im2 + Im4) * (1.0 / 255.0) * valid_m4, 6.0)

    # Past intensity levels (smoothed slightly)
    Im2_s2 = _blur(Im2 * (1.0 / 255.0), 2.0)
    Im4_s3 = _blur(Im4 * (1.0 / 255.0), 3.0)
    Im8_s6 = _blur(Im8 * (1.0 / 255.0), 6.0)
    I_hist_max = np.maximum(np.maximum(I0, Im2), Im4) * (1.0 / 255.0)
    I_hist_max_s2 = _blur(I_hist_max, 2.0)

    # Flow diagnostic fields smoothed
    spd_s = _blur(bundle['speed_main'], 4.0) * 0.1
    fdiff_s = _blur(bundle['flow_diff'], 6.0) * 0.2
    faccel_s = _blur(bundle['flow_accel'], 8.0) * 0.2
    div_s = _blur(bundle['div'], 6.0)
    curl_s = _blur(bundle['curl'], 6.0)
    r2_s = _blur(bundle['resid_lag2'], 4.0)
    r4_s = _blur(bundle['resid_lag4'], 6.0)

    # Per-event global statistics & self-backtest skill curves
    g_mean_0 = float(x[-1].mean() / 255.0)
    g_mean_m4 = float(x[-5].mean() / 255.0)
    g_mean_m8 = float(x[-9].mean() / 255.0)
    g_mean_m12 = float(x[0].mean() / 255.0)
    g_trend_4 = g_mean_0 - g_mean_m4
    g_trend_8 = g_mean_0 - g_mean_m8
    g_trend_12 = g_mean_0 - g_mean_m12
    g_fracs_0 = np.array([float((x[-1] >= t).mean()) for t in THRS_INT], dtype=np.float32)
    g_fracs_m4 = np.array([float((x[-5] >= t).mean()) for t in THRS_INT], dtype=np.float32)
    g_frac_trend = g_fracs_0 - g_fracs_m4

    # Self-backtest MAE / correlation (using ONLY input history!)
    def _bt_mae(a_w, b_o, msk):
        den = float(msk.sum()) + 1.0
        return float(np.sum(np.abs(a_w - b_o) * msk) / (255.0 * den))

    bt_mae_2 = _bt_mae(Im2, I0, valid_m2)
    bt_mae_4 = _bt_mae(Im4, I0, valid_m4)
    bt_mae_6 = _bt_mae(Im6, I0, valid_m6)
    bt_mae_8 = _bt_mae(Im8, I0, valid_m8)

    # Backtest CSI-like persistence of >=74 and >=133 across lag 4
    bt_csi = []
    for k in [0, 1, 2]:
        pb = (Bm4[k] > 0.5) & (valid_m4 > 0.5)
        yb = (B0[k] > 0.5) & (valid_m4 > 0.5)
        h_c = float((pb & yb).sum())
        d_c = float((pb | yb).sum()) + 1.0
        bt_csi.append(h_c / d_c)

    # Global velocity stats
    g_spd = float(np.hypot(gx, gy) * 0.1)
    g_vx = float(gx * 0.1)
    g_vy = float(gy * 0.1)

    # Precompute backward RK2 maps for future lead times 1..12
    px_main, py_main = flow.compute_rk2_maps(f_main, max_steps=12, substeps_per_step=1)
    px_core, py_core = flow.compute_rk2_maps(f_core, max_steps=12, substeps_per_step=1)
    px_steer, py_steer = flow.compute_rk2_maps(f_steer, max_steps=12, substeps_per_step=1)

    # Global flow maps (straight lines)
    # Keep lag2 and lag4 direct straight/RK2? Compute RK2 for lag2 and lag4 cheaply too
    px_l2, py_l2 = flow.compute_rk2_maps(f_lag2, max_steps=12, substeps_per_step=1)
    px_l4, py_l4 = flow.compute_rk2_maps(f_lag4, max_steps=12, substeps_per_step=1)

    return {
        'I0n': I0n, 'I0_s1': I0_s1, 'I0_s2': I0_s2, 'I0_s4': I0_s4,
        'I0_s8': I0_s8, 'I0_s16': I0_s16, 'I0_s32': I0_s32,
        'I0_max3': I0_max3, 'I0_max7': I0_max7, 'I0_max15': I0_max15, 'I0_min3': I0_min3,
        'I0_std4': I0_std4, 'I0_std12': I0_std12, 'I0_grad': I0_grad,
        'B0': B0, 'B_blurs': B_blurs, 'dB_2': dB_2, 'dB_4': dB_4, 'B_age': B_age,
        'dI_2_s2': dI_2_s2, 'dI_2_s6': dI_2_s6, 'dI_4_s4': dI_4_s4, 'dI_4_s12': dI_4_s12,
        'dI_6_s8': dI_6_s8, 'dI_8_s12': dI_8_s12,
        'dMax_2': dMax_2, 'dMax_4': dMax_4, 'ddI_2': ddI_2,
        'Im2_s2': Im2_s2, 'Im4_s3': Im4_s3, 'Im8_s6': Im8_s6, 'I_hist_max_s2': I_hist_max_s2,
        'spd_s': spd_s, 'fdiff_s': fdiff_s, 'faccel_s': faccel_s,
        'div_s': div_s, 'curl_s': curl_s, 'r2_s': r2_s, 'r4_s': r4_s,
        'px_main': px_main, 'py_main': py_main,
        'px_core': px_core, 'py_core': py_core,
        'px_steer': px_steer, 'py_steer': py_steer,
        'px_l2': px_l2, 'py_l2': py_l2,
        'px_l4': px_l4, 'py_l4': py_l4,
        'f_main': f_main, 'gx': gx, 'gy': gy, 'gconf': float(gconf),
        'global_feats': np.array([
            g_mean_0, g_trend_4, g_trend_8, g_trend_12,
            g_fracs_0[0], g_fracs_0[1], g_fracs_0[2], g_fracs_0[3], g_fracs_0[4], g_fracs_0[5],
            g_frac_trend[0], g_frac_trend[1], g_frac_trend[2],
            bt_mae_2, bt_mae_4, bt_mae_6, bt_mae_8,
            bt_csi[0], bt_csi[1], bt_csi[2],
            g_spd, g_vx, g_vy, float(gconf),
        ], dtype=np.float32),
    }


def extract_lead_features(st, lead_idx, thr_idx=None, include_global=True):
    """
    Extract dense feature matrix (H, W, F) for lead_idx in 0..11 (+5..+60 min).
    If thr_idx is None: returns shared features + all-threshold probability features?
    To keep compact & super fast:
      - `build_shared_lead_feats(st, lead_idx)` computes common spatial/flow/tendency/global planes
      - For threshold k in 0..5, we append threshold-specific B0/B_blurs/ensemble/dB/B_age planes!
    Returns float32 array of shape (F, H, W).
    """
    L = lead_idx + 1
    pmx = st['px_main'][lead_idx]
    pmy = st['py_main'][lead_idx]
    pcx = st['px_core'][lead_idx]
    pcy = st['py_core'][lead_idx]
    psx = st['px_steer'][lead_idx]
    psy = st['py_steer'][lead_idx]
    pl2x = st['px_l2'][lead_idx]
    pl2y = st['py_l2'][lead_idx]
    pl4x = st['px_l4'][lead_idx]
    pl4y = st['py_l4'][lead_idx]
    pgx = _XX - st['gx'] * L
    pgy = _YY - st['gy'] * L

    # Out-of-bounds indicators
    oob_x = np.maximum(0.0, np.maximum(-pmx, pmx - (W - 1.0)))
    oob_y = np.maximum(0.0, np.maximum(-pmy, pmy - (H - 1.0)))
    oob_dist = np.hypot(oob_x, oob_y)
    oob_flag = (oob_dist > 0.0).astype(np.float32)
    oob_dist_n = np.minimum(oob_dist / 80.0, 2.0).astype(np.float32)

    # Warped origin radial distance
    wr = _warp_rep(_R_CENTER, pmx, pmy)

    # Intensity multi-flow ensemble (6 flows!)
    I0n = st['I0n']
    i_main = _warp_rep(I0n, pmx, pmy)
    i_main_z = _warp_const(I0n, pmx, pmy, 0.0)
    i_core = _warp_rep(I0n, pcx, pcy)
    i_steer = _warp_rep(I0n, psx, psy)
    i_l2 = _warp_rep(I0n, pl2x, pl2y)
    i_l4 = _warp_rep(I0n, pl4x, pl4y)
    i_glob = _warp_rep(I0n, pgx, pgy)
    i_ens_mean = (i_main + i_core + i_steer + i_l2 + i_l4 + i_glob) * (1.0 / 6.0)
    i_ens_std = np.sqrt(np.maximum(
        ((i_main - i_ens_mean) ** 2 + (i_core - i_ens_mean) ** 2 + (i_steer - i_ens_mean) ** 2 +
         (i_l2 - i_ens_mean) ** 2 + (i_l4 - i_ens_mean) ** 2 + (i_glob - i_ens_mean) ** 2) * (1.0 / 6.0),
        0.0)).astype(np.float32)

    # Anisotropic along-track & cross-track perturbation samples (scaled by L!)
    ux = st['f_main'][..., 0]
    uy = st['f_main'][..., 1]
    spd = np.hypot(ux, uy) + 1e-4
    # Along-track +/- 15% of displacement
    dx_a = 0.15 * L * ux
    dy_a = 0.15 * L * uy
    # Cross-track +/- (0.08 * L * spd + 0.5*L) clamped
    c_amp = np.minimum(0.10 * L * spd + 0.35 * L, 20.0)
    dx_c = -c_amp * (uy / spd)
    dy_c = c_amp * (ux / spd)
    i_along_p = _warp_rep(I0n, pmx + dx_a, pmy + dy_a)
    i_along_m = _warp_rep(I0n, pmx - dx_a, pmy - dy_a)
    i_cross_p = _warp_rep(I0n, pmx + dx_c, pmy + dy_c)
    i_cross_m = _warp_rep(I0n, pmx - dx_c, pmy - dy_c)
    i_aniso_mean = 0.25 * (i_along_p + i_along_m + i_cross_p + i_cross_m)

    # Multi-scale blurs & morphs warped along flow_main
    i_s1 = _warp_rep(st['I0_s1'], pmx, pmy)
    i_s2 = _warp_rep(st['I0_s2'], pmx, pmy)
    i_s4 = _warp_rep(st['I0_s4'], pmx, pmy)
    i_s8 = _warp_rep(st['I0_s8'], pmx, pmy)
    i_s16 = _warp_rep(st['I0_s16'], pmx, pmy)
    i_s32 = _warp_rep(st['I0_s32'], pmx, pmy)
    i_max3 = _warp_rep(st['I0_max3'], pmx, pmy)
    i_max7 = _warp_rep(st['I0_max7'], pmx, pmy)
    i_max15 = _warp_rep(st['I0_max15'], pmx, pmy)
    i_min3 = _warp_rep(st['I0_min3'], pmx, pmy)
    i_std4 = _warp_rep(st['I0_std4'], pmx, pmy)
    i_std12 = _warp_rep(st['I0_std12'], pmx, pmy)
    i_grad = _warp_rep(st['I0_grad'], pmx, pmy)

    # Tendencies & history warped along flow_main
    dI_2_s2 = _warp_rep(st['dI_2_s2'], pmx, pmy)
    dI_2_s6 = _warp_rep(st['dI_2_s6'], pmx, pmy)
    dI_4_s4 = _warp_rep(st['dI_4_s4'], pmx, pmy)
    dI_4_s12 = _warp_rep(st['dI_4_s12'], pmx, pmy)
    dI_6_s8 = _warp_rep(st['dI_6_s8'], pmx, pmy)
    dI_8_s12 = _warp_rep(st['dI_8_s12'], pmx, pmy)
    dMax_2 = _warp_rep(st['dMax_2'], pmx, pmy)
    dMax_4 = _warp_rep(st['dMax_4'], pmx, pmy)
    ddI_2 = _warp_rep(st['ddI_2'], pmx, pmy)
    im2_s2 = _warp_rep(st['Im2_s2'], pmx, pmy)
    im4_s3 = _warp_rep(st['Im4_s3'], pmx, pmy)
    ihmax = _warp_rep(st['I_hist_max_s2'], pmx, pmy)

    # Flow diagnostics warped along flow_main
    f_spd = _warp_rep(st['spd_s'], pmx, pmy)
    f_diff = _warp_rep(st['fdiff_s'], pmx, pmy)
    f_accel = _warp_rep(st['faccel_s'], pmx, pmy)
    f_div = _warp_rep(st['div_s'], pmx, pmy)
    f_curl = _warp_rep(st['curl_s'], pmx, pmy)
    r2_s = _warp_rep(st['r2_s'], pmx, pmy)
    r4_s = _warp_rep(st['r4_s'], pmx, pmy)

    shared = [
        i_main, i_main_z, i_core, i_steer, i_l2, i_l4, i_glob,
        i_ens_mean, i_ens_std,
        i_along_p, i_along_m, i_cross_p, i_cross_m, i_aniso_mean,
        i_s1, i_s2, i_s4, i_s8, i_s16, i_s32,
        i_max3, i_max7, i_max15, i_min3,
        i_std4, i_std12, i_grad,
        dI_2_s2, dI_2_s6, dI_4_s4, dI_4_s12, dI_6_s8, dI_8_s12,
        dMax_2, dMax_4, ddI_2,
        im2_s2, im4_s3, ihmax,
        f_spd, f_diff, f_accel, f_div, f_curl, r2_s, r4_s,
        oob_flag, oob_dist_n, _R_CENTER, _R_CENTER2, _EDGE_DIST, wr,
    ]
    shared_arr = np.stack(shared, axis=0).astype(np.float32)  # (52, H, W)

    # Lead-time specific binary threshold features
    # For each k, compute: b_main, b_core, b_steer, b_l2, b_l4, b_glob, b_blurs(5), dB_2, dB_4, B_age
    if thr_idx is None:
        return shared_arr

    k = thr_idx
    b0 = st['B0'][k]
    b_main = _warp_rep(b0, pmx, pmy)
    b_core = _warp_rep(b0, pcx, pcy)
    b_steer = _warp_rep(b0, psx, psy)
    b_l2 = _warp_rep(b0, pl2x, pl2y)
    b_l4 = _warp_rep(b0, pl4x, pl4y)
    b_glob = _warp_rep(b0, pgx, pgy)
    b_ens = (b_main + b_core + b_steer + b_l2 + b_l4 + b_glob) * (1.0 / 6.0)
    b_ap = _warp_rep(b0, pmx + dx_a, pmy + dy_a)
    b_am = _warp_rep(b0, pmx - dx_a, pmy - dy_a)
    b_cp = _warp_rep(b0, pmx + dx_c, pmy + dy_c)
    b_cm = _warp_rep(b0, pmx - dx_c, pmy - dy_c)
    b_aniso = 0.25 * (b_ap + b_am + b_cp + b_cm)
    bb0 = _warp_rep(st['B_blurs'][k, 0], pmx, pmy)
    bb1 = _warp_rep(st['B_blurs'][k, 1], pmx, pmy)
    bb2 = _warp_rep(st['B_blurs'][k, 2], pmx, pmy)
    bb3 = _warp_rep(st['B_blurs'][k, 3], pmx, pmy)
    bb4 = _warp_rep(st['B_blurs'][k, 4], pmx, pmy)
    db2 = _warp_rep(st['dB_2'][k], pmx, pmy)
    db4 = _warp_rep(st['dB_4'][k], pmx, pmy)
    bage = _warp_rep(st['B_age'][k], pmx, pmy)

    # Also grab neighbor threshold probabilities (k-1 and k+1 blur sigma=3 and 6) for cross-threshold context!
    extra = []
    if k > 0:
        extra.append(_warp_rep(st['B_blurs'][k - 1, 1], pmx, pmy))
        extra.append(_warp_rep(st['B_blurs'][k - 1, 3], pmx, pmy))
    else:
        extra.append(np.ones((H, W), dtype=np.float32))
        extra.append(np.ones((H, W), dtype=np.float32))
    if k < N_THRS - 1:
        extra.append(_warp_rep(st['B_blurs'][k + 1, 1], pmx, pmy))
        extra.append(_warp_rep(st['B_blurs'][k + 1, 3], pmx, pmy))
    else:
        extra.append(np.zeros((H, W), dtype=np.float32))
        extra.append(np.zeros((H, W), dtype=np.float32))

    # Also include B_blurs[k, 1] and [k, 2] along core and steer flows
    bb_core = _warp_rep(st['B_blurs'][k, 1], pcx, pcy)
    bb_steer = _warp_rep(st['B_blurs'][k, 2], psx, psy)

    tfeats = np.stack([
        b_main, b_core, b_steer, b_l2, b_l4, b_glob, b_ens, b_aniso,
        bb0, bb1, bb2, bb3, bb4,
        db2, db4, bage,
        bb_core, bb_steer,
        *extra,
    ], axis=0).astype(np.float32)  # (22, H, W)

    out = np.concatenate([shared_arr, tfeats], axis=0)  # (74, H, W)
    if include_global:
        gf = st['global_feats']
        g_planes = np.broadcast_to(gf[:, None, None], (len(gf), H, W))
        out = np.concatenate([out, g_planes], axis=0)  # (98, H, W)
    return out


def extract_all_thr_lead_features(st, lead_idx):
    """
    Fast path returning shared (52, H, W), thr_specific list of 6 x (22, H, W), global (24,).
    Avoids recomputing shared features 6 times!
    """
    L = lead_idx + 1
    pmx = st['px_main'][lead_idx]
    pmy = st['py_main'][lead_idx]
    pcx = st['px_core'][lead_idx]
    pcy = st['py_core'][lead_idx]
    psx = st['px_steer'][lead_idx]
    psy = st['py_steer'][lead_idx]
    pl2x = st['px_l2'][lead_idx]
    pl2y = st['py_l2'][lead_idx]
    pl4x = st['px_l4'][lead_idx]
    pl4y = st['py_l4'][lead_idx]
    pgx = _XX - st['gx'] * L
    pgy = _YY - st['gy'] * L

    oob_x = np.maximum(0.0, np.maximum(-pmx, pmx - (W - 1.0)))
    oob_y = np.maximum(0.0, np.maximum(-pmy, pmy - (H - 1.0)))
    oob_dist = np.hypot(oob_x, oob_y)
    oob_flag = (oob_dist > 0.0).astype(np.float32)
    oob_dist_n = np.minimum(oob_dist / 80.0, 2.0).astype(np.float32)
    wr = _warp_rep(_R_CENTER, pmx, pmy)

    I0n = st['I0n']
    i_main = _warp_rep(I0n, pmx, pmy)
    i_main_z = _warp_const(I0n, pmx, pmy, 0.0)
    i_core = _warp_rep(I0n, pcx, pcy)
    i_steer = _warp_rep(I0n, psx, psy)
    i_l2 = _warp_rep(I0n, pl2x, pl2y)
    i_l4 = _warp_rep(I0n, pl4x, pl4y)
    i_glob = _warp_rep(I0n, pgx, pgy)
    i_ens_mean = (i_main + i_core + i_steer + i_l2 + i_l4 + i_glob) * (1.0 / 6.0)
    i_ens_std = np.sqrt(np.maximum(
        ((i_main - i_ens_mean) ** 2 + (i_core - i_ens_mean) ** 2 + (i_steer - i_ens_mean) ** 2 +
         (i_l2 - i_ens_mean) ** 2 + (i_l4 - i_ens_mean) ** 2 + (i_glob - i_ens_mean) ** 2) * (1.0 / 6.0),
        0.0)).astype(np.float32)

    ux = st['f_main'][..., 0]
    uy = st['f_main'][..., 1]
    spd = np.hypot(ux, uy) + 1e-4
    dx_a = 0.15 * L * ux
    dy_a = 0.15 * L * uy
    c_amp = np.minimum(0.10 * L * spd + 0.35 * L, 20.0)
    dx_c = -c_amp * (uy / spd)
    dy_c = c_amp * (ux / spd)
    i_along_p = _warp_rep(I0n, pmx + dx_a, pmy + dy_a)
    i_along_m = _warp_rep(I0n, pmx - dx_a, pmy - dy_a)
    i_cross_p = _warp_rep(I0n, pmx + dx_c, pmy + dy_c)
    i_cross_m = _warp_rep(I0n, pmx - dx_c, pmy - dy_c)
    i_aniso_mean = 0.25 * (i_along_p + i_along_m + i_cross_p + i_cross_m)

    shared = np.stack([
        i_main, i_main_z, i_core, i_steer, i_l2, i_l4, i_glob,
        i_ens_mean, i_ens_std,
        i_along_p, i_along_m, i_cross_p, i_cross_m, i_aniso_mean,
        _warp_rep(st['I0_s1'], pmx, pmy), _warp_rep(st['I0_s2'], pmx, pmy),
        _warp_rep(st['I0_s4'], pmx, pmy), _warp_rep(st['I0_s8'], pmx, pmy),
        _warp_rep(st['I0_s16'], pmx, pmy), _warp_rep(st['I0_s32'], pmx, pmy),
        _warp_rep(st['I0_max3'], pmx, pmy), _warp_rep(st['I0_max7'], pmx, pmy),
        _warp_rep(st['I0_max15'], pmx, pmy), _warp_rep(st['I0_min3'], pmx, pmy),
        _warp_rep(st['I0_std4'], pmx, pmy), _warp_rep(st['I0_std12'], pmx, pmy),
        _warp_rep(st['I0_grad'], pmx, pmy),
        _warp_rep(st['dI_2_s2'], pmx, pmy), _warp_rep(st['dI_2_s6'], pmx, pmy),
        _warp_rep(st['dI_4_s4'], pmx, pmy), _warp_rep(st['dI_4_s12'], pmx, pmy),
        _warp_rep(st['dI_6_s8'], pmx, pmy), _warp_rep(st['dI_8_s12'], pmx, pmy),
        _warp_rep(st['dMax_2'], pmx, pmy), _warp_rep(st['dMax_4'], pmx, pmy),
        _warp_rep(st['ddI_2'], pmx, pmy),
        _warp_rep(st['Im2_s2'], pmx, pmy), _warp_rep(st['Im4_s3'], pmx, pmy),
        _warp_rep(st['I_hist_max_s2'], pmx, pmy),
        _warp_rep(st['spd_s'], pmx, pmy), _warp_rep(st['fdiff_s'], pmx, pmy),
        _warp_rep(st['faccel_s'], pmx, pmy), _warp_rep(st['div_s'], pmx, pmy),
        _warp_rep(st['curl_s'], pmx, pmy), _warp_rep(st['r2_s'], pmx, pmy),
        _warp_rep(st['r4_s'], pmx, pmy),
        oob_flag, oob_dist_n, _R_CENTER, _R_CENTER2, _EDGE_DIST, wr,
    ], axis=0).astype(np.float32)

    bb_all_1 = [_warp_rep(st['B_blurs'][k, 1], pmx, pmy) for k in range(N_THRS)]
    bb_all_3 = [_warp_rep(st['B_blurs'][k, 3], pmx, pmy) for k in range(N_THRS)]
    thr_list = []
    for k in range(N_THRS):
        b0 = st['B0'][k]
        b_main = _warp_rep(b0, pmx, pmy)
        b_core = _warp_rep(b0, pcx, pcy)
        b_steer = _warp_rep(b0, psx, psy)
        b_l2 = _warp_rep(b0, pl2x, pl2y)
        b_l4 = _warp_rep(b0, pl4x, pl4y)
        b_glob = _warp_rep(b0, pgx, pgy)
        b_ens = (b_main + b_core + b_steer + b_l2 + b_l4 + b_glob) * (1.0 / 6.0)
        b_aniso = 0.25 * (
            _warp_rep(b0, pmx + dx_a, pmy + dy_a) + _warp_rep(b0, pmx - dx_a, pmy - dy_a) +
            _warp_rep(b0, pmx + dx_c, pmy + dy_c) + _warp_rep(b0, pmx - dx_c, pmy - dy_c)
        )
        bb0 = _warp_rep(st['B_blurs'][k, 0], pmx, pmy)
        bb1 = bb_all_1[k]
        bb2 = _warp_rep(st['B_blurs'][k, 2], pmx, pmy)
        bb3 = bb_all_3[k]
        bb4 = _warp_rep(st['B_blurs'][k, 4], pmx, pmy)
        db2 = _warp_rep(st['dB_2'][k], pmx, pmy)
        db4 = _warp_rep(st['dB_4'][k], pmx, pmy)
        bage = _warp_rep(st['B_age'][k], pmx, pmy)
        bb_core = _warp_rep(st['B_blurs'][k, 1], pcx, pcy)
        bb_steer = _warp_rep(st['B_blurs'][k, 2], psx, psy)
        prev1 = bb_all_1[k - 1] if k > 0 else np.ones((H, W), dtype=np.float32)
        prev3 = bb_all_3[k - 1] if k > 0 else np.ones((H, W), dtype=np.float32)
        next1 = bb_all_1[k + 1] if k < N_THRS - 1 else np.zeros((H, W), dtype=np.float32)
        next3 = bb_all_3[k + 1] if k < N_THRS - 1 else np.zeros((H, W), dtype=np.float32)
        thr_list.append(np.stack([
            b_main, b_core, b_steer, b_l2, b_l4, b_glob, b_ens, b_aniso,
            bb0, bb1, bb2, bb3, bb4,
            db2, db4, bage,
            bb_core, bb_steer,
            prev1, prev3, next1, next3,
        ], axis=0).astype(np.float32))

    return shared, thr_list, st['global_feats']


N_SHARED = 52
N_THR_SPEC = 22
N_GLOBAL = 24
N_TOTAL = N_SHARED + N_THR_SPEC + N_GLOBAL
