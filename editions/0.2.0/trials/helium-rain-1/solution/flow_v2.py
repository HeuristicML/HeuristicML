import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
from numba import njit, prange
import flow

_GRID_CACHE_V2 = {}


def _build_grid_laplacian_exact(ny, nx, alpha, beta):
    return flow._build_grid_laplacian(ny, nx, alpha, beta)


def estimate_pair_flow_v2(a_img, b_img, mode='soft', sigma=1.2, lag=4,
                          init_flow=None, max_speed=14.0, levels=None,
                          return_diag=False, asc=0.08, bsc=0.04):
    """
    Multi-scale block-match + structure-tensor LK flow solved via exact SPD sparse solve.
    Tracks total-flow smoothness across levels.
    Returns flow (384,384,2) per 1 step, global (gx, gy, gconf), and optional local residual diag.
    """
    h, w = a_img.shape
    a = flow.preprocess_frame(a_img, mode=mode, sigma=sigma)
    b = flow.preprocess_frame(b_img, mode=mode, sigma=sigma)

    if init_flow is None:
        gx, gy, gconf = flow.global_shift_fft(a, b, max_shift=min(60, int(max_speed * lag) + 2))
        gspd = float(np.hypot(gx, gy))
        if gspd > max_speed * lag:
            sc = (max_speed * lag) / gspd
            gx *= sc
            gy *= sc
        ux = np.full((h, w), gx, dtype=np.float32)
        uy = np.full((h, w), gy, dtype=np.float32)
    else:
        ux = (init_flow[..., 0] * float(lag)).astype(np.float32).copy()
        uy = (init_flow[..., 1] * float(lag)).astype(np.float32).copy()
        gx = float(np.median(ux))
        gy = float(np.median(uy))
        gconf = 1.0

    if levels is None:
        r1 = min(14, max(6, 4 + 2 * lag))
        levels = [
            (48, 48, r1, 4, 1.5 * asc, 3.0 * bsc, 0.05, 0.0),
            (24, 32, 6,  3, 2.5 * asc, 4.0 * bsc, 0.03, 600.0),
            (12, 20, 4,  2, 4.0 * asc, 6.0 * bsc, 0.02, 2000.0),
            (8,  12, 2,  1, 6.0 * asc, 8.0 * bsc, 0.01, 5000.0),
        ]

    aw = np.empty_like(a)
    for step, hw, rad, sev, alpha, beta, gamma, lk_w in levels:
        ny = max(3, int(round((h - 1) / step)) + 1)
        nx = max(3, int(round((w - 1) / step)) + 1)
        ys = np.rint(np.linspace(0, h - 1, ny)).astype(np.int32)
        xs = np.rint(np.linspace(0, w - 1, nx)).astype(np.int32)

        flow._warp_bilinear_numba(a, ux, uy, aw)
        if rad > 0:
            du, dv, wt = flow._block_match_ncc_numba(aw, b, ys, xs, hw, rad, sev)
            du = np.clip(du, -rad, rad)
            dv = np.clip(dv, -rad, rad)
        else:
            du = np.zeros((ny, nx), dtype=np.float32)
            dv = np.zeros((ny, nx), dtype=np.float32)
            wt = np.zeros((ny, nx), dtype=np.float32)

        u_cur = ux[np.ix_(ys, xs)]
        v_cur = uy[np.ix_(ys, xs)]

        if lk_w > 0.0:
            Gxx, Gxy, Gyy, bx, by = flow._structure_tensor_lk_numba(aw, b, ys, xs, hw)
        else:
            Gxx = Gxy = Gyy = bx = by = None

        # Exact total-flow smoothness: solve for total (u_new, v_new) where obs is (u_cur + du)
        u_obs = u_cur + du
        v_obs = v_cur + dv
        if lk_w > 0.0:
            # LK equation: G * (v_new - v_cur) = b_rhs  =>  G * v_new = b_rhs + G * v_cur
            bx = bx + Gxx * u_cur + Gxy * v_cur
            by = by + Gxy * u_cur + Gyy * v_cur
        u_prior = np.full((ny, nx), gx, dtype=np.float32)
        v_prior = np.full((ny, nx), gy, dtype=np.float32)
        u_new, v_new = flow._solve_grid_flow(
            u_obs, v_obs, wt, u_prior, v_prior,
            alpha=alpha, beta=beta, gamma=gamma,
            Gxx=Gxx, Gxy=Gxy, Gyy=Gyy, bx=bx, by=by, lk_weight=lk_w
        )
        # Upsample delta (u_new - u_cur) to keep smooth interpolation between levels
        ru_full = cv2.resize((u_new - u_cur), (w, h), interpolation=cv2.INTER_LINEAR)
        rv_full = cv2.resize((v_new - v_cur), (w, h), interpolation=cv2.INTER_LINEAR)
        ux += ru_full
        uy += rv_full
        spd = np.hypot(ux, uy)
        cap = max_speed * lag
        over = spd > cap
        if over.any():
            sc = cap / np.maximum(spd, 1e-6)
            ux = np.where(over, ux * sc, ux)
            uy = np.where(over, uy * sc, uy)

    out_flow = np.stack([ux / float(lag), uy / float(lag)], axis=-1).astype(np.float32)
    if return_diag:
        # Compute per-pixel warped residual between a and b using final flow
        flow._warp_bilinear_numba(a, ux, uy, aw)
        resid = np.abs(b - aw).astype(np.float32)
        return out_flow, (gx / float(lag), gy / float(lag), gconf), resid
    return out_flow, (gx / float(lag), gy / float(lag), gconf)


def estimate_flow_bundle(seq):
    """
    Estimate rich physically-diverse optical flow bundle from 13-frame input sequence (13, 384, 384).
    Handles blank/dropped frames via repair_zero_frames before calling.
    Returns dict with:
      flow_main: composite smooth+fine motion (0.40*lag2 + 0.60*lag4, soft mode)
      flow_steer: heavily smoothed steering motion (global+coarse, capturing stratiform shield)
      flow_core: convective core motion (core mode >=65, refined from flow_main)
      flow_prev: earlier velocity (t-6 -> t-2, lag4) to measure acceleration/turning
      global_v: (vx, vy, conf)
      resid_lag2, resid_lag4: local warping residual magnitude (normalized [0,1])
      flow_diff: |flow_lag2 - flow_lag4|
      flow_accel: |flow_lag4 - flow_prev|
      div, curl: divergence and vorticity of flow_main
    """
    # Check empty input
    if seq[-1].sum() == 0:
        z = np.zeros((384, 384, 2), dtype=np.float32)
        z1 = np.zeros((384, 384), dtype=np.float32)
        return {
            'flow_main': z, 'flow_lag2': z, 'flow_lag4': z, 'flow_steer': z,
            'flow_core': z, 'flow_prev': z, 'global_v': (0.0, 0.0, 0.0),
            'resid_lag2': z1, 'resid_lag4': z1, 'flow_diff': z1, 'flow_accel': z1,
            'div': z1, 'curl': z1, 'speed_main': z1,
        }

    # Estimate lag4 first (highest SNR!)
    f4, g4, r4 = estimate_pair_flow_v2(seq[-5], seq[-1], mode='soft', lag=4,
                                       asc=0.08, bsc=0.04, return_diag=True)
    # Initialize lag2 from f4 (skips coarse search, much faster & outlier-free!)
    lv_fast = [
        (24, 32, 4, 3, 2.5 * 0.08, 4.0 * 0.04, 0.03, 600.0),
        (12, 20, 3, 2, 4.0 * 0.08, 6.0 * 0.04, 0.02, 2000.0),
        (8,  12, 2, 1, 6.0 * 0.08, 8.0 * 0.04, 0.01, 5000.0),
    ]
    f2, g2, r2 = estimate_pair_flow_v2(seq[-3], seq[-1], mode='soft', lag=2,
                                       init_flow=f4, levels=lv_fast, return_diag=True)

    f_main = (0.40 * f2 + 0.60 * f4).astype(np.float32)

    # Heavy steering wind: heavily blurred f4 + global anchor
    gx, gy = float(g4[0]), float(g4[1])
    f_steer = np.empty_like(f_main)
    f_steer[..., 0] = 0.70 * cv2.GaussianBlur(f_main[..., 0], (0, 0), 36.0) + 0.30 * gx
    f_steer[..., 1] = 0.70 * cv2.GaussianBlur(f_main[..., 1], (0, 0), 36.0) + 0.30 * gy

    # Convective core flow (only run if heavy cores exist)
    if (seq[-1] >= 74).sum() > 200 and (seq[-5] >= 74).sum() > 200:
        lv_core = [
            (24, 32, 4, 3, 2.5 * 0.15, 4.0 * 0.05, 0.05, 1000.0),
            (12, 20, 3, 2, 4.0 * 0.15, 6.0 * 0.05, 0.03, 3000.0),
        ]
        f_core, _ = estimate_pair_flow_v2(seq[-5], seq[-1], mode='core', lag=4,
                                          init_flow=f_main, levels=lv_core)
    else:
        f_core = f_main.copy()

    # Earlier lag4 flow (t-8 -> t-4) to measure acceleration / turning / stability
    lv_prev = [
        (24, 32, 5, 3, 2.5 * 0.10, 4.0 * 0.05, 0.04, 600.0),
        (12, 20, 3, 2, 4.0 * 0.10, 6.0 * 0.05, 0.02, 2000.0),
    ]
    f_prev, _ = estimate_pair_flow_v2(seq[-9], seq[-5], mode='soft', lag=4,
                                      init_flow=f_main, levels=lv_prev)

    # Diagnostics
    flow_diff = np.hypot(f2[..., 0] - f4[..., 0], f2[..., 1] - f4[..., 1]).astype(np.float32)
    flow_accel = np.hypot(f4[..., 0] - f_prev[..., 0], f4[..., 1] - f_prev[..., 1]).astype(np.float32)
    speed_main = np.hypot(f_main[..., 0], f_main[..., 1]).astype(np.float32)

    # Divergence and vorticity of smoothed f_main (scale=4px)
    sm_u = cv2.GaussianBlur(f_main[..., 0], (0, 0), 4.0)
    sm_v = cv2.GaussianBlur(f_main[..., 1], (0, 0), 4.0)
    dux = cv2.Sobel(sm_u, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    duy = cv2.Sobel(sm_u, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    dvx = cv2.Sobel(sm_v, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    dvy = cv2.Sobel(sm_v, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    div = (dux + dvy).astype(np.float32)
    curl = (dvx - duy).astype(np.float32)

    return {
        'flow_main': f_main,
        'flow_lag2': f2,
        'flow_lag4': f4,
        'flow_steer': f_steer,
        'flow_core': f_core,
        'flow_prev': f_prev,
        'global_v': g4,
        'resid_lag2': r2,
        'resid_lag4': r4,
        'flow_diff': flow_diff,
        'flow_accel': flow_accel,
        'div': div,
        'curl': curl,
        'speed_main': speed_main,
    }


def estimate_flow_sequence_bundle(seq):
    """
    Also useful for computing historical Lagrangian trajectory: returns flow_main
    and backward maps from frame -1 to historical frames -2..-13?
    Using stationary -flow_main (or -flow_prev) backward maps gives fast Lagrangian history!
    """
    return estimate_flow_bundle(seq)
