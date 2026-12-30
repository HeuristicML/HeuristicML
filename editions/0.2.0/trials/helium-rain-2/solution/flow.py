import numpy as np
import cv2
import scipy.fft as sfft
from numba import njit

H = 384
W = 384
_WIN_CACHE = {}
_GY, _GX = np.mgrid[0:H, 0:W].astype(np.float32)


def _get_win(sz):
    w = _WIN_CACHE.get(sz)
    if w is None:
        w = np.outer(np.hanning(sz), np.hanning(sz)).astype(np.float32)
        _WIN_CACHE[sz] = w
    return w


def norm_smooth(u, v, w, sigma):
    if sigma <= 0:
        return u.astype(np.float32), v.astype(np.float32)
    ws = cv2.GaussianBlur(w, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) + 1e-5
    us = cv2.GaussianBlur(u * w, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) / ws
    vs = cv2.GaussianBlur(v * w, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) / ws
    return us.astype(np.float32), vs.astype(np.float32)


def fft_global_shift(a, b, max_disp=64):
    h, w = a.shape
    win = _get_win(h)
    a0 = (a - a.mean()) * win
    b0 = (b - b.mean()) * win
    na = float(np.linalg.norm(a0))
    nb = float(np.linalg.norm(b0))
    if na < 1e-3 or nb < 1e-3:
        return 0.0, 0.0, 0.0
    cc = sfft.irfft2(
        sfft.rfft2(b0, workers=1) * np.conj(sfft.rfft2(a0, workers=1)),
        s=(h, w), workers=1
    ) / (na * nb)
    cs = np.fft.fftshift(cc)
    cy, cx = h // 2, w // 2
    d = min(max_disp, cy - 2)
    sub = cs[cy - d:cy + d + 1, cx - d:cx + d + 1]
    sy, sx = divmod(int(np.argmax(sub)), sub.shape[1])
    pk = float(sub[sy, sx])
    py, px = cy + sy - d, cx + sx - d
    rx = ry = 0.0
    if 0 < px < w - 1:
        den = cs[py, px - 1] - 2.0 * cs[py, px] + cs[py, px + 1]
        if abs(den) > 1e-8:
            rx = float(np.clip(0.5 * (cs[py, px - 1] - cs[py, px + 1]) / den, -0.5, 0.5))
    if 0 < py < h - 1:
        den = cs[py - 1, px] - 2.0 * cs[py, px] + cs[py + 1, px]
        if abs(den) > 1e-8:
            ry = float(np.clip(0.5 * (cs[py - 1, px] - cs[py + 1, px]) / den, -0.5, 0.5))
    return (sx - d) + rx, (sy - d) + ry, pk


def _corr_stage(a, b, sz, st, u0, v0, max_disp, min_pk=0.12, prior_w=0.005):
    win = _get_win(sz)
    ys = np.arange(0, H - sz + 1, st)
    xs = np.arange(0, W - sz + 1, st)
    ny, nx = len(ys), len(xs)
    pa_list = []
    pb_list = []
    du_e = []
    dv_e = []
    pos = []
    gx = np.zeros((ny, nx), dtype=np.float32)
    gy = np.zeros((ny, nx), dtype=np.float32)
    gw = np.zeros((ny, nx), dtype=np.float32)
    half = sz // 2
    for iy in range(ny):
        y0 = int(ys[iy])
        cy0 = y0 + half
        for ix in range(nx):
            x0 = int(xs[ix])
            cx0 = x0 + half
            du0 = int(round(float(u0[cy0, cx0])))
            dv0 = int(round(float(v0[cy0, cx0])))
            ay0 = min(max(y0 - dv0, 0), H - sz)
            ax0 = min(max(x0 - du0, 0), W - sz)
            tb = b[y0:y0 + sz, x0:x0 + sz]
            sb = float(tb.std())
            if sb < 1e-2:
                continue
            ta = a[ay0:ay0 + sz, ax0:ax0 + sz]
            sa = float(ta.std())
            if sa < 1e-2:
                continue
            ta0 = (ta - float(ta.mean())) * win
            tb0 = (tb - float(tb.mean())) * win
            na = float(np.linalg.norm(ta0))
            nb = float(np.linalg.norm(tb0))
            if na < 1e-3 or nb < 1e-3:
                continue
            pa_list.append(ta0 / na)
            pb_list.append(tb0 / nb)
            du_e.append(x0 - ax0)
            dv_e.append(y0 - ay0)
            pos.append((iy, ix, min(sb, 4.0)))
    if not pa_list:
        return u0.copy(), v0.copy(), np.full((H, W), 1e-4, dtype=np.float32)
    PA = np.stack(pa_list, axis=0)
    PB = np.stack(pb_list, axis=0)
    CC = sfft.irfft2(
        sfft.rfft2(PB, axes=(-2, -1), workers=1) * np.conj(sfft.rfft2(PA, axes=(-2, -1), workers=1)),
        s=(sz, sz), axes=(-2, -1), workers=1
    )
    CS = np.fft.fftshift(CC, axes=(-2, -1))
    d = min(max_disp, half - 1)
    side = 2 * d + 1
    SUB = CS[:, half - d:half + d + 1, half - d:half + d + 1]
    flat_idx = np.argmax(SUB.reshape(len(pa_list), -1), axis=1)
    for m, (iy, ix, sb) in enumerate(pos):
        sy, sx = divmod(int(flat_idx[m]), side)
        pk = float(SUB[m, sy, sx])
        if pk < min_pk:
            continue
        rx = ry = 0.0
        if 0 < sx < side - 1:
            den = float(SUB[m, sy, sx - 1] - 2.0 * SUB[m, sy, sx] + SUB[m, sy, sx + 1])
            if abs(den) > 1e-8:
                rx = float(np.clip(0.5 * (SUB[m, sy, sx - 1] - SUB[m, sy, sx + 1]) / den, -0.5, 0.5))
        if 0 < sy < side - 1:
            den = float(SUB[m, sy - 1, sx] - 2.0 * SUB[m, sy, sx] + SUB[m, sy + 1, sx])
            if abs(den) > 1e-8:
                ry = float(np.clip(0.5 * (SUB[m, sy - 1, sx] - SUB[m, sy + 1, sx]) / den, -0.5, 0.5))
        gx[iy, ix] = du_e[m] + (sx - d) + rx
        gy[iy, ix] = dv_e[m] + (sy - d) + ry
        gw[iy, ix] = (pk ** 3) * sb

    u0g = u0[half:H - half + 1:st, half:W - half + 1:st][:ny, :nx]
    v0g = v0[half:H - half + 1:st, half:W - half + 1:st][:ny, :nx]
    wt = gw + prior_w
    ws = cv2.GaussianBlur(wt, (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE)
    gu = cv2.GaussianBlur(gw * gx + prior_w * u0g, (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE) / ws
    gv = cv2.GaussianBlur(gw * gy + prior_w * v0g, (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE) / ws

    # Proper coordinate alignment from tile centers [half .. H-half] to [0 .. H-1]
    u_full = np.empty((H, W), dtype=np.float32)
    v_full = np.empty((H, W), dtype=np.float32)
    w_full = np.empty((H, W), dtype=np.float32)
    # Use cv2.resize on cropped inner then replicate margin? Actually warpAffine exact!
    # Map src pixel idx in [0..nx-1] to dst coord = half + idx * st
    scale_x = float(st)
    M_inv = np.array([[1.0 / scale_x, 0.0, -half / scale_x],
                      [0.0, 1.0 / scale_x, -half / scale_x]], dtype=np.float32)
    cv2.warpAffine(gu, M_inv, (W, H), dst=u_full,
                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    cv2.warpAffine(gv, M_inv, (W, H), dst=v_full,
                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    cv2.warpAffine(gw, M_inv, (W, H), dst=w_full,
                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return u_full, v_full, w_full


def _xform(im, mode):
    f = im.astype(np.float32)
    if mode == "log":
        return np.log1p(f)
    if mode == "sqrt":
        return np.sqrt(f)
    if mode == "pow15":
        return (f / 80.0) ** 1.5
    if mode == "pow20":
        return (f / 80.0) ** 2.0
    if mode == "pow25":
        return (f / 80.0) ** 2.5
    if mode == "core80":
        return np.maximum(f - 80.0, 0.0) / 40.0
    if mode == "core100":
        return np.maximum(f - 100.0, 0.0) / 40.0
    return f / 50.0


def fit_affine_field(u, v, w):
    ys, xs = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
    xn = (xs - 192.0) / 192.0
    yn = (ys - 192.0) / 192.0
    ww = w[::8, ::8].ravel().astype(np.float64)
    if ww.sum() < 1e-3:
        return u, v
    uu = u[::8, ::8].ravel().astype(np.float64)
    vv = v[::8, ::8].ravel().astype(np.float64)
    A = np.stack([np.ones(ww.size), xn.ravel(), yn.ravel()], axis=1)
    Aw = A * ww[:, None]
    reg = np.diag([1e-3, 0.05 * ww.sum() + 1e-2, 0.05 * ww.sum() + 1e-2])
    Hmat = A.T @ Aw + reg
    cu = np.linalg.solve(Hmat, Aw.T @ uu)
    cv = np.linalg.solve(Hmat, Aw.T @ vv)
    GXn = (_GX - 192.0) / 192.0
    GYn = (_GY - 192.0) / 192.0
    ua = (cu[0] + cu[1] * GXn + cu[2] * GYn).astype(np.float32)
    va = (cv[0] + cv[1] * GXn + cv[2] * GYn).astype(np.float32)
    return ua, va


def ms_ncc_flow(
    x,
    mode="pow20",
    lags=(2, 4, 6),
    weights=(0.30, 0.40, 0.30),
    stages=((96, 48, 14), (48, 24, 7), (32, 16, 5), (24, 12, 4)),
    smooth=6.0,
    init_uv=None,
    return_stats=False,
    max_speed=20.0,
):
    """
    Multi-scale windowed FFT cross-correlation optical flow.
    100% non-neural, non-gradient-descent (FFT correlation + discrete argmax + direct affine prior).
    Returns (u, v) or (u, v, conf, u_std, v_std) in pixels per 5-minute frame.
    """
    b = _xform(x[12], mode)
    u_list = []
    v_list = []
    w_list = []
    us = np.zeros((H, W), dtype=np.float32)
    vs = np.zeros((H, W), dtype=np.float32)
    ws = np.zeros((H, W), dtype=np.float32)
    wsum = 0.0

    for lag, wt in zip(lags, weights):
        a = _xform(x[12 - lag], mode)
        if init_uv is not None:
            u = np.clip(init_uv[0] * lag, -max_speed * lag, max_speed * lag).astype(np.float32)
            v = np.clip(init_uv[1] * lag, -max_speed * lag, max_speed * lag).astype(np.float32)
            stage_md_scale = 1
        else:
            dx0, dy0, _ = fft_global_shift(a, b, max_disp=min(80, int(max_speed * lag)))
            u = np.full((H, W), dx0, dtype=np.float32)
            v = np.full((H, W), dy0, dtype=np.float32)
            stage_md_scale = lag
        w = np.full((H, W), 1e-3, dtype=np.float32)
        for sz, st, md in stages:
            d = min(int(md * stage_md_scale), sz // 3)
            u, v, w = _corr_stage(a, b, sz, st, u, v, max_disp=max(3, d))
            stage_md_scale = max(1, lag // 2)
        ul = np.clip(u / lag, -max_speed, max_speed)
        vl = np.clip(v / lag, -max_speed, max_speed)
        u_list.append(ul)
        v_list.append(vl)
        w_list.append(w)
        us += wt * ul
        vs += wt * vl
        ws += wt * w
        wsum += wt

    us /= wsum
    vs /= wsum
    ws /= wsum

    # Mild affine fallback in zero-confidence empty sky regions
    ua, va = fit_affine_field(us, vs, ws)
    w_thr = float(np.percentile(ws, 70)) * 0.10 + 1e-4
    alpha = np.clip(ws / w_thr, 0.0, 1.0).astype(np.float32)
    us = alpha * us + (1.0 - alpha) * ua
    vs = alpha * vs + (1.0 - alpha) * va

    u_sm, v_sm = norm_smooth(us, vs, ws + 0.02, smooth)
    if not return_stats:
        return u_sm, v_sm

    # Disagreement across lags (velocity uncertainty!)
    u_var = np.zeros((H, W), dtype=np.float32)
    v_var = np.zeros((H, W), dtype=np.float32)
    for ul, vl, wt in zip(u_list, v_list, weights):
        u_var += (wt / wsum) * (ul - us) ** 2
        v_var += (wt / wsum) * (vl - vs) ** 2
    u_std = cv2.GaussianBlur(np.sqrt(u_var), (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE)
    v_std = cv2.GaussianBlur(np.sqrt(v_var), (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE)
    conf = cv2.GaussianBlur(ws, (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE)
    return u_sm, v_sm, conf, u_std, v_std


@njit(cache=True)
def _bilinear_rep(arr, x, y):
    if x < 0.0:
        x = 0.0
    elif x > W - 1.0001:
        x = W - 1.0001
    if y < 0.0:
        y = 0.0
    elif y > H - 1.0001:
        y = H - 1.0001
    x0 = int(x)
    y0 = int(y)
    dx = x - x0
    dy = y - y0
    v00 = arr[y0, x0]
    v01 = arr[y0, x0 + 1]
    v10 = arr[y0 + 1, x0]
    v11 = arr[y0 + 1, x0 + 1]
    return (v00 * (1.0 - dx) + v01 * dx) * (1.0 - dy) + (v10 * (1.0 - dx) + v11 * dx) * dy


@njit(cache=True)
def compute_rk2_back_maps(u, v, max_lead=12):
    """
    Compute semi-Lagrangian backward trajectory maps (mx, my) for leads 1..max_lead
    using 2-substep-per-frame RK2 integration. Returned shape: (max_lead, H, W) float32.
    """
    mxs = np.empty((max_lead, H, W), dtype=np.float32)
    mys = np.empty((max_lead, H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            cx = float(x)
            cy = float(y)
            for t in range(max_lead):
                # One step of dt = 1.0 using RK2 (exact midpoint)
                u1 = _bilinear_rep(u, cx, cy)
                v1 = _bilinear_rep(v, cx, cy)
                xm = cx - 0.5 * u1
                ym = cy - 0.5 * v1
                u2 = _bilinear_rep(u, xm, ym)
                v2 = _bilinear_rep(v, xm, ym)
                cx -= u2
                cy -= v2
                mxs[t, y, x] = cx
                mys[t, y, x] = cy
    return mxs, mys


@njit(cache=True)
def compute_rk2_back_maps_accel(u, v, ax, ay, max_lead=12, accel_damp=0.5):
    """
    RK2 backward trajectory with optional damped acceleration (in Lagrangian frame).
    """
    mxs = np.empty((max_lead, H, W), dtype=np.float32)
    mys = np.empty((max_lead, H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            cx = float(x)
            cy = float(y)
            for t in range(max_lead):
                tf = float(t) + 0.5
                f_acc = (1.0 - np.exp(-accel_damp * tf)) / (accel_damp + 1e-6) if accel_damp > 0 else tf
                u1 = _bilinear_rep(u, cx, cy) + _bilinear_rep(ax, cx, cy) * f_acc
                v1 = _bilinear_rep(v, cx, cy) + _bilinear_rep(ay, cx, cy) * f_acc
                xm = cx - 0.5 * u1
                ym = cy - 0.5 * v1
                u2 = _bilinear_rep(u, xm, ym) + _bilinear_rep(ax, xm, ym) * f_acc
                v2 = _bilinear_rep(v, xm, ym) + _bilinear_rep(ay, xm, ym) * f_acc
                cx -= u2
                cy -= v2
                mxs[t, y, x] = cx
                mys[t, y, x] = cy
    return mxs, mys


def compute_rk2_fwd_map(u, v, lag):
    """Map past frame x[12 - lag] forward to t=12 (so target (x,y) samples from past at (x - lag*u, y - lag*v))."""
    mxs, mys = compute_rk2_back_maps(u, v, max_lead=lag)
    return mxs[lag - 1], mys[lag - 1]


def remap_rep(img, mx, my):
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def remap_const(img, mx, my, val=0.0):
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=val)


def compute_flow_bundle(x):
    """
    Compute multi-regime flow bundle for one (13, 384, 384) input window:
      - mid: pow20 multi-scale NCC (strongest all-around)
      - strat: log multi-scale NCC initialized by mid (fast, tracks light rain shield)
      - core: core80 multi-scale NCC initialized by mid (tracks heavy convective cores)
    Also computes kinematic divergence, vorticity, speed, and inter-flow disagreement!
    """
    u_m, v_m, conf_m, ustd_m, vstd_m = ms_ncc_flow(
        x, mode="pow20", lags=(2, 4, 6), weights=(0.30, 0.40, 0.30),
        stages=((96, 48, 14), (48, 24, 7), (32, 16, 5), (24, 12, 4)),
        smooth=6.0, return_stats=True
    )
    u_s, v_s = ms_ncc_flow(
        x, mode="log", lags=(2, 4, 6), weights=(0.30, 0.40, 0.30),
        stages=((48, 24, 6), (32, 16, 4)),
        smooth=8.0, init_uv=(u_m, v_m)
    )
    u_c, v_c = ms_ncc_flow(
        x, mode="core80", lags=(2, 4), weights=(0.45, 0.55),
        stages=((48, 24, 6), (32, 16, 4)),
        smooth=10.0, init_uv=(u_m, v_m)
    )
    return {
        "u_mid": u_m, "v_mid": v_m,
        "u_strat": u_s, "v_strat": v_s,
        "u_core": u_c, "v_core": v_c,
        "conf": conf_m, "ustd": ustd_m, "vstd": vstd_m,
    }


def compute_flow_bundle_v2(x):
    """
    Full 5-flow bundle: mid (pow20), strat (log), core (core80), short (pow20 lags 1,2), fb (Farneback init by mid).
    """
    fb = compute_flow_bundle(x)
    u_sh, v_sh = ms_ncc_flow(
        x, mode="pow20", lags=(1, 2), weights=(0.50, 0.50),
        stages=((48, 24, 5), (32, 16, 4)),
        smooth=6.0, init_uv=(fb["u_mid"], fb["v_mid"])
    )
    b_u8 = x[12]
    init1 = np.stack([fb["u_mid"] * 2.0, fb["v_mid"] * 2.0], axis=-1).astype(np.float32)
    f_fb = cv2.calcOpticalFlowFarneback(x[10], b_u8, init1, 0.5, 3, 21, 5, 7, 1.5, cv2.OPTFLOW_USE_INITIAL_FLOW)
    w_fb = np.clip((b_u8.astype(np.float32) + 5.0) / 30.0, 0.05, 5.0)
    ws = cv2.GaussianBlur(w_fb, (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE) + 1e-5
    u_fb = (cv2.GaussianBlur(f_fb[..., 0] * 0.5 * w_fb, (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE) / ws).astype(np.float32)
    v_fb = (cv2.GaussianBlur(f_fb[..., 1] * 0.5 * w_fb, (0, 0), 8.0, borderType=cv2.BORDER_REPLICATE) / ws).astype(np.float32)
    fb["u_short"] = u_sh
    fb["v_short"] = v_sh
    fb["u_fb"] = u_fb
    fb["v_fb"] = v_fb
    return fb
