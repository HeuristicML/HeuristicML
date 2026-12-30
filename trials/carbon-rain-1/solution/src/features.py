import numpy as np
import numba as nb

THRESHOLDS = np.array([16.0, 74.0, 133.0, 160.0, 181.0, 219.0], dtype=np.float32)

@nb.njit(fastmath=True)
def tent_blur(img, r):
    if r <= 0:
        return img.copy()
    H, W = img.shape
    b1 = np.empty((H, W), dtype=np.float32)
    b2 = np.empty((H, W), dtype=np.float32)
    inv_w = np.float32(1.0 / (2 * r + 1))
    for p in range(2):
        src = img if p == 0 else b1
        dst = b1 if p == 0 else b2
        for y in range(H):
            s = np.float32(r + 1) * src[y, 0]
            for x in range(1, r + 1):
                ix = x if x < W else W - 1
                s += src[y, ix]
            for x in range(W):
                dst[y, x] = s * inv_w
                i_rem = x - r if x - r > 0 else 0
                i_add = x + r + 1 if x + r + 1 < W else W - 1
                s += src[y, i_add] - src[y, i_rem]
    out = np.empty((H, W), dtype=np.float32)
    for p in range(2):
        src = b2 if p == 0 else b1
        dst = b1 if p == 0 else out
        for x in range(W):
            s = np.float32(r + 1) * src[0, x]
            for y in range(1, r + 1):
                iy = y if y < H else H - 1
                s += src[iy, x]
            for y in range(H):
                dst[y, x] = s * inv_w
                i_rem = y - r if y - r > 0 else 0
                i_add = y + r + 1 if y + r + 1 < H else H - 1
                s += src[i_add, x] - src[i_rem, x]
    return out

@nb.njit(fastmath=True)
def downsample_2x(img):
    H, W = img.shape
    h2, w2 = H // 2, W // 2
    out = np.empty((h2, w2), dtype=np.float32)
    for y in range(h2):
        for x in range(w2):
            out[y, x] = 0.25 * (img[2*y, 2*x] + img[2*y, 2*x+1] + img[2*y+1, 2*x] + img[2*y+1, 2*x+1])
    return out

@nb.njit(fastmath=True)
def upsample_2x(img, scale_val):
    h2, w2 = img.shape
    H, W = h2 * 2, w2 * 2
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        sy = 0.5 * (y - 0.5)
        if sy < 0.0: sy = 0.0
        elif sy > h2 - 1.001: sy = h2 - 1.001
        y0 = int(sy)
        dy = sy - y0
        y1 = y0 + 1 if y0 + 1 < h2 else y0
        for x in range(W):
            sx = 0.5 * (x - 0.5)
            if sx < 0.0: sx = 0.0
            elif sx > w2 - 1.001: sx = w2 - 1.001
            x0 = int(sx)
            dx = sx - x0
            x1 = x0 + 1 if x0 + 1 < w2 else x0
            v = ((1.0 - dy)*((1.0 - dx)*img[y0, x0] + dx*img[y0, x1]) +
                 dy*((1.0 - dx)*img[y1, x0] + dx*img[y1, x1]))
            out[y, x] = scale_val * v
    return out

@nb.njit(fastmath=True)
def upsample_3x(img):
    """Exact zero-phase-shift 3x bilinear upsample for centers at 1::3 (3*i + 1)."""
    h3, w3 = img.shape
    H, W = h3 * 3, w3 * 3
    out = np.empty((H, W), dtype=np.float32)
    inv3 = np.float32(1.0 / 3.0)
    for y in range(H):
        sy = (y - 1.0) * inv3
        if sy < 0.0: sy = 0.0
        elif sy > h3 - 1.001: sy = h3 - 1.001
        y0 = int(sy)
        dy = sy - y0
        y1 = y0 + 1 if y0 + 1 < h3 else y0
        for x in range(W):
            sx = (x - 1.0) * inv3
            if sx < 0.0: sx = 0.0
            elif sx > w3 - 1.001: sx = w3 - 1.001
            x0 = int(sx)
            dx = sx - x0
            x1 = x0 + 1 if x0 + 1 < w3 else x0
            out[y, x] = ((1.0 - dy)*((1.0 - dx)*img[y0, x0] + dx*img[y0, x1]) +
                         dy*((1.0 - dx)*img[y1, x0] + dx*img[y1, x1]))
    return out

@nb.njit(fastmath=True)
def multiscale_blur(img, sigma):
    if sigma <= 5.0:
        r = max(1, int(round(sigma * 1.22)))
        return tent_blur(img, r)
    elif sigma <= 16.0:
        d2 = downsample_2x(img)
        r = max(1, int(round(sigma * 0.5 * 1.22)))
        return upsample_2x(tent_blur(d2, r), 1.0)
    else:
        d4 = downsample_2x(downsample_2x(img))
        r = max(1, int(round(sigma * 0.25 * 1.22)))
        return upsample_2x(upsample_2x(tent_blur(d4, r), 1.0), 1.0)

@nb.njit(fastmath=True)
def max_filter_2d(img, radius):
    H, W = img.shape
    tmp = np.empty((H, W), dtype=np.float32)
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            x0 = x - radius if x - radius > 0 else 0
            x1 = x + radius + 1 if x + radius + 1 < W else W
            m = img[y, x0]
            for ix in range(x0 + 1, x1):
                if img[y, ix] > m:
                    m = img[y, ix]
            tmp[y, x] = m
    for y in range(H):
        y0 = y - radius if y - radius > 0 else 0
        y1 = y + radius + 1 if y + radius + 1 < H else H
        for x in range(W):
            m = tmp[y0, x]
            for iy in range(y0 + 1, y1):
                if tmp[iy, x] > m:
                    m = tmp[iy, x]
            out[y, x] = m
    return out

@nb.njit(fastmath=True)
def bilinear_warp_2d(img, flow_y, flow_x, scale_dt):
    H, W = img.shape
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            sy = y - scale_dt * flow_y[y, x]
            sx = x - scale_dt * flow_x[y, x]
            if sy < 0.0: sy = 0.0
            elif sy > H - 1.001: sy = H - 1.001
            if sx < 0.0: sx = 0.0
            elif sx > W - 1.001: sx = W - 1.001
            y0 = int(sy)
            x0 = int(sx)
            dy = sy - y0
            dx = sx - x0
            y1 = y0 + 1 if y0 + 1 < H else y0
            x1 = x0 + 1 if x0 + 1 < W else x0
            out[y, x] = ((1.0 - dy)*((1.0 - dx)*img[y0, x0] + dx*img[y0, x1]) +
                         dy*((1.0 - dx)*img[y1, x0] + dx*img[y1, x1]))
    return out

@nb.njit(fastmath=True)
def compute_lk_terms(I_ref, I_warped, dt_lag):
    H, W = I_ref.shape
    Jyy = np.zeros((H, W), dtype=np.float32)
    Jyx = np.zeros((H, W), dtype=np.float32)
    Jxx = np.zeros((H, W), dtype=np.float32)
    Jyt = np.zeros((H, W), dtype=np.float32)
    Jxt = np.zeros((H, W), dtype=np.float32)
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            gy = 0.25 * ((I_warped[y+1, x] - I_warped[y-1, x]) + (I_ref[y+1, x] - I_ref[y-1, x])) * dt_lag
            gx = 0.25 * ((I_warped[y, x+1] - I_warped[y, x-1]) + (I_ref[y, x+1] - I_ref[y, x-1])) * dt_lag
            it = I_warped[y, x] - I_ref[y, x]
            Jyy[y, x] = gy * gy
            Jyx[y, x] = gy * gx
            Jxx[y, x] = gx * gx
            Jyt[y, x] = gy * it
            Jxt[y, x] = gx * it
    return Jyy, Jyx, Jxx, Jyt, Jxt

def fft_global_shift(f_prev, f_curr, max_shift=24):
    H, W = f_prev.shape
    wy = np.hanning(H).astype(np.float32)[:, None]
    wx = np.hanning(W).astype(np.float32)[None, :]
    win = wy * wx
    a = (f_prev.astype(np.float32) - f_prev.mean()) * win
    b = (f_curr.astype(np.float32) - f_curr.mean()) * win
    if np.std(a) < 1e-3 or np.std(b) < 1e-3:
        return 0.0, 0.0
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cross = fb * np.conj(fa)
    denom = np.abs(cross) + 1e-3 * np.max(np.abs(cross)) + 1e-8
    corr = np.fft.fftshift(np.fft.irfft2(cross / denom, s=(H, W)))
    cy, cx = H // 2, W // 2
    sub = corr[cy - max_shift:cy + max_shift + 1, cx - max_shift:cx + max_shift + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dy = float(iy - max_shift)
    dx = float(ix - max_shift)
    if 0 < iy < sub.shape[0] - 1:
        dn = sub[iy-1, ix] - 2*sub[iy, ix] + sub[iy+1, ix]
        if abs(dn) > 1e-8:
            dy += 0.5 * (sub[iy-1, ix] - sub[iy+1, ix]) / dn
    if 0 < ix < sub.shape[1] - 1:
        dn = sub[iy, ix-1] - 2*sub[iy, ix] + sub[iy, ix+1]
        if abs(dn) > 1e-8:
            dx += 0.5 * (sub[iy, ix-1] - sub[iy, ix+1]) / dn
    return dy, dx

def _solve_pyramid_lk(pyrs, pairs, g_vy, g_vx, finest_lv=0, win_fine=7, reg_fine=55.0):
    n_levels = 5
    scale0 = 2 ** (n_levels - 1)
    h0, w0 = pyrs[12][-1].shape
    vy = np.full((h0, w0), g_vy / scale0, dtype=np.float32)
    vx = np.full((h0, w0), g_vx / scale0, dtype=np.float32)

    for lv in range(n_levels - 1, finest_lv - 1, -1):
        H, W = pyrs[12][lv].shape
        if lv < n_levels - 1:
            vy = upsample_2x(vy, 2.0)
            vx = upsample_2x(vx, 2.0)
        vy_prior = tent_blur(vy, 4)
        vx_prior = tent_blur(vx, 4)

        win_r = 3 if lv >= 2 else (5 if lv == 1 else win_fine)
        reg = (reg_fine * 0.36) if lv >= 2 else ((reg_fine * 0.64) if lv == 1 else reg_fine)
        for _ in range(3):
            Syy = np.zeros((H, W), dtype=np.float32)
            Syx = np.zeros((H, W), dtype=np.float32)
            Sxx = np.zeros((H, W), dtype=np.float32)
            Syt = np.zeros((H, W), dtype=np.float32)
            Sxt = np.zeros((H, W), dtype=np.float32)
            for t0, t1, wp in pairs:
                dt = float(t1 - t0)
                if lv >= 3 and dt > 4:
                    continue
                I_ref = pyrs[t1][lv]
                I_warp = bilinear_warp_2d(pyrs[t0][lv], vy, vx, dt)
                jyy, jyx, jxx, jyt, jxt = compute_lk_terms(I_ref, I_warp, dt)
                inv_w = np.float32(wp / (dt * dt))
                Syy += inv_w * jyy
                Syx += inv_w * jyx
                Sxx += inv_w * jxx
                Syt += inv_w * jyt
                Sxt += inv_w * jxt

            Syy = tent_blur(Syy, win_r)
            Syx = tent_blur(Syx, win_r)
            Sxx = tent_blur(Sxx, win_r)
            Syt = tent_blur(Syt, win_r)
            Sxt = tent_blur(Sxt, win_r)

            by = Syt + reg * (vy_prior - vy)
            bx = Sxt + reg * (vx_prior - vx)
            A11 = Syy + reg
            A12 = Syx
            A22 = Sxx + reg
            det = A11 * A22 - A12 * A12
            vy = vy + np.clip((A22 * by - A12 * bx) / det, -2.0, 2.0)
            vx = vx + np.clip((A11 * bx - A12 * by) / det, -2.0, 2.0)

        conf = Syy + Sxx
        fill_sig = 6.0 if lv >= 2 else (12.0 if lv == 1 else 20.0)
        tot_c = float(np.sum(conf))
        if tot_c > 1e-2:
            mean_vy = float(np.sum(conf * vy)) / tot_c
            mean_vx = float(np.sum(conf * vx)) / tot_c
        else:
            mean_vy = g_vy / (2 ** lv)
            mean_vx = g_vx / (2 ** lv)
        c_sm = multiscale_blur(conf, fill_sig) + 1e-2
        vy_fill = (multiscale_blur(conf * vy, fill_sig) + 1e-2 * mean_vy) / c_sm
        vx_fill = (multiscale_blur(conf * vx, fill_sig) + 1e-2 * mean_vx) / c_sm
        alpha = conf / (conf + 25.0)
        vy = alpha * vy + (1.0 - alpha) * vy_fill
        vx = alpha * vx + (1.0 - alpha) * vx_fill

    if finest_lv == 1:
        vy = upsample_2x(vy, 2.0)
        vx = upsample_2x(vx, 2.0)
        conf = upsample_2x(conf, 1.0)
    return vy, vx, conf

def estimate_triple_flow(frames_uint8):
    dy1, dx1 = fft_global_shift(frames_uint8[11], frames_uint8[12], max_shift=20)
    dy2, dx2 = fft_global_shift(frames_uint8[10], frames_uint8[12], max_shift=32)
    dy3, dx3 = fft_global_shift(frames_uint8[8], frames_uint8[12], max_shift=48)
    g_vy = float(np.median([dy1, 0.5 * dy2, 0.25 * dy3]))
    g_vx = float(np.median([dx1, 0.5 * dx2, 0.25 * dx3]))

    # 1. Full-resolution 1-km Convective Core Flow (raw VIL, t=6..12)
    core_idxs = [6, 8, 9, 10, 11, 12]
    core_pairs = [(11, 12, 1.0), (10, 12, 0.90), (9, 12, 0.70), (8, 11, 0.55), (6, 10, 0.40)]
    pyrs_c = {idx: [tent_blur(frames_uint8[idx].astype(np.float32), 1)] for idx in core_idxs}
    for idx in core_idxs:
        for _ in range(1, 5):
            pyrs_c[idx].append(downsample_2x(tent_blur(pyrs_c[idx][-1], 1)))
    vy_c, vx_c, conf_c = _solve_pyramid_lk(pyrs_c, core_pairs, g_vy, g_vx, finest_lv=0, win_fine=7, reg_fine=55.0)

    # 2. 45-minute Sqrt(VIL) Storm Envelope Flow (t=3..12)
    env_idxs = [3, 5, 7, 9, 10, 11, 12]
    env_pairs = [(11, 12, 1.0), (10, 12, 0.95), (9, 12, 0.80), (7, 11, 0.65), (5, 10, 0.50), (3, 9, 0.35)]
    pyrs_e = {}
    for idx in env_idxs:
        sq = np.sqrt(frames_uint8[idx].astype(np.float32) * 255.0).astype(np.float32)
        pyrs_e[idx] = [tent_blur(sq, 1)]
        for _ in range(1, 5):
            pyrs_e[idx].append(downsample_2x(tent_blur(pyrs_e[idx][-1], 1)))
    vy_e, vx_e, conf_e = _solve_pyramid_lk(pyrs_e, env_pairs, g_vy, g_vx, finest_lv=1, win_fine=7, reg_fine=65.0)

    # 3. Rigid 34-km Deep Mesoscale Steering Flow
    conf_tot = 0.5 * conf_c + 0.5 * conf_e
    c_meso = multiscale_blur(conf_tot, 34.0) + 1e-2
    vy_meso = (multiscale_blur(conf_tot * (0.5*vy_c + 0.5*vy_e), 34.0) + 1e-2 * g_vy) / c_meso
    vx_meso = (multiscale_blur(conf_tot * (0.5*vx_c + 0.5*vx_e), 34.0) + 1e-2 * g_vx) / c_meso
    return vy_c, vx_c, vy_e, vx_e, vy_meso, vx_meso

@nb.njit(fastmath=True)
def step_departure_coords(dep_y, dep_x, vy, vx):
    H, W = vy.shape
    new_y = np.empty((H, W), dtype=np.float32)
    new_x = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            sy = y - vy[y, x]
            sx = x - vx[y, x]
            if sy < 0.0:
                ody = sy
                sy_c = 0.0
            elif sy > H - 1.001:
                ody = sy - (H - 1.001)
                sy_c = H - 1.001
            else:
                ody = 0.0
                sy_c = sy
            if sx < 0.0:
                odx = sx
                sx_c = 0.0
            elif sx > W - 1.001:
                odx = sx - (W - 1.001)
                sx_c = W - 1.001
            else:
                odx = 0.0
                sx_c = sx
            y0 = int(sy_c)
            x0 = int(sx_c)
            dy = sy_c - y0
            dx = sx_c - x0
            y1 = y0 + 1 if y0 + 1 < H else y0
            x1 = x0 + 1 if x0 + 1 < W else x0
            new_y[y, x] = ((1.0 - dy)*((1.0 - dx)*dep_y[y0, x0] + dx*dep_y[y0, x1]) +
                           dy*((1.0 - dx)*dep_y[y1, x0] + dx*dep_y[y1, x1])) + ody
            new_x[y, x] = ((1.0 - dy)*((1.0 - dx)*dep_x[y0, x0] + dx*dep_x[y0, x1]) +
                           dy*((1.0 - dx)*dep_x[y1, x0] + dx*dep_x[y1, x1])) + odx
    return new_y, new_x

@nb.njit(fastmath=True)
def cubic_weight(t):
    t2 = t * t
    t3 = t2 * t
    return (-0.5*t + t2 - 0.5*t3, 1.0 - 2.5*t2 + 1.5*t3, 0.5*t + 2.0*t2 - 1.5*t3, -0.5*t2 + 0.5*t3)

@nb.njit(fastmath=True)
def eval_bicubic_point(img, sy, sx):
    H, W = img.shape
    if sy < 0.0: sy = 0.0
    elif sy > H - 1.001: sy = H - 1.001
    if sx < 0.0: sx = 0.0
    elif sx > W - 1.001: sx = W - 1.001
    y0 = int(sy)
    x0 = int(sx)
    dy = sy - y0
    dx = sx - x0
    if y0 < 1 or y0 >= H - 2 or x0 < 1 or x0 >= W - 2:
        y1 = y0 + 1 if y0 + 1 < H else y0
        x1 = x0 + 1 if x0 + 1 < W else x0
        return ((1.0 - dy)*((1.0 - dx)*img[y0, x0] + dx*img[y0, x1]) +
                dy*((1.0 - dx)*img[y1, x0] + dx*img[y1, x1]))
    wy0, wy1, wy2, wy3 = cubic_weight(dy)
    wx0, wx1, wx2, wx3 = cubic_weight(dx)
    wy_a = (wy0, wy1, wy2, wy3)
    val = 0.0
    for j in range(4):
        ry = y0 - 1 + j
        val += wy_a[j] * (wx0*img[ry, x0-1] + wx1*img[ry, x0] + wx2*img[ry, x0+1] + wx3*img[ry, x0+2])
    c00, c01, c10, c11 = img[y0, x0], img[y0, x0+1], img[y0+1, x0], img[y0+1, x0+1]
    cmin = min(min(c00, c01), min(c10, c11))
    cmax = max(max(c00, c01), max(c10, c11))
    if val < cmin: val = cmin
    elif val > cmax: val = cmax
    return val

@nb.njit(inline='always', fastmath=True)
def eval_bilinear_clamped(img, sy, sx, H, W):
    if sy < 0.0: sy = 0.0
    elif sy > H - 1.001: sy = H - 1.001
    if sx < 0.0: sx = 0.0
    elif sx > W - 1.001: sx = W - 1.001
    y0 = int(sy)
    x0 = int(sx)
    dy = sy - y0
    dx = sx - x0
    y1 = y0 + 1 if y0 + 1 < H else y0
    x1 = x0 + 1 if x0 + 1 < W else x0
    return ((1.0 - dy)*((1.0 - dx)*img[y0, x0] + dx*img[y0, x1]) +
            dy*((1.0 - dx)*img[y1, x0] + dx*img[y1, x1]))

def build_t0_cubes(frames_uint8, vy, vx, vye, vxe, vym, vxm):
    I0 = frames_uint8[12].astype(np.float32)
    I0_sm2 = tent_blur(I0, 2)

    Im1 = bilinear_warp_2d(frames_uint8[11].astype(np.float32), vy, vx, 1.0)
    Im2 = bilinear_warp_2d(frames_uint8[10].astype(np.float32), vy, vx, 2.0)
    Im3 = bilinear_warp_2d(frames_uint8[9].astype(np.float32), 0.75*vy + 0.25*vye, 0.75*vx + 0.25*vxe, 3.0)
    Im6 = bilinear_warp_2d(frames_uint8[6].astype(np.float32), 0.35*vy + 0.65*vye, 0.35*vx + 0.65*vxe, 6.0)
    Im9 = bilinear_warp_2d(frames_uint8[3].astype(np.float32), 0.30*vye + 0.70*vym, 0.30*vxe + 0.70*vxm, 9.0)
    Im12 = bilinear_warp_2d(frames_uint8[0].astype(np.float32), 0.20*vye + 0.80*vym, 0.20*vxe + 0.80*vxm, 12.0)

    m12 = float(np.mean(np.exp((I0 - 160.0) / 42.0)))
    m6 = float(np.mean(np.exp((frames_uint8[6].astype(np.float32) - 160.0) / 42.0)))
    m0 = float(np.mean(np.exp((frames_uint8[0].astype(np.float32) - 160.0) / 42.0)))
    dom_g60 = np.float32((m12 - m0) / (m12 + m0 + 0.01))
    dom_g30 = np.float32((m12 - m6) / (m12 + m6 + 0.01))
    dom_rates = np.array([float(np.mean(I0 >= T)) for T in THRESHOLDS], dtype=np.float32)

    feats_rel = []
    feats_env = []

    I0_n = I0 / 255.0
    Im1_n = Im1 / 255.0
    Im2_n = Im2 / 255.0
    Im3_n = Im3 / 255.0
    Im6_n = Im6 / 255.0
    Im9_n = Im9 / 255.0
    Im12_n = Im12 / 255.0

    I_lag_short = 0.45 * I0_n + 0.25 * Im1_n + 0.18 * Im2_n + 0.12 * Im3_n
    I_lag_long = 0.30 * I0_n + 0.25 * Im3_n + 0.25 * Im6_n + 0.20 * Im9_n
    I_persist30 = np.minimum(tent_blur(I0_n, 2), np.minimum(tent_blur(Im3_n, 3), tent_blur(Im6_n, 4)))
    feats_rel.extend([I0_n, Im1_n, Im2_n, I_lag_short, I_lag_long, I_persist30])

    mass = np.exp((I0 - 160.0) / 42.0).astype(np.float32)
    for sig in (2.0, 5.0, 12.0, 28.0, 60.0):
        b_i = multiscale_blur(I0_n, sig)
        b_m = multiscale_blur(mass, sig)
        feats_rel.append(b_i)
        feats_rel.append(b_m)
        if sig in (5.0, 12.0, 28.0):
            feats_env.append(b_i)
            feats_env.append(b_m)

    feats_rel.append(multiscale_blur(I_lag_short, 4.0))
    feats_rel.append(multiscale_blur(I_lag_short, 14.0))
    feats_rel.append(multiscale_blur(I_lag_long, 10.0))

    d10 = multiscale_blur(I0_n - Im2_n, 4.0)
    d25 = multiscale_blur(0.5*(I0_n + Im1_n) - 0.5*(Im3_n + Im6_n), 8.0)
    d50 = multiscale_blur(0.5*(I0_n + Im2_n) - 0.5*(Im9_n + Im12_n), 14.0)
    accel = multiscale_blur((I0_n - Im3_n) - (Im3_n - Im6_n), 8.0)
    feats_rel.extend([
        np.maximum(d10, 0.0), np.minimum(d10, 0.0),
        np.maximum(d25, 0.0), np.minimum(d25, 0.0),
        np.maximum(d50, 0.0), np.minimum(d50, 0.0),
        accel
    ])

    track_err = np.abs(I0_n - Im1_n) + 0.5 * np.abs(I0_n - Im2_n)
    feats_rel.extend([multiscale_blur(track_err, 5.0), multiscale_blur(track_err, 16.0)])

    speed = np.sqrt(vy * vy + vx * vx) / 15.0
    sp_sm = multiscale_blur(speed, 6.0)
    flow_spread = np.sqrt((vy - vye)**2 + (vx - vxe)**2) / 10.0
    fs_sm = multiscale_blur(flow_spread, 6.0)
    div = np.zeros_like(vy)
    div[1:-1, 1:-1] = 0.5 * ((vy[2:, 1:-1] - vy[:-2, 1:-1]) + (vx[1:-1, 2:] - vx[1:-1, :-2]))
    feats_rel.extend([sp_sm, fs_sm, multiscale_blur(div, 6.0)])

    mcs_support = multiscale_blur(I0_n, 28.0)
    for k in range(6):
        T = THRESHOLDS[k]
        b0 = (I0 >= T).astype(np.float32)
        bm1 = (Im1 >= T).astype(np.float32)
        bm2 = (Im2 >= T).astype(np.float32)
        bm3 = (Im3 >= T).astype(np.float32)
        feats_rel.append(b0)
        feats_rel.append(np.clip((I0 - (T - 10.0)) / 20.0, 0.0, 1.0))
        feats_rel.append(np.clip((I0 - (T - 26.0)) / 52.0, 0.0, 1.0))

        b_s18 = multiscale_blur(b0, 1.8)
        b_s45 = multiscale_blur(b0, 4.5)
        b_s10 = multiscale_blur(b0, 10.0)
        b_s22 = multiscale_blur(b0, 22.0)
        b_s48 = multiscale_blur(b0, 48.0)
        feats_rel.extend([b_s18, b_s45, b_s10, b_s22, b_s48])
        feats_env.extend([b_s18, b_s45, b_s10])

        feats_rel.append(multiscale_blur(0.5 * b0 + 0.3 * bm1 + 0.2 * bm3, 6.0))
        feats_rel.append(multiscale_blur(b0 - bm2, 6.0))
        feats_rel.append(sp_sm * (b_s10 - b_s18))
        feats_rel.append(dom_g60 * b_s45)
        if k >= 2:
            feats_rel.append(b_s45 * mcs_support)

    max2 = max_filter_2d(I0_n, 2)
    max5 = max_filter_2d(I0_n, 5)
    max10 = upsample_2x(max_filter_2d(downsample_2x(I0_n), 5), 1.0)
    peaked = np.maximum(max5 - multiscale_blur(I0_n, 8.0), 0.0)
    feats_rel.extend([max2, multiscale_blur(max5, 3.0), multiscale_blur(max10, 6.0), peaked])

    ch_rel = np.ascontiguousarray(np.stack(feats_rel, axis=-1), dtype=np.float32)
    ch_env = np.ascontiguousarray(np.stack(feats_env, axis=-1), dtype=np.float32)
    dom_meta = np.concatenate([dom_rates, np.array([dom_g60, dom_g30], dtype=np.float32)])
    return I0, I0_sm2, ch_rel, ch_env, dom_meta

@nb.njit(fastmath=True)
def extract_lead_design(
    I0, I0_sm2, ch_rel, ch_env, dom_meta,
    dep_yc, dep_xc, dep_ye, dep_xe, dep_ym, dep_xm,
    lead_t, stride
):
    H, W, C1 = ch_rel.shape
    C2 = ch_env.shape[2]
    D = C1 + C2 + 51
    Hs = H // stride
    Ws = W // stride
    out = np.empty((Hs * Ws, D), dtype=np.float32)
    w_storm = np.empty(Hs * Ws, dtype=np.float32)
    w_core = np.empty(Hs * Ws, dtype=np.float32)
    thresh = np.array([16.0, 74.0, 133.0, 160.0, 181.0, 219.0], dtype=np.float32)
    gw = np.array([0.28, 0.11, 0.11, 0.11, 0.11, 0.07, 0.07, 0.07, 0.07], dtype=np.float32)

    idx = 0
    offset = stride // 2
    t_step = float(lead_t + 1)

    for ys in range(Hs):
        y = ys * stride + offset
        for xs in range(Ws):
            x = xs * stride + offset

            sy = dep_yc[y, x]
            sx = dep_xc[y, x]
            esy = dep_ye[y, x]
            esx = dep_xe[y, x]
            msy = dep_ym[y, x]
            msx = dep_xm[y, x]

            oy = 0.0
            if sy < 0.0:
                oy = -sy
                sy_c = 0.0
            elif sy > H - 1.001:
                oy = sy - (H - 1.0)
                sy_c = H - 1.001
            else:
                sy_c = sy

            ox = 0.0
            if sx < 0.0:
                ox = -sx
                sx_c = 0.0
            elif sx > W - 1.001:
                ox = sx - (W - 1.0)
                sx_c = W - 1.001
            else:
                sx_c = sx

            oob = np.sqrt(oy * oy + ox * ox)
            a_fine = np.exp(-oob / 10.0)
            a_med = np.exp(-oob / 30.0)

            y0 = int(sy_c)
            x0 = int(sx_c)
            dy = sy_c - y0
            dx = sx_c - x0
            y1 = y0 + 1 if y0 + 1 < H else y0
            x1 = x0 + 1 if x0 + 1 < W else x0
            w00 = (1.0 - dy) * (1.0 - dx)
            w01 = (1.0 - dy) * dx
            w10 = dy * (1.0 - dx)
            w11 = dy * dx
            for c in range(C1):
                out[idx, c] = (w00 * ch_rel[y0, x0, c] + w01 * ch_rel[y0, x1, c] +
                               w10 * ch_rel[y1, x0, c] + w11 * ch_rel[y1, x1, c])

            if esy < 0.0: esy_c = 0.0
            elif esy > H - 1.001: esy_c = H - 1.001
            else: esy_c = esy
            if esx < 0.0: esx_c = 0.0
            elif esx > W - 1.001: esx_c = W - 1.001
            else: esx_c = esx
            ey0 = int(esy_c)
            ex0 = int(esx_c)
            edy = esy_c - ey0
            edx = esx_c - ex0
            ey1 = ey0 + 1 if ey0 + 1 < H else ey0
            ex1 = ex0 + 1 if ex0 + 1 < W else ex0
            ew00 = (1.0 - edy) * (1.0 - edx)
            ew01 = (1.0 - edy) * edx
            ew10 = edy * (1.0 - edx)
            ew11 = edy * edx
            base2 = C1
            for c in range(C2):
                out[idx, base2 + c] = (ew00 * ch_env[ey0, ex0, c] + ew01 * ch_env[ey0, ex1, c] +
                                       ew10 * ch_env[ey1, ex0, c] + ew11 * ch_env[ey1, ex1, c])

            if msy < 0.0: msy_c = 0.0
            elif msy > H - 1.001: msy_c = H - 1.001
            else: msy_c = msy
            if msx < 0.0: msx_c = 0.0
            elif msx > W - 1.001: msx_c = W - 1.001
            else: msx_c = msx

            bc = eval_bicubic_point(I0, sy_c, sx_c)
            be = eval_bicubic_point(I0, esy_c, esx_c)
            bm = eval_bicubic_point(I0, msy_c, msx_c)

            b3 = C1 + C2
            out[idx, b3] = a_fine * (bc / 255.0)
            out[idx, b3 + 1] = a_fine * (be / 255.0)
            out[idx, b3 + 2] = a_fine * (bm / 255.0)
            out[idx, b3 + 3] = a_med * ((bc + be + bm) / (3.0 * 255.0))
            out[idx, b3 + 4] = abs(bc - be) / 255.0
            out[idx, b3 + 5] = abs(bc - bm) / 255.0
            for k in range(6):
                tk = thresh[k]
                out[idx, b3 + 6 + 3*k] = a_fine if bc >= tk else 0.0
                out[idx, b3 + 6 + 3*k + 1] = a_fine if be >= tk else 0.0
                out[idx, b3 + 6 + 3*k + 2] = a_fine if bm >= tk else 0.0

            csy = 0.5 * (sy + esy)
            csx = 0.5 * (sx + esx)
            d_y = csy - float(y)
            d_x = csx - float(x)
            dist = np.sqrt(d_y * d_y + d_x * d_x)
            if dist > 0.5:
                uy = d_y / dist
                ux = d_x / dist
            else:
                uy = 1.0
                ux = 0.0
            py_perp = -ux
            px_perp = uy

            s_par = 0.16 * dist + 0.28 * t_step
            s_perp = 0.13 * dist + 0.28 * t_step

            q_vals = np.empty(9, dtype=np.float32)
            q_vals[0] = eval_bilinear_clamped(I0, csy, csx, H, W)
            q_sm0 = eval_bilinear_clamped(I0_sm2, csy, csx, H, W)
            q_vals[1] = eval_bilinear_clamped(I0, csy + 1.35*s_par*uy, csx + 1.35*s_par*ux, H, W)
            q_vals[2] = eval_bilinear_clamped(I0, csy - 1.35*s_par*uy, csx - 1.35*s_par*ux, H, W)
            q_vals[3] = eval_bilinear_clamped(I0, csy + 1.35*s_perp*py_perp, csx + 1.35*s_perp*px_perp, H, W)
            q_vals[4] = eval_bilinear_clamped(I0, csy - 1.35*s_perp*py_perp, csx - 1.35*s_perp*px_perp, H, W)
            q_vals[5] = eval_bilinear_clamped(I0, csy + 0.90*(s_par*uy + s_perp*py_perp), csx + 0.90*(s_par*ux + s_perp*px_perp), H, W)
            q_vals[6] = eval_bilinear_clamped(I0, csy + 0.90*(s_par*uy - s_perp*py_perp), csx + 0.90*(s_par*ux - s_perp*px_perp), H, W)
            q_vals[7] = eval_bilinear_clamped(I0, csy - 0.90*(s_par*uy + s_perp*py_perp), csx - 0.90*(s_par*ux + s_perp*px_perp), H, W)
            q_vals[8] = eval_bilinear_clamped(I0, csy - 0.90*(s_par*uy - s_perp*py_perp), csx - 0.90*(s_par*ux - s_perp*px_perp), H, W)

            gh_mean = np.float32(0.0)
            gh_max = max(bc, max(be, bm))
            gh_min = q_vals[0]
            for q in range(9):
                vq = q_vals[q]
                gh_mean += gw[q] * vq
                if vq > gh_max: gh_max = vq
                if vq < gh_min: gh_min = vq
            gh_sm = gw[0] * q_sm0 + (gh_mean - gw[0] * q_vals[0])

            b4 = b3 + 24
            out[idx, b4] = a_med * (gh_mean / 255.0)
            out[idx, b4 + 1] = a_med * (gh_sm / 255.0)
            out[idx, b4 + 2] = a_med * (gh_max / 255.0)
            out[idx, b4 + 3] = (gh_max - gh_min) / 255.0

            for k in range(6):
                tk = thresh[k]
                ph = np.float32(0.0)
                ps = np.float32(0.0)
                for q in range(9):
                    vq = q_vals[q]
                    if vq >= tk:
                        ph += gw[q]
                    rmp = (vq - (tk - 14.0)) * np.float32(1.0 / 28.0)
                    if rmp > 0.0:
                        if rmp > 1.0: rmp = 1.0
                        ps += gw[q] * rmp
                out[idx, b4 + 4 + 2*k] = a_med * ph
                out[idx, b4 + 4 + 2*k + 1] = a_med * ps

            b5 = b4 + 16
            om_fine = 1.0 - a_fine
            out[idx, b5] = 1.0 if oob > 0.5 else 0.0
            out[idx, b5 + 1] = om_fine
            out[idx, b5 + 2] = 1.0 - a_med
            for k in range(6):
                out[idx, b5 + 3 + k] = om_fine * dom_meta[k]
            out[idx, b5 + 9] = dom_meta[6]
            out[idx, b5 + 10] = 1.0

            nv = max(gh_max, max(out[idx, 10] * 255.0, out[idx, C1 - 2] * 255.0))
            ws = np.float32(0.15)
            if nv > 10.0:
                ws += np.float32(0.025) * (nv - np.float32(10.0))
            w_storm[idx] = ws

            vc = (nv - np.float32(30.0)) * np.float32(1.0 / 110.0)
            if vc < 0.0:
                vc = np.float32(0.0)
            w_core[idx] = np.float32(0.006) + vc * vc * vc * np.float32(15.0)

            idx += 1
    return out, w_storm, w_core
