import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
from numba import njit, prange


def make_hann2d(h, w):
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    return wy[:, None] * wx[None, :]


_HANN_384 = make_hann2d(384, 384)
_GRID_CACHE = {}


def preprocess_frame(img, mode='soft', sigma=1.2):
    """Transform uint8 VIL [0..254] into motion-friendly float32."""
    x = img.astype(np.float32)
    if mode == 'soft':
        # Kill clutter noise floor <=12, soften 254 clipping spikes
        y = np.maximum(x - 12.0, 0.0)
        y = np.minimum(y, 180.0) / 180.0
    elif mode == 'light':
        y = np.clip((x - 12.0) / 60.0, 0.0, 1.0)
    elif mode == 'core':
        y = np.clip((x - 65.0) / 140.0, 0.0, 1.0)
    elif mode == 'sqrt':
        y = np.sqrt(np.maximum(x - 10.0, 0.0) / 244.0)
    elif mode == 'raw':
        y = x / 255.0
    else:
        y = np.maximum(x - 12.0, 0.0) / 242.0
    if sigma > 0:
        y = cv2.GaussianBlur(y, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return y


def global_shift_fft(a, b, max_shift=48, use_window=True):
    """
    FFT cross-correlation with parabolic subpixel interpolation.
    Returns (vx, vy, conf) where b(x, y) ~ a(x - vx, y - vy).
    """
    h, w = a.shape
    a0 = a - a.mean()
    b0 = b - b.mean()
    na = float(np.sqrt(np.sum(a0 * a0)))
    nb = float(np.sqrt(np.sum(b0 * b0)))
    if na < 1e-4 or nb < 1e-4:
        return 0.0, 0.0, 0.0
    if use_window and h == 384 and w == 384:
        a0 = a0 * _HANN_384
        b0 = b0 * _HANN_384
    fa = np.fft.rfft2(a0)
    fb = np.fft.rfft2(b0)
    cc = np.fft.irfft2(fb * np.conj(fa), s=(h, w))
    # Shift zero displacement to center
    ms = min(max_shift, h // 2 - 2, w // 2 - 2)
    cc_s = np.fft.fftshift(cc)
    cy, cx = h // 2, w // 2
    sub = cc_s[cy - ms:cy + ms + 1, cx - ms:cx + ms + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    peak = float(sub[iy, ix])
    # Subpixel parabolic interpolation
    dy_sub = 0.0
    dx_sub = 0.0
    if 0 < iy < sub.shape[0] - 1:
        l, c, r = float(sub[iy - 1, ix]), peak, float(sub[iy + 1, ix])
        den = l - 2.0 * c + r
        if abs(den) > 1e-9:
            dy_sub = np.clip(0.5 * (l - r) / den, -0.5, 0.5)
    if 0 < ix < sub.shape[1] - 1:
        l, c, r = float(sub[iy, ix - 1]), peak, float(sub[iy, ix + 1])
        den = l - 2.0 * c + r
        if abs(den) > 1e-9:
            dx_sub = np.clip(0.5 * (l - r) / den, -0.5, 0.5)
    # Confidence: normalized correlation peak (rough)
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))) + 1e-9
    conf = max(0.0, peak / denom)
    vy = (iy - ms) + dy_sub
    vx = (ix - ms) + dx_sub
    return float(vx), float(vy), float(conf)


@njit(cache=True)
def _warp_bilinear_numba(img, ux, uy, out):
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            sx = x - ux[y, x]
            sy = y - uy[y, x]
            if sx < 0.0 or sx >= w - 1.0 or sy < 0.0 or sy >= h - 1.0:
                if sx < 0.0:
                    sx = 0.0
                elif sx > w - 1.0001:
                    sx = w - 1.0001
                if sy < 0.0:
                    sy = 0.0
                elif sy > h - 1.0001:
                    sy = h - 1.0001
            x0 = int(sx)
            y0 = int(sy)
            fx = sx - x0
            fy = sy - y0
            v00 = img[y0, x0]
            v01 = img[y0, x0 + 1]
            v10 = img[y0 + 1, x0]
            v11 = img[y0 + 1, x0 + 1]
            out[y, x] = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)


@njit(parallel=True, cache=True)
def _block_match_ncc_numba(aw, b, ys, xs, half_win, radius, stride_eval):
    """
    Search displacement (du, dv) in [-radius, radius]^2 on strided pixels
    so that b[y, x] matches aw[y - dv, x - du].
    Returns du, dv, weight for each grid node (ny, nx).
    Uses SSD / energy-normalized matching + margin confidence.
    """
    h, w = b.shape
    ny = len(ys)
    nx = len(xs)
    du_out = np.zeros((ny, nx), dtype=np.float32)
    dv_out = np.zeros((ny, nx), dtype=np.float32)
    wt_out = np.zeros((ny, nx), dtype=np.float32)

    for iy in prange(ny):
        cy = ys[iy]
        y0 = max(0, cy - half_win)
        y1 = min(h, cy + half_win + 1)
        for ix in range(nx):
            cx = xs[ix]
            x0 = max(0, cx - half_win)
            x1 = min(w, cx + half_win + 1)

            # Check local energy and variance in b
            sb = 0.0
            sb2 = 0.0
            cnt = 0
            for y in range(y0, y1, stride_eval):
                for x in range(x0, x1, stride_eval):
                    vb = b[y, x]
                    sb += vb
                    sb2 += vb * vb
                    cnt += 1
            if cnt < 4:
                continue
            mb = sb / cnt
            var_b = sb2 / cnt - mb * mb
            if var_b < 1e-4:
                continue

            # Evaluate SSD surface for integer shifts (dy, dx)
            best_ssd = 1e30
            best_dx = 0
            best_dy = 0
            nrad = 2 * radius + 1
            ssds = np.full((nrad, nrad), 1e30, dtype=np.float32)

            for rdy in range(-radius, radius + 1):
                for rdx in range(-radius, radius + 1):
                    # valid overlap only
                    err = 0.0
                    c2 = 0
                    for y in range(y0, y1, stride_eval):
                        sy = y - rdy
                        if sy < 0 or sy >= h:
                            continue
                        for x in range(x0, x1, stride_eval):
                            sx = x - rdx
                            if sx < 0 or sx >= w:
                                continue
                            d = b[y, x] - aw[sy, sx]
                            err += d * d
                            c2 += 1
                    if c2 < cnt // 2:
                        continue
                    # tiny regularization preferring smaller residual shift
                    score = (err / c2) + 1e-5 * (rdx * rdx + rdy * rdy)
                    ssds[rdy + radius, rdx + radius] = score
                    if score < best_ssd:
                        best_ssd = score
                        best_dx = rdx
                        best_dy = rdy

            # Check improvement over var_b (R^2) and 2D curvature
            zero_ssd = ssds[radius, radius]
            if best_ssd >= 1e20:
                continue
            # Subpixel parabolic interpolation
            sub_x = 0.0
            sub_y = 0.0
            rx = best_dx + radius
            ry = best_dy + radius
            curv_x = 0.0
            curv_y = 0.0
            if 0 < rx < nrad - 1:
                l = ssds[ry, rx - 1]
                r = ssds[ry, rx + 1]
                if l < 1e20 and r < 1e20:
                    den = l - 2.0 * best_ssd + r
                    curv_x = max(0.0, den)
                    if den > 1e-6:
                        sub_x = 0.5 * (l - r) / den
                        if sub_x > 0.5:
                            sub_x = 0.5
                        elif sub_x < -0.5:
                            sub_x = -0.5
            if 0 < ry < nrad - 1:
                u = ssds[ry - 1, rx]
                d = ssds[ry + 1, rx]
                if u < 1e20 and d < 1e20:
                    den = u - 2.0 * best_ssd + d
                    curv_y = max(0.0, den)
                    if den > 1e-6:
                        sub_y = 0.5 * (u - d) / den
                        if sub_y > 0.5:
                            sub_y = 0.5
                        elif sub_y < -0.5:
                            sub_y = -0.5

            # Weight combines local energy, fit quality, and curvature (anti-aperture!)
            fit_q = 1.0 - best_ssd / (var_b + best_ssd + 1e-6)
            if fit_q < 0.0:
                fit_q = 0.0
            curv = 0.5 * (curv_x + curv_y)
            # Stronger weight when SSD actually drops cleanly in BOTH directions
            min_curv = curv_x if curv_x < curv_y else curv_y
            wgt = fit_q * (curv * 20.0 + min_curv * 40.0) * (var_b / (var_b + 0.005))
            if wgt > 50.0:
                wgt = 50.0
            du_out[iy, ix] = best_dx + sub_x
            dv_out[iy, ix] = best_dy + sub_y
            wt_out[iy, ix] = wgt

    return du_out, dv_out, wt_out


@njit(parallel=True, cache=True)
def _structure_tensor_lk_numba(aw, b, ys, xs, half_win):
    """
    Compute 2x2 spatial gradient structure tensor G and RHS g at grid nodes
    for residual refinement between warped frame aw and target frame b:
        b(x,y) - aw(x,y) ~ - (I_x * du + I_y * dv)
    (Since b(x,y) ~ aw(x - du, y - dv) ~ aw(x,y) - I_x*du - I_y*dv => I_x*du + I_y*dv = aw - b)
    Returns Gxx, Gxy, Gyy, bx, by (all ny, nx).
    """
    h, w = b.shape
    ny = len(ys)
    nx = len(xs)
    Gxx = np.zeros((ny, nx), dtype=np.float32)
    Gxy = np.zeros((ny, nx), dtype=np.float32)
    Gyy = np.zeros((ny, nx), dtype=np.float32)
    bx = np.zeros((ny, nx), dtype=np.float32)
    by = np.zeros((ny, nx), dtype=np.float32)

    for iy in prange(ny):
        cy = ys[iy]
        y0 = max(1, cy - half_win)
        y1 = min(h - 1, cy + half_win + 1)
        for ix in range(nx):
            cx = xs[ix]
            x0 = max(1, cx - half_win)
            x1 = min(w - 1, cx + half_win + 1)
            sxx = 0.0
            sxy = 0.0
            syy = 0.0
            sbx = 0.0
            sby = 0.0
            sw = 0.0
            inv_s2 = 2.0 / (half_win * half_win + 1.0)
            for y in range(y0, y1):
                dy = y - cy
                wy = np.exp(-0.5 * dy * dy * inv_s2)
                for x in range(x0, x1):
                    dx = x - cx
                    wt = wy * np.exp(-0.5 * dx * dx * inv_s2)
                    # Symmetric gradient using average of aw and b (reduces bias!)
                    ix_val = 0.25 * ((aw[y, x + 1] - aw[y, x - 1]) + (b[y, x + 1] - b[y, x - 1]))
                    iy_val = 0.25 * ((aw[y + 1, x] - aw[y - 1, x]) + (b[y + 1, x] - b[y - 1, x]))
                    it_val = aw[y, x] - b[y, x]
                    # Reject huge saturated diffs slightly? Pure quadratic here (exact linear!)
                    sxx += wt * ix_val * ix_val
                    sxy += wt * ix_val * iy_val
                    syy += wt * iy_val * iy_val
                    sbx += wt * ix_val * it_val
                    sby += wt * iy_val * it_val
                    sw += wt
            if sw > 0.0:
                inv = 1.0 / sw
                Gxx[iy, ix] = sxx * inv
                Gxy[iy, ix] = sxy * inv
                Gyy[iy, ix] = syy * inv
                bx[iy, ix] = sbx * inv
                by[iy, ix] = sby * inv
    return Gxx, Gxy, Gyy, bx, by


def _build_grid_laplacian(ny, nx, alpha, beta):
    """
    Build SPD smoothness + divergence-penalty matrix on (ny, nx) grid
    for stacked vector [u; v] of length 2*N where N = ny*nx.
    """
    key = (ny, nx, float(alpha), float(beta))
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    N = ny * nx
    rows, cols, vals = [], [], []

    def add_term(pairs):
        # pairs: list of (idx, coef) representing (sum coef*x_idx)^2
        for i1, c1 in pairs:
            for i2, c2 in pairs:
                rows.append(i1)
                cols.append(i2)
                vals.append(c1 * c2)

    # First-order smoothness: alpha * [(u_x)^2 + (u_y)^2 + (v_x)^2 + (v_y)^2]
    # Note: multiply by 1.0 per edge
    if alpha > 0:
        for y in range(ny):
            for x in range(nx):
                i = y * nx + x
                if x + 1 < nx:
                    j = i + 1
                    add_term([(i, -np.sqrt(alpha)), (j, np.sqrt(alpha))])
                    add_term([(N + i, -np.sqrt(alpha)), (N + j, np.sqrt(alpha))])
                if y + 1 < ny:
                    j = i + nx
                    add_term([(i, -np.sqrt(alpha)), (j, np.sqrt(alpha))])
                    add_term([(N + i, -np.sqrt(alpha)), (N + j, np.sqrt(alpha))])

    # Divergence penalty: beta * (du/dx + dv/dy)^2 on cell faces
    if beta > 0:
        sb = np.sqrt(beta)
        for y in range(ny - 1):
            for x in range(nx - 1):
                i00 = y * nx + x
                i01 = i00 + 1
                i10 = i00 + nx
                i11 = i10 + 1
                # Average du/dx and dv/dy on cell
                add_term([
                    (i01, 0.5 * sb), (i00, -0.5 * sb), (i11, 0.5 * sb), (i10, -0.5 * sb),
                    (N + i10, 0.5 * sb), (N + i00, -0.5 * sb), (N + i11, 0.5 * sb), (N + i01, -0.5 * sb),
                ])

    L = sparse.coo_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N), dtype=np.float64).tocsc()
    _GRID_CACHE[key] = L
    return L


def _solve_grid_flow(du_obs, dv_obs, wt_obs, u_prior, v_prior, alpha=1.5, beta=2.0, gamma=0.02,
                     Gxx=None, Gxy=None, Gyy=None, bx=None, by=None, lk_weight=0.0):
    """
    Exact direct SPD sparse linear solve for regularized flow [u; v] on grid.
    """
    ny, nx = wt_obs.shape
    N = ny * nx
    L = _build_grid_laplacian(ny, nx, alpha, beta)
    wf = (wt_obs.ravel().astype(np.float64)) + gamma
    uf = u_prior.ravel().astype(np.float64)
    vf = v_prior.ravel().astype(np.float64)
    duf = du_obs.ravel().astype(np.float64)
    dvf = dv_obs.ravel().astype(np.float64)
    wo = wt_obs.ravel().astype(np.float64)

    diag_uu = wf.copy()
    diag_vv = wf.copy()
    rhs_u = wo * duf + gamma * uf
    rhs_v = wo * dvf + gamma * vf

    if lk_weight > 0.0 and Gxx is not None:
        gxx = lk_weight * Gxx.ravel().astype(np.float64)
        gxy = lk_weight * Gxy.ravel().astype(np.float64)
        gyy = lk_weight * Gyy.ravel().astype(np.float64)
        diag_uu += gxx
        diag_vv += gyy
        rhs_u += lk_weight * bx.ravel().astype(np.float64)
        rhs_v += lk_weight * by.ravel().astype(np.float64)
        # Assemble diagonal + off-diagonal blocks
        idx = np.arange(N)
        rows = np.concatenate([idx, N + idx, idx, N + idx])
        cols = np.concatenate([idx, N + idx, N + idx, idx])
        vals = np.concatenate([diag_uu, diag_vv, gxy, gxy])
        D = sparse.coo_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N), dtype=np.float64).tocsc()
    else:
        D = sparse.diags(np.concatenate([diag_uu, diag_vv]), format='csc')

    M = L + D
    rhs = np.concatenate([rhs_u, rhs_v])
    sol = spsolve(M, rhs)
    u = sol[:N].reshape(ny, nx).astype(np.float32)
    v = sol[N:].reshape(ny, nx).astype(np.float32)
    return u, v


def estimate_pair_flow(a_img, b_img, mode='soft', sigma=1.2, max_global_shift=48,
                       alpha_scale=1.0, beta_scale=1.0, use_lk=True, lag=1,
                       levels=None, max_speed=14.0):
    """
    Estimate dense optical flow (ux, uy) mapping a_img -> b_img:
        b_img(x, y) ~ a_img(x - ux, y - uy)
    Returns flow (384, 384, 2) normalized per 1 step (divided by lag), plus global (gx, gy, gconf).
    """
    h, w = a_img.shape
    a = preprocess_frame(a_img, mode=mode, sigma=sigma)
    b = preprocess_frame(b_img, mode=mode, sigma=sigma)

    gx, gy, gconf = global_shift_fft(a, b, max_shift=min(max_global_shift, int(max_speed * lag) + 2))
    # Cap runaway global shifts on sparse frames
    gspd = float(np.hypot(gx, gy))
    if gspd > max_speed * lag:
        sc = (max_speed * lag) / gspd
        gx *= sc
        gy *= sc

    if levels is None:
        # (grid_step, half_win, radius, stride_eval, alpha, beta, gamma, lk_w)
        # Scale search radius modestly with lag for level 1
        r1 = min(14, max(6, 4 + 2 * lag))
        levels = [
            (48, 48, r1, 4, 1.5 * alpha_scale, 3.0 * beta_scale, 0.05, 0.0),
            (24, 32, 6,  3, 2.5 * alpha_scale, 4.0 * beta_scale, 0.03, 100.0 if use_lk else 0.0),
            (12, 20, 4,  2, 4.0 * alpha_scale, 6.0 * beta_scale, 0.02, 250.0 if use_lk else 0.0),
        ]

    # Start from constant global flow
    ux = np.full((h, w), gx, dtype=np.float32)
    uy = np.full((h, w), gy, dtype=np.float32)
    aw = np.empty_like(a)

    for step, hw, rad, sev, alpha, beta, gamma, lk_w in levels:
        ys = np.arange(0, h + step // 2, step, dtype=np.int32)
        ys = np.clip(ys, 0, h - 1)
        if ys[-1] != h - 1:
            ys = np.append(ys, h - 1)
        xs = np.arange(0, w + step // 2, step, dtype=np.int32)
        xs = np.clip(xs, 0, w - 1)
        if xs[-1] != w - 1:
            xs = np.append(xs, w - 1)
        ny, nx = len(ys), len(xs)

        _warp_bilinear_numba(a, ux, uy, aw)
        du, dv, wt = _block_match_ncc_numba(aw, b, ys, xs, hw, rad, sev)
        # Reject huge outlier residual jumps softly by capping
        du = np.clip(du, -rad, rad)
        dv = np.clip(dv, -rad, rad)

        # Solve residual flow (prior 0 relative to current ux, uy; anchor gently toward global-minus-current)
        u_cur = ux[np.ix_(ys, xs)]
        v_cur = uy[np.ix_(ys, xs)]
        # Wait: anchoring total flow toward (gx, gy) means anchoring residual toward (gx - u_cur, gy - v_cur)
        # AND smoothness should penalize total flow gradient? Solving residual smooth keeps nice incremental update!
        if lk_w > 0.0:
            # First shift slightly? Better: compute LK on aw vs b directly with modest weight
            Gxx, Gxy, Gyy, bx, by = _structure_tensor_lk_numba(aw, b, ys, xs, hw)
        else:
            Gxx = Gxy = Gyy = bx = by = None
        ru, rv = _solve_grid_flow(du, dv, wt, gx - u_cur, gy - v_cur,
                                  alpha=alpha, beta=beta, gamma=gamma,
                                  Gxx=Gxx, Gxy=Gxy, Gyy=Gyy, bx=bx, by=by, lk_weight=lk_w)
        # Upsample residual to full resolution and add
        ru_full = cv2.resize(ru, (w, h), interpolation=cv2.INTER_LINEAR)
        rv_full = cv2.resize(rv, (w, h), interpolation=cv2.INTER_LINEAR)
        # Note: cv2.resize maps corners slightly offset vs exact node coords; good enough when grid hits 0 and w-1
        ux += ru_full
        uy += rv_full
        # Mild physical speed clamp
        spd = np.hypot(ux, uy)
        cap = max_speed * lag
        over = spd > cap
        if over.any():
            sc = cap / np.maximum(spd, 1e-6)
            ux = np.where(over, ux * sc, ux)
            uy = np.where(over, uy * sc, uy)

    flow = np.stack([ux / float(lag), uy / float(lag)], axis=-1).astype(np.float32)
    return flow, (gx / float(lag), gy / float(lag), gconf)


def warp_semi_lagrangian(img, flow, steps, border_mode='constant', border_value=0.0, rk_substeps=None):
    """
    Backward semi-Lagrangian warp using RK2 integration along stationary flow field.
    steps: float (positive = advect forward in time from img to +steps).
    Returns warped float32 image (H, W) and optionally map_x, map_y.
    """
    h, w = img.shape
    if rk_substeps is None:
        rk_substeps = max(1, int(np.ceil(abs(steps) / 2.0)))
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    px = gx.copy()
    py = gy.copy()
    dt = float(steps) / rk_substeps
    fx = flow[..., 0]
    fy = flow[..., 1]

    if rk_substeps == 1:
        px -= dt * fx
        py -= dt * fy
    else:
        for _ in range(rk_substeps):
            vx1 = cv2.remap(fx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy1 = cv2.remap(fy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mx = px - 0.5 * dt * vx1
            my = py - 0.5 * dt * vy1
            vx2 = cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy2 = cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            px -= dt * vx2
            py -= dt * vy2

    bm = cv2.BORDER_CONSTANT if border_mode == 'constant' else cv2.BORDER_REPLICATE
    warped = cv2.remap(img.astype(np.float32), px, py, cv2.INTER_LINEAR,
                       borderMode=bm, borderValue=float(border_value))
    return warped


def warp_with_maps(img, px, py, border_mode='constant', border_value=0.0, interp=cv2.INTER_LINEAR):
    bm = cv2.BORDER_CONSTANT if border_mode == 'constant' else cv2.BORDER_REPLICATE
    return cv2.remap(img.astype(np.float32), px, py, interp,
                     borderMode=bm, borderValue=float(border_value))


def compute_rk2_maps(flow, max_steps=12, substeps_per_step=1):
    """
    Precompute backward RK2 trajectories (px, py) for integer lead times 1..max_steps.
    Returns px_all, py_all of shape (max_steps, H, W).
    """
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    px = gx.copy()
    py = gy.copy()
    fx = flow[..., 0]
    fy = flow[..., 1]
    dt = 1.0 / substeps_per_step
    px_all = np.empty((max_steps, h, w), dtype=np.float32)
    py_all = np.empty((max_steps, h, w), dtype=np.float32)
    for t in range(max_steps):
        for _ in range(substeps_per_step):
            vx1 = cv2.remap(fx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy1 = cv2.remap(fy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mx = px - 0.5 * dt * vx1
            my = py - 0.5 * dt * vy1
            vx2 = cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy2 = cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            px -= dt * vx2
            py -= dt * vy2
        px_all[t] = px
        py_all[t] = py
    return px_all, py_all
