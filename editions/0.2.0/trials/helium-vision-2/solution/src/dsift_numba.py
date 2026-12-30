import cv2
import numpy as np
from numba import njit


@njit(fastmath=True)
def _dsift_single_channel(img_f32: np.ndarray, cell_sz: int, step_cells: int):
    h, w = img_f32.shape
    gx = np.zeros((h, w), dtype=np.float32)
    gy = np.zeros((h, w), dtype=np.float32)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx[y, x] = img_f32[y, x + 1] - img_f32[y, x - 1]
            gy[y, x] = img_f32[y + 1, x] - img_f32[y - 1, x]

    ny = (h - 2) // cell_sz
    nx = (w - 2) // cell_sz
    if ny < 4 or nx < 4:
        return np.zeros((0, 128), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    hist = np.zeros((ny, nx, 8), dtype=np.float32)
    inv_cell = 1.0 / cell_sz
    scale_ori = 8.0 / (2.0 * np.pi)

    for y in range(1, 1 + ny * cell_sz):
        cy_f = (y - 1 + 0.5) * inv_cell - 0.5
        iy0 = int(np.floor(cy_f))
        wy1 = cy_f - iy0
        wy0 = 1.0 - wy1
        for x in range(1, 1 + nx * cell_sz):
            dx = gx[y, x]
            dy = gy[y, x]
            mag = np.sqrt(dx * dx + dy * dy)
            if mag < 1e-6:
                continue
            ang = np.arctan2(dy, dx)
            if ang < 0.0:
                ang += 2.0 * np.pi
            ob = ang * scale_ori
            io0 = int(np.floor(ob))
            wo1 = ob - io0
            wo0 = 1.0 - wo1
            io0 = io0 & 7
            io1 = (io0 + 1) & 7

            cx_f = (x - 1 + 0.5) * inv_cell - 0.5
            ix0 = int(np.floor(cx_f))
            wx1 = cx_f - ix0
            wx0 = 1.0 - wx1

            for dy_i in range(2):
                iy = iy0 + dy_i
                if iy < 0 or iy >= ny:
                    continue
                wy = wy0 if dy_i == 0 else wy1
                for dx_i in range(2):
                    ix = ix0 + dx_i
                    if ix < 0 or ix >= nx:
                        continue
                    wx = wx0 if dx_i == 0 else wx1
                    mw = mag * wy * wx
                    hist[iy, ix, io0] += mw * wo0
                    hist[iy, ix, io1] += mw * wo1

    # Gaussian spatial weights on 4x4 block (sigma = 1.5 cells)
    gw = np.empty((4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            dr = r - 1.5
            dc = c - 1.5
            gw[r, c] = np.exp(-(dr * dr + dc * dc) / 4.5)

    n_by = (ny - 4) // step_cells + 1
    n_bx = (nx - 4) // step_cells + 1
    n_desc = n_by * n_bx
    out = np.zeros((n_desc, 128), dtype=np.float32)
    coords = np.zeros((n_desc, 2), dtype=np.float32)
    idx = 0
    for by in range(n_by):
        y0 = by * step_cells
        cy_norm = (y0 + 2.0) / ny
        for bx in range(n_bx):
            x0 = bx * step_cells
            cx_norm = (x0 + 2.0) / nx
            coords[idx, 0] = cx_norm
            coords[idx, 1] = cy_norm
            p = 0
            s2 = 0.0
            for r in range(4):
                for c in range(4):
                    w_rc = gw[r, c]
                    for o in range(8):
                        v = hist[y0 + r, x0 + c, o] * w_rc
                        out[idx, p] = v
                        s2 += v * v
                        p += 1
            if s2 > 1e-12:
                inv_n = 1.0 / np.sqrt(s2)
                s1 = 0.0
                for k in range(128):
                    v = out[idx, k] * inv_n
                    if v > 0.2:
                        v = 0.2
                    out[idx, k] = v
                    s1 += v
                if s1 > 1e-12:
                    inv_l1 = 1.0 / s1
                    for k in range(128):
                        out[idx, k] = np.sqrt(out[idx, k] * inv_l1)
            idx += 1
    return out, coords


@njit(fastmath=True)
def _dsift_3ch_with_color(img_c3: np.ndarray, lab_f32: np.ndarray, cell_sz: int, step_cells: int):
    """3-channel RootSIFT + mean/std of 3 color channels inside each 4x4 block."""
    d0, xy = _dsift_single_channel(img_c3[:, :, 0], cell_sz, step_cells)
    d1, _ = _dsift_single_channel(img_c3[:, :, 1], cell_sz, step_cells)
    d2, _ = _dsift_single_channel(img_c3[:, :, 2], cell_sz, step_cells)
    n = d0.shape[0]
    h, w, _ = lab_f32.shape
    ny = (h - 2) // cell_sz
    nx = (w - 2) // cell_sz
    col = np.zeros((n, 6), dtype=np.float32)
    idx = 0
    n_by = (ny - 4) // step_cells + 1
    n_bx = (nx - 4) // step_cells + 1
    for by in range(n_by):
        y0 = 1 + by * step_cells * cell_sz
        y1 = min(h, y0 + 4 * cell_sz)
        for bx in range(n_bx):
            x0 = 1 + bx * step_cells * cell_sz
            x1 = min(w, x0 + 4 * cell_sz)
            cnt = 0.0
            s0 = 0.0; s1 = 0.0; s2 = 0.0
            q0 = 0.0; q1 = 0.0; q2 = 0.0
            for y in range(y0, y1, 2):
                for x in range(x0, x1, 2):
                    v0 = lab_f32[y, x, 0]
                    v1 = lab_f32[y, x, 1]
                    v2 = lab_f32[y, x, 2]
                    s0 += v0; s1 += v1; s2 += v2
                    q0 += v0 * v0; q1 += v1 * v1; q2 += v2 * v2
                    cnt += 1.0
            if cnt > 0.0:
                ic = 1.0 / cnt
                m0 = s0 * ic; m1 = s1 * ic; m2 = s2 * ic
                col[idx, 0] = m0
                col[idx, 1] = m1
                col[idx, 2] = m2
                col[idx, 3] = np.sqrt(max(q0 * ic - m0 * m0, 0.0))
                col[idx, 4] = np.sqrt(max(q1 * ic - m1 * m1, 0.0))
                col[idx, 5] = np.sqrt(max(q2 * ic - m2 * m2, 0.0))
            idx += 1
    return d0, d1, d2, col, xy


@njit(fastmath=True)
def _sample_color_patches(rgb_f32: np.ndarray, lab_f32: np.ndarray, hsv_f32: np.ndarray,
                          opp_f32: np.ndarray, gmag: np.ndarray, lap_abs: np.ndarray,
                          ori_f32: np.ndarray, sal: np.ndarray, patch_sz: int, step: int):
    h, w, _ = rgb_f32.shape
    n_y = (h - patch_sz) // step + 1
    n_x = (w - patch_sz) // step + 1
    if n_y <= 0 or n_x <= 0:
        return np.zeros((0, 34), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
    n = n_y * n_x
    # 12 channels mean + 12 channels std + grad_m, grad_s, lap_m + 4 ori + 3 opp_grad? Let's do exact 32 dims:
    # mean(RGB,Lab,HSV_SV,O1,O2) = 10; std(RGB,Lab,O1,O2,S,V) = 10; Hue cos/sin (S-weighted) = 2;
    # gmag_m, gmag_s, lap_m = 3; 4-bin ori hist = 4; contrast_lap_ratio, edge_frac = 2 => 31 + sal_m? keep sal separate!
    feats = np.zeros((n, 31), dtype=np.float32)
    coords = np.zeros((n, 2), dtype=np.float32)
    sal_w = np.zeros(n, dtype=np.float32)
    idx = 0
    st = 2 if patch_sz >= 10 else 1
    for py in range(n_y):
        y0 = py * step
        cy = (y0 + 0.5 * patch_sz) / h
        for px in range(n_x):
            x0 = px * step
            cx = (x0 + 0.5 * patch_sz) / w
            coords[idx, 0] = cx
            coords[idx, 1] = cy
            cnt = 0.0
            sm = np.zeros(10, dtype=np.float64)
            sq = np.zeros(10, dtype=np.float64)
            hc = 0.0; hs = 0.0; hsw = 0.0
            gm1 = 0.0; gm2 = 0.0; lm1 = 0.0; ef = 0.0; sal_s = 0.0
            oh = np.zeros(4, dtype=np.float64)
            for y in range(y0, y0 + patch_sz, st):
                for x in range(x0, x0 + patch_sz, st):
                    vals = (
                        rgb_f32[y, x, 0], rgb_f32[y, x, 1], rgb_f32[y, x, 2],
                        lab_f32[y, x, 0], lab_f32[y, x, 1], lab_f32[y, x, 2],
                        hsv_f32[y, x, 1], hsv_f32[y, x, 2],
                        opp_f32[y, x, 1], opp_f32[y, x, 2],
                    )
                    for k in range(10):
                        v = vals[k]
                        sm[k] += v
                        sq[k] += v * v
                    hue_rad = hsv_f32[y, x, 0] * (2.0 * np.pi)
                    sat = hsv_f32[y, x, 1]
                    hc += sat * np.cos(hue_rad)
                    hs += sat * np.sin(hue_rad)
                    hsw += sat
                    gm = gmag[y, x]
                    gm1 += gm
                    gm2 += gm * gm
                    lm1 += lap_abs[y, x]
                    if gm > 0.15:
                        ef += 1.0
                    ob = int(ori_f32[y, x] * 4.0) & 3
                    oh[ob] += gm
                    sal_s += sal[y, x]
                    cnt += 1.0
            ic = 1.0 / max(cnt, 1.0)
            for k in range(10):
                m = sm[k] * ic
                feats[idx, k] = m
                feats[idx, 10 + k] = np.sqrt(max(sq[k] * ic - m * m, 0.0))
            if hsw > 1e-6:
                feats[idx, 20] = hc / hsw
                feats[idx, 21] = hs / hsw
            gm_m = gm1 * ic
            feats[idx, 22] = gm_m
            feats[idx, 23] = np.sqrt(max(gm2 * ic - gm_m * gm_m, 0.0))
            feats[idx, 24] = lm1 * ic
            oh_sum = oh[0] + oh[1] + oh[2] + oh[3] + 1e-6
            for k in range(4):
                feats[idx, 25 + k] = np.sqrt(oh[k] / oh_sum)
            feats[idx, 29] = ef * ic
            feats[idx, 30] = lm1 * ic / (gm_m + 0.05)
            sal_w[idx] = sal_s * ic
            idx += 1
    return feats, coords, sal_w


def extract_dsift_and_patches(rgb_u8: np.ndarray, sal_map: np.ndarray, max_side: int = 208):
    """Extract multi-scale Gray+Opponent+Lab RootSIFT and Color-Texture Patches."""
    h0, w0 = rgb_u8.shape[:2]
    sc = max_side / max(h0, w0)
    nh = max(48, int(round(h0 * sc)))
    nw = max(48, int(round(w0 * sc)))
    sm = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    sal_sm = cv2.resize(sal_map, (nw, nh), interpolation=cv2.INTER_LINEAR)

    rf = sm.astype(np.float32) * np.float32(1.0 / 255.0)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32(1.0 / 255.0)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] *= np.float32(1.0 / 180.0)
    hsv[:, :, 1] *= np.float32(1.0 / 255.0)
    hsv[:, :, 2] *= np.float32(1.0 / 255.0)

    r, g, b = rf[:, :, 0], rf[:, :, 1], rf[:, :, 2]
    opp = np.empty_like(rf)
    opp[:, :, 0] = (r + g + b) * (1.0 / 3.0)
    opp[:, :, 1] = (r - g) * 0.7071
    opp[:, :, 2] = (r + g - 2.0 * b) * 0.4082

    gray = opp[:, :, 0]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.sqrt(gx * gx + gy * gy)
    ori = (np.arctan2(gy, gx) % np.pi) * np.float32(1.0 / np.pi)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

    # Multi-scale Dense Opponent SIFT + patch Lab mean/std (scales: cell=4 step=2, cell=6 step=2, cell=9 step=1)
    d0s, d1s, d2s, cols, xys = [], [], [], [], []
    for cell_sz, step_c in ((4, 2), (6, 2), (9, 1)):
        d0, d1, d2, col, xy = _dsift_3ch_with_color(opp, lab, cell_sz, step_c)
        if d0.shape[0] > 0:
            d0s.append(d0); d1s.append(d1); d2s.append(d2); cols.append(col); xys.append(xy)
    d0_all = np.vstack(d0s)
    d1_all = np.vstack(d1s)
    d2_all = np.vstack(d2s)
    col_all = np.vstack(cols)
    xy_all = np.vstack(xys)
    # Sample saliency at descriptor coords
    ix = np.clip((xy_all[:, 0] * (nw - 1)).astype(np.int32), 0, nw - 1)
    iy = np.clip((xy_all[:, 1] * (nh - 1)).astype(np.int32), 0, nh - 1)
    sal_d = sal_sm[iy, ix]

    # Multi-scale Color-Texture Patches (sizes 8, 14, 24)
    p_fs, p_xys, p_sals = [], [], []
    for ps, stp in ((8, 6), (14, 10), (24, 16)):
        pf, pxy, psal = _sample_color_patches(rf, lab, hsv, opp, gmag, lap_abs, ori, sal_sm, ps, stp)
        if pf.shape[0] > 0:
            p_fs.append(pf); p_xys.append(pxy); p_sals.append(psal)
    p_f = np.vstack(p_fs)
    p_xy = np.vstack(p_xys)
    p_sal = np.concatenate(p_sals)

    # Note: d0_all is Gray/Intensity RootSIFT (128), opp_sift is [d0, d1, d2] (384), col_sift is [d0, d1, d2, col] (390)
    return d0_all, d1_all, d2_all, col_all, xy_all, sal_d, p_f, p_xy, p_sal
