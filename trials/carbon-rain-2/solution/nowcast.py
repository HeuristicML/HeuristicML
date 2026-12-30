import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit

THRESHOLDS = np.array([16.0, 74.0, 133.0, 160.0, 181.0, 219.0], dtype=np.float32)
D_FEAT = 212

@njit(fastmath=True, nogil=True)
def make_gaussian_kernel1d(sigma):
    if sigma <= 0.25:
        k = np.empty(1, dtype=np.float32)
        k[0] = 1.0
        return k
    rad = int(np.ceil(2.5 * sigma))
    if rad < 1:
        rad = 1
    k = np.empty(2 * rad + 1, dtype=np.float32)
    s = 0.0
    inv2s2 = 0.5 / (sigma * sigma)
    for i in range(-rad, rad + 1):
        v = np.exp(-float(i * i) * inv2s2)
        k[i + rad] = v
        s += v
    for i in range(2 * rad + 1):
        k[i] /= s
    return k

@njit(fastmath=True, nogil=True)
def gaussian_blur_2d(img, sigma):
    if sigma <= 0.25:
        return img.copy()
    k = make_gaussian_kernel1d(sigma)
    rad = len(k) // 2
    H, W = img.shape
    tmp = np.empty((H, W), dtype=np.float32)
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            acc = 0.0
            for j in range(-rad, rad + 1):
                xx = x + j
                if xx < 0:
                    xx = 0
                elif xx >= W:
                    xx = W - 1
                acc += img[y, xx] * k[j + rad]
            tmp[y, x] = acc
    for y in range(H):
        for i in range(-rad, rad + 1):
            yy = y + i
            if yy < 0:
                yy = 0
            elif yy >= H:
                yy = H - 1
            w = k[i + rad]
            if i == -rad:
                for x in range(W):
                    out[y, x] = tmp[yy, x] * w
            else:
                for x in range(W):
                    out[y, x] += tmp[yy, x] * w
    return out

@njit(fastmath=True, nogil=True)
def fast_binom5_blur_2d(img):
    # Separable [1, 4, 6, 4, 1] / 16 Gaussian kernel (branch-free interior for SIMD auto-vectorization!)
    H, W = img.shape
    tmp = np.empty((H, W), dtype=np.float32)
    out = np.empty((H, W), dtype=np.float32)
    c0 = np.float32(0.375)
    c1 = np.float32(0.25)
    c2 = np.float32(0.0625)
    for y in range(H):
        tmp[y, 0] = (c0 + c1 + c2) * img[y, 0] + c1 * img[y, 1] + c2 * img[y, 2]
        tmp[y, 1] = (c1 + c2) * img[y, 0] + c0 * img[y, 1] + c1 * img[y, 2] + c2 * img[y, 3]
        for x in range(2, W - 2):
            tmp[y, x] = c2 * (img[y, x - 2] + img[y, x + 2]) + c1 * (img[y, x - 1] + img[y, x + 1]) + c0 * img[y, x]
        tmp[y, W - 2] = c2 * img[y, W - 4] + c1 * img[y, W - 3] + c0 * img[y, W - 2] + (c1 + c2) * img[y, W - 1]
        tmp[y, W - 1] = c2 * img[y, W - 3] + c1 * img[y, W - 2] + (c0 + c1 + c2) * img[y, W - 1]

    for x in range(W):
        out[0, x] = (c0 + c1 + c2) * tmp[0, x] + c1 * tmp[1, x] + c2 * tmp[2, x]
        out[1, x] = (c1 + c2) * tmp[0, x] + c0 * tmp[1, x] + c1 * tmp[2, x] + c2 * tmp[3, x]
        for y in range(2, H - 2):
            out[y, x] = c2 * (tmp[y - 2, x] + tmp[y + 2, x]) + c1 * (tmp[y - 1, x] + tmp[y + 1, x]) + c0 * tmp[y, x]
        out[H - 2, x] = c2 * tmp[H - 4, x] + c1 * tmp[H - 3, x] + c0 * tmp[H - 2, x] + (c1 + c2) * tmp[H - 1, x]
        out[H - 1, x] = c2 * tmp[H - 3, x] + c1 * tmp[H - 2, x] + (c0 + c1 + c2) * tmp[H - 1, x]
    return out

@njit(fastmath=True, nogil=True)
def max_filter_2d(img, rad):
    if rad <= 0:
        return img.copy()
    H, W = img.shape
    tmp = np.empty((H, W), dtype=np.float32)
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            m = img[y, x]
            x0 = 0 if x - rad < 0 else x - rad
            x1 = W - 1 if x + rad >= W else x + rad
            for xx in range(x0, x1 + 1):
                v = img[y, xx]
                if v > m:
                    m = v
            tmp[y, x] = m
    for y in range(H):
        y0 = 0 if y - rad < 0 else y - rad
        y1 = H - 1 if y + rad >= H else y + rad
        for x in range(W):
            m = tmp[y, x]
            for yy in range(y0, y1 + 1):
                v = tmp[yy, x]
                if v > m:
                    m = v
            out[y, x] = m
    return out

@njit(fastmath=True, nogil=True)
def min_filter_2d(img, rad):
    if rad <= 0:
        return img.copy()
    H, W = img.shape
    tmp = np.empty((H, W), dtype=np.float32)
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            m = img[y, x]
            x0 = 0 if x - rad < 0 else x - rad
            x1 = W - 1 if x + rad >= W else x + rad
            for xx in range(x0, x1 + 1):
                v = img[y, xx]
                if v < m:
                    m = v
            tmp[y, x] = m
    for y in range(H):
        y0 = 0 if y - rad < 0 else y - rad
        y1 = H - 1 if y + rad >= H else y + rad
        for x in range(W):
            m = tmp[y, x]
            for yy in range(y0, y1 + 1):
                v = tmp[yy, x]
                if v < m:
                    m = v
            out[y, x] = m
    return out

@njit(fastmath=True, nogil=True)
def resize_bilinear_2d(img, new_h, new_w):
    H, W = img.shape
    if H == new_h and W == new_w:
        return img.copy()
    out = np.empty((new_h, new_w), dtype=np.float32)
    scale_y = (H - 1.0) / max(new_h - 1.0, 1.0)
    scale_x = (W - 1.0) / max(new_w - 1.0, 1.0)
    for y in range(new_h):
        sy = y * scale_y
        y0 = int(np.floor(sy))
        y1 = y0 + 1 if y0 + 1 < H else H - 1
        wy = sy - y0
        for x in range(new_w):
            sx = x * scale_x
            x0 = int(np.floor(sx))
            x1 = x0 + 1 if x0 + 1 < W else W - 1
            wx = sx - x0
            out[y, x] = (1.0 - wy) * ((1.0 - wx) * img[y0, x0] + wx * img[y0, x1]) + wy * ((1.0 - wx) * img[y1, x0] + wx * img[y1, x1])
    return out

@njit(fastmath=True, nogil=True)
def bilerp_2d(arr, sy, sx):
    Hs, Ws = arr.shape
    if sx < 0.0:
        sx = 0.0
    elif sx > Ws - 1.0:
        sx = Ws - 1.0
    if sy < 0.0:
        sy = 0.0
    elif sy > Hs - 1.0:
        sy = Hs - 1.0
    x0 = int(np.floor(sx))
    y0 = int(np.floor(sy))
    x1 = x0 + 1 if x0 + 1 < Ws else Ws - 1
    y1 = y0 + 1 if y0 + 1 < Hs else Hs - 1
    wx = sx - x0
    wy = sy - y0
    return (1.0 - wy) * ((1.0 - wx) * arr[y0, x0] + wx * arr[y0, x1]) + wy * ((1.0 - wx) * arr[y1, x0] + wx * arr[y1, x1])

@njit(fastmath=True, nogil=True)
def warp_2d_rep(img, u, v):
    H, W = img.shape
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            sx = x - u[y, x]
            sy = y - v[y, x]
            if sx < 0.0:
                sx = 0.0
            elif sx > W - 1.0:
                sx = W - 1.0
            if sy < 0.0:
                sy = 0.0
            elif sy > H - 1.0:
                sy = H - 1.0
            x0 = int(np.floor(sx))
            y0 = int(np.floor(sy))
            x1 = x0 + 1 if x0 + 1 < W else W - 1
            y1 = y0 + 1 if y0 + 1 < H else H - 1
            wx = sx - x0
            wy = sy - y0
            out[y, x] = (1.0 - wy) * ((1.0 - wx) * img[y0, x0] + wx * img[y0, x1]) + wy * ((1.0 - wx) * img[y1, x0] + wx * img[y1, x1])
    return out

@njit(fastmath=True, nogil=True)
def lk_level_step(s1, s2, u, v, win_sigma, reg_s, max_step):
    H, W = s1.shape
    w1 = warp_2d_rep(s1, u, v)
    Ix = np.zeros((H, W), dtype=np.float32)
    Iy = np.zeros((H, W), dtype=np.float32)
    echo_w = np.empty((H, W), dtype=np.float32)
    It = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            It[y, x] = w1[y, x] - s2[y, x]
            mx = w1[y, x] if w1[y, x] > s2[y, x] else s2[y, x]
            echo_w[y, x] = 0.02 + mx * (1.0 / 255.0)
    for y in range(H):
        for x in range(1, W - 1):
            m_r = 0.5 * (w1[y, x + 1] + s2[y, x + 1])
            m_l = 0.5 * (w1[y, x - 1] + s2[y, x - 1])
            Ix[y, x] = 0.5 * (m_r - m_l)
    for y in range(1, H - 1):
        for x in range(W):
            m_d = 0.5 * (w1[y + 1, x] + s2[y + 1, x])
            m_u = 0.5 * (w1[y - 1, x] + s2[y - 1, x])
            Iy[y, x] = 0.5 * (m_d - m_u)

    wIx2 = np.empty((H, W), dtype=np.float32)
    wIy2 = np.empty((H, W), dtype=np.float32)
    wIxy = np.empty((H, W), dtype=np.float32)
    wIxt = np.empty((H, W), dtype=np.float32)
    wIyt = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            ew = echo_w[y, x]
            ix = Ix[y, x]
            iy = Iy[y, x]
            it = It[y, x]
            wIx2[y, x] = ew * ix * ix
            wIy2[y, x] = ew * iy * iy
            wIxy[y, x] = ew * ix * iy
            wIxt[y, x] = ew * ix * it
            wIyt[y, x] = ew * iy * it

    Sxx = gaussian_blur_2d(wIx2, win_sigma)
    Syy = gaussian_blur_2d(wIy2, win_sigma)
    Sxy = gaussian_blur_2d(wIxy, win_sigma)
    bx = gaussian_blur_2d(wIxt, win_sigma)
    by = gaussian_blur_2d(wIyt, win_sigma)

    uw = np.empty((H, W), dtype=np.float32)
    vw = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            a = Sxx[y, x] + reg_s
            d = Syy[y, x] + reg_s
            b = Sxy[y, x]
            det = a * d - b * b + 1e-6
            du = (d * bx[y, x] - b * by[y, x]) / det
            dv = (a * by[y, x] - b * bx[y, x]) / det
            if du > max_step:
                du = max_step
            elif du < -max_step:
                du = -max_step
            if dv > max_step:
                dv = max_step
            elif dv < -max_step:
                dv = -max_step
            ew = echo_w[y, x]
            uw[y, x] = (u[y, x] + du) * ew
            vw[y, x] = (v[y, x] + dv) * ew

    smooth_sig = win_sigma * 1.5
    norm_w = gaussian_blur_2d(echo_w, smooth_sig)
    u_out = gaussian_blur_2d(uw, smooth_sig)
    v_out = gaussian_blur_2d(vw, smooth_sig)
    for y in range(H):
        for x in range(W):
            inv = 1.0 / (norm_w[y, x] + 1e-4)
            u_out[y, x] *= inv
            v_out[y, x] *= inv
    return u_out, v_out

def fft_global_shift(im1, im2, max_shift=36):
    H, W = im1.shape
    wy = np.hanning(H).astype(np.float32)
    wx = np.hanning(W).astype(np.float32)
    win = wy[:, None] * wx[None, :]
    wsum = float(np.sum(win))
    m1 = float(np.sum(im1 * win)) / wsum
    m2 = float(np.sum(im2 * win)) / wsum
    a1 = (im1 - m1) * win
    a2 = (im2 - m2) * win
    if np.max(np.abs(a1)) < 1e-3 or np.max(np.abs(a2)) < 1e-3:
        return 0.0, 0.0
    f1 = np.fft.rfft2(a1)
    f2 = np.fft.rfft2(a2)
    cross = f2 * np.conj(f1)
    mag = np.abs(cross)
    denom = mag + 0.05 * float(np.max(mag)) + 1e-6
    corr = np.fft.irfft2(cross / denom, s=(H, W))
    corr_s = np.fft.fftshift(corr)
    cy, cx = H // 2, W // 2
    sub = corr_s[cy - max_shift : cy + max_shift + 1, cx - max_shift : cx + max_shift + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dy = float(iy - max_shift)
    dx = float(ix - max_shift)
    if 0 < iy < sub.shape[0] - 1:
        v0, vm, vp = sub[iy, ix], sub[iy - 1, ix], sub[iy + 1, ix]
        den = 2.0 * (vm - 2.0 * v0 + vp)
        if abs(den) > 1e-9:
            dy += float(np.clip((vm - vp) / den, -0.5, 0.5))
    if 0 < ix < sub.shape[1] - 1:
        v0, vm, vp = sub[iy, ix], sub[iy, ix - 1], sub[iy, ix + 1]
        den = 2.0 * (vm - 2.0 * v0 + vp)
        if abs(den) > 1e-9:
            dx += float(np.clip((vm - vp) / den, -0.5, 0.5))
    return dx, dy

def fft_tile_init_24(im1, im2, max_shift=32):
    H, W = im1.shape
    dx_g, dy_g = fft_global_shift(im1, im2, max_shift=max_shift)
    starts = [0, 96, 192]
    u_grid = np.zeros((3, 3), dtype=np.float32)
    v_grid = np.zeros((3, 3), dtype=np.float32)
    for iy, sy in enumerate(starts):
        for ix, sx in enumerate(starts):
            t1 = im1[sy : sy + 192, sx : sx + 192]
            t2 = im2[sy : sy + 192, sx : sx + 192]
            e = float(np.mean(t1 > 20.0) + np.mean(t2 > 20.0)) * 0.5
            if e > 0.03:
                ms = min(max_shift, 64)
                dx_t, dy_t = fft_global_shift(t1, t2, max_shift=ms)
                if abs(dx_t - dx_g) < 18.0 and abs(dy_t - dy_g) < 18.0:
                    w = min(1.0, e / 0.12)
                    u_grid[iy, ix] = w * dx_t + (1.0 - w) * dx_g
                    v_grid[iy, ix] = w * dy_t + (1.0 - w) * dy_g
                else:
                    u_grid[iy, ix] = dx_g
                    v_grid[iy, ix] = dy_g
            else:
                u_grid[iy, ix] = dx_g
                v_grid[iy, ix] = dy_g
    u24 = resize_bilinear_2d(u_grid, 24, 24) * np.float32(24.0 / W)
    v24 = resize_bilinear_2d(v_grid, 24, 24) * np.float32(24.0 / H)
    return u24, v24

@njit(fastmath=True, nogil=True)
def pyramidal_lk_general(im1_raw, im2_raw, u24_init, v24_init, mode, top_scale, win_sigma, reg):
    H0, W0 = im1_raw.shape
    p1_384 = np.empty((H0, W0), dtype=np.float32)
    p2_384 = np.empty((H0, W0), dtype=np.float32)
    mx1 = 0.0
    mx2 = 0.0
    for y in range(H0):
        for x in range(W0):
            v1 = im1_raw[y, x]
            v2 = im2_raw[y, x]
            if mode == 0:
                s1 = np.sqrt(v1 if v1 > 0.0 else 0.0) * 16.0
                s2 = np.sqrt(v2 if v2 > 0.0 else 0.0) * 16.0
            else:
                s1 = (v1 - 45.0) * 1.25 if v1 > 45.0 else 0.0
                s2 = (v2 - 45.0) * 1.25 if v2 > 45.0 else 0.0
            p1_384[y, x] = s1
            p2_384[y, x] = s2
            if s1 > mx1:
                mx1 = s1
            if s2 > mx2:
                mx2 = s2
    if mx1 < 2.0 or mx2 < 2.0:
        sc = np.float32(W0 / 24.0)
        return resize_bilinear_2d(u24_init, H0, W0) * sc, resize_bilinear_2d(v24_init, H0, W0) * sc

    p1_384 = gaussian_blur_2d(p1_384, 1.0)
    p2_384 = gaussian_blur_2d(p2_384, 1.0)
    p1_192 = resize_bilinear_2d(gaussian_blur_2d(p1_384, 1.0), 192, 192)
    p2_192 = resize_bilinear_2d(gaussian_blur_2d(p2_384, 1.0), 192, 192)
    p1_96 = resize_bilinear_2d(gaussian_blur_2d(p1_192, 1.0), 96, 96)
    p2_96 = resize_bilinear_2d(gaussian_blur_2d(p2_192, 1.0), 96, 96)
    p1_48 = resize_bilinear_2d(gaussian_blur_2d(p1_96, 1.0), 48, 48)
    p2_48 = resize_bilinear_2d(gaussian_blur_2d(p2_96, 1.0), 48, 48)
    p1_24 = resize_bilinear_2d(gaussian_blur_2d(p1_48, 1.0), 24, 24)
    p2_24 = resize_bilinear_2d(gaussian_blur_2d(p2_48, 1.0), 24, 24)

    p1_36 = resize_bilinear_2d(p1_48, 36, 36)
    p2_36 = resize_bilinear_2d(p2_48, 36, 36)
    p1_72 = resize_bilinear_2d(p1_96, 72, 72)
    p2_72 = resize_bilinear_2d(p2_96, 72, 72)
    p1_144 = resize_bilinear_2d(p1_192, 144, 144)
    p2_144 = resize_bilinear_2d(p2_192, 144, 144)

    pyr1 = (p1_24, p1_36, p1_48, p1_72, p1_96, p1_144, p1_192, p1_384)
    pyr2 = (p2_24, p2_36, p2_48, p2_72, p2_96, p2_144, p2_192, p2_384)
    scales = (24, 36, 48, 72, 96, 144, 192, 384)

    u = u24_init.copy()
    v = v24_init.copy()
    prev_s = 24
    for idx in range(8):
        s = scales[idx]
        if s > top_scale:
            break
        if s != prev_s:
            ratio = np.float32(s / prev_s)
            u = resize_bilinear_2d(u, s, s) * ratio
            v = resize_bilinear_2d(v, s, s) * ratio
            prev_s = s
        reg_s = np.float32(reg * np.sqrt(s / H0))
        u, v = lk_level_step(pyr1[idx], pyr2[idx], u, v, win_sigma, reg_s, 3.0)

    if prev_s != H0:
        ratio = np.float32(H0 / prev_s)
        u = resize_bilinear_2d(u, H0, W0) * ratio
        v = resize_bilinear_2d(v, H0, W0) * ratio
    return u, v

def compute_triple_flows(x_seq):
    f12 = x_seq[12].astype(np.float32)
    f11 = x_seq[11].astype(np.float32)
    f10 = x_seq[10].astype(np.float32)
    f9  = x_seq[9].astype(np.float32)
    f8  = x_seq[8].astype(np.float32)
    f6  = x_seq[6].astype(np.float32)
    f4  = x_seq[4].astype(np.float32)
    f0  = x_seq[0].astype(np.float32)

    s12 = np.sqrt(np.maximum(f12, 0.0)).astype(np.float32) * 16.0
    s11 = np.sqrt(np.maximum(f11, 0.0)).astype(np.float32) * 16.0
    s10 = np.sqrt(np.maximum(f10, 0.0)).astype(np.float32) * 16.0
    s8  = np.sqrt(np.maximum(f8,  0.0)).astype(np.float32) * 16.0
    s4  = np.sqrt(np.maximum(f4,  0.0)).astype(np.float32) * 16.0
    s0  = np.sqrt(np.maximum(f0,  0.0)).astype(np.float32) * 16.0

    u1i, v1i = fft_tile_init_24(s11, s12, 18)
    u1, v1 = pyramidal_lk_general(f11, f12, u1i, v1i, 0, 384, 3.5, 24.0)

    u2i, v2i = fft_tile_init_24(s10, s12, 28)
    u2, v2 = pyramidal_lk_general(f10, f12, u2i, v2i, 0, 192, 3.8, 26.0)

    u4i, v4i = fft_tile_init_24(s8, s12, 46)
    u4, v4 = pyramidal_lk_general(f8, f12, u4i, v4i, 0, 192, 4.2, 30.0)

    u8i, v8i = fft_tile_init_24(s4, s12, 72)
    u8, v8 = pyramidal_lk_general(f4, f12, u8i, v8i, 0, 192, 5.5, 40.0)

    u12i, v12i = fft_tile_init_24(s0, s12, 90)
    u12, v12 = pyramidal_lk_general(f0, f12, u12i, v12i, 0, 96, 6.0, 48.0)

    u_rec = (0.44 * u1 + 0.34 * (u2 * 0.5) + 0.22 * (u4 * 0.25)).astype(np.float32)
    v_rec = (0.44 * v1 + 0.34 * (v2 * 0.5) + 0.22 * (v4 * 0.25)).astype(np.float32)

    u_str = (0.35 * (u4 * 0.25) + 0.40 * (u8 * 0.125) + 0.25 * (u12 / 12.0)).astype(np.float32)
    v_str = (0.35 * (v4 * 0.25) + 0.40 * (v8 * 0.125) + 0.25 * (v12 / 12.0)).astype(np.float32)

    ur24 = resize_bilinear_2d(u_rec, 24, 24) * np.float32(24.0 / 384.0)
    vr24 = resize_bilinear_2d(v_rec, 24, 24) * np.float32(24.0 / 384.0)
    uc3, vc3 = pyramidal_lk_general(f9, f12, ur24 * 3.0, vr24 * 3.0, 1, 192, 3.8, 28.0)
    u_core = (uc3 / 3.0).astype(np.float32)
    v_core = (vc3 / 3.0).astype(np.float32)

    return u_rec, v_rec, u_str, v_str, u_core, v_core

@njit(fastmath=True, nogil=True)
def step_traj_only(px, py, u, v):
    H, W = u.shape
    oob = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            cx = px[y, x]
            cy = py[y, x]
            ccx = 0.0 if cx < 0.0 else (W - 1.0 if cx > W - 1.0 else cx)
            ccy = 0.0 if cy < 0.0 else (H - 1.0 if cy > H - 1.0 else cy)
            ix0 = int(np.floor(ccx))
            iy0 = int(np.floor(ccy))
            ix1 = ix0 + 1 if ix0 + 1 < W else W - 1
            iy1 = iy0 + 1 if iy0 + 1 < H else H - 1
            wx = ccx - ix0
            wy = ccy - iy0
            ux = (1.0 - wy) * ((1.0 - wx) * u[iy0, ix0] + wx * u[iy0, ix1]) + wy * ((1.0 - wx) * u[iy1, ix0] + wx * u[iy1, ix1])
            vy = (1.0 - wy) * ((1.0 - wx) * v[iy0, ix0] + wx * v[iy0, ix1]) + wy * ((1.0 - wx) * v[iy1, ix0] + wx * v[iy1, ix1])
            nx = cx - ux
            ny = cy - vy
            px[y, x] = nx
            py[y, x] = ny
            dx_oob = -nx if nx < 0.0 else (nx - (W - 1.0) if nx > W - 1.0 else 0.0)
            dy_oob = -ny if ny < 0.0 else (ny - (H - 1.0) if ny > H - 1.0 else 0.0)
            oob[y, x] = np.sqrt(dx_oob * dx_oob + dy_oob * dy_oob)
    return oob

@njit(fastmath=True, nogil=True)
def sample_with_oob_blur(px, py, oob, img, img_blur):
    H, W = img.shape
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            nx = px[y, x]
            ny = py[y, x]
            sx = 0.0 if nx < 0.0 else (W - 1.0 if nx > W - 1.0 else nx)
            sy = 0.0 if ny < 0.0 else (H - 1.0 if ny > H - 1.0 else ny)
            x0 = int(np.floor(sx))
            y0 = int(np.floor(sy))
            x1 = x0 + 1 if x0 + 1 < W else W - 1
            y1 = y0 + 1 if y0 + 1 < H else H - 1
            wx = sx - x0
            wy = sy - y0
            w00 = (1.0 - wy) * (1.0 - wx)
            w01 = (1.0 - wy) * wx
            w10 = wy * (1.0 - wx)
            w11 = wy * wx
            val = w00 * img[y0, x0] + w01 * img[y0, x1] + w10 * img[y1, x0] + w11 * img[y1, x1]
            d = oob[y, x]
            if d > 0.0:
                vb = w00 * img_blur[y0, x0] + w01 * img_blur[y0, x1] + w10 * img_blur[y1, x0] + w11 * img_blur[y1, x1]
                alpha = np.exp(-d * 0.08)
                decay = np.exp(-d * 0.015)
                val = (alpha * val + (1.0 - alpha) * vb) * decay
            out[y, x] = val
    return out

@njit(fastmath=True, nogil=True)
def sample_plain(px, py, img):
    H, W = img.shape
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            nx = px[y, x]
            ny = py[y, x]
            sx = 0.0 if nx < 0.0 else (W - 1.0 if nx > W - 1.0 else nx)
            sy = 0.0 if ny < 0.0 else (H - 1.0 if ny > H - 1.0 else ny)
            x0 = int(np.floor(sx))
            y0 = int(np.floor(sy))
            x1 = x0 + 1 if x0 + 1 < W else W - 1
            y1 = y0 + 1 if y0 + 1 < H else H - 1
            wx = sx - x0
            wy = sy - y0
            out[y, x] = (1.0 - wy) * ((1.0 - wx) * img[y0, x0] + wx * img[y0, x1]) + wy * ((1.0 - wx) * img[y1, x0] + wx * img[y1, x1])
    return out

@njit(fastmath=True, nogil=True)
def sample_kinematic_perturbations(px_m, py_m, f_den, fden_blur):
    H, W = f_den.shape
    z_fast = np.empty((H, W), dtype=np.float32)
    z_slow = np.empty((H, W), dtype=np.float32)
    z_right = np.empty((H, W), dtype=np.float32)
    z_left = np.empty((H, W), dtype=np.float32)
    cos12 = np.float32(0.9781476)
    sin12 = np.float32(0.2079117)

    for y in range(H):
        fy = float(y)
        for x in range(W):
            fx = float(x)
            dx = fx - px_m[y, x]
            dy = fy - py_m[y, x]
            xs0 = fx - 1.16 * dx; ys0 = fy - 1.16 * dy
            xs1 = fx - 0.84 * dx; ys1 = fy - 0.84 * dy
            xs2 = fx - (cos12 * dx - sin12 * dy); ys2 = fy - (sin12 * dx + cos12 * dy)
            xs3 = fx - (cos12 * dx + sin12 * dy); ys3 = fy - (-sin12 * dx + cos12 * dy)
            pts_x = (xs0, xs1, xs2, xs3)
            pts_y = (ys0, ys1, ys2, ys3)
            vals = np.empty(4, dtype=np.float32)
            for m in range(4):
                nx = pts_x[m]
                ny = pts_y[m]
                dx_o = -nx if nx < 0.0 else (nx - (W - 1.0) if nx > W - 1.0 else 0.0)
                dy_o = -ny if ny < 0.0 else (ny - (H - 1.0) if ny > H - 1.0 else 0.0)
                sx = 0.0 if nx < 0.0 else (W - 1.0 if nx > W - 1.0 else nx)
                sy = 0.0 if ny < 0.0 else (H - 1.0 if ny > H - 1.0 else ny)
                x0 = int(np.floor(sx))
                y0 = int(np.floor(sy))
                x1 = x0 + 1 if x0 + 1 < W else W - 1
                y1 = y0 + 1 if y0 + 1 < H else H - 1
                wx = sx - x0
                wy = sy - y0
                val = (1.0 - wy) * ((1.0 - wx) * f_den[y0, x0] + wx * f_den[y0, x1]) + wy * ((1.0 - wx) * f_den[y1, x0] + wx * f_den[y1, x1])
                if dx_o > 0.0 or dy_o > 0.0:
                    d = np.sqrt(dx_o * dx_o + dy_o * dy_o)
                    vb = (1.0 - wy) * ((1.0 - wx) * fden_blur[y0, x0] + wx * fden_blur[y0, x1]) + wy * ((1.0 - wx) * fden_blur[y1, x0] + wx * fden_blur[y1, x1])
                    al = np.exp(-d * 0.08)
                    val = (al * val + (1.0 - al) * vb) * np.exp(-d * 0.015)
                vals[m] = val
            z_fast[y, x] = vals[0]
            z_slow[y, x] = vals[1]
            z_right[y, x] = vals[2]
            z_left[y, x] = vals[3]
    return z_fast, z_slow, z_right, z_left

@njit(fastmath=True, nogil=True)
def filters_native(z_main):
    g2 = fast_binom5_blur_2d(fast_binom5_blur_2d(z_main))
    z_192 = np.empty((192, 192), dtype=np.float32)
    zsq_192 = np.empty((192, 192), dtype=np.float32)
    mp_192 = np.empty((192, 192), dtype=np.float32)
    for y in range(192):
        y2 = y * 2
        for x in range(192):
            x2 = x * 2
            v = 0.25 * (g2[y2, x2] + g2[y2, x2 + 1] + g2[y2 + 1, x2] + g2[y2 + 1, x2 + 1])
            z_192[y, x] = v
            zsq_192[y, x] = v * v
            a = z_main[y2, x2]; b = z_main[y2, x2 + 1]
            c = z_main[y2 + 1, x2]; d = z_main[y2 + 1, x2 + 1]
            if b > a: a = b
            if c > a: a = c
            if d > a: a = d
            mp_192[y, x] = a
    g6_192 = gaussian_blur_2d(z_192, 2.8)
    gsq_192 = gaussian_blur_2d(zsq_192, 2.8)
    std6_192 = np.empty((192, 192), dtype=np.float32)
    for y in range(192):
        for x in range(192):
            vv = gsq_192[y, x] - g6_192[y, x] * g6_192[y, x]
            std6_192[y, x] = np.sqrt(vv) if vv > 0.0 else 0.0

    z_96 = np.empty((96, 96), dtype=np.float32)
    for y in range(96):
        y2 = y * 2
        for x in range(96):
            x2 = x * 2
            z_96[y, x] = 0.25 * (g6_192[y2, x2] + g6_192[y2, x2 + 1] + g6_192[y2 + 1, x2] + g6_192[y2 + 1, x2 + 1])
    g16_96 = gaussian_blur_2d(z_96, 3.4)

    z_48 = np.empty((48, 48), dtype=np.float32)
    for y in range(48):
        y2 = y * 2
        for x in range(48):
            x2 = x * 2
            z_48[y, x] = 0.25 * (g16_96[y2, x2] + g16_96[y2, x2 + 1] + g16_96[y2 + 1, x2] + g16_96[y2 + 1, x2 + 1])
    g36_48 = gaussian_blur_2d(z_48, 3.6)

    m2 = max_filter_2d(z_main, 2)
    m6_192 = max_filter_2d(mp_192, 3)
    m13_192 = max_filter_2d(mp_192, 6)
    return g2, g6_192, g16_96, g36_48, std6_192, m2, m6_192, m13_192

@njit(fastmath=True, nogil=True)
def batch_cones_4scale(z):
    thrs = (16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    deltas = (4.0, 8.0, 10.0, 10.0, 10.0, 10.0)
    H, W = z.shape
    C1 = np.empty((6, 384, 384), dtype=np.float32)
    C5 = np.empty((6, 192, 192), dtype=np.float32)
    C11 = np.empty((6, 96, 96), dtype=np.float32)
    C22 = np.empty((6, 48, 48), dtype=np.float32)
    ind = np.empty((H, W), dtype=np.float32)
    i192 = np.empty((192, 192), dtype=np.float32)
    i96 = np.empty((96, 96), dtype=np.float32)
    i48 = np.empty((48, 48), dtype=np.float32)

    for k in range(6):
        inv2d = 1.0 / (2.0 * deltas[k])
        lo = thrs[k] - deltas[k]
        for y in range(H):
            for x in range(W):
                v = (z[y, x] - lo) * inv2d
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                ind[y, x] = v
        c1 = fast_binom5_blur_2d(fast_binom5_blur_2d(ind))
        C1[k] = c1
        for y in range(192):
            y2 = y * 2
            for x in range(192):
                x2 = x * 2
                i192[y, x] = 0.25 * (c1[y2, x2] + c1[y2, x2 + 1] + c1[y2 + 1, x2] + c1[y2 + 1, x2 + 1])
        c5 = gaussian_blur_2d(i192, 2.2)
        C5[k] = c5
        for y in range(96):
            y2 = y * 2
            for x in range(96):
                x2 = x * 2
                i96[y, x] = 0.25 * (c5[y2, x2] + c5[y2, x2 + 1] + c5[y2 + 1, x2] + c5[y2 + 1, x2 + 1])
        c11 = gaussian_blur_2d(i96, 2.4)
        C11[k] = c11
        for y in range(48):
            y2 = y * 2
            for x in range(48):
                x2 = x * 2
                i48[y, x] = 0.25 * (c11[y2, x2] + c11[y2, x2 + 1] + c11[y2 + 1, x2] + c11[y2 + 1, x2 + 1])
        C22[k] = gaussian_blur_2d(i48, 2.4)
    return C1, C5, C11, C22

@njit(fastmath=True, nogil=True)
def batch_cones_2scale(z, k_start, k_end):
    thrs = (16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    deltas = (4.0, 8.0, 10.0, 10.0, 10.0, 10.0)
    n_k = k_end - k_start
    C3 = np.empty((n_k, 192, 192), dtype=np.float32)
    C9 = np.empty((n_k, 96, 96), dtype=np.float32)
    z192 = np.empty((192, 192), dtype=np.float32)
    for y in range(192):
        y2 = y * 2
        for x in range(192):
            x2 = x * 2
            z192[y, x] = 0.25 * (z[y2, x2] + z[y2, x2 + 1] + z[y2 + 1, x2] + z[y2 + 1, x2 + 1])
    i192 = np.empty((192, 192), dtype=np.float32)
    i96 = np.empty((96, 96), dtype=np.float32)
    for idx_k in range(n_k):
        k = k_start + idx_k
        inv2d = 1.0 / (2.0 * deltas[k])
        lo = thrs[k] - deltas[k]
        for y in range(192):
            for x in range(192):
                v = (z192[y, x] - lo) * inv2d
                if v < 0.0: v = 0.0
                elif v > 1.0: v = 1.0
                i192[y, x] = v
        c3 = gaussian_blur_2d(i192, 1.5)
        C3[idx_k] = c3
        for y in range(96):
            y2 = y * 2
            for x in range(96):
                x2 = x * 2
                i96[y, x] = 0.25 * (c3[y2, x2] + c3[y2, x2 + 1] + c3[y2 + 1, x2] + c3[y2 + 1, x2 + 1])
        C9[idx_k] = gaussian_blur_2d(i96, 2.2)
    return C3, C9

@njit(fastmath=True, nogil=True)
def batch_anisotropic_ensemble_4scale(z_main, z_den, z_str, z_core, z_fast, z_slow, z_right, z_left):
    thrs = (16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    deltas = (4.0, 8.0, 10.0, 10.0, 10.0, 10.0)
    H, W = z_main.shape
    E1 = np.empty((6, 384, 384), dtype=np.float32)
    E5 = np.empty((6, 192, 192), dtype=np.float32)
    E11 = np.empty((6, 96, 96), dtype=np.float32)
    E22 = np.empty((6, 48, 48), dtype=np.float32)
    raw_e = np.empty((H, W), dtype=np.float32)
    e192 = np.empty((192, 192), dtype=np.float32)
    e96 = np.empty((96, 96), dtype=np.float32)
    e48 = np.empty((48, 48), dtype=np.float32)

    for k in range(6):
        inv2d = 1.0 / (2.0 * deltas[k])
        lo = thrs[k] - deltas[k]
        for y in range(H):
            for x in range(W):
                v0 = (z_main[y, x] - lo) * inv2d
                if v0 < 0.0: v0 = 0.0
                elif v0 > 1.0: v0 = 1.0
                v1 = (z_den[y, x] - lo) * inv2d
                if v1 < 0.0: v1 = 0.0
                elif v1 > 1.0: v1 = 1.0
                v2 = (z_str[y, x] - lo) * inv2d
                if v2 < 0.0: v2 = 0.0
                elif v2 > 1.0: v2 = 1.0
                v3 = (z_core[y, x] - lo) * inv2d
                if v3 < 0.0: v3 = 0.0
                elif v3 > 1.0: v3 = 1.0
                v4 = (z_fast[y, x] - lo) * inv2d
                if v4 < 0.0: v4 = 0.0
                elif v4 > 1.0: v4 = 1.0
                v5 = (z_slow[y, x] - lo) * inv2d
                if v5 < 0.0: v5 = 0.0
                elif v5 > 1.0: v5 = 1.0
                v6 = (z_right[y, x] - lo) * inv2d
                if v6 < 0.0: v6 = 0.0
                elif v6 > 1.0: v6 = 1.0
                v7 = (z_left[y, x] - lo) * inv2d
                if v7 < 0.0: v7 = 0.0
                elif v7 > 1.0: v7 = 1.0
                raw_e[y, x] = 0.24 * v0 + 0.22 * v1 + 0.14 * v2 + 0.14 * v3 + 0.065 * (v4 + v5 + v6 + v7)
        e1 = fast_binom5_blur_2d(raw_e)
        E1[k] = e1
        for y in range(192):
            y2 = y * 2
            for x in range(192):
                x2 = x * 2
                e192[y, x] = 0.25 * (e1[y2, x2] + e1[y2, x2 + 1] + e1[y2 + 1, x2] + e1[y2 + 1, x2 + 1])
        e5 = gaussian_blur_2d(e192, 2.2)
        E5[k] = e5
        for y in range(96):
            y2 = y * 2
            for x in range(96):
                x2 = x * 2
                e96[y, x] = 0.25 * (e5[y2, x2] + e5[y2, x2 + 1] + e5[y2 + 1, x2] + e5[y2 + 1, x2 + 1])
        e11 = gaussian_blur_2d(e96, 2.4)
        E11[k] = e11
        for y in range(48):
            y2 = y * 2
            for x in range(48):
                x2 = x * 2
                e48[y, x] = 0.25 * (e11[y2, x2] + e11[y2, x2 + 1] + e11[y2 + 1, x2] + e11[y2 + 1, x2 + 1])
        E22[k] = gaussian_blur_2d(e48, 2.4)
    return E1, E5, E11, E22

@njit(fastmath=True, nogil=True)
def build_features(
    z_main, z_den, z_str, z_core, z_open, z_fast, z_slow, z_right, z_left,
    d1_lag, d3_lag, dprev_lag, age_lag, vol_lag, oob_main,
    x12, x12_b8, speed_m, div_m, flow_sp, ctx0, ctx1, ctx2, ctx3, stride
):
    H, W = z_main.shape
    g2, g6_192, g16_96, g36_48, std6_192, m2, m6_192, m13_192 = filters_native(z_main)
    C1, C5, C11, C22 = batch_cones_4scale(z_main)
    E1, E5, E11, E22 = batch_anisotropic_ensemble_4scale(z_main, z_den, z_str, z_core, z_fast, z_slow, z_right, z_left)
    CD3, CD9 = batch_cones_2scale(z_den, 0, 6)
    CC3, CC9 = batch_cones_2scale(z_core, 2, 6)
    CO3, CO9 = batch_cones_2scale(z_open, 3, 6)
    CS3, CS9 = batch_cones_2scale(z_str, 0, 3)

    Hs = (H + stride - 1) // stride
    Ws = (W + stride - 1) // stride
    N = Hs * Ws
    F = np.empty((N, D_FEAT), dtype=np.float32)

    knots_z = (0.0, 10.0, 16.0, 40.0, 74.0, 105.0, 133.0, 160.0, 181.0, 200.0, 219.0)
    knots_den = (0.0, 16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    knots_m = (74.0, 133.0, 160.0, 181.0, 219.0)
    ve1 = np.empty(6, dtype=np.float32)
    ve5 = np.empty(6, dtype=np.float32)
    ve11 = np.empty(6, dtype=np.float32)

    inv255 = np.float32(1.0 / 255.0)
    idx = 0
    for ys in range(Hs):
        y = ys * stride
        y192 = (y - 0.5) * 0.5
        y96  = (y - 1.5) * 0.25
        y48  = (y - 3.5) * 0.125
        for xs in range(Ws):
            x = xs * stride
            x192 = (x - 0.5) * 0.5
            x96  = (x - 1.5) * 0.25
            x48  = (x - 3.5) * 0.125

            zm = z_main[y, x]; zd = z_den[y, x]; zs = z_str[y, x]; zc = z_core[y, x]; zo = z_open[y, x]
            c = 0

            for k in range(6):
                v1 = C1[k, y, x]
                v5 = bilerp_2d(C5[k], y192, x192)
                F[idx, c] = v1; c += 1
                F[idx, c] = v5; c += 1
                F[idx, c] = bilerp_2d(C11[k], y96, x96); c += 1
                F[idx, c] = bilerp_2d(C22[k], y48, x48); c += 1
                F[idx, c] = v1 * v1; c += 1
                F[idx, c] = v5 * v5; c += 1

            for k in range(6):
                e1 = E1[k, y, x]
                e5 = bilerp_2d(E5[k], y192, x192)
                e11 = bilerp_2d(E11[k], y96, x96)
                e22 = bilerp_2d(E22[k], y48, x48)
                if e5 < 0.0: e5 = 0.0
                if e11 < 0.0: e11 = 0.0
                ve1[k] = e1; ve5[k] = e5; ve11[k] = e11
                F[idx, c] = e1; c += 1
                F[idx, c] = e1 * e1; c += 1
                F[idx, c] = e5; c += 1
                F[idx, c] = e5 * e5; c += 1
                F[idx, c] = np.sqrt(e5); c += 1
                F[idx, c] = e11; c += 1
                F[idx, c] = np.sqrt(e11); c += 1
                F[idx, c] = e22; c += 1

            for k in range(6):
                F[idx, c] = bilerp_2d(CD3[k], y192, x192); c += 1
                F[idx, c] = bilerp_2d(CD9[k], y96, x96); c += 1

            vcc3_3 = 0.0; vcc3_5 = 0.0
            for ik in range(4):
                v3 = bilerp_2d(CC3[ik], y192, x192)
                if ik == 1: vcc3_3 = v3
                elif ik == 3: vcc3_5 = v3
                F[idx, c] = v3; c += 1
                F[idx, c] = bilerp_2d(CC9[ik], y96, x96); c += 1

            for ik in range(3):
                F[idx, c] = bilerp_2d(CO3[ik], y192, x192); c += 1
                F[idx, c] = bilerp_2d(CO9[ik], y96, x96); c += 1

            vcs3_1 = 0.0
            for ik in range(3):
                v3 = bilerp_2d(CS3[ik], y192, x192)
                if ik == 1: vcs3_1 = v3
                F[idx, c] = v3; c += 1
                F[idx, c] = bilerp_2d(CS9[ik], y96, x96); c += 1

            for k in range(11):
                val = zm - knots_z[k]; F[idx, c] = (val if val > 0.0 else 0.0) * inv255; c += 1
            for k in range(7):
                val = zd - knots_den[k]; F[idx, c] = (val if val > 0.0 else 0.0) * inv255; c += 1

            F[idx, c] = zs * inv255; c += 1
            F[idx, c] = zc * inv255; c += 1
            F[idx, c] = zo * inv255; c += 1
            zmin3 = zm if zm < zs else zs
            if zc < zmin3: zmin3 = zc
            zmax3 = zm if zm > zs else zs
            if zc > zmax3: zmax3 = zc
            F[idx, c] = zmin3 * inv255; c += 1
            F[idx, c] = (zmin3 - 74.0 if zmin3 > 74.0 else 0.0) * inv255; c += 1
            F[idx, c] = (zmin3 - 133.0 if zmin3 > 133.0 else 0.0) * inv255; c += 1
            F[idx, c] = (zmin3 - 181.0 if zmin3 > 181.0 else 0.0) * inv255; c += 1
            F[idx, c] = zmax3 * inv255; c += 1
            F[idx, c] = (zmax3 - zmin3) * inv255; c += 1
            kin_sp = (np.abs(z_fast[y, x] - z_slow[y, x]) + np.abs(z_right[y, x] - z_left[y, x])) * 0.5 * inv255
            F[idx, c] = kin_sp; c += 1

            vg2 = g2[y, x]
            vg6 = bilerp_2d(g6_192, y192, x192)
            vg16 = bilerp_2d(g16_96, y96, x96)
            vg36 = bilerp_2d(g36_48, y48, x48)
            F[idx, c] = vg2 * inv255; c += 1
            F[idx, c] = (vg2 - 133.0 if vg2 > 133.0 else 0.0) * inv255; c += 1
            F[idx, c] = (vg2 - 181.0 if vg2 > 181.0 else 0.0) * inv255; c += 1
            F[idx, c] = vg6 * inv255; c += 1
            F[idx, c] = (vg6 - 74.0 if vg6 > 74.0 else 0.0) * inv255; c += 1
            F[idx, c] = (vg6 - 133.0 if vg6 > 133.0 else 0.0) * inv255; c += 1
            F[idx, c] = (vg6 - 160.0 if vg6 > 160.0 else 0.0) * inv255; c += 1
            F[idx, c] = vg16 * inv255; c += 1
            F[idx, c] = (vg16 - 16.0 if vg16 > 16.0 else 0.0) * inv255; c += 1
            F[idx, c] = (vg16 - 74.0 if vg16 > 74.0 else 0.0) * inv255; c += 1
            F[idx, c] = vg36 * inv255; c += 1
            F[idx, c] = (vg36 - 25.0 if vg36 > 25.0 else 0.0) * inv255; c += 1
            F[idx, c] = bilerp_2d(std6_192, y192, x192) * inv255; c += 1

            vm2 = m2[y, x]
            vm6 = bilerp_2d(m6_192, y192, x192)
            vm13 = bilerp_2d(m13_192, y192, x192)
            for k in range(5):
                val = vm2 - knots_m[k]; F[idx, c] = (val if val > 0.0 else 0.0) * inv255; c += 1
            for k in range(5):
                val = vm6 - knots_m[k]; F[idx, c] = (val if val > 0.0 else 0.0) * inv255; c += 1
            for k in range(5):
                val = vm13 - knots_m[k]; F[idx, c] = (val if val > 0.0 else 0.0) * inv255; c += 1

            d1 = d1_lag[y, x]; d3 = d3_lag[y, x]; dp = dprev_lag[y, x]
            F[idx, c] = (d1 if d1 > 0.0 else 0.0) * inv255; c += 1
            F[idx, c] = (-d1 if d1 < 0.0 else 0.0) * inv255; c += 1
            F[idx, c] = (d3 if d3 > 0.0 else 0.0) * inv255; c += 1
            F[idx, c] = (-d3 if d3 < 0.0 else 0.0) * inv255; c += 1
            F[idx, c] = (dp if dp > 0.0 else 0.0) * inv255; c += 1
            F[idx, c] = (-dp if dp < 0.0 else 0.0) * inv255; c += 1
            age = age_lag[y, x]
            F[idx, c] = age; c += 1
            F[idx, c] = vol_lag[y, x] * inv255; c += 1

            F[idx, c] = ve5[2] * age; c += 1
            F[idx, c] = ve5[3] * age; c += 1
            F[idx, c] = ve5[4] * age; c += 1
            F[idx, c] = ve5[5] * age; c += 1
            F[idx, c] = ve11[2] * age; c += 1
            F[idx, c] = ve11[4] * age; c += 1
            org = vg16 * inv255
            F[idx, c] = ve5[2] * org; c += 1
            F[idx, c] = ve5[3] * org; c += 1
            F[idx, c] = ve5[4] * org; c += 1
            F[idx, c] = ve5[5] * org; c += 1
            d3n_s = d3 * inv255
            F[idx, c] = ve5[2] * d3n_s; c += 1
            F[idx, c] = ve5[3] * d3n_s; c += 1
            F[idx, c] = ve5[4] * d3n_s; c += 1
            F[idx, c] = ve5[5] * d3n_s; c += 1
            F[idx, c] = ve5[1] * vcs3_1; c += 1
            F[idx, c] = ve5[3] * vcc3_3; c += 1
            F[idx, c] = ve5[5] * vcc3_5; c += 1
            zo_n = zo * inv255
            F[idx, c] = ve1[3] * zo_n; c += 1
            F[idx, c] = ve1[4] * zo_n; c += 1
            F[idx, c] = ve1[5] * zo_n; c += 1

            F[idx, c] = x12[y, x] * inv255; c += 1
            F[idx, c] = x12_b8[y, x] * inv255; c += 1
            doob = oob_main[y, x]
            doob_n = doob * 0.02
            if doob_n > 1.0: doob_n = 1.0
            F[idx, c] = doob_n; c += 1
            F[idx, c] = (zm * inv255) * doob_n; c += 1
            F[idx, c] = speed_m[y, x]; c += 1
            F[idx, c] = div_m[y, x]; c += 1
            F[idx, c] = flow_sp[y, x]; c += 1
            F[idx, c] = ctx0; c += 1
            F[idx, c] = ctx1; c += 1
            F[idx, c] = ctx2; c += 1
            F[idx, c] = ctx3; c += 1
            F[idx, c] = 1.0; c += 1
            idx += 1
    return F

def prepare_window(x_seq):
    u_rec, v_rec, u_str, v_str, u_core, v_core = compute_triple_flows(x_seq)
    f12 = x_seq[12].astype(np.float32)
    f11 = x_seq[11].astype(np.float32)
    f10 = x_seq[10].astype(np.float32)
    f9  = x_seq[9].astype(np.float32)
    f8  = x_seq[8].astype(np.float32)
    f4  = x_seq[4].astype(np.float32)
    f0  = x_seq[0].astype(np.float32)

    f_open = max_filter_2d(min_filter_2d(f12, 1), 1)
    H, W = f12.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    w11 = warp_2d_rep(f11, u_rec, v_rec)
    px, py = xx.copy(), yy.copy()
    for _ in range(2):
        _ = step_traj_only(px, py, u_rec, v_rec)
    w10 = sample_plain(px, py, f10)
    _ = step_traj_only(px, py, u_rec, v_rec)
    w9 = sample_plain(px, py, f9)
    _ = step_traj_only(px, py, u_rec, v_rec)
    w8 = sample_plain(px, py, f8)

    pxs, pys = xx.copy(), yy.copy()
    for _ in range(8):
        _ = step_traj_only(pxs, pys, u_str, v_str)
    w4 = sample_plain(pxs, pys, f4)
    for _ in range(4):
        _ = step_traj_only(pxs, pys, u_str, v_str)
    w0 = sample_plain(pxs, pys, f0)

    f_den = (0.52 * f12 + 0.28 * w11 + 0.20 * w10).astype(np.float32)
    f12_blur = gaussian_blur_2d(f12, 12.0)
    fden_blur = gaussian_blur_2d(f_den, 12.0)

    d1_t0 = (f12 - w11).astype(np.float32)
    d3_t0 = (f_den - 0.5 * (w9 + w8)).astype(np.float32)
    dprev_t0 = (w10 - w8).astype(np.float32)
    vol_t0 = (np.abs(f12 - w11) + 0.5 * np.abs(w11 - w10)).astype(np.float32)
    age_t0 = (
        0.25 * (f12 >= 74.0) + 0.20 * (w10 >= 74.0) + 0.20 * (w8 >= 74.0) + 0.20 * (w4 >= 74.0) + 0.15 * (w0 >= 74.0)
        + 0.25 * (f12 >= 133.0) + 0.20 * (w8 >= 133.0) + 0.20 * (w4 >= 133.0)
    ).astype(np.float32) * 0.6

    f12_b8 = gaussian_blur_2d(f12, 8.0)
    u_mid = 0.6 * u_rec + 0.4 * u_str
    v_mid = 0.6 * v_rec + 0.4 * v_str
    speed_m = (np.sqrt(u_mid * u_mid + v_mid * v_mid) * (1.0 / 15.0)).astype(np.float32)
    div_m = np.zeros((H, W), dtype=np.float32)
    div_m[:, 1:-1] += 0.5 * (u_mid[:, 2:] - u_mid[:, :-2])
    div_m[1:-1, :] += 0.5 * (v_mid[2:, :] - v_mid[:-2, :])
    div_m = gaussian_blur_2d(div_m, 4.0)
    flow_sp = (
        (np.sqrt((u_rec - u_str) ** 2 + (v_rec - v_str) ** 2) + np.sqrt((u_core - u_rec) ** 2 + (v_core - v_rec) ** 2))
        * (1.0 / 15.0)
    ).astype(np.float32)

    ctx0 = np.float32(np.mean(f12) / 255.0)
    ctx1 = np.float32(np.mean(f12 >= 74.0))
    ctx2 = np.float32(np.mean(f12 >= 160.0) * 10.0)
    ctx3 = np.float32((np.mean(f12) - np.mean(x_seq[6])) / 255.0)

    return (
        u_rec, v_rec, u_str, v_str, u_core, v_core,
        f12, f_den, f_open, f12_blur, fden_blur,
        d1_t0, d3_t0, dprev_t0, age_t0, vol_t0,
        f12_b8, speed_m, div_m, flow_sp, ctx0, ctx1, ctx2, ctx3
    )

def iterate_window_features(x_seq, stride=1):
    (
        u_rec, v_rec, u_str, v_str, u_core, v_core,
        f12, f_den, f_open, f12_blur, fden_blur,
        d1_t0, d3_t0, dprev_t0, age_t0, vol_t0,
        f12_b8, speed_m, div_m, flow_sp, ctx0, ctx1, ctx2, ctx3
    ) = prepare_window(x_seq)

    H, W = f12.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    px_m, py_m = xx.copy(), yy.copy()
    px_s, py_s = xx.copy(), yy.copy()
    px_c, py_c = xx.copy(), yy.copy()

    for lt in range(12):
        a_lt = np.float32(min(0.58, 0.12 + 0.042 * lt))
        u_step = (1.0 - a_lt) * u_rec + a_lt * u_str
        v_step = (1.0 - a_lt) * v_rec + a_lt * v_str

        oob_m = step_traj_only(px_m, py_m, u_step, v_step)
        oob_s = step_traj_only(px_s, py_s, u_str, v_str)
        oob_c = step_traj_only(px_c, py_c, u_core, v_core)

        z_main = sample_with_oob_blur(px_m, py_m, oob_m, f12, f12_blur)
        z_den  = sample_with_oob_blur(px_m, py_m, oob_m, f_den, fden_blur)
        z_open = sample_with_oob_blur(px_m, py_m, oob_m, f_open, f12_blur)
        z_str  = sample_with_oob_blur(px_s, py_s, oob_s, f12, f12_blur)
        z_core = sample_with_oob_blur(px_c, py_c, oob_c, f12, f12_blur)

        z_fast, z_slow, z_right, z_left = sample_kinematic_perturbations(px_m, py_m, f_den, fden_blur)

        d1_lag    = sample_plain(px_m, py_m, d1_t0)
        d3_lag    = sample_plain(px_m, py_m, d3_t0)
        dprev_lag = sample_plain(px_m, py_m, dprev_t0)
        age_lag   = sample_plain(px_m, py_m, age_t0)
        vol_lag   = sample_plain(px_m, py_m, vol_t0)

        F = build_features(
            z_main, z_den, z_str, z_core, z_open, z_fast, z_slow, z_right, z_left,
            d1_lag, d3_lag, dprev_lag, age_lag, vol_lag, oob_m,
            f12, f12_b8, speed_m, div_m, flow_sp, ctx0, ctx1, ctx2, ctx3, stride
        )
        yield lt, F

def find_event_folds(X, Y, n_folds=4):
    N = len(X)
    sigs = {}
    for idx in range(N):
        for t in range(13):
            h = hash(X[idx, t, ::16, ::16].tobytes())
            sigs.setdefault(h, []).append((idx, 0, t))
        for t in range(12):
            h = hash(Y[idx, t, ::16, ::16].tobytes())
            sigs.setdefault(h, []).append((idx, 1, t))
    parent = list(range(N))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for h, items in sigs.items():
        if 1 < len(items) < 100:
            for a in range(len(items)):
                for b in range(a + 1, len(items)):
                    i1, s1, t1 = items[a]
                    i2, s2, t2 = items[b]
                    if find(i1) != find(i2):
                        arr1 = X[i1, t1] if s1 == 0 else Y[i1, t1]
                        arr2 = X[i2, t2] if s2 == 0 else Y[i2, t2]
                        if np.any(arr1 > 0) and np.array_equal(arr1, arr2):
                            union(i1, i2)
    comps = {}
    for i in range(N):
        comps.setdefault(find(i), []).append(i)
    events = sorted(comps.values(), key=lambda g: min(g))
    fold_id = np.zeros(N, dtype=np.int32)
    for e_idx, g in enumerate(events):
        f = e_idx % n_folds
        for w_idx in g:
            fold_id[w_idx] = f
    return fold_id

@njit(fastmath=True, nogil=True)
def eval_decode_counts(probs, targs, tau, weights, thresholds):
    N = probs.shape[0]
    hits = np.zeros(6, dtype=np.int64)
    fas = np.zeros(6, dtype=np.int64)
    for i in range(N):
        p0 = probs[i, 0]
        p1 = probs[i, 1]
        p2 = probs[i, 2]
        p3 = probs[i, 3]
        p4 = probs[i, 4]
        p5 = probs[i, 5]
        if p0 < 0.0: p0 = 0.0
        elif p0 > 1.0: p0 = 1.0
        if p1 > p0: p1 = p0
        elif p1 < 0.0: p1 = 0.0
        if p2 > p1: p2 = p1
        elif p2 < 0.0: p2 = 0.0
        if p3 > p2: p3 = p2
        elif p3 < 0.0: p3 = 0.0
        if p4 > p3: p4 = p3
        elif p4 < 0.0: p4 = 0.0
        if p5 > p4: p5 = p4
        elif p5 < 0.0: p5 = 0.0

        ps = (p0, p1, p2, p3, p4, p5)
        best_m = 0
        best_score = 0.0
        cum = 0.0
        for k in range(6):
            cum += weights[k] * (ps[k] - tau[k])
            if cum > best_score:
                best_score = cum
                best_m = k + 1

        if best_m > 0:
            tv = targs[i]
            for k in range(best_m):
                if tv >= thresholds[k]:
                    hits[k] += 1
                else:
                    fas[k] += 1
    return hits, fas

@njit(fastmath=True, nogil=True)
def decode_predictions_dinkelbach(probs, mu, tau, weights):
    N = probs.shape[0]
    out = np.empty(N, dtype=np.float32)
    bounds_lo = (0.0, 16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    bounds_hi = (15.9, 73.9, 132.9, 159.9, 180.9, 218.9, 254.0)
    for i in range(N):
        p0 = probs[i, 0]
        p1 = probs[i, 1]
        p2 = probs[i, 2]
        p3 = probs[i, 3]
        p4 = probs[i, 4]
        p5 = probs[i, 5]
        if p0 < 0.0: p0 = 0.0
        elif p0 > 1.0: p0 = 1.0
        if p1 > p0: p1 = p0
        elif p1 < 0.0: p1 = 0.0
        if p2 > p1: p2 = p1
        elif p2 < 0.0: p2 = 0.0
        if p3 > p2: p3 = p2
        elif p3 < 0.0: p3 = 0.0
        if p4 > p3: p4 = p3
        elif p4 < 0.0: p4 = 0.0
        if p5 > p4: p5 = p4
        elif p5 < 0.0: p5 = 0.0

        ps = (p0, p1, p2, p3, p4, p5)
        best_m = 0
        best_score = 0.0
        cum = 0.0
        for k in range(6):
            cum += weights[k] * (ps[k] - tau[k])
            if cum > best_score:
                best_score = cum
                best_m = k + 1

        lo = bounds_lo[best_m]
        hi = bounds_hi[best_m]
        v = mu[i]
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        out[i] = v
    return out

def load_labeled_data(test_dir):
    in_files = sorted(glob.glob("/data/train/input/*.npy"))
    tg_files = sorted(glob.glob("/data/train/target/*.npy"))

    # Include /data/dev labeled data in final offline fit ONLY when not evaluating on /data/dev itself!
    real_test = os.path.realpath(test_dir)
    real_dev = os.path.realpath("/data/dev")
    if real_test != real_dev and os.path.isdir("/data/dev/input") and os.path.isdir("/data/dev/target"):
        dev_in = sorted(glob.glob("/data/dev/input/*.npy"))
        dev_tg = sorted(glob.glob("/data/dev/target/*.npy"))
        if len(dev_in) > 0 and len(dev_in) == len(dev_tg):
            in_files = in_files + dev_in
            tg_files = tg_files + dev_tg

    X = np.stack([np.load(f) for f in in_files], axis=0)
    Y = np.stack([np.load(f) for f in tg_files], axis=0)
    return X, Y

def fit_model(test_dir):
    np.random.seed(42)
    X_train, Y_train = load_labeled_data(test_dir)
    fold_id = find_event_folds(X_train, Y_train, n_folds=4)

    # Warmup JIT functions
    for _lt, _F in iterate_window_features(X_train[0], stride=4):
        break
    _ = eval_decode_counts(np.zeros((4, 6), dtype=np.float32), np.zeros(4, dtype=np.uint8),
                           np.full(6, 0.3, dtype=np.float32), np.ones(6, dtype=np.float32), THRESHOLDS)
    _ = decode_predictions_dinkelbach(np.zeros((4, 6), dtype=np.float32), np.zeros(4, dtype=np.float32),
                                      np.full(6, 0.3, dtype=np.float32), np.ones(6, dtype=np.float32))

    D = D_FEAT
    n_folds = 4
    G_ols = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    B_ols = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
    G_act = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    B_act = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
    G_cnv = np.zeros((n_folds, 12, D, D), dtype=np.float64)
    B_cnv = np.zeros((n_folds, 12, D, 7), dtype=np.float64)

    # 24x24 subgrid (every 4th row/col of 96x96 stride-4 grid = 576 pixels/frame -> ~4M calibration points in 1.5GB RAM)
    cal_mask = np.zeros((96, 96), dtype=bool)
    cal_mask[::4, ::4] = True
    cal_idx = np.where(cal_mask.ravel())[0]
    n_cal = len(cal_idx)

    F_cal = np.empty((len(X_train), 12, n_cal, D), dtype=np.float16)
    Y_cal = np.empty((len(X_train), 12, n_cal), dtype=np.uint8)

    def proc_chunk(indices):
        Go = np.zeros((n_folds, 12, D, D), dtype=np.float64); Bo = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
        Ga = np.zeros((n_folds, 12, D, D), dtype=np.float64); Ba = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
        Gc = np.zeros((n_folds, 12, D, D), dtype=np.float64); Bc = np.zeros((n_folds, 12, D, 7), dtype=np.float64)
        Y_buf = np.empty((96 * 96, 7), dtype=np.float32)
        for idx in indices:
            f = fold_id[idx]
            y_seq = Y_train[idx]
            for lt, F in iterate_window_features(X_train[idx], stride=4):
                yt_u8 = y_seq[lt, ::4, ::4].ravel()
                yt = yt_u8.astype(np.float32)
                for k in range(6):
                    Y_buf[:, k] = (yt >= THRESHOLDS[k]).astype(np.float32)
                Y_buf[:, 6] = yt / 255.0
                Go[f, lt] += F.T @ F
                Bo[f, lt] += F.T @ Y_buf

                w_act = 0.04 + 0.96 * np.minimum(1.0, 3.0 * F[:, 3] + 25.0 * F[:, 154] + 25.0 * F[:, 201])
                Fa = F * w_act[:, None]
                Ga[f, lt] += Fa.T @ F
                Ba[f, lt] += Fa.T @ Y_buf

                w_cnv = 0.015 + 0.985 * np.minimum(1.0, 3.0 * F[:, 9] + 5.0 * F[:, 15] + 15.0 * F[:, 151])
                Fc = F * w_cnv[:, None]
                Gc[f, lt] += Fc.T @ F
                Bc[f, lt] += Fc.T @ Y_buf

                F_cal[idx, lt] = F[cal_idx].astype(np.float16)
                Y_cal[idx, lt] = yt_u8[cal_idx]
        return Go, Bo, Ga, Ba, Gc, Bc

    chunks = [list(range(w, len(X_train), 4)) for w in range(4)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for Go, Bo, Ga, Ba, Gc, Bc in ex.map(proc_chunk, chunks):
            G_ols += Go; B_ols += Bo
            G_act += Ga; B_act += Ba
            G_cnv += Gc; B_cnv += Bc

    Go_tot = np.sum(G_ols, axis=0); Bo_tot = np.sum(B_ols, axis=0)
    Ga_tot = np.sum(G_act, axis=0); Ba_tot = np.sum(B_act, axis=0)
    Gc_tot = np.sum(G_cnv, axis=0); Bc_tot = np.sum(B_cnv, axis=0)

    T_flat = Y_cal.reshape(-1)
    pos_counts = np.array([np.count_nonzero(T_flat >= thr) for thr in THRESHOLDS], dtype=np.float64)

    lams = [1.5, 6.0, 25.0, 90.0]
    G_list = [
        ("OLS", G_ols, B_ols, Go_tot, Bo_tot),
        ("ACT", G_act, B_act, Ga_tot, Ba_tot),
        ("CNV", G_cnv, B_cnv, Gc_tot, Bc_tot),
    ]
    n_cands = len(G_list) * len(lams)
    W_cands_oof = np.zeros((n_cands, n_folds, 12, D, 7), dtype=np.float32)
    W_cands_full = np.zeros((n_cands, 12, D, 7), dtype=np.float32)
    cand_names = []

    ci = 0
    for gname, Gf, Bf, Gt, Bt in G_list:
        for lam in lams:
            cand_names.append(f"{gname}_{lam}")
            reg_mat = np.eye(D, dtype=np.float64) * lam
            reg_mat[D - 1, D - 1] = 1e-6
            for lt in range(12):
                W_cands_full[ci, lt] = np.linalg.solve(Gt[lt] + reg_mat, Bt[lt]).astype(np.float32)
                for f in range(n_folds):
                    W_cands_oof[ci, f, lt] = np.linalg.solve(Gt[lt] - Gf[f, lt] + reg_mat, Bt[lt] - Bf[f, lt]).astype(np.float32)
            ci += 1

    P_cands = np.empty((n_cands, len(X_train) * 12 * n_cal, 6), dtype=np.float32)
    for ci in range(n_cands):
        buf = np.empty((len(X_train), 12, n_cal, 6), dtype=np.float32)
        for idx in range(len(X_train)):
            f = fold_id[idx]
            for lt in range(12):
                buf[idx, lt] = F_cal[idx, lt].astype(np.float32) @ W_cands_oof[ci, f, lt, :, :6]
        P_cands[ci] = buf.reshape(-1, 6)

    base_ci = cand_names.index("ACT_6.0")
    ols_ci = cand_names.index("OLS_6.0")
    P_cur = P_cands[base_ci].copy()

    act_mask = (P_cur[:, 0] >= 0.015) | (P_cands[ols_ci, :, 0] >= 0.015)
    Ta = np.ascontiguousarray(T_flat[act_mask])
    P_cur_a = np.ascontiguousarray(P_cur[act_mask]).copy()

    C_est = np.array([0.70, 0.58, 0.35, 0.24, 0.19, 0.12], dtype=np.float64)
    D_est = np.maximum(pos_counts * 1.25, 1.0)
    for _ in range(8):
        tau = (C_est / (1.0 + C_est)).astype(np.float32)
        weights = ((1.0 + C_est) / D_est).astype(np.float32); weights /= np.mean(weights)
        hits, fas = eval_decode_counts(P_cur_a, Ta, tau, weights, THRESHOLDS)
        dens = pos_counts + fas + 0.0001
        C_est, D_est = hits / dens, dens

    tau_opt = (C_est / (1.0 + C_est)).astype(np.float32)
    weights_opt = ((1.0 + C_est) / D_est).astype(np.float32); weights_opt /= np.mean(weights_opt)

    W_fused = np.zeros((12, D, 7), dtype=np.float32)
    W_fused[:, :, 6] = 0.75 * W_cands_full[ols_ci, :, :, 6] + 0.25 * W_cands_full[base_ci, :, :, 6]

    # Subsample every 2nd active row for ultra-fast discrete grid search (~15s total!)
    act_idx_all = np.where(act_mask)[0]
    act_sub = act_idx_all[::2]
    pos_sub = pos_counts * 0.5
    Ta_s = np.ascontiguousarray(T_flat[act_sub])
    P_cur_s = np.ascontiguousarray(P_cur[act_sub]).copy()

    for k in range(6):
        best_sc = -1.0
        best_choice = (base_ci, 1.0)
        for ci_try in range(n_cands):
            for w_try in (1.0, 0.5):
                if ci_try == base_ci and w_try == 0.5:
                    continue
                P_try = P_cur_s.copy()
                if w_try == 1.0:
                    P_try[:, k] = P_cands[ci_try, act_sub, k]
                else:
                    P_try[:, k] = 0.5 * (P_cands[ci_try, act_sub, k] + P_cands[base_ci, act_sub, k])
                hits, fas = eval_decode_counts(P_try, Ta_s, tau_opt, weights_opt, THRESHOLDS)
                sc = float(np.mean(hits / (pos_sub + fas + 0.0001)))
                if sc > best_sc:
                    best_sc = sc
                    best_choice = (ci_try, w_try)
        ci_win, w_win = best_choice
        if w_win == 1.0:
            P_cur[:, k] = P_cands[ci_win, :, k]
            W_fused[:, :, k] = W_cands_full[ci_win, :, :, k]
        else:
            P_cur[:, k] = 0.5 * (P_cands[ci_win, :, k] + P_cands[base_ci, :, k])
            W_fused[:, :, k] = 0.5 * (W_cands_full[ci_win, :, :, k] + W_cands_full[base_ci, :, :, k])
        P_cur_s[:, k] = P_cur[act_sub, k]
        P_cur_a[:, k] = P_cur[act_mask, k]

    for _ in range(5):
        hits, fas = eval_decode_counts(P_cur_a, Ta, tau_opt, weights_opt, THRESHOLDS)
        dens = pos_counts + fas + 0.0001
        C_est = hits / dens
        tau_opt = (C_est / (1.0 + C_est)).astype(np.float32)
        weights_opt = ((1.0 + C_est) / dens).astype(np.float32); weights_opt /= np.mean(weights_opt)

    for _ in range(2):
        for k in range(6):
            best_t = tau_opt[k]; best_sc = -1.0
            for mult in np.linspace(0.75, 1.30, 17):
                cand = tau_opt.copy(); cand[k] = np.clip(tau_opt[k] * mult, 0.02, 0.85)
                hits, fas = eval_decode_counts(P_cur_s, Ta_s, cand, weights_opt, THRESHOLDS)
                sc = float(np.mean(hits / (pos_sub + fas + 0.0001)))
                if sc > best_sc:
                    best_sc = sc; best_t = cand[k]
            tau_opt[k] = best_t
        for k in range(6):
            best_w = weights_opt[k]; best_sc = -1.0
            for mult in np.linspace(0.65, 1.50, 15):
                cw = weights_opt.copy(); cw[k] = weights_opt[k] * mult
                hits, fas = eval_decode_counts(P_cur_s, Ta_s, tau_opt, cw, THRESHOLDS)
                sc = float(np.mean(hits / (pos_sub + fas + 0.0001)))
                if sc > best_sc:
                    best_sc = sc; best_w = cw[k]
            weights_opt[k] = best_w

    return W_fused, tau_opt, weights_opt

def predict_test(W_fused, tau_opt, weights_opt, test_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    test_files = sorted(glob.glob(os.path.join(test_dir, "input", "*.npy")))
    prob_sigmas = (1.4, 1.2, 1.0, 0.85, 0.65, 0.0)

    def proc_one(fpath):
        x_seq = np.load(fpath)
        pred = np.empty((12, 384, 384), dtype=np.float32)
        for lt, F in iterate_window_features(x_seq, stride=1):
            out = F @ W_fused[lt]
            probs = out[:, :6]
            mu = np.clip(out[:, 6] * 255.0, 0.0, 254.0)
            probs_sm = np.empty_like(probs)
            for k in range(6):
                if prob_sigmas[k] > 0.25:
                    probs_sm[:, k] = gaussian_blur_2d(probs[:, k].reshape(384, 384), prob_sigmas[k]).ravel()
                else:
                    probs_sm[:, k] = probs[:, k]
            frame_pred = decode_predictions_dinkelbach(probs_sm, mu, tau_opt, weights_opt)
            pred[lt] = np.clip(frame_pred, 0.0, 255.0).reshape(384, 384)
        out_path = os.path.join(out_dir, os.path.basename(fpath))
        np.save(out_path, pred)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(proc_one, test_files))

def main():
    t0 = time.time()
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    out_dir = "/output"
    W_fused, tau_opt, weights_opt = fit_model(test_dir)
    t1 = time.time()
    predict_test(W_fused, tau_opt, weights_opt, test_dir, out_dir)
    t2 = time.time()
    print(f"Fit completed in {t1-t0:.2f}s | Inference completed in {t2-t1:.2f}s")

if __name__ == "__main__":
    main()
