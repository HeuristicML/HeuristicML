"""SEVIR VIL nowcasting (standalone, no neural networks, no gradient descent).

Pipeline
  1. Motion: five dense optical-flow fields estimated by discrete inverse-search
     block matching (OpenCV DIS, FAST preset) on downscaled frame pairs.  Four use
     half resolution with time baselines of 1, 2, 3 and 4 five-minute steps, one
     uses 0.35 resolution with a 2-step baseline.  Flows are upsampled to 384x384.
  2. Transport: for each flow variant the last VIL frame is advected with a
     semi-Lagrangian scheme whose velocity field is itself advected, giving one
     forecast field per lead time (+5 .. +60 min).
  3. Features: every pixel/lead is described by six discretised quantities -
     advected VIL (18 bins), 9x9 local maximum (18), 25x25 local mean (13),
     trajectory-validity fraction (5), last observed VIL (9) and lead index (12) - giving a
     2,274,480-cell context grid.
  4. Learning: exact full-pixel counts of P(future VIL >= t | cell) for the six CSI
     thresholds, accumulated over every labelled window and every flow variant,
     then smoothed by hierarchical back-off (each level shrinks towards the
     marginal that drops the least important feature, alpha pseudo-pixels).
     This is pure aggregation - no optimisation of parameters by gradients.
  5. Inference: the five variant probability lookups are averaged, one global
     probability cut-off per threshold is applied (the decision rule that
     maximises a pooled hits/(hits+misses+false alarms) score), threshold sets are
     made nested, small holes are filled with a 7x7 elliptical closing, and
     band-representative uint8 values are emitted.

Only the mounted data are read; every asset is rebuilt from them at run time.
"""
import numpy as np
import cv2

cv2.setNumThreads(4)
H = W = 384
NL = 12
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
THS = np.array([16, 74, 133, 160, 181, 219])
VARIANTS = ((2, 0.5), (1, 0.5), (3, 0.5), (4, 0.5), (2, 0.35))  # (time baseline, resolution scale)
ALPHA = 1000.0                 # back-off smoothing strength (pseudo pixels)
# probability cut-offs, calibrated on the development split (see nomination notes)
CUTS = np.array([0.3713, 0.3691, 0.2810, 0.1909, 0.1802, 0.1064], np.float32)
BAND = np.array([40, 100, 146, 170, 200, 235], np.uint8)
CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# ---------------- discretisation ----------------
EDGES = [
    np.array([1, 6, 12, 16, 24, 40, 56, 74, 96, 116, 133, 150, 168, 181, 200, 219, 238], np.float32),
    np.array([1, 8, 16, 32, 48, 64, 74, 90, 110, 133, 146, 160, 172, 181, 196, 219, 238], np.float32),
    np.array([1, 4, 8, 16, 24, 36, 48, 64, 80, 100, 120, 150], np.float32),
    np.array([0.05, 0.5, 0.9, 0.99], np.float32),
    np.array([1, 8, 16, 40, 74, 133, 181, 219], np.float32),
    np.arange(1, 12, dtype=np.float32),
]
NB = [len(e) + 1 for e in EDGES]
ST = [int(np.prod(NB[i + 1:])) for i in range(len(NB))]
NCELL = int(np.prod(NB))


def _lut(edges, offset=0.0):
    xs = np.arange(256, dtype=np.float32) - offset
    return np.searchsorted(edges, xs, side='right').astype(np.uint8)


LUTS = [_lut(e) for e in EDGES]
LUTS[3] = np.searchsorted(EDGES[3], np.arange(256, dtype=np.float32) / 255.0, side='right').astype(np.uint8)

KH9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
KV9 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))


def u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def estimate_flow(a, dt, scale):
    s = (int(W * scale), int(H * scale))
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    d.setUseSpatialPropagation(True)
    x = [cv2.resize(a[k], s, interpolation=cv2.INTER_AREA) for k in (-1 - dt, -1)]
    v = d.calc(x[0], x[1], None)
    return cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR) / (scale * dt)


def advect(last, v, nsteps=NL):
    out = np.empty((nsteps, H, W), np.float32)
    F = last.astype(np.float32).copy()
    vc = v.copy()
    for k in range(nsteps):
        mx = XX - vc[:, :, 0]
        my = YY - vc[:, :, 1]
        F = cv2.remap(F, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[k] = F
        if k < nsteps - 1:
            vc[:, :, 0] = cv2.remap(vc[:, :, 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vc[:, :, 1] = cv2.remap(vc[:, :, 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def advect2(last, v, nsteps=NL):
    """Advect the VIL field and, alongside it, a field of ones (trajectory validity)."""
    out = np.empty((nsteps, H, W), np.float32)
    val = np.empty((nsteps, H, W), np.float32)
    F = last.astype(np.float32).copy()
    V = np.ones((H, W), np.float32)
    vc = v.copy()
    for k in range(nsteps):
        mx = XX - vc[:, :, 0]
        my = YY - vc[:, :, 1]
        F = cv2.remap(F, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        V = cv2.remap(V, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[k] = F
        val[k] = V
        if k < nsteps - 1:
            vc[:, :, 0] = cv2.remap(vc[:, :, 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vc[:, :, 1] = cv2.remap(vc[:, :, 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, val


def variant_cells(a, dt, scale):
    """Discretised context cells for every lead time / pixel, one flow variant."""
    v = estimate_flow(a, dt, scale)
    last = a[-1]
    A, V = advect2(last.astype(np.float32), v)
    lb = np.take(LUTS[4], last).astype(np.int32) * ST[4]
    cells = np.empty((NL, H, W), np.int32)
    for k in range(NL):
        Fa = A[k]
        mx9 = cv2.dilate(cv2.dilate(Fa, KH9), KV9)
        b0 = np.take(LUTS[0], u8(Fa))
        b1 = np.take(LUTS[1], u8(mx9))
        b2 = np.take(LUTS[2], u8(cv2.boxFilter(Fa, -1, (25, 25), borderType=cv2.BORDER_CONSTANT)))
        b3 = np.take(LUTS[3], u8(V[k] * 255.0))
        cells[k] = (b0.astype(np.int32) * ST[0] + b1.astype(np.int32) * ST[1]
                    + b2.astype(np.int32) * ST[2] + b3.astype(np.int32) * ST[3] + lb + k)
    return cells


def accumulate(a, b, ns, hs):
    yv = b.ravel()
    pos = [np.flatnonzero(yv >= t) for t in THS]
    for vi, (dt, sc) in enumerate(VARIANTS):
        c = variant_cells(a, dt, sc).ravel()
        ns[vi] += np.bincount(c, minlength=NCELL)
        for j, pi in enumerate(pos):
            hs[vi][:, j] += np.bincount(c[pi], minlength=NCELL)


def _level_idx(keep, F):
    st = {k: int(np.prod([NB[j] for j in keep if j > k])) for k in keep}
    idx = np.zeros(NCELL, np.int32)
    for k in keep:
        idx += F[k] * st[k]
    return idx, int(np.prod([NB[j] for j in keep]))


def fit_table(n, hits, alpha=ALPHA):
    """Hierarchical back-off estimate of P(y >= t | cell). Pure counting."""
    a = np.arange(NCELL, dtype=np.int32)
    F = np.stack([(a // s) % k for s, k in zip(ST, NB)]).astype(np.int32)
    L = len(NB)
    chain = [[L - 1]] + [[L - 1] + list(range(m)) for m in range(1, L)]
    prev_idx = prev_p = None
    for keep in chain:
        idx, size = _level_idx(keep, F)
        cn = np.bincount(idx, weights=n, minlength=size)
        ch = np.stack([np.bincount(idx, weights=hits[:, j], minlength=size) for j in range(6)], 1)
        if prev_p is None:
            cp = ch / np.maximum(cn, 1e-9)[:, None]
        else:
            pmap = np.empty(size, np.int32)
            pmap[idx] = prev_idx
            cp = (ch + alpha * prev_p[pmap]) / np.maximum(cn + alpha, 1e-9)[:, None]
        prev_idx, prev_p = idx, cp
    return np.minimum.accumulate(prev_p, axis=1).astype(np.float32)


def predict(a, P, cuts=CUTS):
    cs = [variant_cells(a, dt, sc) for dt, sc in VARIANTS]
    nv = float(len(cs))
    out = np.empty((NL, H, W), np.uint8)
    for k in range(NL):
        p = P[cs[0][k]]
        for c in cs[1:]:
            p += P[c[k]]
        p *= (1.0 / nv)
        s = p >= cuts[None, None, :]
        for j in range(4, -1, -1):
            s[:, :, j] |= s[:, :, j + 1]
        for j in range(6):
            s[:, :, j] = cv2.morphologyEx(s[:, :, j].astype(np.uint8), cv2.MORPH_CLOSE, CLOSE_K).astype(bool)
        for j in range(4, -1, -1):
            s[:, :, j] |= s[:, :, j + 1]
        val = np.zeros((H, W), np.uint8)
        for j in range(6):
            val = np.maximum(val, np.where(s[:, :, j], BAND[j], 0))
        bg = np.clip(np.rint(p[:, :, 0] * 12.0), 0, 15).astype(np.uint8)
        out[k] = np.where(val > 0, val, bg)
    return out


def fallback(a):
    """Pure advection, used only if no labelled data are available."""
    v = estimate_flow(a, 2, 0.5)
    return np.clip(np.rint(advect(a[-1].astype(np.float32), v)), 0, 255).astype(np.uint8)
