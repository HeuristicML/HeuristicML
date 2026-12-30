import os
import glob
import hashlib
import numpy as np
from numba import njit

THRESHOLDS = np.array([16, 74, 133, 160, 181, 219], dtype=np.int32)
LEVELS = np.array([0, 16, 74, 133, 160, 181, 219], dtype=np.int32)
LEVEL_UPPER = np.array([15, 73, 132, 159, 180, 218, 254], dtype=np.int32)
EPS = 1e-4
H = 384
W = 384
T_IN = 13
T_OUT = 12


def list_paired_files(data_dir):
    in_paths = sorted(glob.glob(os.path.join(data_dir, "input", "*.npy")))
    tg_dir = os.path.join(data_dir, "target")
    tg_paths = []
    for ip in in_paths:
        tp = os.path.join(tg_dir, os.path.basename(ip))
        if not os.path.exists(tp):
            raise FileNotFoundError(f"Missing target for {os.path.basename(ip)}")
        tg_paths.append(tp)
    return in_paths, tg_paths


def list_input_files(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "input", "*.npy")))


def _frame_digest(arr):
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def group_events_and_reconstruct(in_paths, tg_paths):
    """
    Group overlapping windows into distinct events purely from pixel-array hashes
    (never using filenames or file order). Returns:
      event_ids: np.ndarray (N,) int32 in [0..E-1]
      events_info: list of dicts with 'windows' sorted in chronological order
                   and 'offsets' relative to event start (0, 12, 24, ...).
    """
    n = len(in_paths)
    hashes_per_win = []
    t219_counts = np.zeros(n, dtype=np.int64)
    t133_counts = np.zeros(n, dtype=np.int64)
    for i, (ip, tp) in enumerate(zip(in_paths, tg_paths)):
        x = np.load(ip)
        y = np.load(tp)
        hs = [_frame_digest(x[t]) for t in range(x.shape[0])] + \
             [_frame_digest(y[t]) for t in range(y.shape[0])]
        hashes_per_win.append(hs)
        t219_counts[i] = int((y >= 219).sum())
        t133_counts[i] = int((y >= 133).sum())

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    hmap = {}
    for i, hs in enumerate(hashes_per_win):
        for h in hs:
            if h in hmap:
                union(i, hmap[h])
            else:
                hmap[h] = i

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # Sort groups deterministically by combined severity + hash (independent of filename)
    raw_groups = []
    for g in groups.values():
        g_key = min(hashes_per_win[i][0] for i in g)
        raw_groups.append((g_key, g))
    raw_groups.sort(key=lambda z: z[0])

    event_ids = np.zeros(n, dtype=np.int32)
    events_info = []
    for eid, (_, idxs) in enumerate(raw_groups):
        # Compute relative temporal offsets within event
        t_off = {idxs[0]: 0}
        changed = True
        while changed:
            changed = False
            for a in idxs:
                if a not in t_off:
                    continue
                ha = {h: t for t, h in enumerate(hashes_per_win[a])}
                for b in idxs:
                    if b in t_off:
                        continue
                    for tb, hb in enumerate(hashes_per_win[b]):
                        if hb in ha:
                            t_off[b] = t_off[a] + ha[hb] - tb
                            changed = True
                            break
        min_t = min(t_off.values())
        rel = {i: t_off[i] - min_t for i in idxs}
        ordered = sorted(idxs, key=lambda i: (rel[i], hashes_per_win[i][0]))
        for i in ordered:
            event_ids[i] = eid
        events_info.append({
            "event_id": eid,
            "windows": ordered,
            "offsets": [rel[i] for i in ordered],
            "t219": int(sum(t219_counts[i] for i in ordered)),
            "t133": int(sum(t133_counts[i] for i in ordered)),
        })
    return event_ids, events_info


def make_stratified_event_folds(events_info, n_folds=6):
    """
    Snake-draft events sorted by (T=219 count, T=133 count, event_id) into n_folds
    so every fold has balanced severe-core counts.
    """
    ordered = sorted(events_info, key=lambda e: (-e["t219"], -e["t133"], e["event_id"]))
    event_fold = np.zeros(len(events_info), dtype=np.int32)
    for rank, e in enumerate(ordered):
        blk = rank // n_folds
        pos = rank % n_folds
        fold = pos if (blk % 2 == 0) else (n_folds - 1 - pos)
        event_fold[e["event_id"]] = fold
    return event_fold


@njit(cache=True)
def update_counts_u8(pred, target, hits, misses, fa):
    """Accumulate pooled CSI counts for shape (T, H, W) uint8/int arrays."""
    t_sz, h_sz, w_sz = pred.shape
    ths = (16, 74, 133, 160, 181, 219)
    for t in range(t_sz):
        for y in range(h_sz):
            for x in range(w_sz):
                p = pred[t, y, x]
                g = target[t, y, x]
                for k in range(6):
                    th = ths[k]
                    pb = p >= th
                    gb = g >= th
                    if pb:
                        if gb:
                            hits[k] += 1
                        else:
                            fa[k] += 1
                    elif gb:
                        misses[k] += 1


@njit(cache=True)
def update_counts_f32(pred, target, hits, misses, fa):
    t_sz, h_sz, w_sz = pred.shape
    ths = (16.0, 74.0, 133.0, 160.0, 181.0, 219.0)
    for t in range(t_sz):
        for y in range(h_sz):
            for x in range(w_sz):
                p = pred[t, y, x]
                g = target[t, y, x]
                for k in range(6):
                    th = ths[k]
                    pb = p >= th
                    gb = g >= th
                    if pb:
                        if gb:
                            hits[k] += 1
                        else:
                            fa[k] += 1
                    elif gb:
                        misses[k] += 1


def csi_from_counts(hits, misses, fa):
    csis = hits.astype(np.float64) / (hits + misses + fa + EPS)
    return csis, float(csis.mean())


def compute_metrics_arrays(preds, targets):
    hits = np.zeros(6, dtype=np.int64)
    misses = np.zeros(6, dtype=np.int64)
    fa = np.zeros(6, dtype=np.int64)
    se = 0.0
    tot = 0
    for p, g in zip(preds, targets):
        if p.dtype == np.uint8:
            update_counts_u8(p, g, hits, misses, fa)
        else:
            update_counts_f32(p.astype(np.float32), g, hits, misses, fa)
        diff = p.astype(np.float64) - g.astype(np.float64)
        se += float((diff * diff).sum())
        tot += g.size
    csis, csim = csi_from_counts(hits, misses, fa)
    mse = se / tot / (255.0 * 255.0)
    return csim, csis, mse, (hits, misses, fa)


@njit(cache=True)
def decode_probs_joint_numba(probs, alpha, beta, out):
    """
    Exact linearized Bayes-optimal joint CSI-M decoder:
      probs: float32 (T, 6, H, W) calibrated P(Y >= T_k | X)
      alpha: float64 (6,) = (1 + c_k) / D_k   (normalized so max=1 doesn't change argmax)
      beta:  float64 (6,) = c_k / D_k
    Picks v* in {0, 16, 74, 133, 160, 181, 219} maximizing sum_{k: T_k <= v} (alpha_k * p_k - beta_k).
    """
    t_sz, _, h_sz, w_sz = probs.shape
    lvls = (0, 16, 74, 133, 160, 181, 219)
    for t in range(t_sz):
        for y in range(h_sz):
            for x in range(w_sz):
                best_val = 0.0
                best_lvl = 0
                cur = 0.0
                for k in range(6):
                    cur += alpha[k] * probs[t, k, y, x] - beta[k]
                    if cur > best_val:
                        best_val = cur
                        best_lvl = lvls[k + 1]
                out[t, y, x] = best_lvl


@njit(cache=True)
def decode_probs_joint_mse_numba(probs, exp_y, alpha, beta, out):
    """
    Same exact CSI-M-optimal level v*, then fills within [v*, next_T - 1]
    using clipped expected intensity exp_y to reduce MSE without altering CSI-M.
    """
    t_sz, _, h_sz, w_sz = probs.shape
    lvls = (0, 16, 74, 133, 160, 181, 219)
    upps = (15, 73, 132, 159, 180, 218, 254)
    for t in range(t_sz):
        for y in range(h_sz):
            for x in range(w_sz):
                best_val = 0.0
                best_idx = 0
                cur = 0.0
                for k in range(6):
                    cur += alpha[k] * probs[t, k, y, x] - beta[k]
                    if cur > best_val:
                        best_val = cur
                        best_idx = k + 1
                lo = lvls[best_idx]
                hi = upps[best_idx]
                ev = int(exp_y[t, y, x] + 0.5)
                if ev < lo:
                    ev = lo
                elif ev > hi:
                    ev = hi
                out[t, y, x] = ev


@njit(cache=True)
def _eval_joint_sample(probs_s, y_s, alpha, beta, hits, misses, fa):
    """probs_s: (N, 6) float32, y_s: (N,) uint8."""
    n = probs_s.shape[0]
    lvls = (0, 16, 74, 133, 160, 181, 219)
    ths = (16, 74, 133, 160, 181, 219)
    for k in range(6):
        hits[k] = 0
        misses[k] = 0
        fa[k] = 0
    for i in range(n):
        best_val = 0.0
        best_lvl = 0
        cur = 0.0
        for k in range(6):
            cur += alpha[k] * probs_s[i, k] - beta[k]
            if cur > best_val:
                best_val = cur
                best_lvl = lvls[k + 1]
        g = y_s[i]
        for k in range(6):
            th = ths[k]
            pb = best_lvl >= th
            gb = g >= th
            if pb:
                if gb:
                    hits[k] += 1
                else:
                    fa[k] += 1
            elif gb:
                misses[k] += 1


@njit(cache=True)
def _eval_joint_sample_w(probs_s, y_s, w_s, alpha, beta, hits, misses, fa):
    n = probs_s.shape[0]
    lvls = (0, 16, 74, 133, 160, 181, 219)
    ths = (16, 74, 133, 160, 181, 219)
    for k in range(6):
        hits[k] = 0.0
        misses[k] = 0.0
        fa[k] = 0.0
    for i in range(n):
        best_val = 0.0
        best_lvl = 0
        cur = 0.0
        for k in range(6):
            cur += alpha[k] * probs_s[i, k] - beta[k]
            if cur > best_val:
                best_val = cur
                best_lvl = lvls[k + 1]
        g = y_s[i]
        w = w_s[i]
        for k in range(6):
            th = ths[k]
            pb = best_lvl >= th
            gb = g >= th
            if pb:
                if gb:
                    hits[k] += w
                else:
                    fa[k] += w
            elif gb:
                misses[k] += w


def fit_joint_csi_fixed_point(probs_s, y_s, weights=None, n_iter=15, damp=0.5):
    """
    Fixed-point solver for the exact Bayes-optimal joint CSI-M decoder:
      alpha_k = (1 + c_k) / D_k
      beta_k  = c_k / D_k
    where c_k is pooled CSI_k and D_k is pooled (hits + misses + fa)_k.
    Note: multiplying all (alpha, beta) by a positive constant does not change argmax.
    """
    n = probs_s.shape[0]
    if weights is None:
        w_s = np.ones(n, dtype=np.float64)
    else:
        w_s = weights.astype(np.float64)

    # Initialize from independent optimal threshold fixed point
    c = np.zeros(6, dtype=np.float64)
    D = np.zeros(6, dtype=np.float64)
    for k, th in enumerate(THRESHOLDS):
        gb = (y_s >= th)
        pos_w = float(w_s[gb].sum())
        c_k = 0.35 if k < 2 else (0.20 if k < 4 else 0.12)
        for _ in range(10):
            tau = c_k / (1.0 + c_k)
            pb = probs_s[:, k] >= tau
            h = float(w_s[pb & gb].sum())
            u = float(w_s[pb | gb].sum())
            c_k = h / (u + EPS)
        c[k] = max(c_k, 1e-4)
        tau = c[k] / (1.0 + c[k])
        pb = probs_s[:, k] >= tau
        D[k] = max(float(w_s[pb | gb].sum()), 1.0)

    hits = np.zeros(6, dtype=np.float64)
    misses = np.zeros(6, dtype=np.float64)
    fa = np.zeros(6, dtype=np.float64)
    best_csim = -1.0
    best_ab = None

    for it in range(n_iter):
        # Scale by D[0] for numerical stability
        scale = D[0]
        alpha = (1.0 + c) * scale / D
        beta = c * scale / D
        _eval_joint_sample_w(probs_s, y_s, w_s, alpha, beta, hits, misses, fa)
        new_D = np.maximum(hits + misses + fa, 1.0)
        new_c = np.maximum(hits / (new_D + EPS), 1e-4)
        csim = float((hits / (new_D + EPS)).mean())
        if csim > best_csim:
            best_csim = csim
            best_ab = (alpha.copy(), beta.copy(), new_c.copy(), new_D.copy())
        c = (1.0 - damp) * c + damp * new_c
        D = (1.0 - damp) * D + damp * new_D

    return best_ab[0], best_ab[1], best_ab[2], best_ab[3], best_csim
