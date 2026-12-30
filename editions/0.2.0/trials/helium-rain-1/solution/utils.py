import os
import glob
import hashlib
import numpy as np
from collections import defaultdict

THRS = np.array([16, 74, 133, 160, 181, 219], dtype=np.float32)
THRS_INT = [16, 74, 133, 160, 181, 219]
N_THRS = 6
H = 384
W = 384
T_IN = 13
T_OUT = 12


def list_pairs(data_dir):
    in_files = sorted(glob.glob(os.path.join(data_dir, 'input', '*.npy')))
    tg_files = sorted(glob.glob(os.path.join(data_dir, 'target', '*.npy')))
    assert len(in_files) > 0, f"No input files in {data_dir}"
    assert len(in_files) == len(tg_files), f"Mismatch in {data_dir}"
    for ip, tp in zip(in_files, tg_files):
        assert os.path.basename(ip) == os.path.basename(tp)
    return in_files, tg_files


def list_inputs(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, 'input', '*.npy')))


def repair_zero_frames(seq):
    """
    Replace completely blank (all-zero) frames that are sandwiched between
    non-empty frames (dropped radar scans) by linear interpolation from
    nearest valid neighbors. Leaves genuinely empty sequences untouched.
    seq: uint8 or float32 array (T, H, W). Returns float32 copy or same dtype.
    """
    T = seq.shape[0]
    sums = seq.reshape(T, -1).sum(axis=1)
    valid = np.where(sums > 0)[0]
    if len(valid) == 0 or len(valid) == T:
        return seq
    out = seq.astype(np.float32).copy()
    for t in range(T):
        if sums[t] == 0:
            left = valid[valid < t]
            right = valid[valid > t]
            if len(left) > 0 and len(right) > 0:
                l, r = int(left[-1]), int(right[0])
                w = (t - l) / float(r - l)
                out[t] = (1.0 - w) * out[l] + w * out[r]
            elif len(left) > 0:
                out[t] = out[int(left[-1])]
            elif len(right) > 0:
                out[t] = out[int(right[0])]
    if seq.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out


class CSIMAccumulator:
    def __init__(self):
        self.hits = np.zeros(N_THRS, dtype=np.float64)
        self.misses = np.zeros(N_THRS, dtype=np.float64)
        self.fa = np.zeros(N_THRS, dtype=np.float64)
        self.hits_lead = np.zeros((T_OUT, N_THRS), dtype=np.float64)
        self.misses_lead = np.zeros((T_OUT, N_THRS), dtype=np.float64)
        self.fa_lead = np.zeros((T_OUT, N_THRS), dtype=np.float64)
        self.sq_err = 0.0
        self.n_pix = 0

    def update(self, pred, target):
        pf = pred.astype(np.float32)
        tf = target.astype(np.float32)
        d = (pf - tf) / 255.0
        self.sq_err += float(np.sum(d * d, dtype=np.float64))
        self.n_pix += target.size
        for k, thr in enumerate(THRS_INT):
            pb = pf >= thr
            tb = tf >= thr
            h = np.sum(pb & tb, axis=(1, 2))
            m = np.sum((~pb) & tb, axis=(1, 2))
            f = np.sum(pb & (~tb), axis=(1, 2))
            self.hits_lead[:, k] += h
            self.misses_lead[:, k] += m
            self.fa_lead[:, k] += f
            self.hits[k] += float(h.sum())
            self.misses[k] += float(m.sum())
            self.fa[k] += float(f.sum())

    def result(self):
        csis = self.hits / (self.hits + self.misses + self.fa + 0.0001)
        csis_lead = self.hits_lead / (self.hits_lead + self.misses_lead + self.fa_lead + 0.0001)
        return {
            'csi_m': float(csis.mean()),
            'csis': csis,
            'mse': self.sq_err / max(1, self.n_pix),
            'csis_lead': csis_lead,
            'hits': self.hits.copy(),
            'misses': self.misses.copy(),
            'fa': self.fa.copy(),
        }


def decode_probs_bayes_csim(probs, c_k, d_k, use_midpoints=True, alpha=1.0):
    """
    Exact Bayes-optimal discrete decoding for CSI-M given calibrated probabilities.
    probs: float32/float64 array (..., 6) representing P(Y >= T_k).
    c_k: current pooled CSI estimate for each threshold (6,)
    d_k: current pooled denominator H_k + M_k + F_k (normalized to same scale, e.g. per-pixel!)
    Maximizes sum_{k: T_k <= v} [p_k * (1 + c_k) - c_k] / d_k over v in {0, 16, 74, 133, 160, 181, 219}.
    Note: alpha scales relative threshold if desired, default 1.0 is exact Bayes optimal.
    Returns uint8 array of shape (...).
    """
    # Compute marginal gain g_k = (p_k * (1 + c_k) - alpha * c_k) / d_k
    # Wait: mathematically exact marginal gain of assigning >= T_k is:
    #   [p_k * (1 + c_k) - c_k] / d_k
    w = (1.0 + c_k) / (d_k + 1e-12)
    b = (alpha * c_k) / (d_k + 1e-12)
    # Cumulative score for choosing class m in 0..6 (0 -> val < 16, m -> val in [T_{m-1}, T_m))
    shape = probs.shape[:-1]
    best_score = np.zeros(shape, dtype=np.float32)
    best_m = np.zeros(shape, dtype=np.uint8)
    cum = np.zeros(shape, dtype=np.float32)
    for k in range(N_THRS):
        cum += probs[..., k] * w[k] - b[k]
        better = cum > best_score
        best_score = np.where(better, cum, best_score)
        best_m = np.where(better, np.uint8(k + 1), best_m)
    lut = np.array([0, 16, 74, 133, 160, 181, 219], dtype=np.uint8)
    return lut[best_m]


def decode_probs_with_thresholds(probs, taus):
    """
    Simple monotone nested thresholding: assign max T_k where probs[..., k] >= taus[k].
    Wait: for exact nested decision, scan from k=0..5 and stop? Or take max k?
    If we take max k where p >= tau, wait: if p_0 < tau_0 and p_1 >= tau_1, assigning T_1
    also turns on >= T_0! So exact coupled optimization (decode_probs_bayes_csim) is better!
    This helper provides thresholded max-k baseline for comparison.
    """
    best_m = np.zeros(probs.shape[:-1], dtype=np.uint8)
    for k in range(N_THRS):
        best_m = np.where(probs[..., k] >= taus[k], np.uint8(k + 1), best_m)
    lut = np.array([0, 16, 74, 133, 160, 181, 219], dtype=np.uint8)
    return lut[best_m]


def solve_optimal_csim_params(probs_list, target_list, n_iters=12):
    """
    Fixed-point iteration to find exact self-consistent (c_k, d_k) for
    Bayes-optimal CSI-M decoding from empirical counts on OOF validation data.
    Uses pure analytical plug-in counts (no gradient descent).
    """
    # Initialize with reasonable CSIs and base-rate denominators
    total_pix = sum(y.size for y in target_list)
    pos_rate = np.zeros(N_THRS, dtype=np.float64)
    for y in target_list:
        for k, t in enumerate(THRS_INT):
            pos_rate[k] += (y >= t).sum()
    pos_rate /= total_pix
    c_k = np.array([0.75, 0.65, 0.40, 0.30, 0.25, 0.15], dtype=np.float64)
    d_k = np.maximum(pos_rate * 1.4, 1e-6)

    for it in range(n_iters):
        hits = np.zeros(N_THRS, dtype=np.float64)
        misses = np.zeros(N_THRS, dtype=np.float64)
        fa = np.zeros(N_THRS, dtype=np.float64)
        for p, y in zip(probs_list, target_list):
            pred = decode_probs_bayes_csim(p, c_k, d_k)
            for k, t in enumerate(THRS_INT):
                pb = pred >= t
                yb = y >= t
                hits[k] += np.sum(pb & yb)
                misses[k] += np.sum((~pb) & yb)
                fa[k] += np.sum(pb & (~yb))
        d_new = (hits + misses + fa + 0.0001) / total_pix
        c_new = hits / (hits + misses + fa + 0.0001)
        if np.max(np.abs(c_new - c_k)) < 1e-5:
            c_k, d_k = c_new, d_new
            break
        c_k, d_k = c_new, d_new
    return c_k, d_k


def group_train_events(train_dir='/data/train'):
    """
    Deterministically group windows in train_dir into distinct storm events
    purely from array content (shared exact non-blank frames).
    Returns: event_ids (N,), rel_pos (N,) in {0, 12, 24}, full_events list of dict.
    """
    in_files, tg_files = list_pairs(train_dir)
    n = len(in_files)
    frame_to_win = defaultdict(list)
    for i, (ip, tp) in enumerate(zip(in_files, tg_files)):
        x = np.load(ip)
        y = np.load(tp)
        seq = np.concatenate([x, y], axis=0)
        for t in range(25):
            if seq[t].any():
                h = hashlib.blake2b(seq[t].tobytes(), digest_size=12).digest()
                frame_to_win[h].append((i, t))
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    edges = defaultdict(list)
    for h, lst in frame_to_win.items():
        if len(lst) > 1:
            for i1 in range(len(lst)):
                for i2 in range(i1 + 1, len(lst)):
                    a, ta = lst[i1]
                    b, tb = lst[i2]
                    if a != b:
                        ra, rb = find(a), find(b)
                        if ra != rb:
                            parent[rb] = ra
                        edges[(min(a, b), max(a, b))].append(tb - ta if a < b else ta - tb)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    # Sort event groups deterministically by hash of member indices
    roots = sorted(comps.keys(), key=lambda r: min(comps[r]))
    event_ids = np.zeros(n, dtype=np.int32)
    rel_pos = np.zeros(n, dtype=np.int32)
    for eid, r in enumerate(roots):
        members = comps[r]
        offsets = {members[0]: 0}
        changed = True
        while changed:
            changed = False
            for a in members:
                if a not in offsets:
                    continue
                for b in members:
                    if b in offsets:
                        continue
                    k = (min(a, b), max(a, b))
                    if k in edges:
                        d = int(np.median(edges[k]))
                        offsets[b] = offsets[a] - d if a < b else offsets[a] + d
                        changed = True
        mn = min(offsets.values())
        for m in members:
            event_ids[m] = eid
            rel_pos[m] = offsets[m] - mn
    return event_ids, rel_pos


def make_event_folds(event_ids, n_folds=6, seed=42):
    uniq = np.unique(event_ids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(uniq)
    eid_to_fold = {}
    for idx, eid in enumerate(perm):
        eid_to_fold[int(eid)] = idx % n_folds
    return np.array([eid_to_fold[int(e)] for e in event_ids], dtype=np.int32)


def print_eval(name, res):
    print(f"[{name}] CSI-M={res['csi_m']:.5f} | MSE={res['mse']:.6f} | "
          + " ".join(f"{t}:{res['csis'][k]:.4f}" for k, t in enumerate(THRS_INT)))
