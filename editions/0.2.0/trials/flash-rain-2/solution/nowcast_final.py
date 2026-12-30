#!/usr/bin/env python3
"""SEVIR VIL nowcasting: classical optical-flow ensemble + empirical calibration.

No neural networks, no gradient-descent parameter fitting.  Motion is estimated
with classical optical flow / patch correlation; the ensemble weighting and
threshold decisions are fitted from labeled histories by direct normal-equation
solves (NNLS) and pooled empirical counts.
"""
import os, sys, glob, time, argparse
import numpy as np
import cv2
from scipy.optimize import nnls
from concurrent.futures import ProcessPoolExecutor

from nowcast_core import THS, MEMBERS, DEFAULT_WEIGHTS, compute_all_members

MEMBER_NAMES = [n for n, _ in MEMBERS]
M = len(MEMBER_NAMES)
DEFAULT_W = np.array([DEFAULT_WEIGHTS[n] for n in MEMBER_NAMES], np.float64)
DEFAULT_W /= DEFAULT_W.sum()

CANDS = ['base','g1','g2','g3','g4','dil1','dil2','dil3','dil4','dil6',
         'mix1_5','mix2_5','mix3_5','mix3_7','mix4_7','mix6_7']
NC = len(CANDS)
NB = 512
KER = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
       for r in (1, 2, 3, 4, 6)}
GROUPS = [list(range(0, 3)), list(range(3, 6)),
          list(range(6, 9)), list(range(9, 12))]


def make_cands(x):
    out = {'base': x}
    for s in (1, 2, 3, 4):
        out[f'g{s}'] = cv2.GaussianBlur(x, (0, 0), float(s))
    dils = {}
    for r in (1, 2, 3, 4, 6):
        d = cv2.dilate(x, KER[r])
        dils[r] = d
        out[f'dil{r}'] = d
    out['mix1_5'] = 0.5*x + 0.5*dils[1]
    out['mix2_5'] = 0.5*x + 0.5*dils[2]
    out['mix3_5'] = 0.5*x + 0.5*dils[3]
    out['mix3_7'] = 0.3*x + 0.7*dils[3]
    out['mix4_7'] = 0.3*x + 0.7*dils[4]
    out['mix6_7'] = 0.3*x + 0.7*dils[6]
    return out


def apply_cand(x, name):
    if name == 'base':
        return x
    if name.startswith('g'):
        return cv2.GaussianBlur(x, (0, 0), float(name[1:]))
    if name.startswith('dil'):
        return cv2.dilate(x, KER[int(name[3:])])
    if name.startswith('mix'):
        r, a = name[3:].split('_')
        rr = int(r); aa = float(a) / 10.0
        return (1.0-aa)*x + aa*cv2.dilate(x, KER[rr])
    raise ValueError(name)


def members_array(a):
    d = compute_all_members(a)
    return np.stack([d[n] for n in MEMBER_NAMES], axis=0)  # (M,12,H,W) uint8


# ---------------- parallel fitting workers ----------------
def worker_gram(task):
    wid, pairs = task
    cv2.setNumThreads(1)
    xtx = np.zeros((M+1, M+1), np.float64)
    xty = np.zeros((M+1, len(THS)), np.float64)
    for inp, tgt in pairs:
        a = np.load(inp)
        T = np.load(tgt)
        arrs = members_array(a)
        # spatial stride 2 to keep fitting memory/compute modest
        sub = arrs[:, :, ::2, ::2].astype(np.float32)
        X = np.empty((sub.shape[1]*sub.shape[2]*sub.shape[3], M+1), np.float32)
        X[:, :M] = sub.reshape(M, -1).T
        X[:, M] = 1.0
        Tv = T[:, ::2, ::2].reshape(-1)
        xtx += (X.T @ X).astype(np.float64)
        for ti, th in enumerate(THS):
            y = (Tv >= th).astype(np.float32)
            xty[:, ti] += (X.T @ y).astype(np.float64)
    return xtx, xty


def worker_hist(task):
    wid, pairs, W = task
    cv2.setNumThreads(1)
    hist = np.zeros((len(THS), NC, 12, 2*NB), np.int64)
    for inp, tgt in pairs:
        a = np.load(inp)
        T = np.load(tgt)
        arrs = members_array(a)
        arrs_f = arrs.astype(np.float32)
        scores = np.tensordot(W.astype(np.float32), arrs_f, axes=(1, 0))  # (6,12,H,W)
        for ti, th in enumerate(THS):
            for k in range(12):
                cand = make_cands(scores[ti, k])
                pos_i = (T[k] >= th).ravel().astype(np.int32) * NB
                for ci, cn in enumerate(CANDS):
                    y = cand[cn]
                    b = np.rint(np.clip(y, 0.0, 255.0) * 2.0).astype(np.int32).ravel()
                    hist[ti, ci, k] += np.bincount(b + pos_i, minlength=2*NB)
    return hist


# ---------------- rule fitting from histograms ----------------
def prep_hist(hist):
    pos = hist[:, :, :, NB:]
    neg = hist[:, :, :, :NB]
    HP = np.cumsum(pos[:, :, :, ::-1], axis=3)[:, :, :, ::-1]
    HN = np.cumsum(neg[:, :, :, ::-1], axis=3)[:, :, :, ::-1]
    npos = pos[:, 0].sum(axis=2)  # (n_th,12)
    return HP, HN, npos


def fit_rule_for_threshold(HP, HN, npos_th, ti):
    # npos_th: (12,) positive counts per lead
    Npos = float(npos_th.sum())
    # global transform + global cutoff
    best_ci, best_c = 0, 0
    best_s = -1.0
    for ci in range(NC):
        h = HP[ti, ci].sum(axis=0)
        fa = HN[ti, ci].sum(axis=0)
        cs = h / (Npos + fa + 1e-4)
        c = int(np.argmax(cs))
        if cs[c] > best_s:
            best_s = float(cs[c]); best_ci = ci; best_c = c
    ci0, c0 = best_ci, best_c
    # per-lead cutoffs with the single global transform (strategy B)
    cuts = np.full(12, c0, dtype=np.int64)
    def score_B(cuts):
        hh = sum(HP[ti, ci0, k, cuts[k]] for k in range(12))
        ff = sum(HN[ti, ci0, k, cuts[k]] for k in range(12))
        return hh / (Npos + ff + 1e-4)
    s = score_B(cuts)
    for _ in range(3):
        for k in range(12):
            ho = sum(HP[ti, ci0, j, cuts[j]] for j in range(12) if j != k)
            fo = sum(HN[ti, ci0, j, cuts[j]] for j in range(12) if j != k)
            cs = (ho + HP[ti, ci0, k]) / (Npos + fo + HN[ti, ci0, k] + 1e-4)
            jj = int(np.argmax(cs))
            if cs[jj] > s:
                s = float(cs[jj]); cuts[k] = jj
    # regularized lead-group transform selection + per-lead cutoffs
    ci_grp = [ci0] * len(GROUPS)
    def score_groups(ci_grp, cuts):
        hh = 0.0; ff = 0.0
        for g, ks in enumerate(GROUPS):
            ci = ci_grp[g]
            for k in ks:
                hh += HP[ti, ci, k, cuts[k]]
                ff += HN[ti, ci, k, cuts[k]]
        return hh / (Npos + ff + 1e-4)
    sg = score_groups(ci_grp, cuts)
    for _ in range(4):
        for g, ks in enumerate(GROUPS):
            best = (-1.0, ci_grp[g])
            for ci in range(NC):
                old = ci_grp[g]; ci_grp[g] = ci
                sc = score_groups(ci_grp, cuts)
                if sc > best[0]:
                    best = (sc, ci)
                ci_grp[g] = old
            ci_grp[g] = best[1]
            if best[0] > sg:
                sg = best[0]
        for g, ks in enumerate(GROUPS):
            ci = ci_grp[g]
            for k in ks:
                ho = 0.0; fo = 0.0
                for gg, jks in enumerate(GROUPS):
                    cci = ci_grp[gg]
                    for j in jks:
                        if j == k:
                            continue
                        ho += HP[ti, cci, j, cuts[j]]
                        fo += HN[ti, cci, j, cuts[j]]
                cs = (ho + HP[ti, ci, k]) / (Npos + fo + HN[ti, ci, k] + 1e-4)
                jj = int(np.argmax(cs))
                cuts[k] = jj
        sg = score_groups(ci_grp, cuts)
    ci_by_k = np.zeros(12, dtype=np.int64)
    for g, ks in enumerate(GROUPS):
        for k in ks:
            ci_by_k[k] = ci_grp[g]
    return ci_by_k, cuts


# ---------------- inference ----------------
def predict_one(a, W, rule_ci, rule_cuts):
    arrs = members_array(a)
    arrs_f = arrs.astype(np.float32)
    scores = np.tensordot(W.astype(np.float32), arrs_f, axes=(1, 0))  # (6,12,H,W)
    H, Wd = a.shape[1], a.shape[2]
    level = np.zeros((12, H, Wd), np.uint8)
    for ti in range(len(THS)):
        for k in range(12):
            y = apply_cand(scores[ti, k], CANDS[int(rule_ci[ti, k])])
            b = np.rint(np.clip(y, 0.0, 255.0) * 2.0).astype(np.int32)
            m = b >= int(rule_cuts[ti, k])
            if m.any():
                level[k][m] = ti + 1
    # Values chosen inside each threshold bracket improve MSE without changing CSI
    table = np.array([4, 34, 95, 145, 170, 198, 232], dtype=np.uint8)
    return table[level]


# ---------------- data / fit ----------------
def labeled_pairs(include_dev=True):
    pairs = []
    for split in (['train', 'dev'] if include_dev else ['train']):
        in_dir = f'/data/{split}/input'
        tg_dir = f'/data/{split}/target'
        ins = sorted(glob.glob(os.path.join(in_dir, '*.npy')))
        tmap = {os.path.basename(f): f for f in glob.glob(os.path.join(tg_dir, '*.npy'))}
        for fi in ins:
            bn = os.path.basename(fi)
            if bn in tmap:
                pairs.append((fi, tmap[bn]))
    return pairs


def fit_model(pairs, nworkers=4, fit_limit=0):
    if fit_limit and len(pairs) > fit_limit:
        idx = np.linspace(0, len(pairs)-1, fit_limit).astype(int)
        pairs = [pairs[i] for i in idx]
    t0 = time.time()
    chunks = [p.tolist() for p in np.array_split(np.arange(len(pairs)), nworkers) if len(p) > 0]
    # Pass 1: Gram matrix for per-threshold ensemble weights
    tasks = [(w, [pairs[i] for i in ch]) for w, ch in enumerate(chunks)]
    XtX = np.zeros((M+1, M+1), np.float64)
    Xty = np.zeros((M+1, len(THS)), np.float64)
    if len(tasks) == 1:
        x1, y1 = worker_gram(tasks[0]); XtX += x1; Xty += y1
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for x1, y1 in ex.map(worker_gram, tasks):
                XtX += x1; Xty += y1
    scale = float(np.diag(XtX)[:M].mean())
    A = XtX.copy()
    A[:M, :M] += 0.01 * scale * np.eye(M)
    A[M, M] += 1e-6 * scale + 1e-12
    Wmat = np.zeros((len(THS), M), np.float64)
    for ti in range(len(THS)):
        wb, _ = nnls(A, Xty[:, ti])
        w = wb[:M].copy()
        if w.sum() > 1e-12:
            w /= w.sum()
        else:
            w = DEFAULT_W.copy()
        # mild shrinkage toward the hand-balanced default ensemble
        Wmat[ti] = 0.7 * w + 0.3 * DEFAULT_W
    print(f'[fit] weights done {time.time()-t0:.1f}s', flush=True)
    # Pass 2: score histograms for candidate spatial transforms
    tasks = [(w, [pairs[i] for i in ch], Wmat) for w, ch in enumerate(chunks)]
    hist = np.zeros((len(THS), NC, 12, 2*NB), np.int64)
    if len(tasks) == 1:
        hist += worker_hist(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for h1 in ex.map(worker_hist, tasks):
                hist += h1
    print(f'[fit] histograms done {time.time()-t0:.1f}s', flush=True)
    HP, HN, npos = prep_hist(hist)
    rule_ci = np.zeros((len(THS), 12), np.int64)
    rule_cuts = np.zeros((len(THS), 12), np.int64)
    for ti in range(len(THS)):
        ci, cuts = fit_rule_for_threshold(HP, HN, npos[ti], ti)
        rule_ci[ti] = ci; rule_cuts[ti] = cuts
    print(f'[fit] rules done {time.time()-t0:.1f}s', flush=True)
    return Wmat, rule_ci, rule_cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_dir', default=os.environ.get('TEST_DIR', '/data/test'))
    ap.add_argument('--out_dir', default=os.environ.get('OUT_DIR', '/output'))
    ap.add_argument('--fit_limit', type=int, default=int(os.environ.get('FIT_LIMIT', '0')))
    ap.add_argument('--no_dev_fit', action='store_true', default=(os.environ.get('FIT_DEV','1')=='0'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pairs = labeled_pairs(include_dev=not args.no_dev_fit)
    if len(pairs) == 0:
        raise RuntimeError('No labeled training data found under /data/train')
    W, rule_ci, rule_cuts = fit_model(pairs, nworkers=4, fit_limit=args.fit_limit)
    # Inference: independent forecast for each test history
    cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))
    test_files = sorted(glob.glob(os.path.join(args.test_dir, 'input', '*.npy')))
    t0 = time.time()
    for j, fi in enumerate(test_files):
        a = np.load(fi)
        out = predict_one(a, W, rule_ci, rule_cuts)
        np.save(os.path.join(args.out_dir, os.path.basename(fi)), out, allow_pickle=False)
        if (j+1) % 32 == 0:
            print(f'[infer] {j+1}/{len(test_files)} elapsed {time.time()-t0:.1f}s', flush=True)
    print(f'[done] {len(test_files)} forecasts written to {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
