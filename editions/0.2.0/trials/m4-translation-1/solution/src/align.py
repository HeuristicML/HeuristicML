import numpy as np
from numba import njit, prange

@njit(parallel=True, cache=True)
def _fill_keys(src, soff, tgt, toff, pbase, Vt1, keys):
    for s in prange(len(soff) - 1):
        a = soff[s]; b = soff[s+1]; c = toff[s]; d = toff[s+1]
        lt = d - c
        base = pbase[s]
        for i in range(b - a):
            f = src[a+i] * Vt1
            for j in range(lt):
                keys[base + i*(lt+1) + j] = f + tgt[c+j]
            keys[base + i*(lt+1) + lt] = f + Vt1 - 1

@njit(parallel=True, cache=True)
def _estep(src, soff, tgt, toff, pbase, pair_ids, tvec, lam, out):
    for s in prange(len(soff) - 1):
        a = soff[s]; b = soff[s+1]; c = toff[s]; d = toff[s+1]
        ls = b - a; lt = d - c
        base = pbase[s]
        if ls == 0 or lt == 0:
            continue
        uni = (1.0 - lam) / (lt + 1)
        for i in range(ls):
            tot = 0.0
            for j in range(lt + 1):
                k = base + i*(lt+1) + j
                q = uni
                if j == i and i < lt:
                    q += lam
                elif j == lt and i >= lt:
                    q += lam
                v = tvec[pair_ids[k]] * q
                out[k] = v
                tot += v
            if tot > 0:
                inv = 1.0 / tot
            else:
                inv = 1.0 / (lt + 1)
            for j in range(lt + 1):
                out[base + i*(lt+1) + j] *= inv

@njit(parallel=True, cache=True)
def _viterbi(src, soff, tgt, toff, pbase, pair_ids, tvec, lam, asrc, atgt, acnt):
    for s in prange(len(soff) - 1):
        a = soff[s]; b = soff[s+1]; c = toff[s]; d = toff[s+1]
        ls = b - a; lt = d - c
        base = pbase[s]
        acnt[s] = 0
        if ls == 0 or lt == 0:
            continue
        uni = (1.0 - lam) / (lt + 1)
        for i in range(ls):
            best = -1.0; bj = -1
            for j in range(lt + 1):
                k = base + i*(lt+1) + j
                q = uni
                if j == i and i < lt:
                    q += lam
                elif j == lt and i >= lt:
                    q += lam
                v = tvec[pair_ids[k]] * q
                if v > best:
                    best = v; bj = j
            if bj < lt:
                asrc[a+i] = i; atgt[a+i] = bj; acnt[s] += 1

def train_align(src, soff, tgt, toff, Vt1, n1=5, n2=5, lam=0.9, log=print, mode=0):
    import time
    t0 = time.time()
    ls = np.diff(soff); lt = np.diff(toff)
    pbase = np.zeros(len(ls), np.int64)
    pbase[1:] = np.cumsum(ls * (lt + 1))[:-1]
    total = int(pbase[-1] + ls[-1] * (lt[-1] + 1))
    keys = np.empty(total, np.int64)
    _fill_keys(src, soff, tgt, toff, pbase, Vt1, keys)
    uniq, inv = np.unique(keys, return_inverse=True)
    pair_ids = inv.astype(np.int32)
    del keys, inv
    e_of = (uniq % Vt1).astype(np.int64)
    tvec = np.ones(len(uniq), np.float32)
    out = np.empty(total, np.float32)
    log(f'  align: pairs={len(uniq)} cells={total} prep={time.time()-t0:.1f}s')
    n_iter = n1 + n2 if mode == 0 else n1
    for it in range(n_iter):
        lam_it = 0.0 if it < n1 else lam
        _estep(src, soff, tgt, toff, pbase, pair_ids, tvec, lam_it, out)
        counts = np.bincount(pair_ids, weights=out, minlength=len(uniq))
        sums = np.bincount(e_of, weights=counts, minlength=Vt1)
        tvec = (counts / np.maximum(sums[e_of], 1e-12)).astype(np.float32)
    log(f'  align: em done {time.time()-t0:.1f}s')
    asrc = np.zeros(len(src), np.int32); atgt = np.zeros(len(src), np.int32)
    acnt = np.zeros(len(soff) - 1, np.int32)
    lam_v = lam if mode == 2 else (lam if mode == 0 else 0.0)
    _viterbi(src, soff, tgt, toff, pbase, pair_ids, tvec, lam_v, asrc, atgt, acnt)
    aoff = np.zeros(len(acnt) + 1, np.int64); aoff[1:] = np.cumsum(acnt)
    total = int(aoff[-1])
    if total > 0:
        pos = np.repeat(soff[:-1], acnt) + (np.arange(total) - np.repeat(aoff[:-1], acnt))
        asrc = asrc[pos].copy(); atgt = atgt[pos].copy()
    return (asrc, atgt, aoff), (uniq, tvec, counts)

@njit(cache=True)
def _gdfa(n, m, a1s, a1t, o1, a2s, a2t, o2, out_s, out_t, mode):
    A = np.zeros((n, m), np.uint8)
    U = np.zeros((n, m), np.uint8)
    for k in range(o1, o1 + len(a1s)):
        i = a1s[k]; j = a1t[k]; A[i, j] = 1; U[i, j] = 1
    for k in range(o2, o2 + len(a2s)):
        i = a2s[k]; j = a2t[k]; U[i, j] = 1
    changed = mode >= 1
    while changed:
        changed = False
        for i in range(n):
            for j in range(m):
                if A[i, j]:
                    for di in range(-1, 2):
                        for dj in range(-1, 2):
                            ii = i + di; jj = j + dj
                            if 0 <= ii < n and 0 <= jj < m and U[ii, jj] and not A[ii, jj]:
                                A[ii, jj] = 1; changed = True
    if mode < 2:
        cnt = 0
        for i in range(n):
            for j in range(m):
                if A[i, j]:
                    out_s[cnt] = i; out_t[cnt] = j; cnt += 1
        return cnt
    for k in range(o1, o1 + len(a1s)):
        i = a1s[k]; j = a1t[k]
        if not A[i, j]:
            ok = True
            if i > 0 and A[i-1, j]: ok = False
            if i < n-1 and A[i+1, j]: ok = False
            if ok: A[i, j] = 1
    for k in range(o2, o2 + len(a2s)):
        i = a2s[k]; j = a2t[k]
        if not A[i, j]:
            ok = True
            if i > 0 and A[i-1, j]: ok = False
            if i < n-1 and A[i+1, j]: ok = False
            if ok: A[i, j] = 1
    cnt = 0
    for i in range(n):
        for j in range(m):
            if A[i, j]:
                out_s[cnt] = i; out_t[cnt] = j; cnt += 1
    return cnt

def symmetrize(soff, toff, a1, a2, max_len=100, sym='gdfa'):
    asrc1, atgt1, aoff1 = a1
    asrc2, atgt2, aoff2 = a2
    ns = len(soff) - 1
    out_s = np.zeros(int(soff[-1]) + int(toff[-1]) + 1, np.int32)
    out_t = np.zeros(int(soff[-1]) + int(toff[-1]) + 1, np.int32)
    base = soff[:-1] + toff[:-1]
    cnt = np.zeros(ns, np.int64)
    for s in range(ns):
        n = soff[s+1] - soff[s]; m = toff[s+1] - toff[s]
        if n == 0 or m == 0 or n > max_len or m > max_len:
            continue
        o1 = aoff1[s]; o2 = aoff2[s]
        b = int(base[s])
        cnt[s] = _gdfa(n, m, asrc1[o1:aoff1[s+1]], atgt1[o1:aoff1[s+1]], 0, atgt2[o2:aoff2[s+1]], asrc2[o2:aoff2[s+1]], 0,
                       out_s[b:b + n + m], out_t[b:b + n + m], {'inter': 0, 'gd': 1, 'gdfa': 2}[sym])
    aoff = np.zeros(ns + 1, np.int64); aoff[1:] = np.cumsum(cnt)
    total = int(aoff[-1])
    if total > 0:
        pos = np.repeat(base, cnt) + (np.arange(total) - np.repeat(aoff[:-1], cnt))
        return out_s[pos].copy(), out_t[pos].copy(), aoff
    return out_s[:0].copy(), out_t[:0].copy(), aoff
