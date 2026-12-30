import numpy as np
from numba import njit, prange
from hashing import mix, hash_seq, hash_seq_w, ht_find

@njit(parallel=True, cache=True)
def extract_count(src, soff, tgt, toff, a_s, a_t, a_off, maxlen, c0, counts):
    for x in prange(len(counts)):
        s = c0 + x
        n = soff[s+1] - soff[s]; m = toff[s+1] - toff[s]
        if n == 0 or m == 0:
            counts[x] = 0
            continue
        a = soff[s]
        al = np.zeros((n, m), np.uint8)
        for k in range(a_off[s], a_off[s+1]):
            al[a_s[k], a_t[k]] = 1
        pref = np.zeros(m + 1, np.int32)
        for j in range(m):
            c = 0
            for i in range(n):
                c += al[i, j]
            pref[j+1] = pref[j] + c
        cnt = 0
        for i1 in range(n):
            tmin = m; tmax = -1; c = 0
            for i2 in range(i1, min(n, i1 + maxlen)):
                for j in range(m):
                    if al[i2, j]:
                        c += 1
                        if j < tmin: tmin = j
                        if j > tmax: tmax = j
                if tmax < 0:
                    continue
                if c != pref[tmax+1] - pref[tmin]:
                    continue
                j1lo = max(tmin, tmax - maxlen + 1)
                for j1 in range(j1lo, tmax + 1):
                    for j2 in range(j1, min(tmax, j1 + maxlen - 1) + 1):
                        cnt += 1
        counts[x] = cnt

@njit(parallel=True, cache=True)
def extract_fill(src, soff, tgt, toff, a_s, a_t, a_off, maxlen, c0, pbase, keys, so, sl, to, tl):
    for x in prange(len(pbase)):
        s = c0 + x
        n = soff[s+1] - soff[s]; m = toff[s+1] - toff[s]
        if n == 0 or m == 0:
            continue
        a = soff[s]; b = toff[s]
        al = np.zeros((n, m), np.uint8)
        for k in range(a_off[s], a_off[s+1]):
            al[a_s[k], a_t[k]] = 1
        pref = np.zeros(m + 1, np.int32)
        for j in range(m):
            c = 0
            for i in range(n):
                c += al[i, j]
            pref[j+1] = pref[j] + c
        cnt = pbase[x]
        for i1 in range(n):
            tmin = m; tmax = -1; c = 0
            for i2 in range(i1, min(n, i1 + maxlen)):
                for j in range(m):
                    if al[i2, j]:
                        c += 1
                        if j < tmin: tmin = j
                        if j > tmax: tmax = j
                if tmax < 0:
                    continue
                if c != pref[tmax+1] - pref[tmin]:
                    continue
                h1 = hash_seq(src, a + i1, a + i2 + 1)
                j1lo = max(tmin, tmax - maxlen + 1)
                for j1 in range(j1lo, tmax + 1):
                    for j2 in range(j1, min(tmax, j1 + maxlen - 1) + 1):
                        h2 = hash_seq(tgt, b + j1, b + j2 + 1)
                        keys[cnt] = np.int64(mix(h1, h2))
                        so[cnt] = a + i1; sl[cnt] = i2 - i1 + 1
                        to[cnt] = b + j1; tl[cnt] = j2 - j1 + 1
                        cnt += 1

@njit(parallel=True, cache=True)
def extract_words(src, tgt, so, sl, to, tl, wos, wot, sword, tword):
    for k in prange(len(so)):
        for i in range(sl[k]):
            sword[wos[k] + i] = src[so[k] + i]
        for j in range(tl[k]):
            tword[wot[k] + j] = tgt[to[k] + j]

@njit(cache=True)
def prefix_offsets(lens, n, out):
    acc = np.int64(0)
    for k in range(n):
        out[k] = acc
        acc += lens[k]
    out[n] = acc

@njit(parallel=True, cache=True)
def gather_words(sel, offs, lens, words, n):
    noff = np.zeros(n + 1, np.int64)
    prefix_offsets(lens[sel], n, noff)
    nw = np.zeros(noff[n], np.int32)
    for i in prange(n):
        k = sel[i]
        for j in range(lens[k]):
            nw[noff[i] + j] = words[offs[k] + j]
    return noff[:n].copy(), nw

@njit(cache=True)
def hash_all(words, offs, lens, n, out):
    for k in range(n):
        out[k] = np.int64(hash_seq(words, offs[k], offs[k] + lens[k]))

@njit(parallel=True, cache=True)
def score_pairs(sw, so, sl, tw, to, tl, cs, ct, lk, lv, lmask, Vt1, lex):
    for k in prange(len(so)):
        a = so[k]; b = to[k]
        ls = 0.0; lt_ = 0.0
        for i in range(sl[k]):
            best = 0.0
            f = np.int64(sw[a+i]) * Vt1
            for j in range(tl[k]):
                idx = ht_find(lk, lmask, f + tw[b+j])
                if idx >= 0:
                    v = lv[idx]
                    if v > best: best = v
            if best <= 0.0:
                idx = ht_find(lk, lmask, f + Vt1 - 1)
                if idx >= 0: best = lv[idx]
            if best <= 0.0: best = 1e-7
            ls += np.log(best)
        for j in range(tl[k]):
            best = 0.0
            e = np.int64(tw[b+j])
            for i in range(sl[k]):
                idx = ht_find(lk, lmask, np.int64(sw[a+i]) * Vt1 + e)
                if idx >= 0:
                    v = lv[idx]
                    if v > best: best = v
            if best <= 0.0: best = 1e-7
            lt_ += np.log(best)
        lex[k, 0] = ls
        lex[k, 1] = lt_

@njit(cache=True)
def prune_groups(h1, score, K):
    n = len(h1)
    sel = np.empty(n, np.int64)
    m = 0
    start = 0
    for i in range(1, n + 1):
        if i == n or h1[i] != h1[start]:
            g = i - start
            idx = np.arange(start, i)
            if g > K:
                sub = score[start:i].copy()
                sub.sort()
                thr = sub[g - K]
                j = 0
                for k in range(g):
                    if score[start + k] >= thr:
                        idx[j] = start + k
                        j += 1
                idx = idx[:j]
            idx = idx[np.argsort(-score[idx])]
            for k in range(len(idx)):
                sel[m] = idx[k]
                m += 1
            start = i
    return sel[:m]
@njit(cache=True)
def group_bounds(h, n):
    starts = np.zeros(n, np.int64)
    cnt = 0
    start = 0
    for i in range(1, n + 1):
        if i == n or h[i] != h[start]:
            starts[cnt] = start
            cnt += 1
            start = i
    return starts[:cnt]
