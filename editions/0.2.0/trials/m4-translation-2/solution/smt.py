#!/usr/bin/env python3
"""Standalone non-neural German->English translator: HMM word alignment,
phrase table, modified Kneser-Ney n-gram LM, stack beam-search decoder.
No gradient descent / neural components anywhere."""
import os, sys, time, math
import numpy as np
from numba import njit, prange

T0 = time.time()
def log(*a):
    print("[%7.1f]" % (time.time() - T0), *a, flush=True)

HB = np.uint64(0x9E3779B97F4A7C15)
HB2 = np.uint64(0xC2B2AE3D27D4EB4F)

# ------------------------------------------------------------------ vocab
class Vocab:
    def __init__(self, special=()):
        self.w2i = {}; self.i2w = []
        for s in special: self.add(s)
    def add(self, w):
        i = self.w2i.get(w)
        if i is None:
            i = len(self.i2w); self.w2i[w] = i; self.i2w.append(w)
        return i

def read_lines(path):
    with open(path, encoding='utf-8') as f:
        return [l.rstrip('\n').split() for l in f]

def encode(lines, vocab, max_len=None, grow=False):
    offs = np.zeros(len(lines) + 1, np.int64)
    tot = 0
    for l in lines:
        tot += len(l) if max_len is None else min(len(l), max_len)
    toks = np.empty(tot, np.int32)
    p = 0
    for i, l in enumerate(lines):
        if max_len is not None: l = l[:max_len]
        for w in l:
            j = vocab.w2i.get(w)
            if j is None:
                j = vocab.add(w) if grow else 0
            toks[p] = j; p += 1
        offs[i + 1] = p
    return offs, toks

# ------------------------------------------------------------------ alignment
@njit(cache=True)
def t_slot(tkey, tmask, key):
    h = np.uint64(key) * HB
    h ^= h >> np.uint64(33)
    slot = np.int64(h & np.uint64(tmask))
    while True:
        k = tkey[slot]
        if k == key: return slot
        if k == -1: return -1 - slot
        slot = (slot + 1) & tmask
    return -1

@njit(cache=True)
def t_init_counts(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask):
    for s in range(len(src_off) - 1):
        for a in range(src_off[s], src_off[s + 1]):
            f = np.int64(src_tok[a])
            for i in range(tgt_off[s], tgt_off[s + 1]):
                key = (f << 32) | np.int64(tgt_tok[i])
                slot = t_slot(tkey, tmask, key)
                if slot < 0:
                    slot = -1 - slot
                    tkey[slot] = key
                tval[slot] += 1.0

@njit(cache=True)
def t_normalize(tkey, tval, n_src):
    fsum = np.zeros(n_src + 1, np.float64)
    for slot in range(len(tkey)):
        k = tkey[slot]
        if k != -1: fsum[k >> 32] += tval[slot]
    for slot in range(len(tkey)):
        k = tkey[slot]
        if k != -1:
            fs = fsum[k >> 32]
            tval[slot] = tval[slot] / fs if fs > 0.0 else 0.0

@njit(cache=True, parallel=True)
def hmm_estep(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, nullp, p0, gam, gam_off):
    nsent = len(src_off) - 1
    c = p0 / (1.0 - p0); q = 1.0 - p0
    for s in prange(nsent):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        if Lf == 0 or Le == 0: continue
        tmat = np.zeros((Le, Lf + 1))
        for i in range(Le):
            e = np.int64(tgt_tok[tgt_off[s] + i])
            tmat[i, 0] = nullp[e]
            for a in range(1, Lf + 1):
                f = np.int64(src_tok[src_off[s] + a - 1])
                slot = t_slot(tkey, tmask, (f << 32) | e)
                if slot >= 0: tmat[i, a] = tval[slot]
        alpha = np.zeros((Le + 1, Lf + 1))
        beta = np.zeros((Le + 1, Lf + 1))
        F = np.zeros(Lf + 1); Bk = np.zeros(Lf + 1)
        tot = 0.0
        for a in range(1, Lf + 1):
            alpha[1, a] = c * (q ** (a - 1)) * tmat[0, a]
            tot += alpha[1, a]
        alpha[1, 0] = p0 * tmat[0, 0]
        tot += alpha[1, 0]
        if tot > 0:
            for a in range(Lf + 1): alpha[1, a] /= tot
        for i in range(2, Le + 1):
            F[0] = alpha[i - 1, 0]
            for a in range(1, Lf + 1): F[a] = alpha[i - 1, a] + q * F[a - 1]
            Bk[Lf] = alpha[i - 1, Lf]
            for a in range(Lf - 1, -1, -1): Bk[a] = alpha[i - 1, a] + q * Bk[a + 1]
            tot = 0.0
            for a in range(Lf + 1):
                if a == 0:
                    v = p0 * tmat[i - 1, 0]
                else:
                    v = c * (F[a] + Bk[a] - alpha[i - 1, a]) * tmat[i - 1, a]
                alpha[i, a] = v; tot += v
            if tot > 0:
                for a in range(Lf + 1): alpha[i, a] /= tot
        for a in range(Lf + 1): beta[Le, a] = 1.0 / (Lf + 1)
        for i in range(Le - 1, 0, -1):
            xi0 = tmat[i, 0] * beta[i + 1, 0]
            F[0] = xi0
            for a in range(1, Lf + 1): F[a] = tmat[i, a] * beta[i + 1, a] + q * F[a - 1]
            Bk[Lf] = tmat[i, Lf] * beta[i + 1, Lf]
            for a in range(Lf - 1, -1, -1): Bk[a] = tmat[i, a] * beta[i + 1, a] + q * Bk[a + 1]
            tot = 0.0; sumxi = xi0
            for a in range(1, Lf + 1):
                sumxi += tmat[i, a] * beta[i + 1, a]
            for a in range(Lf + 1):
                if a == 0:
                    v = p0 * sumxi + c * (Bk[0] - xi0)
                else:
                    v = p0 * xi0 + c * (F[a] + Bk[a] - tmat[i, a] * beta[i + 1, a])
                beta[i, a] = v; tot += v
            if tot > 0:
                for a in range(Lf + 1): beta[i, a] /= tot
        go = gam_off[s]
        for i in range(Le):
            tot = 0.0
            for a in range(Lf + 1):
                v = alpha[i + 1, a] * beta[i + 1, a]
                gam[go + i * (Lf + 1) + a] = v; tot += v
            if tot > 0:
                for a in range(Lf + 1):
                    gam[go + i * (Lf + 1) + a] /= tot

@njit(cache=True)
def hmm_mstep(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, gam, gam_off, nullcnt, n_src):
    tval[:] = 0.0
    nullcnt[:] = 0.0
    for s in range(len(src_off) - 1):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        if Lf == 0 or Le == 0: continue
        go = gam_off[s]
        for i in range(Le):
            e = np.int64(tgt_tok[tgt_off[s] + i])
            nullcnt[e] += gam[go + i * (Lf + 1)]
            for a in range(1, Lf + 1):
                gv = gam[go + i * (Lf + 1) + a]
                if gv > 1e-4:
                    f = np.int64(src_tok[src_off[s] + a - 1])
                    key = (f << 32) | e
                    slot = t_slot(tkey, tmask, key)
                    if slot < 0:
                        slot = -1 - slot
                        tkey[slot] = key
                    tval[slot] += gv
    t_normalize(tkey, tval, n_src)
    tot = 0.0
    for i in range(len(nullcnt)): tot += nullcnt[i]
    if tot > 0:
        for i in range(len(nullcnt)): nullcnt[i] /= tot

@njit(cache=True, parallel=True)
def hmm_decode(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, nullp, p0, gam, gam_off, al):
    nsent = len(src_off) - 1
    for s in prange(nsent):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        go = gam_off[s]
        for i in range(Le):
            best = -1.0; ba = -1
            for a in range(Lf + 1):
                v = gam[go + i * (Lf + 1) + a]
                if v > best:
                    best = v; ba = a
            al[tgt_off[s] + i] = ba - 1

@njit(cache=True)
def symmetrize(src_off, tgt_off, A1, A2, A, A_off):
    for s in range(len(src_off) - 1):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        if Lf == 0 or Le == 0: continue
        M = A[A_off[s]:A_off[s + 1]].reshape((Lf, Le))
        rowal = np.zeros(Lf, np.uint8); colal = np.zeros(Le, np.uint8)
        for a in range(Lf):
            for i in range(Le):
                if A1[tgt_off[s] + i] == a and A2[src_off[s] + a] == i:
                    M[a, i] = 1; rowal[a] = 1; colal[i] = 1
        changed = True
        while changed:
            changed = False
            for a in range(Lf):
                for i in range(Le):
                    if M[a, i] == 1:
                        for da in range(-1, 2):
                            for di in range(-1, 2):
                                a2 = a + da; i2 = i + di
                                if a2 < 0 or a2 >= Lf or i2 < 0 or i2 >= Le: continue
                                if M[a2, i2] == 0 and rowal[a2] == 0 and colal[i2] == 0:
                                    if A1[tgt_off[s] + i2] == a2 or A2[src_off[s] + a2] == i2:
                                        M[a2, i2] = 1; rowal[a2] = 1; colal[i2] = 1; changed = True
        for i in range(Le):
            a = A1[tgt_off[s] + i]
            if a >= 0 and rowal[a] == 0 and colal[i] == 0:
                M[a, i] = 1; rowal[a] = 1; colal[i] = 1
        for a in range(Lf):
            i = A2[src_off[s] + a]
            if i >= 0 and rowal[a] == 0 and colal[i] == 0:
                M[a, i] = 1; rowal[a] = 1; colal[i] = 1

def run_hmm(src_off, src_tok, tgt_off, tgt_tok, n_src, n_tgt, n_iter, p0):
    cap_pow = 26
    cap = 1 << cap_pow
    tkey = np.full(cap, -1, np.int64); tval = np.zeros(cap, np.float32)
    tmask = np.int64(cap - 1)
    t_init_counts(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask)
    t_normalize(tkey, tval, n_src)
    nullp = np.bincount(tgt_tok, minlength=n_tgt).astype(np.float64)
    nullp /= nullp.sum()
    Lf = np.diff(src_off); Le = np.diff(tgt_off)
    sizes = Le * (Lf + 1)
    gam_off = np.zeros(len(sizes) + 1, np.int64); gam_off[1:] = np.cumsum(sizes)
    gam = np.zeros(gam_off[-1], np.float32)
    al = np.full(len(tgt_tok), -1, np.int32)
    for it in range(n_iter):
        hmm_estep(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, nullp, p0, gam, gam_off)
        if it < n_iter - 1:
            hmm_mstep(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, gam, gam_off, nullp, n_src)
    hmm_decode(src_off, src_tok, tgt_off, tgt_tok, tkey, tval, tmask, nullp, p0, gam, gam_off, al)
    del gam, tkey, tval
    return al

# ------------------------------------------------------------------ phrase extraction
@njit(cache=True)
def pair_probe(keys1, keys2, cnts, mask, k1, k2):
    h = (k1 * HB) ^ (k2 * HB2)
    h ^= h >> np.uint64(31)
    slot = np.int64(h & np.uint64(mask))
    while True:
        if cnts[slot] == 0: return -1 - slot
        if keys1[slot] == k1 and keys2[slot] == k2: return slot
        slot = (slot + 1) & mask
    return -1

@njit(cache=True)
def extract_pass(s0, s1, src_off, src_tok, tgt_off, tgt_tok, A_off, A, max_len,
                 keys1, keys2, cnts, ids, min_count, mode,
                 o_sh, o_th, o_cnt, o_sent, o_ss, o_ts, o_sl, o_tl, n_used, n_out):
    mask = np.int64(len(cnts) - 1)
    limit = np.int64(0.92 * len(cnts))
    capout = len(o_sh)
    for s in range(s0, s1):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        if Lf == 0 or Le == 0: continue
        Acur = A[A_off[s]:A_off[s + 1]].reshape((Lf, Le))
        preA = np.zeros(Le + 1, np.int32)
        for f in range(Lf):
            for e in range(Le):
                if Acur[f, e] > 0: preA[e + 1] += 1
        for e in range(Le): preA[e + 1] += preA[e]
        prevA = np.full(Le, -1, np.int32); nextA = np.full(Le, Le, np.int32)
        last = -1
        for e in range(Le):
            prevA[e] = last
            if preA[e + 1] > preA[e]: last = e
        nxt = Le
        for e in range(Le - 1, -1, -1):
            nextA[e] = nxt
            if preA[e + 1] > preA[e]: nxt = e
        stamp = np.zeros(Le, np.int64); cur = np.int64(0)
        for i in range(Lf):
            hsrc = np.uint64(0)
            for j in range(i, min(Lf, i + max_len)):
                hsrc = hsrc * HB + np.uint64(src_tok[src_off[s] + j])
                mn = Le; mx = -1; cnt_in = 0; cur += 1
                for f in range(i, j + 1):
                    for e in range(Le):
                        if Acur[f, e] > 0:
                            if e < mn: mn = e
                            if e > mx: mx = e
                            if stamp[e] != cur:
                                stamp[e] = cur; cnt_in += 1
                if mx < 0: continue
                if preA[mx + 1] - preA[mn] != cnt_in: continue
                lo = max(prevA[mn] + 1, mx - max_len + 1)
                if lo < 0: lo = 0
                hi = min(nextA[mx], mn + max_len, Le)
                for t0 in range(lo, mn + 1):
                    ht = np.uint64(0)
                    for e in range(t0, mx + 1):
                        ht = ht * HB + np.uint64(tgt_tok[tgt_off[s] + e])
                    for t1 in range(mx + 1, hi + 1):
                        ht = ht * HB + np.uint64(tgt_tok[tgt_off[s] + t1 - 1])
                        slot = pair_probe(keys1, keys2, cnts, mask, hsrc, ht)
                        if mode == 0:
                            if slot < 0:
                                slot = -1 - slot
                                if n_used < limit:
                                    keys1[slot] = hsrc; keys2[slot] = ht; cnts[slot] = 1; n_used += 1
                            else:
                                cnts[slot] += 1
                        else:
                            if slot >= 0 and cnts[slot] >= min_count:
                                idv = ids[slot]
                                if idv == 0:
                                    if n_out < capout:
                                        ids[slot] = n_out + 1
                                        o_sh[n_out] = hsrc; o_th[n_out] = ht; o_cnt[n_out] = cnts[slot]
                                        o_sent[n_out] = s; o_ss[n_out] = i; o_ts[n_out] = t0
                                        o_sl[n_out] = j - i + 1; o_tl[n_out] = t1 - t0
                                        n_out += 1
    return n_used, n_out

def grow_table(keys1, keys2, cnts, ids, n_used):
    cap = len(cnts) * 2
    nk1 = np.zeros(cap, np.uint64); nk2 = np.zeros(cap, np.uint64)
    nc = np.zeros(cap, np.int32); nid = np.zeros(cap, np.int32)
    mask = np.int64(cap - 1)
    sel = np.nonzero(cnts > 0)[0]
    for q in range(0, len(sel), 4_000_000):
        part = sel[q:q + 4_000_000]
        for sl in part:
            k1 = keys1[sl]; k2 = keys2[sl]
            h = (k1 * HB) ^ (k2 * HB2); h ^= h >> np.uint64(31)
            slot = np.int64(h & mask)
            while nc[slot] != 0: slot = (slot + 1) & mask
            nk1[slot] = k1; nk2[slot] = k2; nc[slot] = cnts[sl]
    return nk1, nk2, nc, nid, n_used

@njit(cache=True, parallel=True)
def lex_scores(o_sent, o_ss, o_ts, o_sl, o_tl, src_off, src_tok, tgt_off, tgt_tok,
               lexkey, lexval, lexmask, cf, ce, nulls, nullt, out):
    for e in prange(len(o_sent)):
        s = o_sent[e]
        sl = o_sl[e]; tl = o_tl[e]
        acc1 = 0.0
        for a in range(sl):
            f = np.int64(src_tok[src_off[s] + o_ss[e] + a])
            sm = 0.0; hl = False
            for i in range(tl):
                t = np.int64(tgt_tok[tgt_off[s] + o_ts[e] + i])
                key = (f << 32) | t
                h = np.uint64(key) * HB; h ^= h >> np.uint64(33)
                slot = np.int64(h & np.uint64(lexmask))
                c = 0.0
                while True:
                    k = lexkey[slot]
                    if k == -1: break
                    if k == key:
                        c = lexval[slot]; break
                    slot = (slot + 1) & lexmask
                if c > 0.0: hl = True
                sm += (c + nulls[t]) / (cf[f] + 1.0)
            if hl:
                acc1 += math.log(sm / tl)
            else:
                acc1 += math.log(1.0 / tl)
        out[e, 0] = acc1
        acc2 = 0.0
        for i in range(tl):
            t = np.int64(tgt_tok[tgt_off[s] + o_ts[e] + i])
            sm = 0.0; hl = False
            for a in range(sl):
                f = np.int64(src_tok[src_off[s] + o_ss[e] + a])
                key = (f << 32) | t
                h = np.uint64(key) * HB; h ^= h >> np.uint64(33)
                slot = np.int64(h & np.uint64(lexmask))
                c = 0.0
                while True:
                    k = lexkey[slot]
                    if k == -1: break
                    if k == key:
                        c = lexval[slot]; break
                    slot = (slot + 1) & lexmask
                if c > 0.0: hl = True
                sm += (c + nullt[f]) / (ce[t] + 1.0)
            if hl:
                acc2 += math.log(sm / sl)
            else:
                acc2 += math.log(1.0 / sl)
        out[e, 1] = acc2

@njit(cache=True)
def fill_words(o_sent, o_ts, o_tl, tgt_off, tgt_tok, e_toff, e_words):
    for e in range(len(o_sent)):
        s = o_sent[e]
        p = e_toff[e]
        for i in range(o_tl[e]):
            e_words[p + i] = tgt_tok[tgt_off[s] + o_ts[e] + i]

@njit(cache=True)
def lex_counts(A_off, A, src_off, src_tok, tgt_off, tgt_tok, lexkey, lexval, lexmask, cf, ce):
    for s in range(len(src_off) - 1):
        Lf = src_off[s + 1] - src_off[s]
        Le = tgt_off[s + 1] - tgt_off[s]
        M = A[A_off[s]:A_off[s + 1]].reshape((Lf, Le))
        for a in range(Lf):
            f = np.int64(src_tok[src_off[s] + a])
            for i in range(Le):
                if M[a, i] > 0:
                    t = np.int64(tgt_tok[tgt_off[s] + i])
                    key = (f << 32) | t
                    h = np.uint64(key) * HB; h ^= h >> np.uint64(33)
                    slot = np.int64(h & np.uint64(lexmask))
                    while True:
                        k = lexkey[slot]
                        if k == key: break
                        if k == -1:
                            lexkey[slot] = key; lexval[slot] = 0.0; break
                        slot = (slot + 1) & lexmask
                    lexval[slot] += 1.0
                    cf[f] += 1.0; ce[t] += 1.0

@njit(cache=True)
def best_target(lexkey, lexval, n_src):
    bestt = np.full(n_src, -1, np.int64)
    bestc = np.zeros(n_src, np.float64)
    for slot in range(len(lexkey)):
        k = lexkey[slot]
        if k != -1:
            f = k >> 32; t = k & 0xFFFFFFFF
            if lexval[slot] > bestc[f]:
                bestt[f] = t; bestc[f] = lexval[slot]
    return bestt

# ------------------------------------------------------------------ language model
@njit(cache=True, parallel=True)
def ngram_hashes(xt_off, xt, k, starts, full, pre, suf):
    for s in prange(len(xt_off) - 1):
        L = xt_off[s + 1] - xt_off[s]
        base = xt_off[s]
        for i in range(k - 1, L):
            h = np.uint64(0); hp = np.uint64(0); hs = np.uint64(0)
            for j in range(k):
                v = np.uint64(xt[base + i - k + 1 + j])
                h = h * HB + v
                if j < k - 1: hp = hp * HB + v
                if j > 0: hs = hs * HB + v
            p = starts[s] + i - (k - 1)
            full[p] = h; pre[p] = hp; suf[p] = hs

@njit(cache=True)
def build_ht(keys, cap):
    tab = np.full(cap, -1, np.int32)
    mask = np.int64(cap - 1)
    umask = np.uint64(cap - 1)
    for i in range(len(keys)):
        h = keys[i] * HB; h ^= h >> np.uint64(32)
        slot = np.int64(h & umask)
        while tab[slot] != -1: slot = (slot + 1) & mask
        tab[slot] = i
    return tab

def build_lm(tgt_off, tgt_tok, order, n_tgt):
    nsent = len(tgt_off) - 1
    L = np.diff(tgt_off)
    xt_off = np.zeros(nsent + 1, np.int64)
    xt_off[1:] = np.cumsum(L + 2)
    xt = np.empty(xt_off[-1], np.int32)
    for s in range(nsent):
        xt[xt_off[s]] = 0
        a = tgt_off[s]; b = tgt_off[s + 1]
        xt[xt_off[s] + 1:xt_off[s] + 1 + (b - a)] = tgt_tok[a:b]
        xt[xt_off[s + 1] - 1] = 1
    us = [None] * (order + 1); cnt = [None] * (order + 1)
    pk = [None] * (order + 1); sk = [None] * (order + 1)
    for k in range(1, order + 1):
        starts = np.zeros(nsent + 1, np.int64)
        starts[1:] = np.cumsum(np.maximum(0, L + 2 - k + 1))
        n = int(starts[-1])
        full = np.empty(n, np.uint64); pre = np.empty(n, np.uint64); suf = np.empty(n, np.uint64)
        ngram_hashes(xt_off, xt, k, starts, full, pre, suf)
        u, first, c = np.unique(full, return_index=True, return_counts=True)
        del full
        if k > 1:
            up = us[k - 1]; nu = len(up)
            pf = pre[first]; sf = suf[first]
            pi = np.searchsorted(up, pf)
            ok = (pi < nu) & (up[np.minimum(pi, nu - 1)] == pf)
            pk[k] = np.where(ok, pi, -1).astype(np.int64)
            si = np.searchsorted(up, sf)
            ok2 = (si < nu) & (up[np.minimum(si, nu - 1)] == sf)
            sk[k] = np.where(ok2, si, -1).astype(np.int64)
        us[k] = u; cnt[k] = c.astype(np.float64)
        del pre, suf
        log("lm order", k, "types", len(u))
    v = [None] * (order + 1)
    v[order] = cnt[order]
    for k in range(order - 1, 0, -1):
        s = sk[k + 1]
        cont = np.bincount(s[s >= 0], minlength=len(us[k])).astype(np.float64)
        v[k] = np.where(cont > 0, cont, cnt[k])
    c = cnt[order]
    Y = [float(np.sum(c == j)) for j in range(1, 6)]
    D = np.zeros(5, np.float64)
    for j in (1, 2, 3, 4):
        D[j] = j - (j + 1) * Y[j] / max(Y[j - 1], 1.0)
    D[1] = min(max(D[1], 0.5), 0.8); D[2] = min(max(D[2], 0.6), 0.9)
    D[3] = min(max(D[3], 0.7), 0.95); D[4] = min(max(D[4], 0.75), 0.98)
    log("lm discounts", D[1:5], "Y", Y[:4])
    gam = [None] * (order + 1); den = [None] * (order + 1)
    for k in range(order - 1, 0, -1):
        n = len(us[k])
        p = pk[k + 1]; ok = p >= 0
        p = p[ok]; vv = v[k + 1][ok]
        N1 = np.bincount(p[vv == 1], minlength=n); N2 = np.bincount(p[vv == 2], minlength=n)
        N3 = np.bincount(p[vv == 3], minlength=n); N4 = np.bincount(p[vv >= 4], minlength=n)
        denom = np.bincount(p, weights=vv, minlength=n)
        g = (D[1] * N1 + D[2] * N2 + D[3] * N3 + D[4] * N4) / np.maximum(denom, 1e-12)
        g[denom == 0] = 1.0
        gam[k] = g; den[k] = denom
    lh = []; lc = []; lden = []; lgam = []; tabs = []
    lbase = np.zeros(order + 1, np.int64); tbase = np.zeros(order + 1, np.int64)
    tmask = np.zeros(order + 1, np.int64)
    off = 0; toff = 0
    lden1 = float(v[1].sum())
    for k in range(1, order + 1):
        n = len(us[k])
        lh.append(us[k]); lc.append(v[k].astype(np.float32))
        if k == 1:
            lden.append(np.ones(n, np.float32)); lgam.append(np.ones(n, np.float32))
        else:
            p = pk[k]
            lden.append(np.where(p >= 0, den[k - 1][np.maximum(p, 0)], 1.0).astype(np.float32))
            lgam.append(np.where(p >= 0, gam[k - 1][np.maximum(p, 0)], 1.0).astype(np.float32))
        cap = 1 << int(np.ceil(np.log2(max(2 * n, 16))))
        tabs.append(build_ht(us[k], cap))
        lbase[k] = off; tbase[k] = toff; tmask[k] = cap - 1
        off += n; toff += cap
    lm = dict(lh=np.concatenate(lh), lc=np.concatenate(lc), lden=np.concatenate(lden),
              lgam=np.concatenate(lgam), ltab=np.concatenate(tabs), lbase=lbase, tbase=tbase,
              tmask=tmask, D=D, order=order, lden1=lden1, n_tgt=n_tgt, lc_1=v[1], lh1=us[1])
    # index of <s> unigram
    lm['bos'] = int(build_ht(us[1], 1 << int(np.ceil(np.log2(2 * len(us[1])))))[
        0:1].shape[0] and 0)
    lm['bos'] = int(np.searchsorted(us[1], np.uint64(0)))
    return lm

@njit(cache=True)
def lm_lookup(h, k, lh, ltab, tbase, tmask, lbase):
    key = h
    m = h * HB
    m ^= m >> np.uint64(32)
    base = lbase[k]
    slot = tbase[k] + np.int64(m & np.uint64(tmask[k]))
    end = tbase[k] + tmask[k] + 1
    while True:
        idx = ltab[slot]
        if idx < 0: return -1
        if lh[base + idx] == key: return base + idx
        slot += 1
        if slot >= end: slot = tbase[k]
    return -1

@njit(cache=True)
def lm_step(w, ctx, lh, ltab, tbase, tmask, lbase, lc, lden, lgam, D, order, lden1, log_unk):
    t1 = lm_lookup(np.uint64(w), 1, lh, ltab, tbase, tmask, lbase)
    if t1 < 0:
        for k in range(order - 1): ctx[k] = -1
        return log_unk
    logp = math.log(lc[t1] / lden1)
    c = ctx[0]
    ctx[0] = t1
    nvalid = 1
    for k in range(2, order + 1):
        cn = ctx[k - 1] if k < order else -1
        if c < 0: break
        h = lh[c] * HB + np.uint64(w)
        t = lm_lookup(h, k, lh, ltab, tbase, tmask, lbase)
        g = lgam[c]
        if t < 0:
            logp += math.log(g)
            if k > 2: ctx[k - 2] = -1
            nvalid = k - 2 if k > 2 else 1
            break
        cnt = lc[t]
        if cnt >= 4: d = D[4]
        elif cnt == 3: d = D[3]
        elif cnt == 2: d = D[2]
        else: d = D[1]
        lin = (cnt - d) / lden[t]
        logp = math.log(lin + g * math.exp(logp))
        if k < order: ctx[k - 1] = t
        nvalid = k
        c = cn
    for k in range(nvalid, order - 1): ctx[k] = -1
    return logp

# ------------------------------------------------------------------ decoder
@njit(cache=True)
def heap_push(hs, hi, n, s, idx):
    i = n
    while i > 0:
        p = (i - 1) // 2
        if hs[p] <= s: break
        hs[i] = hs[p]; hi[i] = hi[p]
        i = p
    hs[i] = s; hi[i] = idx
    return n + 1

@njit(cache=True)
def heap_replace(hs, hi, s, idx):
    n = len(hs)
    i = 0
    hs[0] = s; hi[0] = idx
    while True:
        l = 2 * i + 1; r = l + 1
        m = i
        if l < n and hs[l] < hs[m]: m = l
        if r < n and hs[r] < hs[m]: m = r
        if m == i: break
        t = hs[i]; hs[i] = hs[m]; hs[m] = t
        t2 = hi[i]; hi[i] = hi[m]; hi[m] = t2
        i = m

@njit(cache=True)
def bsearch(arr, x):
    lo = 0; hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < x: lo = mid + 1
        else: hi = mid
    if lo < len(arr) and arr[lo] == x: return lo
    return -1

@njit(cache=True)
def decode_chunk(s0, s1, src_off, src_tok, copy_tgt, sp_hash, sp_off, e_toff, e_tlen, e_sc, e_words,
                 lh, ltab, tbase, tmask, lbase, lc, lden, lgam, D, order, lden1,
                 W, beam, max_len, max_dist, thresh, log_unk, bos, out_tok, out_len,
                 hs, hm, he, hp, hn, hcw, hctx, bk, bn, hps, hpi, sel, ctx, c2, span_off, span_cnt,
                 bestw, hfs, bbest, ftab, lu, stats, dbg, lmc):
    W0 = W[0]; W1 = W[1]; W2 = W[2]; W3 = W[3]; W4 = W[4]; W5 = W[5]
    Ww = W[6]; Wd = W[7]; Wdel = W[8]; Wcopy = W[9]; Wpp = W[10]
    CAP = bk.shape[1]
    MAXH = len(hs)
    for s in range(s0, s1):
        L = src_off[s + 1] - src_off[s]
        if L == 0 or L > 62:
            out_len[s] = 0
            continue
        for i in range(L):
            h = np.uint64(0)
            bestw[i] = Wdel
            for l in range(1, max_len + 1):
                if i + l > L: break
                h = h * HB + np.uint64(src_tok[src_off[s] + i + l - 1])
                idx = bsearch(sp_hash, h)
                if idx >= 0:
                    span_off[i, l] = sp_off[idx]; span_cnt[i, l] = sp_off[idx + 1] - sp_off[idx]
                else:
                    span_off[i, l] = -1; span_cnt[i, l] = 0
            if span_cnt[i, 1] > 0:
                best = -1e30
                for e in range(span_off[i, 1], span_off[i, 1] + span_cnt[i, 1]):
                    v = (W1 * e_sc[e, 0] + W2 * e_sc[e, 1] + W3 * e_sc[e, 2] + W4 * e_sc[e, 3]
                         + W5 * e_sc[e, 4] + Ww * e_tlen[e] + Wpp + W0 * lmc * e_tlen[e])
                    if v > best: best = v
                bestw[i] = best
            elif copy_tgt[src_tok[src_off[s] + i]] >= 0:
                cw = copy_tgt[src_tok[src_off[s] + i]]
                v = Wcopy + W0 * lmc + Ww
                bestw[i] = v if v > Wdel else Wdel
        for b in range(8):
            for v in range(256):
                acc = 0.0
                for q in range(8):
                    if (v >> q) & 1: acc += bestw[b * 8 + q]
                ftab[b, v] = acc
        hs[0] = 0.0; hm[0] = np.uint64(0); he[0] = 0; hp[0] = -1; hn[0] = -1; hcw[0] = 0; hfs[0] = 0.0
        hctx[0, 0] = bos
        for k in range(1, order - 1): hctx[0, k] = -1
        nh = 1
        for c in range(L + 1):
            bn[c] = 0; bbest[c] = -1e30
        bk[0, 0] = 0; bn[0] = 1
        for c in range(L):
            if bn[c] == 0: continue
            nheap = 0
            for q in range(bn[c]):
                idx = bk[c, q]
                fsc = hfs[idx]
                if nheap < beam:
                    nheap = heap_push(hps, hpi, nheap, fsc, idx)
                elif fsc > hps[0]:
                    heap_replace(hps, hpi, fsc, idx)
            best = -1e30
            for q in range(nheap):
                if hps[q] > best: best = hps[q]
            keep = 0
            for q in range(nheap):
                if hps[q] >= best - thresh:
                    sel[keep] = hpi[q]; keep += 1
            bn[c] = keep
            for q in range(keep): bk[c, q] = sel[q]
            for q in range(keep):
                h = bk[c, q]
                if nh >= MAXH: break
                base = hs[h]; mask = hm[h]; end = he[h]
                first_unc = -1
                for i in range(L):
                    if ((mask >> np.uint64(i)) & np.uint64(1)) == 0:
                        first_unc = i; break
                for k in range(order - 1): ctx[k] = hctx[h, k]
                for i in range(L):
                    if (mask >> np.uint64(i)) & np.uint64(1): continue
                    dist = abs(i - end)
                    if h != 0 and dist > max_dist:
                        if i != first_unc: continue
                        dist = max_dist + 3
                    nmask = mask
                    for l in range(1, max_len + 1):
                        if i + l > L: break
                        if (mask >> np.uint64(i + l - 1)) & np.uint64(1): break
                        nmask = nmask | (np.uint64(1) << np.uint64(i + l - 1))
                        ci = c + l
                        cnt = span_cnt[i, l]
                        if cnt > 0:
                            fc = 0.0
                            for b in range(8):
                                fc += ftab[b, np.int64((nmask >> np.uint64(8 * b)) & np.uint64(255))]
                            for e in range(span_off[i, l], span_off[i, l] + cnt):
                                if nh >= MAXH: break
                                tl = e_tlen[e]
                                pre = (base + W1 * e_sc[e, 0] + W2 * e_sc[e, 1] + W3 * e_sc[e, 2]
                                       + W4 * e_sc[e, 3] + W5 * e_sc[e, 4] + Ww * tl + Wpp + Wd * dist)
                                est = pre + W0 * 4.5 * tl
                                for t in range(tl):
                                    est += W0 * lu[e_words[e_toff[e] + t]]
                                if est + fc < bbest[ci] - thresh - 4.0: continue
                                for k in range(order - 1): c2[k] = ctx[k]
                                lms = 0.0
                                for t in range(tl):
                                    lms += lm_step(e_words[e_toff[e] + t], c2, lh, ltab, tbase, tmask,
                                                   lbase, lc, lden, lgam, D, order, lden1, log_unk)
                                sc = pre + W0 * lms
                                if bn[ci] < CAP:
                                    hs[nh] = sc; hm[nh] = nmask; he[nh] = ci; hp[nh] = h
                                    hn[nh] = e; hcw[nh] = 0
                                    for k in range(order - 1): hctx[nh, k] = c2[k]
                                    fsc = sc + fc
                                    hfs[nh] = fsc
                                    if fsc > bbest[ci]: bbest[ci] = fsc
                                    bk[ci, bn[ci]] = nh; bn[ci] += 1
                                    nh += 1
                        else:
                            if l == 1:
                                if bn[ci] < CAP and nh < MAXH:
                                    fc = 0.0
                                    for b in range(8):
                                        fc += ftab[b, np.int64((nmask >> np.uint64(8 * b)) & np.uint64(255))]
                                    hs[nh] = base + Wdel + Wd * dist; hm[nh] = nmask; he[nh] = ci
                                    hp[nh] = h; hn[nh] = -1; hcw[nh] = 0
                                    for k in range(order - 1): hctx[nh, k] = ctx[k]
                                    hfs[nh] = hs[nh] + fc
                                    if hfs[nh] > bbest[ci]: bbest[ci] = hfs[nh]
                                    bk[ci, bn[ci]] = nh; bn[ci] += 1
                                    nh += 1
                                cw = copy_tgt[src_tok[src_off[s] + i]]
                                if cw >= 0 and bn[ci] < CAP and nh < MAXH:
                                    for k in range(order - 1): c2[k] = ctx[k]
                                    lms = lm_step(cw, c2, lh, ltab, tbase, tmask, lbase, lc, lden,
                                                  lgam, D, order, lden1, log_unk)
                                    hs[nh] = base + Wcopy + W0 * lms + Ww + Wd * dist
                                    hm[nh] = nmask; he[nh] = ci; hp[nh] = h; hn[nh] = -2; hcw[nh] = cw
                                    for k in range(order - 1): hctx[nh, k] = c2[k]
                                    fc = 0.0
                                    for b in range(8):
                                        fc += ftab[b, np.int64((nmask >> np.uint64(8 * b)) & np.uint64(255))]
                                    hfs[nh] = hs[nh] + fc
                                    if hfs[nh] > bbest[ci]: bbest[ci] = hfs[nh]
                                    bk[ci, bn[ci]] = nh; bn[ci] += 1
                                    nh += 1
        best = -1e30; bh = -1
        for q in range(bn[L]):
            idx = bk[L, q]
            for k in range(order - 1): c2[k] = hctx[idx, k]
            sc = hs[idx] + W0 * lm_step(1, c2, lh, ltab, tbase, tmask, lbase, lc, lden, lgam,
                                        D, order, lden1, log_unk)
            if sc > best:
                best = sc; bh = idx
        if nh > stats[0]: stats[0] = nh
        if bh < 0: stats[1] += 1

        n = 0
        if bh >= 0:
            h = bh
            while h > 0 and n < out_tok.shape[1]:
                if hn[h] >= 0:
                    e = hn[h]
                    for t in range(e_tlen[e] - 1, -1, -1):
                        if n < out_tok.shape[1]:
                            out_tok[s, n] = e_words[e_toff[e] + t]; n += 1
                elif hn[h] == -2:
                    out_tok[s, n] = hcw[h]; n += 1
                h = hp[h]
            for a in range(n // 2):
                t = out_tok[s, a]; out_tok[s, a] = out_tok[s, n - 1 - a]; out_tok[s, n - 1 - a] = t
        out_len[s] = n
        if s == dbg:
            print("DBG L", L, "nh", nh, "bn[L]", bn[L], "best", best, "outlen", n)
            for c in range(L + 1):
                print("DBG stack", c, bn[c], bbest[c])
            h = bh; steps = []
            while h > 0:
                steps.append(hn[h]); h = hp[h]
            print("DBG chain", steps)

# ------------------------------------------------------------------ pipeline
from concurrent.futures import ThreadPoolExecutor

SPLIT_TOKS = {',', ';', ':', '.', '?', '!', 'and', 'und', 'but', 'aber', 'oder', 'or', 'weil',
              'because', 'dass', 'that', 'wenn', 'if', 'wo', 'where', 'while', 'während', 'als',
              'when', 'so', 'also', 'denn', 'for', 'damit', 'to', 'zu'}
STRONG = {',', ';', ':', '.', '?', '!'}

def split_long(toks, maxlen):
    if len(toks) <= maxlen:
        return [toks]
    n = len(toks); best = None; bestd = 1e9
    for p in range(n // 4, 3 * n // 4 + 1):
        w = toks[p - 1]
        if w in SPLIT_TOKS:
            d = abs(p - n / 2.0) + (0.0 if w in STRONG else 4.0)
            if d < bestd:
                bestd = d; best = p
    if best is None:
        best = n // 2
    return split_long(toks[:best], maxlen) + split_long(toks[best:], maxlen)

def build_model(src_lines, tgt_lines, order=5, max_len=7, min_count=2, hmm_iter=5, p0=0.2,
                cap_pow=25, max_sent=100, max_entries=12):
    pairs = [(a, b) for a, b in zip(src_lines, tgt_lines)
             if 0 < len(a) <= max_sent and 0 < len(b) <= max_sent]
    sv = Vocab(); tv = Vocab(('<s>', '</s>', '<unk>'))
    for a, b in pairs:
        for w in a: sv.add(w)
        for w in b: tv.add(w)
    src_off, src_tok = encode([a for a, b in pairs], sv)
    tgt_off, tgt_tok = encode([b for a, b in pairs], tv)
    nsrc = len(sv.i2w); ntgt = len(tv.i2w)
    nsent = len(pairs)
    log("corpus", nsent, "src vocab", nsrc, "tgt vocab", ntgt)
    A1 = run_hmm(src_off, src_tok, tgt_off, tgt_tok, nsrc, ntgt, hmm_iter, p0)
    log("hmm forward done")
    A2 = run_hmm(tgt_off, tgt_tok, src_off, src_tok, ntgt, nsrc, hmm_iter, p0)
    log("hmm backward done")
    Lf = np.diff(src_off); Le = np.diff(tgt_off)
    A_off = np.zeros(nsent + 1, np.int64); A_off[1:] = np.cumsum(Lf * Le)
    A = np.zeros(int(A_off[-1]), np.uint8)
    symmetrize(src_off, tgt_off, A1, A2, A, A_off)
    log("symmetrized; links", int(A.sum()))
    lexcap = 1 << 24
    lexkey = np.full(lexcap, -1, np.int64); lexval = np.zeros(lexcap, np.float32)
    cf = np.zeros(nsrc + 1, np.float64); ce = np.zeros(ntgt + 1, np.float64)
    lex_counts(A_off, A, src_off, src_tok, tgt_off, tgt_tok, lexkey, lexval, np.int64(lexcap - 1), cf, ce)
    bestt = best_target(lexkey, lexval, nsrc + 1)
    nulls = np.bincount(tgt_tok, minlength=ntgt).astype(np.float64); nulls /= nulls.sum()
    nullt = np.bincount(src_tok, minlength=nsrc).astype(np.float64); nullt /= nullt.sum()
    cap = 1 << cap_pow
    keys1 = np.zeros(cap, np.uint64); keys2 = np.zeros(cap, np.uint64)
    cnts = np.zeros(cap, np.int32); ids = np.zeros(cap, np.int32)
    d1 = np.zeros(1, np.uint64); d2 = np.zeros(1, np.uint64); d3 = np.zeros(1, np.int32)
    d4 = np.zeros(1, np.int32); d5 = np.zeros(1, np.int32); d6 = np.zeros(1, np.int32); d7 = np.zeros(1, np.int32); d8 = np.zeros(1, np.int32)
    n_used = 0
    CH = 20000
    for s0 in range(0, nsent, CH):
        n_used, _ = extract_pass(s0, min(s0 + CH, nsent), src_off, src_tok, tgt_off, tgt_tok, A_off, A,
                                 max_len, keys1, keys2, cnts, ids, min_count, 0,
                                 d1, d2, d3, d4, d5, d6, d7, d8, n_used, 0)
        if n_used > 0.6 * cap:
            keys1, keys2, cnts, ids, n_used = grow_table(keys1, keys2, cnts, ids, n_used)
            cap = len(cnts)
            log("grew pair table to", cap, "used", n_used)
    log("distinct phrase pairs", n_used)
    ocap = 1 << 22
    def newout(n):
        return (np.zeros(n, np.uint64), np.zeros(n, np.uint64), np.zeros(n, np.int32), np.zeros(n, np.int32),
                np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32))
    o_sh, o_th, o_cnt, o_sent, o_ss, o_ts, o_sl, o_tl = newout(ocap)
    n_out = 0
    for s0 in range(0, nsent, CH):
        n_used, n_out = extract_pass(s0, min(s0 + CH, nsent), src_off, src_tok, tgt_off, tgt_tok, A_off, A,
                                     max_len, keys1, keys2, cnts, ids, min_count, 1,
                                     o_sh, o_th, o_cnt, o_sent, o_ss, o_ts, o_sl, o_tl, n_used, n_out)
        if n_out > 0.8 * ocap:
            ocap *= 2
            grown = newout(ocap)
            for a, b in zip(grown, (o_sh, o_th, o_cnt, o_sent, o_ss, o_ts, o_sl, o_tl)):
                a[:n_out] = b[:n_out]
            o_sh, o_th, o_cnt, o_sent, o_ss, o_ts, o_sl, o_tl = grown
            log("grew entry table to", ocap, "entries", n_out)
    log("phrase table entries (count>=%d)" % min_count, n_out)
    del keys1, keys2, cnts, ids
    o_sh = o_sh[:n_out]; o_th = o_th[:n_out]; o_cnt = o_cnt[:n_out]; o_sent = o_sent[:n_out]
    o_ss = o_ss[:n_out]; o_ts = o_ts[:n_out]; o_sl = o_sl[:n_out]; o_tl = o_tl[:n_out]
    oi = np.argsort(o_sh, kind='stable')
    o_sh = o_sh[oi]; o_th = o_th[oi]; o_cnt = o_cnt[oi]; o_sent = o_sent[oi]; o_ss = o_ss[oi]
    o_ts = o_ts[oi]; o_sl = o_sl[oi]; o_tl = o_tl[oi]
    del oi
    sp_hash, idx, cn = np.unique(o_sh, return_index=True, return_counts=True)
    sp_off = np.zeros(len(sp_hash) + 1, np.int64); sp_off[1:] = np.cumsum(cn)
    cdf = o_cnt.astype(np.float64)
    cs = np.repeat(np.add.reduceat(cdf, idx), cn)
    uu, uidx, ucn = np.unique(o_th, return_index=True, return_counts=True)
    ctp = np.add.reduceat(cdf, uidx)[np.searchsorted(uu, o_th)]
    del uu, uidx, ucn
    e_sc = np.empty((n_out, 5), np.float32)
    e_sc[:, 0] = np.log(cdf / cs); e_sc[:, 1] = np.log(cdf / ctp)
    lex = np.empty((n_out, 2), np.float32)
    lex_scores(o_sent, o_ss, o_ts, o_sl, o_tl, src_off, src_tok, tgt_off, tgt_tok, lexkey, lexval,
               np.int64(lexcap - 1), cf, ce, nulls, nullt, lex)
    e_sc[:, 2] = lex[:, 0]; e_sc[:, 3] = lex[:, 1]; e_sc[:, 4] = np.log(cdf)
    del lex
    if max_entries > 0 and n_out > max_entries:
        proxy = -(e_sc[:, 0] + e_sc[:, 1] + e_sc[:, 2] + e_sc[:, 3])
        ordx = np.lexsort((proxy, o_sh))
        ssh = o_sh[ordx]
        ng = np.empty(n_out, np.bool_); ng[0] = True; ng[1:] = ssh[1:] != ssh[:-1]
        gs = np.nonzero(ng)[0]
        rank = np.arange(n_out) - np.repeat(gs, np.diff(np.append(gs, n_out)))
        kp = ordx[rank < max_entries]
        del ordx, ssh, ng, gs, rank, proxy
        o_sh = o_sh[kp]; o_th = o_th[kp]; o_cnt = o_cnt[kp]; o_sent = o_sent[kp]; o_ss = o_ss[kp]
        o_ts = o_ts[kp]; o_sl = o_sl[kp]; o_tl = o_tl[kp]; e_sc = e_sc[kp]
        n_out = len(kp)
        sp_hash, idx, cn = np.unique(o_sh, return_index=True, return_counts=True)
        sp_off = np.zeros(len(sp_hash) + 1, np.int64); sp_off[1:] = np.cumsum(cn)
        log("after top-%d pruning: src phrases %d entries %d" % (max_entries, len(sp_hash), n_out))
    e_toff = np.zeros(n_out + 1, np.int64); e_toff[1:] = np.cumsum(o_tl)
    e_words = np.empty(int(e_toff[-1]), np.int32)
    fill_words(o_sent, o_ts, o_tl, tgt_off, tgt_tok, e_toff, e_words)
    log("phrase table built: src phrases", len(sp_hash), "entries", n_out, "words", len(e_words))
    copy_tgt = np.full(nsrc, -1, np.int32)
    for w in range(nsrc):
        if bsearch(sp_hash, np.uint64(w)) < 0:
            if bestt[w] >= 0:
                copy_tgt[w] = bestt[w]
            else:
                copy_tgt[w] = tv.w2i.get(sv.i2w[w], 2)
    del lexkey, lexval
    lm = build_lm(tgt_off, tgt_tok, order, ntgt)
    log("lm built")
    model = dict(sv=sv, tv=tv, sp_hash=sp_hash, sp_off=sp_off, e_toff=e_toff, e_tlen=o_tl, e_slen=o_sl,
                 e_sc=e_sc, e_words=e_words, copy_tgt=copy_tgt, lm=lm)
    return model

MAXOUT = 400

def make_workspace(order, max_len, beam):
    MAXH = 2500000
    return dict(hs=np.empty(MAXH, np.float64), hm=np.empty(MAXH, np.uint64), he=np.empty(MAXH, np.int32),
                hp=np.empty(MAXH, np.int32), hn=np.empty(MAXH, np.int32), hcw=np.empty(MAXH, np.int32),
                hctx=np.empty((MAXH, max(order - 1, 1)), np.int32),
                bk=np.empty((64, 40000), np.int32), bn=np.zeros(64, np.int32),
                hps=np.empty(beam, np.float64), hpi=np.empty(beam, np.int32), sel=np.empty(beam, np.int32),
                ctx=np.empty(max(order - 1, 1), np.int32), c2=np.empty(max(order - 1, 1), np.int32),
                span_off=np.empty((64, max_len + 1), np.int32), span_cnt=np.empty((64, max_len + 1), np.int32),
                bestw=np.empty(64, np.float64), hfs=np.empty(MAXH, np.float64),
                bbest=np.empty(64, np.float64), ftab=np.empty((8, 256), np.float64),
                lu=np.zeros(1, np.float64), stats=np.zeros(4, np.int64))

def translate(model, src_lines, W, beam=64, max_len=7, max_dist=7, thresh=10.0, nthreads=4, dbg=-1, lmc=-4.5):
    sv = model['sv']; tv = model['tv']; lm = model['lm']
    chunk_line = []; chunk_toks = []
    for li, toks in enumerate(src_lines):
        if not toks: continue
        for part in split_long(toks, 60):
            chunk_line.append(li); chunk_toks.append(part)
    nch = len(chunk_toks)
    ids = np.empty(sum(len(p) for p in chunk_toks), np.int32)
    offs = np.zeros(nch + 1, np.int64)
    extra = []; added = []
    p = 0
    for i, part in enumerate(chunk_toks):
        for w in part:
            j = sv.w2i.get(w)
            if j is None:
                j = len(sv.i2w)
                sv.w2i[w] = j; sv.i2w.append(w); added.append(w)
                extra.append(tv.w2i.get(w, 2))
            ids[p] = j; p += 1
        offs[i + 1] = p
    copy_tgt = np.concatenate([model['copy_tgt'], np.array(extra, np.int32)]) if extra else model['copy_tgt']
    out_tok = np.zeros((nch, MAXOUT), np.int32); out_len = np.zeros(nch, np.int32)
    W = np.asarray(W, np.float64)
    lu = np.full(lm['n_tgt'], -9.0, np.float64)
    pos = np.searchsorted(lm['lh1'], np.arange(lm['n_tgt'], dtype=np.uint64))
    ok = (pos < len(lm['lh1'])) & (lm['lh1'][np.minimum(pos, len(lm['lh1']) - 1)] == np.arange(lm['n_tgt'], dtype=np.uint64))
    lu[ok] = np.log(np.maximum(lm['lc_1'][pos[ok]], 1e-9) / lm['lden1'])
    stats = np.zeros(4, np.int64)
    bounds = [int(round(nch * i / nthreads)) for i in range(nthreads + 1)]
    args_common = (model['sp_hash'], model['sp_off'], model['e_toff'], model['e_tlen'], model['e_sc'],
                   model['e_words'], lm['lh'], lm['ltab'], lm['tbase'], lm['tmask'], lm['lbase'], lm['lc'],
                   lm['lden'], lm['lgam'], lm['D'], lm['order'], lm['lden1'])
    def work(t):
        ws = make_workspace(lm['order'], max_len, beam)
        decode_chunk(bounds[t], bounds[t + 1], offs, ids, copy_tgt, *args_common, W, beam, max_len,
                     max_dist, thresh, -9.0, lm['bos'], out_tok, out_len, ws['hs'], ws['hm'], ws['he'],
                     ws['hp'], ws['hn'], ws['hcw'], ws['hctx'], ws['bk'], ws['bn'], ws['hps'], ws['hpi'],
                     ws['sel'], ws['ctx'], ws['c2'], ws['span_off'], ws['span_cnt'], ws['bestw'],
                     ws['hfs'], ws['bbest'], ws['ftab'], lu, stats, dbg, lmc)
    if nthreads > 1 and nch > 0:
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(work, range(nthreads)))
    elif nch > 0:
        work(0)
    model['stats'] = stats
    for w in added:
        del sv.w2i[w]; sv.i2w.pop()
    i2w = tv.i2w
    res = [[] for _ in src_lines]
    for c in range(nch):
        n = int(out_len[c])
        res[chunk_line[c]].append(' '.join(i2w[x] for x in out_tok[c, :n]))
    return [' '.join(r) if r else '.' for r in res]

DEFAULT_W = [1.0, 0.2, 0.2, 0.2, 0.2, 0.0, -1.0, 0.3, -1.0, -3.0, 0.0]

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_src', default='/data/train/source.de')
    ap.add_argument('--train_tgt', default='/data/train/reference.en')
    ap.add_argument('--extra_src', default='')
    ap.add_argument('--extra_tgt', default='')
    ap.add_argument('--test_src', default=os.environ.get('TEST_DIR', '/data/test') + '/source.de')
    ap.add_argument('--out', default='/output/predictions.en')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--order', type=int, default=5)
    ap.add_argument('--max_len', type=int, default=7)
    ap.add_argument('--min_count', type=int, default=2)
    ap.add_argument('--hmm_iter', type=int, default=5)
    ap.add_argument('--max_entries', type=int, default=12)
    ap.add_argument('--beam', type=int, default=64)
    ap.add_argument('--max_dist', type=int, default=7)
    ap.add_argument('--thresh', type=float, default=10.0)
    ap.add_argument('--cache', default='')
    ap.add_argument('--limit_test', type=int, default=0)
    ap.add_argument('--weights', default='')
    a = ap.parse_args()
    import pickle
    if a.cache and os.path.exists(a.cache + '.pkl'):
        model = pickle.load(open(a.cache + '.pkl', 'rb'))
        log("loaded cached model")
    else:
        src = read_lines(a.train_src); tgt = read_lines(a.train_tgt)
        if a.extra_src and os.path.exists(a.extra_src) and os.path.exists(a.extra_tgt):
            src += read_lines(a.extra_src); tgt += read_lines(a.extra_tgt)
        if a.limit:
            src = src[:a.limit]; tgt = tgt[:a.limit]
        model = build_model(src, tgt, order=a.order, max_len=a.max_len, min_count=a.min_count,
                            hmm_iter=a.hmm_iter, max_entries=a.max_entries)
        if a.cache:
            pickle.dump(model, open(a.cache + '.pkl', 'wb'))
    W = [float(x) for x in a.weights.split(',')] if a.weights else DEFAULT_W
    test = read_lines(a.test_src)
    if a.limit_test: test = test[:a.limit_test]
    log("translating", len(test), "lines")
    out = translate(model, test, W, beam=a.beam, max_len=a.max_len, max_dist=a.max_dist, thresh=a.thresh)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for l in out:
            f.write((l if l.strip() else '.') + '\n')
    log("done")

if __name__ == '__main__':
    main()
