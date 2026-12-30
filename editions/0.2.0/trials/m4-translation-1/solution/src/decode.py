import numpy as np
from numba import njit
from hashing import mix, hash_seq, ht_find
from lm import lm_score

@njit(inline='always')
def fut_cost(c1, c2, n, rc):
    tot = 0.0
    a = -1
    for p in range(n):
        if p < 64:
            cov = (c1 >> np.int64(p)) & np.int64(1)
        else:
            cov = (c2 >> np.int64(p - 64)) & np.int64(1)
        if cov == 0:
            if a < 0:
                a = p
        else:
            if a >= 0:
                tot += rc[a, p]
                a = -1
    if a >= 0:
        tot += rc[a, n]
    return tot

@njit(inline='always')
def _bit_index(lsb):
    u = np.uint64(lsb)
    k = 0
    while (u >> np.uint64(k)) != np.uint64(1):
        k += 1
    return k

@njit(inline='always')
def first_uncov(c1, c2):
    if c1 != np.int64(-1):
        inv = ~c1
        return _bit_index(inv & (-inv))
    inv = ~c2
    return 64 + _bit_index(inv & (-inv))

@njit(cache=True)
def decode_sent(src, n, ph_keys, ph_mask, ph_idx, sp_off, sp_len, sp_words, c_off, c_cnt, c_toff, c_tlen, c_words, c_feat,
               lk, lv, lb, lm, log_unk, w, beam, maxlen, window, nfeat, max_dist, nbest):
    B = beam
    NF = nfeat + 4
    wlm = w[nfeat]; wwp = w[nfeat + 1]; wd = w[nfeat + 2]; wsw = w[nfeat + 3]
    init_lm = np.int64(1) | (np.int64(1) << np.int64(16)) | (np.int64(1) << np.int64(32)) | (np.int64(1) << np.int64(48))
    if n < 64:
        full1 = (np.int64(1) << np.int64(n)) - 1; full2 = np.int64(0)
    elif n == 64:
        full1 = np.int64(-1); full2 = np.int64(0)
    elif n < 128:
        full1 = np.int64(-1); full2 = (np.int64(1) << np.int64(n - 64)) - 1
    else:
        return (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32),
                np.zeros(0, np.int32), np.zeros(1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, NF), np.float64))
    cache = np.full((n, maxlen + 1), -2, np.int32)
    bc = np.full((n, maxlen + 1), 1000.0)
    for a in range(n):
        for L in range(1, maxlen + 1):
            if a + L > n:
                break
            h = np.int64(hash_seq(src, a, a + L))
            j = np.uint64(h) & ph_mask
            idx = -1
            while ph_keys[j] != 0:
                if ph_keys[j] == h:
                    pi = ph_idx[j]
                    if sp_len[pi] == L:
                        ok = True
                        for q in range(L):
                            if sp_words[sp_off[pi] + q] != src[a + q]:
                                ok = False
                                break
                        if ok:
                            idx = pi
                            break
                j = (j + np.uint64(1)) & ph_mask
            cache[a, L] = idx
            if idx >= 0:
                best = 1e30
                for q in range(c_off[idx], c_off[idx] + c_cnt[idx]):
                    v = wwp * c_tlen[q]
                    for f in range(nfeat):
                        v += w[f] * c_feat[q, f]
                    if v < best:
                        best = v
                bc[a, L] = best
    rc = np.zeros((n + 1, n + 1))
    for a in range(n - 1, -1, -1):
        for b in range(a + 1, n + 1):
            best = 1e30
            for L in range(1, min(maxlen, b - a) + 1):
                v = bc[a, L] + rc[a + L, b]
                if v < best:
                    best = v
            rc[a, b] = best

    cov1 = np.zeros(B, np.int64); cov2 = np.zeros(B, np.int64); lmst = np.zeros(B, np.int64)
    sc = np.zeros(B, np.float64); fcv = np.zeros(B, np.float64); le = np.zeros(B, np.int32)
    facc = np.zeros((B, NF), np.float64)
    hist_par = np.zeros((n + 1, B), np.int32); hist_cand = np.zeros((n + 1, B), np.int32)
    hist_start = np.zeros((n + 1, B), np.int32); hist_len = np.zeros((n + 1, B), np.int32)
    nb = 1
    lmst[0] = init_lm; fcv[0] = rc[0, n]; le[0] = -1

    KMAX = 1
    for i in range(len(c_cnt)):
        if c_cnt[i] > KMAX:
            KMAX = c_cnt[i]
    cap = B * window * maxlen * KMAX + 64
    n_cov1 = np.zeros(cap, np.int64); n_cov2 = np.zeros(cap, np.int64); n_lm = np.zeros(cap, np.int64)
    n_sc = np.zeros(cap, np.float64); n_fc = np.zeros(cap, np.float64); n_le = np.zeros(cap, np.int32)
    n_par = np.zeros(cap, np.int32); n_cand = np.zeros(cap, np.int32)
    n_start = np.zeros(cap, np.int32); n_len = np.zeros(cap, np.int32)
    n_facc = np.zeros((cap, NF), np.float64)
    hcap = 1
    while hcap < 4 * cap:
        hcap *= 2
    hmask = np.uint64(hcap - 1)
    rk = np.zeros((hcap, 4), np.int64); rv = np.zeros(hcap, np.int32)
    touched = np.zeros(cap, np.int32)
    fin_sc = np.zeros(cap, np.float64); fin_feat = np.zeros((cap, NF), np.float64)
    fin_step = np.zeros(cap, np.int32); fin_idx = np.zeros(cap, np.int32); fin_cand = np.zeros(cap, np.int32)
    fin_start = np.zeros(cap, np.int32); fin_len = np.zeros(cap, np.int32)
    nfin = 0

    for step in range(1, n + 1):
        if nb == 0:
            break
        cnt = 0; nt = 0
        for h in range(nb):
            c1 = cov1[h]; c2 = cov2[h]
            first = first_uncov(c1, c2)
            for start in range(first, min(n, first + window)):
                if start < 64:
                    if (c1 >> np.int64(start)) & np.int64(1):
                        continue
                else:
                    if (c2 >> np.int64(start - 64)) & np.int64(1):
                        continue
                for L in range(1, maxlen + 1):
                    if start + L > n:
                        break
                    p = start + L - 1
                    if p < 64:
                        if (c1 >> np.int64(p)) & np.int64(1):
                            break
                    else:
                        if (c2 >> np.int64(p - 64)) & np.int64(1):
                            break
                    idx = cache[start, L]
                    if idx < 0:
                        continue
                    if le[h] >= 0:
                        dist = abs(start - le[h])
                        if dist > max_dist and not (start == first and L == 1):
                            continue
                        swp = 1.0 if dist > 0 else 0.0
                    else:
                        dist = 0
                        swp = 0.0
                    m1 = np.int64(0); m2 = np.int64(0)
                    for p2 in range(start, start + L):
                        if p2 < 64:
                            m1 |= np.int64(1) << np.int64(p2)
                        else:
                            m2 |= np.int64(1) << np.int64(p2 - 64)
                    nc1 = c1 | m1; nc2 = c2 | m2
                    done = (nc1 == full1) and (nc2 == full2)
                    if done:
                        fcv_new = 0.0
                    else:
                        fcv_new = fut_cost(nc1, nc2, n, rc)
                    for q in range(c_off[idx], c_off[idx] + c_cnt[idx]):
                        st = lmst[h]; lms = 0.0
                        tlen = c_tlen[q]
                        for j in range(tlen):
                            ww = c_words[c_toff[q] + j]
                            lms += lm_score(st, ww, lk, lv, lb, lm, log_unk)
                            st = ((st << np.int64(16)) | np.int64(ww))
                        s = sc[h] + wlm * lms + wwp * tlen - wd * dist - wsw * swp
                        for f in range(nfeat):
                            s += w[f] * c_feat[q, f]
                        if done:
                            s += wlm * lm_score(st, np.int64(2), lk, lv, lb, lm, log_unk)
                            if nfin < cap:
                                fin_sc[nfin] = s
                                for f in range(nfeat):
                                    fin_feat[nfin, f] = facc[h, f] + c_feat[q, f]
                                fin_feat[nfin, nfeat] = facc[h, nfeat] + lms + lm_score(st, np.int64(2), lk, lv, lb, lm, log_unk)
                                fin_feat[nfin, nfeat + 1] = facc[h, nfeat + 1] + tlen
                                fin_feat[nfin, nfeat + 2] = facc[h, nfeat + 2] + dist
                                fin_feat[nfin, nfeat + 3] = facc[h, nfeat + 3] + swp
                                fin_step[nfin] = step; fin_idx[nfin] = h; fin_cand[nfin] = q
                                fin_start[nfin] = start; fin_len[nfin] = L
                                nfin += 1
                        else:
                            if cnt >= cap:
                                continue
                            hh = mix(mix(mix(np.uint64(nc1), np.uint64(nc2)), np.uint64(st)), np.uint64(start + L + 2))
                            slot = hh & hmask
                            found = False
                            while True:
                                if rk[slot, 0] == 0:
                                    break
                                if rk[slot, 0] == nc1 and rk[slot, 1] == nc2 and rk[slot, 2] == st and rk[slot, 3] == start + L + 2:
                                    found = True
                                    break
                                slot = (slot + np.uint64(1)) & hmask
                            tot = s + fcv_new
                            if found:
                                ii = rv[slot]
                                if tot > n_fc[ii]:
                                    n_fc[ii] = tot; n_sc[ii] = s; n_par[ii] = h; n_cand[ii] = q
                                    n_start[ii] = start; n_len[ii] = L
                                    for f in range(nfeat):
                                        n_facc[ii, f] = facc[h, f] + c_feat[q, f]
                                    n_facc[ii, nfeat] = facc[h, nfeat] + lms
                                    n_facc[ii, nfeat + 1] = facc[h, nfeat + 1] + tlen
                                    n_facc[ii, nfeat + 2] = facc[h, nfeat + 2] + dist
                                    n_facc[ii, nfeat + 3] = facc[h, nfeat + 3] + swp
                            else:
                                rk[slot, 0] = nc1; rk[slot, 1] = nc2; rk[slot, 2] = st; rk[slot, 3] = start + L + 2
                                rv[slot] = cnt; touched[nt] = slot; nt += 1
                                n_cov1[cnt] = nc1; n_cov2[cnt] = nc2; n_lm[cnt] = st
                                n_sc[cnt] = s; n_fc[cnt] = tot; n_le[cnt] = start + L
                                n_par[cnt] = h; n_cand[cnt] = q; n_start[cnt] = start; n_len[cnt] = L
                                for f in range(nfeat):
                                    n_facc[cnt, f] = facc[h, f] + c_feat[q, f]
                                n_facc[cnt, nfeat] = facc[h, nfeat] + lms
                                n_facc[cnt, nfeat + 1] = facc[h, nfeat + 1] + tlen
                                n_facc[cnt, nfeat + 2] = facc[h, nfeat + 2] + dist
                                n_facc[cnt, nfeat + 3] = facc[h, nfeat + 3] + swp
                                cnt += 1
        for t in range(nt):
            rk[touched[t], 0] = 0
        if cnt == 0:
            nb = 0
            break
        order = np.argsort(-n_fc[:cnt])
        newnb = min(B, cnt)
        for j in range(newnb):
            i = order[j]
            cov1[j] = n_cov1[i]; cov2[j] = n_cov2[i]; lmst[j] = n_lm[i]
            sc[j] = n_sc[i]; fcv[j] = n_fc[i] - n_sc[i]; le[j] = n_le[i]
            for f in range(NF):
                facc[j, f] = n_facc[i, f]
            hist_par[step, j] = n_par[i]; hist_cand[step, j] = n_cand[i]
            hist_start[step, j] = n_start[i]; hist_len[step, j] = n_len[i]
        nb = newnb

    N = min(nbest, nfin)
    maxlen_out = 8 * n + 8
    out_w = np.zeros(maxlen_out, np.int32); out_st = np.zeros(maxlen_out, np.int32); out_ln = np.zeros(maxlen_out, np.int32)
    nb_w = np.zeros(N * maxlen_out, np.int32); nb_st = np.zeros(N * maxlen_out, np.int32); nb_ln = np.zeros(N * maxlen_out, np.int32)
    nb_off = np.zeros(N + 1, np.int32)
    nb_feat = np.zeros((N, NF), np.float64)
    if nfin > 0:
        order = np.argsort(-fin_sc[:nfin])
        for k in range(N):
            fi = order[k]
            nb_feat[k, :] = fin_feat[fi, :]
            m = k * maxlen_out
            q = fin_cand[fi]
            for j in range(c_tlen[q]):
                nb_w[m] = c_words[c_toff[q] + j]; nb_st[m] = fin_start[fi]; nb_ln[m] = fin_len[fi]; m += 1
            idx = fin_idx[fi]
            for t in range(fin_step[fi] - 1, 0, -1):
                q = hist_cand[t, idx]; st = hist_start[t, idx]; ln = hist_len[t, idx]
                for j in range(c_tlen[q]):
                    nb_w[m] = c_words[c_toff[q] + j]; nb_st[m] = st; nb_ln[m] = ln; m += 1
                idx = hist_par[t, idx]
            nb_off[k + 1] = m - k * maxlen_out
            a0 = k * maxlen_out
            b1 = m - 1
            while a0 < b1:
                tmp = nb_w[a0]; nb_w[a0] = nb_w[b1]; nb_w[b1] = tmp
                tmp = nb_st[a0]; nb_st[a0] = nb_st[b1]; nb_st[b1] = tmp
                tmp = nb_ln[a0]; nb_ln[a0] = nb_ln[b1]; nb_ln[b1] = tmp
                a0 += 1; b1 -= 1
            if k == 0:
                mm = nb_off[k + 1]
                b0 = k * maxlen_out
                for j in range(mm):
                    out_w[j] = nb_w[b0 + j]; out_st[j] = nb_st[b0 + j]; out_ln[j] = nb_ln[b0 + j]
    m0 = nb_off[1] if N > 0 else 0
    return out_w[:m0].copy(), out_st[:m0].copy(), out_ln[:m0].copy(), nb_w, nb_off, nb_st, nb_ln, nb_feat

def _fill(words, starts, lens, src_toks, tv_toks):
    res = []
    for j in range(len(words)):
        w = words[j]
        if w == 0:
            st = starts[j]
            res.append(src_toks[st] if st < len(src_toks) else '<unk>')
        else:
            res.append(tv_toks[w])
    return res

_M = None

def _decode_chunk(args):
    lo, hi, weights, beam, window, maxlen, max_dist, nbest = args
    M = _M
    sv_index = M['sv_index']; tv_toks = M['tv_toks']
    out = []
    for s in range(lo, hi):
        toks = M['src_toks'][s]
        n = len(toks)
        if n == 0:
            out.append(('.', []) if nbest > 1 else '.')
            continue
        ids = np.array([sv_index.get(t, 0) for t in toks], np.int32)
        pieces = []
        nb_list = []
        pos = 0
        while pos < n:
            end = min(n, pos + 100)
            sub = ids[pos:end]
            ow, ost, oln, nb_w, nb_off, nb_st, nb_ln, nb_feat = decode_sent(
                sub, len(sub), M['ph_keys'], M['ph_mask'], M['ph_idx'], M['sp_off'], M['sp_len'],
                M['sp_words'], M['c_off'], M['c_cnt'], M['c_toff'], M['c_tlen'], M['c_words'],
                M['c_feat'], M['lk'], M['lv'], M['lb'], M['lm'], M['log_unk'], weights, beam,
                maxlen, window, M['nfeat'], max_dist, nbest)
            if len(ow) == 0:
                for a in range(len(sub)):
                    h = np.uint64(hash_seq(sub, a, a + 1))
                    j = int(h & M['ph_mask'])
                    while M['ph_keys'][j] != 0 and np.uint64(M['ph_keys'][j]) != h:
                        j = int((np.uint64(j) + np.uint64(1)) & M['ph_mask'])
                    pi = M['ph_idx'][j]
                    q = M['c_off'][pi]
                    for k in range(M['c_tlen'][q]):
                        ww = int(M['c_words'][M['c_toff'][q] + k])
                        pieces.append(toks[pos + a] if ww == 0 else tv_toks[ww])
            else:
                pieces.extend(_fill(ow, ost, oln, toks[pos:end], tv_toks))
            if nbest > 1:
                for k in range(len(nb_off) - 1):
                    a = k * (8 * len(sub) + 8)
                    b = a + nb_off[k + 1]
                    nb_list.append((_fill(nb_w[a:b], nb_st[a:b], nb_ln[a:b], toks[pos:end], tv_toks), nb_feat[k].copy()))
            pos = end
        if nbest > 1:
            out.append((' '.join(pieces), nb_list))
        else:
            out.append(' '.join(pieces))
    return out

def decode_corpus(model, sents, weights, beam=50, window=4, maxlen=7, max_dist=1000, nproc=4, nbest=1):
    global _M
    import multiprocessing as mp
    _M = model
    model['src_toks'] = [s.split() for s in sents]
    ns = len(sents)
    w = np.asarray(weights, np.float64)
    chunks = []
    step = max(1, (ns + nproc * 4 - 1) // (nproc * 4))
    for lo in range(0, ns, step):
        chunks.append((lo, min(ns, lo + step), w, beam, window, maxlen, max_dist, nbest))
    if nproc > 1:
        with mp.get_context('fork').Pool(nproc) as pool:
            res = pool.map(_decode_chunk, chunks)
    else:
        res = [_decode_chunk(c) for c in chunks]
    out = []
    for r in res:
        out.extend(r)
    return out
