import numpy as np, time
from common import Vocab, UNK, BOS, EOS, toks_of
from align import train_align, symmetrize
from phrase import (extract_count, extract_fill, extract_words, prefix_offsets, gather_words, hash_all,
                    score_pairs, prune_groups, group_bounds)
from hashing import ht_build, ht_build_i, hash_seq
from lm import build_lm

T0 = time.time()
def log(*a):
    print('[%7.1f]' % (time.time() - T0), *a, flush=True)

def extract_all(src, soff, tgt, toff, a_s, a_t, a_off, maxlen, chunk=8000):
    ns = len(soff) - 1
    K = []; C = []; SO = []; SL = []; TO = []; TL = []; SW = []; TW = []
    for c0 in range(0, ns, chunk):
        c1 = min(ns, c0 + chunk)
        counts = np.zeros(c1 - c0, np.int64)
        extract_count(src, soff, tgt, toff, a_s, a_t, a_off, maxlen, c0, counts)
        pbase = np.zeros(c1 - c0, np.int64)
        pbase[1:] = np.cumsum(counts)[:-1]
        total = int(pbase[-1] + counts[-1])
        keys = np.empty(total, np.int64); so = np.empty(total, np.int32); sl = np.empty(total, np.int8)
        to = np.empty(total, np.int32); tl = np.empty(total, np.int8)
        extract_fill(src, soff, tgt, toff, a_s, a_t, a_off, maxlen, c0, pbase, keys, so, sl, to, tl)
        wos = np.zeros(total + 1, np.int64); wot = np.zeros(total + 1, np.int64)
        prefix_offsets(sl, total, wos); prefix_offsets(tl, total, wot)
        sword = np.empty(int(wos[total]), np.int32); tword = np.empty(int(wot[total]), np.int32)
        extract_words(src, tgt, so, sl, to, tl, wos, wot, sword, tword)
        u, idx, cnt = np.unique(keys, return_index=True, return_counts=True)
        nso, nsw = gather_words(idx, wos, sl, sword, len(u))
        nto, ntw = gather_words(idx, wot, tl, tword, len(u))
        K.append(u); C.append(cnt.astype(np.int32)); SO.append(nso); SL.append(sl[idx]); TO.append(nto); TL.append(tl[idx])
        SW.append(nsw); TW.append(ntw)
        del keys, so, sl, to, tl, sword, tword
    keys = np.concatenate(K); del K
    SO = np.concatenate(SO); SL = np.concatenate(SL); TO = np.concatenate(TO); TL = np.concatenate(TL)
    SW = np.concatenate(SW); TW = np.concatenate(TW)
    u, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    cnt = np.bincount(inv, weights=np.concatenate(C)).astype(np.int32)
    n = len(u)
    so, sw = gather_words(idx, SO, SL, SW, n)
    to, tw = gather_words(idx, TO, TL, TW, n)
    sl = SL[idx]; tl = TL[idx]
    return u, cnt, so, sl, sw, to, tl, tw

def train(src_sents, tgt_sents, maxlen=7, K=25, max_align_len=100, n1=5, n2=0, lam=0.0, mode=1, sym='gdfa'):
    st = toks_of(src_sents); tt = toks_of(tgt_sents)
    sv = Vocab(st, min_count=2, special=False)
    tv = Vocab(tt, min_count=1, max_size=65532)
    log(f'vocab src={len(sv)} tgt={len(tv)}')
    src, soff = sv.encode_flat(st); tgt, toff = tv.encode_flat(tt)
    Vt1 = len(tv) + 1; Vs1 = len(sv) + 1
    a1, (lkeys, lvals, lcounts) = train_align(src, soff, tgt, toff, Vt1, n1, n2, lam, log, mode)
    if sym == 'fwd':
        a_s, a_t, a_off = a1
    else:
        a2, _x = train_align(tgt, toff, src, soff, Vs1, n1, n2, lam, log, mode)
        a_s, a_t, a_off = symmetrize(soff, toff, a1, a2, max_align_len, sym)
    log(f'aligned points={len(a_s)}')
    del a1
    if sym != 'fwd':
        del a2
    keys, cnt, so, sl, sw, to, tl, tw = extract_all(src, soff, tgt, toff, a_s, a_t, a_off, maxlen)
    n = len(keys)
    log(f'phrase pairs={n}')
    keep = ~((cnt == 1) & ((sl >= 3) | (tl >= 4)))
    cnt = cnt[keep]; so = so[keep]; sl = sl[keep]; to = to[keep]; tl = tl[keep]
    n = len(cnt)
    log(f'after singleton pruning: {n} pairs')
    h1 = np.empty(n, np.int64); h2 = np.empty(n, np.int64)
    hash_all(sw, so, sl, n, h1); hash_all(tw, to, tl, n, h2)
    u1, inv1 = np.unique(h1, return_inverse=True)
    cs = np.bincount(inv1, weights=cnt, minlength=len(u1))[inv1]
    u2, inv2 = np.unique(h2, return_inverse=True)
    ct = np.bincount(inv2, weights=cnt, minlength=len(u2))[inv2]
    del u1, inv1, u2, inv2
    log(f'src phrase types={len(np.unique(h1))}')
    cap = 1
    while cap < 2 * len(lkeys):
        cap *= 2
    lk, lv = ht_build(lkeys, lvals, len(lkeys), cap)
    lex = np.empty((n, 2), np.float32)
    score_pairs(sw, so, sl, tw, to, tl, cs, ct, lk, lv, np.uint64(cap - 1), Vt1, lex)
    del lk, lv
    log('lex scored')
    lp1 = np.log(np.maximum(cnt - 0.5, 0.2) / cs).astype(np.float32)
    lp2 = np.log(np.maximum(cnt - 0.5, 0.2) / ct).astype(np.float32)
    static = lp1 + 0.5 * lex[:, 0]
    order = np.argsort(h1, kind='stable')
    h1 = h1[order]; static = static[order]; so = so[order]; sl = sl[order]
    to = to[order]; tl = tl[order]; lp1 = lp1[order]; lp2 = lp2[order]; lex = lex[order]
    del order
    sel = prune_groups(h1, static, K)
    h1 = h1[sel]; so = so[sel]; sl = sl[sel]; to = to[sel]; tl = tl[sel]
    lp1 = lp1[sel]; lp2 = lp2[sel]; lex = lex[sel]
    del sel, static
    nb = len(h1)
    bounds = group_bounds(h1, nb)
    nsp = len(bounds)
    log(f'after pruning: src phrases={nsp} candidates={nb}')
    sp_cnt = np.diff(np.append(bounds, nb)).astype(np.int32)
    sp_len = sl[bounds].astype(np.int32)
    tmp_off = np.zeros(nsp + 1, np.int64); prefix_offsets(sp_len, nsp, tmp_off)
    sp_words = np.empty(int(tmp_off[nsp]), np.int32)
    for i in range(nsp):
        sp_words[tmp_off[i]:tmp_off[i+1]] = sw[so[bounds[i]]:so[bounds[i]] + sp_len[i]]
    sp_off = tmp_off[:nsp].copy()
    c_off = bounds.copy()
    c_toff = to.astype(np.int64); c_tlen = tl.astype(np.int32); c_words = tw
    c_feat = np.empty((nb, 4), np.float32)
    c_feat[:, 0] = lp1; c_feat[:, 1] = lp2; c_feat[:, 2] = lex[:, 0]; c_feat[:, 3] = lex[:, 1]
    # identity fallback for single words lacking candidates
    ident = np.array([tv.index.get(sv.toks[i], UNK) for i in range(len(sv))], np.int32)
    existing = {}
    for i in range(nsp):
        if sp_len[i] == 1:
            existing[int(sp_words[sp_off[i]])] = i
    new_sp = []; new_t = []; new_feat = []
    for w in range(len(sv)):
        if w not in existing:
            new_sp.append(w); new_t.append(int(ident[w]))
            new_feat.append((-6.0, -6.0, -3.0, -3.0))
    if new_sp:
        n_new = len(new_sp)
        sp_off = np.concatenate([sp_off, sp_off[-1] + sp_len[-1] + np.arange(n_new, dtype=np.int64)])
        sp_len = np.concatenate([sp_len, np.ones(n_new, np.int32)])
        sp_words = np.concatenate([sp_words, np.array(new_sp, np.int32)])
        c_off = np.concatenate([c_off, nb + np.arange(n_new, dtype=np.int64)])
        c_cnt = np.concatenate([sp_cnt, np.ones(n_new, np.int32)])
        c_toff = np.concatenate([c_toff, c_toff[-1] + c_tlen[-1] + np.arange(n_new, dtype=np.int64)])
        c_tlen = np.concatenate([c_tlen, np.ones(n_new, np.int32)])
        c_words = np.concatenate([c_words, np.array(new_t, np.int32)])
        c_feat = np.concatenate([c_feat, np.array(new_feat, np.float32)])
        nsp += n_new
    else:
        c_cnt = sp_cnt
    sp_hash = np.empty(nsp, np.int64)
    hash_all(sp_words, sp_off, sp_len, nsp, sp_hash)
    cap = 1
    while cap < 2 * nsp:
        cap *= 2
    ph_keys, ph_idx = ht_build_i(sp_hash, np.arange(nsp, dtype=np.int32), nsp, cap)
    log(f'phrase table ready (fallbacks={len(new_sp)})')
    # language model
    flat = np.empty(len(tgt) + 5 * len(tt), np.int32)
    p = 0
    for s in range(len(tt)):
        flat[p:p+4] = BOS; p += 4
        k = toff[s+1] - toff[s]
        flat[p:p+k] = tgt[toff[s]:toff[s+1]]; p += k
        flat[p] = EOS; p += 1
    flat = flat[:p]
    lk, lv, lb, lm = build_lm(flat, 5, 0.75, len(tv), log)
    log('lm ready')
    return dict(sv_index=sv.index, tv_toks=tv.toks, ph_keys=ph_keys, ph_mask=np.uint64(cap - 1), ph_idx=ph_idx,
                sp_off=sp_off, sp_len=sp_len, sp_words=sp_words, c_off=c_off, c_cnt=c_cnt, c_toff=c_toff,
                c_tlen=c_tlen, c_words=c_words, c_feat=c_feat, lk=lk, lv=lv, lb=lb, lm=lm, nfeat=4,
                log_unk=float(np.log(1.0 / (np.bincount(flat, minlength=len(tv)).sum() + 1000.0))))

def save_model(M, path):
    import pickle
    M2 = dict(M)
    for k in ('lk', 'lv', 'lb', 'lm'):
        M2[k] = tuple(M[k])
    with open(path, 'wb') as f:
        pickle.dump(M2, f, protocol=4)

def load_model(path):
    import pickle, numba
    with open(path, 'rb') as f:
        M = pickle.load(f)
    for k in ('lk', 'lv', 'lb', 'lm'):
        M[k] = numba.typed.List(M[k])
    return M


def train_ibm1(src_sents, tgt_sents, K=30, n1=5, min_count=2, use_null=True):
    """Single-word phrase table built directly from the IBM-1 EM counts."""
    st = toks_of(src_sents); tt = toks_of(tgt_sents)
    sv = Vocab(st, min_count=min_count, special=False)
    tv = Vocab(tt, min_count=1, max_size=65532)
    src, soff = sv.encode_flat(st); tgt, toff = tv.encode_flat(tt)
    Vt1 = len(tv) + 1
    a1, (lkeys, lvals, lcounts) = train_align(src, soff, tgt, toff, Vt1, n1, 0, 0.0, log, 1)
    lk_f = lkeys // Vt1; lk_e = lkeys % Vt1
    lk_f_full = lk_f.copy(); lk_e_full = lk_e.copy()
    valid = lk_e < len(tv)
    lk_f = lk_f[valid]; lk_e = lk_e[valid]; lc = lcounts[valid].astype(np.float64); lv = lvals[valid].astype(np.float64)
    tot_f = np.bincount(lk_f, weights=lc, minlength=len(sv))
    pe = lc / np.maximum(tot_f[lk_f], 1e-12)
    order = np.lexsort((-pe, lk_f))
    lk_f = lk_f[order]; lk_e = lk_e[order]; pe = pe[order]; lv = lv[order]
    bounds = group_bounds(lk_f, len(lk_f))
    ends = np.append(bounds[1:], len(lk_f))
    keep = np.zeros(len(lk_f), np.bool_)
    for i in range(len(bounds)):
        keep[bounds[i]:min(ends[i], bounds[i] + K)] = True
    lk_f = lk_f[keep]; lk_e = lk_e[keep]; pe = pe[keep]; lv = lv[keep]
    bounds = group_bounds(lk_f, len(lk_f))
    nsp = len(bounds)
    ends = np.append(bounds[1:], len(lk_f))
    ndict = {}
    if use_null:
        nm = lk_e_full == len(tv)
        nf = lk_f_full[nm]; nc = lcounts[nm].astype(np.float64)
        tot_all = np.bincount(lk_f_full, weights=lcounts.astype(np.float64), minlength=len(sv))
        pn = nc / np.maximum(tot_all[nf], 1e-12)
        ndict = {int(f): float(p) for f, p in zip(nf, pn) if p > 0.01}
    extra_f = []; extra_pe = []
    for i in range(nsp):
        f = int(lk_f[bounds[i]])
        if f in ndict:
            extra_f.append(f); extra_pe.append(ndict[f])
    ne = len(extra_f)
    if ne:
        all_f = np.concatenate([lk_f, np.array(extra_f, np.int64)])
        all_e = np.concatenate([lk_e, np.zeros(ne, np.int64)])
        all_pe = np.concatenate([pe, np.array(extra_pe, np.float64)])
        all_lv = np.concatenate([lv, np.array(extra_pe, np.float64)])
        all_del = np.concatenate([np.zeros(len(lk_f), np.int64), np.ones(ne, np.int64)])
        order = np.lexsort((-all_pe, all_f))
        all_f = all_f[order]; all_e = all_e[order]; all_pe = all_pe[order]; all_lv = all_lv[order]; all_del = all_del[order]
    else:
        all_f = lk_f; all_e = lk_e; all_pe = pe; all_lv = lv; all_del = np.zeros(len(lk_f), np.int64)
    bounds = group_bounds(all_f, len(all_f))
    nsp = len(bounds)
    nb = len(all_f)
    log(f'ibm1 dictionary: {nsp} source words, {nb} candidates ({ne} deletion candidates)')
    sp_len = np.ones(nsp, np.int32); sp_off = np.arange(nsp, dtype=np.int64); sp_words = all_f[bounds].astype(np.int32)
    c_off = bounds.copy(); c_cnt = np.diff(np.append(bounds, nb)).astype(np.int32)
    c_toff = np.arange(nb, dtype=np.int64)
    c_tlen = np.where(all_del == 1, 0, 1).astype(np.int32)
    c_words = all_e.astype(np.int32)
    pe = all_pe; lv = all_lv
    c_feat = np.empty((nb, 4), np.float32)
    c_feat[:, 0] = np.log(np.maximum(pe, 1e-9)); c_feat[:, 1] = np.log(np.maximum(lv, 1e-9))
    c_feat[:, 2] = np.log(np.maximum(lv, 1e-9)); c_feat[:, 3] = np.log(np.maximum(pe, 1e-9))
    ident = np.array([tv.index.get(sv.toks[i], UNK) for i in range(len(sv))], np.int32)
    have = set(int(x) for x in sp_words)
    new_sp = [w for w in range(len(sv)) if w not in have]
    new_t = [int(ident[w]) for w in new_sp]
    new_feat = [(-6.0, -6.0, -3.0, -3.0)] * len(new_sp)
    n_new = len(new_sp)
    if n_new:
        sp_off = np.concatenate([sp_off, nb + np.arange(n_new, dtype=np.int64)])
        sp_len = np.concatenate([sp_len, np.ones(n_new, np.int32)])
        sp_words = np.concatenate([sp_words, np.array(new_sp, np.int32)])
        c_off = np.concatenate([c_off, nb + np.arange(n_new, dtype=np.int64)])
        c_cnt = np.concatenate([c_cnt, np.ones(n_new, np.int32)])
        c_toff = np.concatenate([c_toff, nb + np.arange(n_new, dtype=np.int64)])
        c_tlen = np.concatenate([c_tlen, np.ones(n_new, np.int32)])
        c_words = np.concatenate([c_words, np.array(new_t, np.int32)])
        c_feat = np.concatenate([c_feat, np.array(new_feat, np.float32)])
        nsp += n_new
    sp_hash = np.empty(nsp, np.int64)
    hash_all(sp_words, sp_off, sp_len, nsp, sp_hash)
    cap = 1
    while cap < 2 * nsp:
        cap *= 2
    ph_keys, ph_idx = ht_build_i(sp_hash, np.arange(nsp, dtype=np.int32), nsp, cap)
    flat = np.empty(len(tgt) + 5 * len(tt), np.int32)
    p = 0
    for s in range(len(tt)):
        flat[p:p+4] = BOS; p += 4
        k = toff[s+1] - toff[s]
        flat[p:p+k] = tgt[toff[s]:toff[s+1]]; p += k
        flat[p] = EOS; p += 1
    flat = flat[:p]
    lk, lv_, lb, lm = build_lm(flat, 5, 0.75, len(tv), log)
    log('lm ready')
    return dict(sv_index=sv.index, tv_toks=tv.toks, ph_keys=ph_keys, ph_mask=np.uint64(cap - 1), ph_idx=ph_idx,
                sp_off=sp_off, sp_len=sp_len, sp_words=sp_words, c_off=c_off, c_cnt=c_cnt, c_toff=c_toff,
                c_tlen=c_tlen, c_words=c_words, c_feat=c_feat, lk=lk, lv=lv_, lb=lb, lm=lm, nfeat=4,
                log_unk=float(np.log(1.0 / (np.bincount(flat, minlength=len(tv)).sum() + 1000.0))))
