#!/usr/bin/env python3
import sys, os, time, struct, collections, math, argparse
import numpy as np
from numba import njit, prange

MIN_COUNT = 5
MAXLEN = 256

def log(msg):
    print(msg, file=sys.stderr, flush=True)

def load_lines(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.rstrip('\n') for line in f]

def build_vocab(source_lines, target_lines):
    cs = collections.Counter(); ct = collections.Counter()
    for line in source_lines: cs.update(line.split())
    for line in target_lines: ct.update(line.split())
    def make(c):
        # deterministic: frequency desc, then lexical
        items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
        vocab = ['<unk>'] + [w for w,n in items]
        idx = {w:i+1 for i,w in enumerate(w for w,n in items)}
        return vocab, idx, c
    sv, si, sc = make(cs)
    tv, ti, tc = make(ct)
    return sv, si, sc, tv, ti, tc

def make_seq(lines, idx):
    offs = [0]
    ids = []
    ap = ids.append
    for line in lines:
        for w in line.split():
            ap(idx.get(w, 0))
        offs.append(len(ids))
    return np.asarray(offs, dtype=np.int32), np.asarray(ids, dtype=np.int32)

def make_align_vocab(vocab, counts, thresh=MIN_COUNT):
    # vocab[0]='<unk>'. align id 0 = UNK; freq words get 1..F
    a2f = [0]
    f2a = np.zeros(len(vocab), dtype=np.int32)
    for i in range(1, len(vocab)):
        w = vocab[i]
        if counts[w] >= thresh:
            aid = len(a2f)
            a2f.append(i)
            f2a[i] = aid
    return np.asarray(a2f, dtype=np.int32), f2a

def map_to_align(full_ids, f2a):
    out = np.empty_like(full_ids)
    # f2a[0] = 0
    out[:] = f2a[full_ids]
    return out

@njit(cache=False)
def em_counts_A(src, tgt, so, to, t, cnt, glut, alpha, null_mass):
    E1 = t.shape[1] - 1
    N = so.shape[0] - 1
    up = np.empty(512, dtype=np.float32)
    for s in range(N):
        sa = so[s]; sb = so[s+1]
        ta = to[s]; tb = to[s+1]
        J = sb - sa; I = tb - ta
        for jj in range(J):
            f = src[sa + jj]
            row = t[f]
            jrel = (jj + 0.5) / J
            sum_u = 0.0
            for ii in range(I):
                rel = (ii + 0.5) / I - jrel
                b = int((rel + 1.0) * 32.0 + 0.5)
                if b < 0: b = 0
                elif b > 64: b = 64
                u = alpha + (1.0 - alpha) * glut[b]
                up[ii] = u
                sum_u += u
            scale = (1.0 - null_mass) / sum_u if sum_u > 0.0 else 0.0
            den = row[E1] * null_mass
            for ii in range(I):
                den += row[tgt[ta + ii]] * (up[ii] * scale)
            inv = 1.0 / den if den > 0.0 else 0.0
            for ii in range(I):
                e = tgt[ta + ii]
                cnt[f, e] += row[e] * (up[ii] * scale) * inv
            cnt[f, E1] += row[E1] * null_mass * inv

@njit(parallel=True, cache=False)
def normalize_rows(cnt, t):
    F, E1p = cnt.shape
    for r in prange(F):
        s = 0.0
        for e in range(E1p):
            s += cnt[r, e]
        if s > 0.0:
            inv = 1.0 / s
            for e in range(E1p):
                t[r, e] = cnt[r, e] * inv
        else:
            inv = 1.0 / E1p
            for e in range(E1p):
                t[r, e] = inv

@njit(cache=False)
def viterbi_align(src, tgt, so, to, t, glut, alpha, null_mass):
    N = so.shape[0] - 1
    out = np.full(src.shape[0], -1, dtype=np.int16)
    E1 = t.shape[1] - 1
    up = np.empty(512, dtype=np.float32)
    for s in range(N):
        sa = so[s]; sb = so[s+1]
        ta = to[s]; tb = to[s+1]
        J = sb - sa; I = tb - ta
        for jj in range(J):
            j = sa + jj
            sid = src[j]
            if sid <= 0:
                continue
            row = t[sid]
            jrel = (jj + 0.5) / J
            sum_u = 0.0
            for ii in range(I):
                rel = (ii + 0.5) / I - jrel
                b = int((rel + 1.0) * 32.0 + 0.5)
                if b < 0: b = 0
                elif b > 64: b = 64
                u = alpha + (1.0 - alpha) * glut[b]
                up[ii] = u
                sum_u += u
            scale = (1.0 - null_mass) / sum_u if sum_u > 0.0 else 0.0
            best = -1e30
            best_i = -1
            for ii in range(I):
                v = row[tgt[ta + ii]] * (up[ii] * scale)
                if v > best:
                    best = v
                    best_i = ii
            if best_i >= 0:
                out[j] = best_i
    return out

@njit(cache=False)
def viterbi_hmm(src, tgt, so, to, t, lam, Dmax):
    N = so.shape[0] - 1
    out = np.full(src.shape[0], -1, dtype=np.int16)
    E1 = t.shape[1] - 1
    MAXL = 256
    prev = np.empty(MAXL, dtype=np.float32)
    cur = np.empty(MAXL, dtype=np.float32)
    lem = np.empty(MAXL, dtype=np.float32)
    bp = np.empty((MAXL, MAXL), dtype=np.int16)
    kidx = np.empty(MAXL, dtype=np.int32)
    for s in range(N):
        sa = so[s]; sb = so[s+1]
        ta = to[s]; tb = to[s+1]
        Ls = sb - sa; Lt = tb - ta
        if Ls <= 0 or Lt <= 0:
            continue
        ratio = float(Lt) / float(Ls)
        nk = 0
        for jj in range(Ls):
            f = src[sa + jj]
            if f <= 0:
                continue
            row = t[f]
            for ii in range(Lt):
                v = row[tgt[ta + ii]]
                if v < 1e-10: v = 1e-10
                lem[ii] = np.log(v)
            if nk == 0:
                for ii in range(Lt):
                    cur[ii] = lem[ii]
                    bp[0, ii] = -1
            else:
                for ii in range(Lt):
                    best = -1e30
                    arg = -1
                    lo = ii - Dmax
                    if lo < 0: lo = 0
                    hi = ii + Dmax + 1
                    if hi > Lt: hi = Lt
                    for pp in range(lo, hi):
                        d = (ii - pp) - ratio
                        if d < 0: d = -d
                        val = prev[pp] - lam * d
                        if val > best:
                            best = val
                            arg = pp
                    cur[ii] = lem[ii] + best
                    bp[nk, ii] = arg
            for ii in range(Lt):
                prev[ii] = cur[ii]
            kidx[nk] = sa + jj
            nk += 1
        if nk == 0:
            continue
        best_i = 0
        best_v = prev[0]
        for ii in range(1, Lt):
            if prev[ii] > best_v:
                best_v = prev[ii]
                best_i = ii
        ii = best_i
        for k in range(nk - 1, -1, -1):
            out[kidx[k]] = ii
            ii = bp[k, ii]
    return out

@njit(parallel=True, cache=False)
def topk_align_matrix(t, K):
    F, E1p = t.shape
    E = E1p - 1
    ids = np.full((F, K), -1, dtype=np.int32)
    vals = np.full((F, K), -1e30, dtype=np.float32)
    for r in prange(F):
        # simple min-heap of size K
        hval = np.empty(K, dtype=np.float32)
        hidx = np.empty(K, dtype=np.int32)
        for k in range(K):
            hval[k] = -1e30
            hidx[k] = -1
        for e in range(1, E):  # exclude unk col 0
            v = t[r, e]
            if v > hval[0]:
                hval[0] = v
                hidx[0] = e
                # sift down min-heap
                p = 0
                while True:
                    l = 2*p + 1
                    if l >= K:
                        break
                    rr = l + 1
                    c = l
                    if rr < K and hval[rr] < hval[l]:
                        c = rr
                    if hval[c] < hval[p]:
                        tv = hval[p]; hval[p] = hval[c]; hval[c] = tv
                        ti = hidx[p]; hidx[p] = hidx[c]; hidx[c] = ti
                        p = c
                    else:
                        break
        # sort descending by val
        for a in range(K):
            bi = a
            bv = hval[a]
            for b in range(a+1, K):
                if hval[b] > bv:
                    bv = hval[b]; bi = b
            if bi != a:
                tv = hval[a]; hval[a] = hval[bi]; hval[bi] = tv
                ti = hidx[a]; hidx[a] = hidx[bi]; hidx[bi] = ti
        for k in range(K):
            ids[r, k] = hidx[k]
            vals[r, k] = hval[k]
    return ids, vals

@njit(cache=False)
def symmetrize(so, to, A, B, maxlen, out_pairs, out_offs, mode):
    # fixed scratch arrays allocated in caller? allocate here once, maxlen max. We use 256 fixed.
    # Numba supports allocating arrays of constant size
    N = so.shape[0] - 1
    inter = np.zeros(maxlen * maxlen, dtype=np.uint8)
    uni = np.zeros(maxlen * maxlen, dtype=np.uint8)
    sym = np.zeros(maxlen * maxlen, dtype=np.uint8)
    row_used = np.zeros(maxlen, dtype=np.uint8)
    col_used = np.zeros(maxlen, dtype=np.uint8)
    q = np.empty(maxlen * 4 + 16, dtype=np.int32)
    pos = 0
    out_offs[0] = 0
    for s in range(N):
        sa = so[s]; sb = so[s+1]
        ta = to[s]; tb = to[s+1]
        I = sb - sa; J = tb - ta
        if I > maxlen or J > maxlen:
            raise ValueError('sentence too long')
        # clear regions used
        for j in range(I):
            b = j * maxlen
            for i in range(J):
                inter[b+i] = 0; uni[b+i] = 0; sym[b+i] = 0
            row_used[j] = 0
        for i in range(J):
            col_used[i] = 0
        # union
        for j in range(I):
            aj = A[sa + j]
            if aj >= 0:
                uni[j*maxlen + aj] = 1
        for i in range(J):
            bi = B[ta + i]
            if bi >= 0:
                uni[bi*maxlen + i] = 1
        # intersection
        qh = 0; qt = 0
        for j in range(I):
            aj = A[sa + j]
            if aj >= 0:
                i = aj
                if B[ta + i] == j:
                    idx = j*maxlen + i
                    inter[idx] = 1
                    sym[idx] = 1
                    row_used[j] = 1
                    col_used[i] = 1
                    q[qt] = (j << 8) | i
                    qt += 1
        # Optional union/intersection simple modes
        if mode == 2:  # intersection only
            for j in range(I):
                for i in range(J):
                    if sym[j*maxlen+i] == 0:
                        row_used[j] = 0
            # ensure only inter (sym currently inter) - nothing to do
        elif mode == 3:  # union only
            for j in range(I):
                for i in range(J):
                    idx = j*maxlen+i
                    if uni[idx]:
                        sym[idx] = 1
        else:
            # BFS grow-diag with AND
            while qh < qt:
                code = q[qh]; qh += 1
                j = code >> 8; i = code & 255
                for dj in range(-1, 2):
                    nj = j + dj
                    if nj < 0 or nj >= I: continue
                    for di in range(-1, 2):
                        ni = i + di
                        if ni < 0 or ni >= J: continue
                        idx = nj*maxlen + ni
                        if uni[idx] and not sym[idx] and row_used[nj] == 0 and col_used[ni] == 0:
                            sym[idx] = 1
                            row_used[nj] = 1
                            col_used[ni] = 1
                            if qt < q.shape[0]:
                                q[qt] = (nj << 8) | ni
                                qt += 1
            # final step
            if mode == 4:
                # first final-and fill (both unaligned), then local many-to-many expansion
                for j in range(I):
                    b = j * maxlen
                    for i in range(J):
                        idx = b + i
                        if uni[idx] and not sym[idx] and row_used[j] == 0 and col_used[i] == 0:
                            sym[idx] = 1; row_used[j] = 1; col_used[i] = 1
                for rnd in range(2):
                    for j in range(I):
                        b = j * maxlen
                        for i in range(J):
                            idx = b + i
                            if uni[idx] and not sym[idx] and (row_used[j] == 0 or col_used[i] == 0):
                                near = False
                                for dj in range(-1, 2):
                                    nj = j + dj
                                    if nj < 0 or nj >= I: continue
                                    for di in range(-1, 2):
                                        ni = i + di
                                        if ni < 0 or ni >= J: continue
                                        if sym[nj*maxlen + ni]:
                                            near = True; break
                                    if near: break
                                if near:
                                    sym[idx] = 1; row_used[j] = 1; col_used[i] = 1
            else:
                for j in range(I):
                    b = j * maxlen
                    for i in range(J):
                        idx = b + i
                        if uni[idx] and not sym[idx]:
                            if mode == 1:
                                ok = (row_used[j] == 0 or col_used[i] == 0)
                            else:  # mode 0: final-and (both unaligned)
                                ok = (row_used[j] == 0 and col_used[i] == 0)
                            if ok:
                                sym[idx] = 1
                                row_used[j] = 1
                                col_used[i] = 1
        # output pairs
        for j in range(I):
            b = j * maxlen
            for i in range(J):
                if sym[b+i]:
                    if pos >= out_pairs.shape[0]:
                        raise ValueError('out_pairs overflow')
                    out_pairs[pos] = (j << 16) | i
                    pos += 1
        out_offs[s+1] = pos
    return pos

def write_lexicon(path, rows, ids_full, logp_full, null_logp_full, K):
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIII', b'LEX1', rows, K, 0))
        f.write(ids_full.astype(np.int32).tobytes())
        f.write(logp_full.astype(np.float32).tobytes())
        f.write(null_logp_full.astype(np.float32).tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-dir', default='/data/train')
    ap.add_argument('--out-dir', default='/work/artifacts')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--iters', type=int, default=6)
    ap.add_argument('--K', type=int, default=32)
    ap.add_argument('--sym', type=int, default=0)
    ap.add_argument('--sigma', type=float, default=0.35)
    ap.add_argument('--hmm', type=int, default=1)
    ap.add_argument('--hmm_lam', type=float, default=0.35)
    ap.add_argument('--hmm_D', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=0.25)
    ap.add_argument('--nullmass', type=float, default=0.02)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    bins = np.arange(65, dtype=np.float32)
    rels = bins / 32.0 - 1.0
    glut = np.exp(-0.5 * (rels / args.sigma) ** 2).astype(np.float32)
    glut /= np.max(glut)
    src_lines = load_lines(os.path.join(args.train_dir, 'source.de'))
    tgt_lines = load_lines(os.path.join(args.train_dir, 'reference.en'))
    if args.limit > 0:
        src_lines = src_lines[:args.limit]; tgt_lines = tgt_lines[:args.limit]
    N = len(src_lines)
    log(f'loaded {N} pairs')
    sv, si, sc, tv, ti, tc = build_vocab(src_lines, tgt_lines)
    log(f'full vocab: src {len(sv)} tgt {len(tv)}')
    so, full_src = make_seq(src_lines, si)
    to, full_tgt = make_seq(tgt_lines, ti)
    log(f'tokens: src {len(full_src)} tgt {len(full_tgt)} ({time.time()-t0:.1f}s)')
    # align vocabs
    a2f_s, f2a_s = make_align_vocab(sv, sc, MIN_COUNT)
    a2f_t, f2a_t = make_align_vocab(tv, tc, MIN_COUNT)
    F = len(a2f_s); E = len(a2f_t)
    log(f'align vocab: F {F} E {E} matrix {F*(E+1)/1e6:.1f}M')
    src_a = map_to_align(full_src, f2a_s)
    tgt_a = map_to_align(full_tgt, f2a_t)
    log(f'mapped align ids ({time.time()-t0:.1f}s)')

    K = args.K
    # ---- Model A: German -> English (target includes NULL column at index E) ----
    tmat = np.ones((F, E+1), dtype=np.float32)
    cnt = np.zeros((F, E+1), dtype=np.float32)
    for it in range(args.iters):
        cnt.fill(0.0)
        em_counts_A(src_a, tgt_a, so, to, tmat, cnt, glut, args.alpha, args.nullmass)
        normalize_rows(cnt, tmat)
        log(f'Model A EM iter {it+1} done ({time.time()-t0:.1f}s)')
    if args.hmm:
        A_align = viterbi_hmm(src_a, tgt_a, so, to, tmat, args.hmm_lam, args.hmm_D)
    else:
        A_align = viterbi_align(src_a, tgt_a, so, to, tmat, glut, args.alpha, args.nullmass)
    idsA_align, valsA_align = topk_align_matrix(tmat, K)
    # null probs per align source row
    nullA_align = tmat[:, E].copy()
    del cnt, tmat
    log(f'Model A align+lex done ({time.time()-t0:.1f}s)')
    # map topK to full vocab
    src_lex_ids = np.full((len(sv), K), -1, dtype=np.int32)
    src_lex_logp = np.full((len(sv), K), -30.0, dtype=np.float32)
    src_null_logp = np.full(len(sv), -30.0, dtype=np.float32)
    for r in range(1, F):
        fi = a2f_s[r]
        src_null_logp[fi] = math.log(max(float(nullA_align[r]), 1e-12))
        for k in range(K):
            e = idsA_align[r, k]
            v = valsA_align[r, k]
            if e > 0 and v > 0:
                src_lex_ids[fi, k] = a2f_t[e]
                src_lex_logp[fi, k] = math.log(float(v))
    del idsA_align, valsA_align, nullA_align

    # ---- Model B: English -> German (target includes NULL col at index F) ----
    tmat = np.ones((E, F+1), dtype=np.float32)
    cnt = np.zeros((E, F+1), dtype=np.float32)
    for it in range(args.iters):
        cnt.fill(0.0)
        em_counts_A(tgt_a, src_a, to, so, tmat, cnt, glut, args.alpha, args.nullmass)
        normalize_rows(cnt, tmat)
        log(f'Model B EM iter {it+1} done ({time.time()-t0:.1f}s)')
    if args.hmm:
        B_align = viterbi_hmm(tgt_a, src_a, to, so, tmat, args.hmm_lam, args.hmm_D)
    else:
        B_align = viterbi_align(tgt_a, src_a, to, so, tmat, glut, args.alpha, args.nullmass)
    idsB_align, valsB_align = topk_align_matrix(tmat, K)
    nullB_align = tmat[:, F].copy()
    del cnt, tmat
    log(f'Model B align+lex done ({time.time()-t0:.1f}s)')
    tgt_lex_ids = np.full((len(tv), K), -1, dtype=np.int32)
    tgt_lex_logp = np.full((len(tv), K), -30.0, dtype=np.float32)
    tgt_null_logp = np.full(len(tv), -30.0, dtype=np.float32)
    for r in range(1, E):
        ei = a2f_t[r]
        tgt_null_logp[ei] = math.log(max(float(nullB_align[r]), 1e-12))
        for k in range(K):
            f = idsB_align[r, k]
            v = valsB_align[r, k]
            if f > 0 and v > 0:
                tgt_lex_ids[ei, k] = a2f_s[f]
                tgt_lex_logp[ei, k] = math.log(float(v))
    del idsB_align, valsB_align, nullB_align

    # ---- Symmetrize alignments ----
    total_src = len(full_src); total_tgt = len(full_tgt)
    out_pairs = np.zeros(total_src + total_tgt + 100, dtype=np.uint32)
    align_offs = np.zeros(N+1, dtype=np.int32)
    # NOTE: numba fixed maxlen scratch; check max lens
    max_i = int(np.max(np.diff(so))); max_j = int(np.max(np.diff(to)))
    log(f'max lens {max_i} {max_j}')
    used_max = max(256, max_i + 1, max_j + 1)
    log(f'A links {(A_align>=0).sum()} B links {(B_align>=0).sum()} inter {((A_align>=0).sum() if False else 0)}')
    n_pairs = symmetrize(so, to, A_align, B_align, used_max, out_pairs, align_offs, args.sym)
    out_pairs = out_pairs[:n_pairs]
    log(f'symmetrized pairs {n_pairs} avg {n_pairs/N:.2f}/sent ({time.time()-t0:.1f}s)')

    # ---- Write artifacts ----
    od = args.out_dir
    so.tofile(os.path.join(od, 'src_offsets.bin'))
    to.tofile(os.path.join(od, 'tgt_offsets.bin'))
    full_src.astype(np.int32).tofile(os.path.join(od, 'src_ids.bin'))
    full_tgt.astype(np.uint16).tofile(os.path.join(od, 'tgt_ids.bin'))
    align_offs.tofile(os.path.join(od, 'align_offsets.bin'))
    out_pairs.astype(np.uint32).tofile(os.path.join(od, 'align_pairs.bin'))
    with open(os.path.join(od, 'src_vocab.txt'), 'w', encoding='utf-8') as f:
        for w in sv: f.write(w + '\n')
    with open(os.path.join(od, 'tgt_vocab.txt'), 'w', encoding='utf-8') as f:
        for w in tv: f.write(w + '\n')
    # Write lexicons
    def write_lex(path, ids, logp, nullp):
        rows, Kk = ids.shape
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'LEX1', rows, Kk))
            f.write(ids.astype(np.int32).tobytes())
            f.write(logp.astype(np.float32).tobytes())
            f.write(nullp.astype(np.float32).tobytes())
    write_lex(os.path.join(od, 'lex_src.bin'), src_lex_ids, src_lex_logp, src_null_logp)
    write_lex(os.path.join(od, 'lex_tgt.bin'), tgt_lex_ids, tgt_lex_logp, tgt_null_logp)
    # Also write simple metadata
    with open(os.path.join(od, 'meta.txt'), 'w') as f:
        f.write(f'N {N}\nsrc_vocab {len(sv)}\ntgt_vocab {len(tv)}\nsrc_tokens {total_src}\ntgt_tokens {total_tgt}\n')
    log(f'all done ({time.time()-t0:.1f}s)')

if __name__ == '__main__':
    main()
