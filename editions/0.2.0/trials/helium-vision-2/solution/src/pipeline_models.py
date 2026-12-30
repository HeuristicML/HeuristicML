import gc
import re
import time
from collections import Counter, defaultdict

import numpy as np
from scipy import linalg, sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from nltk.stem import SnowballStemmer

from eval_metrics import apply_csls, zscore_sym

WORD_RE = re.compile(r"[a-z]+")


def _row_l2(M):
    nr = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) + 1e-8
    return (sparse.diags(1.0 / nr) @ M).tocsr()


def _center_norm(Ktr: np.ndarray, Kte: np.ndarray):
    rm = Ktr.mean(axis=1, keepdims=True)
    gm = float(Ktr.mean())
    Ktr_c = Ktr - rm - rm.T + gm
    d_mean = float(np.mean(np.diag(Ktr_c))) + 1e-8
    Ktr_c /= d_mean
    dm = Kte.mean(axis=1, keepdims=True)
    Kte_c = (Kte - dm - rm.T + gm) / d_mean
    return Ktr_c.astype(np.float32), Kte_c.astype(np.float32)


def _make_lin_nl(A: np.ndarray, B: np.ndarray):
    Ac, Bc = _center_norm(A, B)
    diag_a = np.diag(Ac)
    d2a = np.maximum(diag_a[:, None] + diag_a[None, :] - 2.0 * Ac, 0.0)
    d2b = np.maximum(1.0 + diag_a[None, :] - 2.0 * Bc, 0.0)
    # Use subsampled median for speed
    m2 = float(np.median(d2a[::4, ::4][d2a[::4, ::4] > 0])) + 1e-8
    d1a = np.sqrt(d2a)
    d1b = np.sqrt(d2b)
    m1 = float(np.median(d1a[::4, ::4][d1a[::4, ::4] > 0])) + 1e-8
    na = (0.4 * np.exp(-d2a / m2) + 0.6 * np.exp(-d1a / m1)).astype(np.float32)
    nb = (0.4 * np.exp(-d2b / m2) + 0.6 * np.exp(-d1b / m1)).astype(np.float32)
    na_c, nb_c = _center_norm(na, nb)
    return Ac, Bc, (0.5 * Ac + 0.5 * na_c).astype(np.float32), (0.5 * Bc + 0.5 * nb_c).astype(np.float32)


def _build_tfidf(tr_d, tr_c, te_c, idf_pow=1.0, **kw):
    v = TfidfVectorizer(**kw)
    Td = v.fit_transform(tr_d)
    Tc = v.transform(tr_c)
    Te = v.transform(te_c)
    if idf_pow != 1.0:
        D = sparse.diags(np.power(v.idf_, idf_pow - 1.0).astype(np.float32))
        Td = _row_l2(Td @ D)
        Tc = _row_l2(Tc @ D)
        Te = _row_l2(Te @ D)
    return v, Td.astype(np.float32), Tc.astype(np.float32), Te.astype(np.float32)


def _fscore(W: np.ndarray, Td, Te) -> np.ndarray:
    W32 = W.astype(np.float32, copy=False)
    Yp = W32 @ Td
    if sparse.issparse(Yp):
        Yp = Yp.toarray()
    Yp = Yp.astype(np.float32, copy=False)
    Yp /= (np.linalg.norm(Yp, axis=1, keepdims=True) + 1e-8)
    S = Yp @ Te.T
    return S.toarray().astype(np.float32) if sparse.issparse(S) else S.astype(np.float32)


def _kcca_score(Zx_tr, Zy_tr, Zx_te, Zy_te, lx, ly, nc, pw):
    mx = Zx_tr.mean(axis=0, keepdims=True)
    my = Zy_tr.mean(axis=0, keepdims=True)
    Xc = Zx_tr - mx
    Yc = Zy_tr - my
    Cxx = Xc.T @ Xc + lx * np.eye(Xc.shape[1])
    Cyy = Yc.T @ Yc + ly * np.eye(Yc.shape[1])
    Cxy = Xc.T @ Yc
    ex, Vx = linalg.eigh(Cxx)
    ey, Vy = linalg.eigh(Cyy)
    Wx = (Vx * (np.maximum(ex, 1e-10) ** -0.5)) @ Vx.T
    Wy = (Vy * (np.maximum(ey, 1e-10) ** -0.5)) @ Vy.T
    U, s, Vt = linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    k = min(nc, len(s))
    w = s[:k] ** pw
    Px = ((Zx_te - mx) @ (Wx @ U[:, :k])) * w
    Py = ((Zy_te - my) @ (Wy @ Vt[:k, :].T)) * w
    Px /= (np.linalg.norm(Px, axis=1, keepdims=True) + 1e-8)
    Py /= (np.linalg.norm(Py, axis=1, keepdims=True) + 1e-8)
    return (Px @ Py.T).astype(np.float32)


def _build_A_matrix(W: np.ndarray, k_nb: int = 8, temp: float = 0.07):
    n = W.shape[0]
    Wn = W.copy()
    np.fill_diagonal(Wn, -1e9)
    top_i = np.argpartition(-Wn, k_nb, axis=1)[:, :k_nb]
    rows = np.arange(n)[:, None]
    vals = Wn[rows, top_i]
    P = np.exp((vals - vals.max(axis=1, keepdims=True)) / temp)
    P /= (P.sum(axis=1, keepdims=True) + 1e-12)
    return sparse.csr_matrix(
        (P.ravel().astype(np.float32), (np.repeat(np.arange(n), k_nb), top_i.ravel())),
        shape=(n, n),
    )


def _crowd_col_shift(S: np.ndarray, W: np.ndarray, alpha: float = 4.0, k_top: int = 10, w_thr: float = 0.15, n_rounds: int = 4):
    """Pure column-invariant shift pushing down captions that redundantly crowd image top-K lists.

    Leaves T2I R@1, R@5, R@10 mathematically invariant.
    """
    n_img, n_cap = S.shape
    Sc = S.copy()
    c = np.zeros(n_cap, dtype=np.float32)
    Wn = np.maximum(W, 0.0).copy()
    np.fill_diagonal(Wn, 0.0)
    for _ in range(n_rounds):
        top_idx = np.argpartition(-Sc, k_top, axis=1)[:, :k_top]
        rows = np.arange(n_img)[:, None]
        ord_ = np.argsort(-Sc[rows, top_idx], axis=1)
        top_s = top_idx[rows, ord_]
        red_cnt = np.zeros(n_cap, dtype=np.float32)
        app_cnt = np.zeros(n_cap, dtype=np.float32)
        for i in range(n_img):
            seq = top_s[i]
            for pos in range(k_top):
                j = seq[pos]
                app_cnt[j] += 1.0
                if pos > 0:
                    mx_w = float(Wn[j, seq[:pos]].max())
                    if mx_w > w_thr:
                        red_cnt[j] += mx_w
        c -= alpha * (red_cnt / (app_cnt + 0.5))
        Sc = S + c[None, :]
    return c


def _mmr_safe_demote(S: np.ndarray, W: np.ndarray, lam_div: float = 20.0, k_sel: int = 10, top_scan: int = 100):
    """Row-wise MMR diversification that demotes redundant entries ONLY down to their T2I-safe column floor.

    Strictly preserves every column's top-1, top-5, and top-10 set membership (zero T2I loss).
    """
    n_img, n_cap = S.shape
    Sc = S.copy()
    Wn = np.maximum(W, 0.0).copy()
    np.fill_diagonal(Wn, 0.0)
    ord_col = np.argsort(-S, axis=0, kind="stable")
    s_2 = S[ord_col[1], np.arange(n_cap)]
    s_6 = S[ord_col[5], np.arange(n_cap)]
    s_11 = S[ord_col[10], np.arange(n_cap)]
    col_r = {}
    for j in range(n_cap):
        for r in range(11):
            col_r[(int(ord_col[r, j]), j)] = r
    for i in range(n_img):
        cands = np.argsort(-S[i], kind="stable")[:top_scan].astype(np.int32)
        rel = S[i, cands].astype(np.float32)
        chosen = []
        used = np.zeros(len(cands), dtype=bool)
        for _ in range(k_sel):
            if not chosen:
                bi = 0
            else:
                ms = rel - lam_div * Wn[np.ix_(cands, chosen)].max(axis=1)
                ms[used] = -1e18
                bi = int(np.argmax(ms))
            used[bi] = True
            chosen.append(int(cands[bi]))
        cut = float(S[i, chosen].min())
        cset = set(chosen)
        for j in cands:
            j = int(j)
            if j in cset or S[i, j] <= cut:
                continue
            r = col_r.get((i, j), 99)
            if r == 99:
                Sc[i, j] = cut - 1e-3
            elif r == 0:
                Sc[i, j] = max(cut - 1e-3, float(s_2[j]) + 1e-4)
            elif r < 5:
                Sc[i, j] = max(cut - 1e-3, float(s_6[j]) + 1e-4)
            else:
                Sc[i, j] = max(cut - 1e-3, float(s_11[j]) + 1e-4)
    return Sc


def run_retrieval_and_ranking(
    kernel_loader_fn,
    kernel_names: list,
    tr_caps: list,
    tr_own: np.ndarray,
    te_caps: list,
    n_tr_img: int,
    n_te_img: int,
    seed: int = 42,
    verbose: bool = True,
):
    """Full retrieval + caption-graph Rocchio/smoothing + T2I-safe diversification pipeline.

    kernel_loader_fn(name) must return (K_tr (n_tr, n_tr), K_te (n_te, n_tr)) float32 arrays.
    Returns (final_scores, diagnostics_dict).
    """
    t0 = time.time()
    n_te_cap = len(te_caps)
    grouped = [[] for _ in range(n_tr_img)]
    for c, o in zip(tr_caps, tr_own):
        grouped[int(o)].append(c)
    docs_tr = [" ".join(g) for g in grouped]

    # ===== 1. MULTI-VIEW TEXT REPRESENTATIONS =====
    ss = SnowballStemmer("english")
    stem_cache = {}
    def tok_w(s): return WORD_RE.findall(s.lower())
    def tok_s(s): return [stem_cache.setdefault(t, ss.stem(t)) for t in WORD_RE.findall(s.lower())]

    tr_docs_tok = [tok_s(d) for d in docs_tr]
    tr_caps_tok = [tok_s(c) for c in tr_caps]
    te_caps_tok = [tok_s(c) for c in te_caps]

    df_doc = Counter()
    for toks in tr_docs_tok:
        for t in set(toks):
            df_doc[t] += 1
    df_cap_tr = Counter()
    for toks in tr_caps_tok:
        for t in set(toks):
            df_cap_tr[t] += 1
    df_cap_all = Counter(df_cap_tr)
    for toks in te_caps_tok:
        for t in set(toks):
            df_cap_all[t] += 1

    stop_doc = {w for w, c in df_doc.items() if c > 0.35 * n_tr_img}
    stop_c12 = {w for w, c in df_cap_tr.items() if c > 0.12 * len(tr_caps)}
    N_tot_cap = len(tr_caps) + n_te_cap
    stop_cc = {w for w, c in df_cap_all.items() if c > 0.15 * N_tot_cap}

    def make_co(toks, stp):
        return " ".join(t for t in toks if t not in stp and len(t) > 2)

    def make_skip(toks, stp, max_sk=2):
        cw = [t for t in toks if t not in stp and len(t) > 2 and df_doc.get(t, 0) >= 2]
        out = list(cw)
        for sk in range(1, max_sk + 1):
            for i in range(len(cw) - sk):
                a, b = cw[i], cw[i + sk]
                out.append(f"{a}_{sk}_{b}" if a <= b else f"{b}_{sk}_{a}")
        return " ".join(out)

    docs_w = [" ".join(tok_w(d)) for d in docs_tr]
    caps_w = [" ".join(tok_w(c)) for c in tr_caps]
    te_w = [" ".join(tok_w(c)) for c in te_caps]
    docs_s = [" ".join(t) for t in tr_docs_tok]
    caps_s = [" ".join(t) for t in tr_caps_tok]
    te_s = [" ".join(t) for t in te_caps_tok]
    docs_co = [make_co(t, stop_c12) for t in tr_docs_tok]
    caps_co = [make_co(t, stop_c12) for t in tr_caps_tok]
    te_co = [make_co(t, stop_c12) for t in te_caps_tok]
    docs_sk = [make_skip(t, stop_doc, 2) for t in tr_docs_tok]
    caps_sk = [make_skip(t, stop_doc, 2) for t in tr_caps_tok]
    te_sk = [make_skip(t, stop_doc, 2) for t in te_caps_tok]

    _, Tw12_d, Tw12_c, Tw12_e = _build_tfidf(docs_w, caps_w, te_w, 1.35, ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Ts12_d, Ts12_c, Ts12_e = _build_tfidf(docs_s, caps_s, te_s, 1.45, ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Ts13_d, Ts13_c, Ts13_e = _build_tfidf(docs_s, caps_s, te_s, 1.3, ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Tco1_d, Tco1_c, Tco1_e = _build_tfidf(docs_co, caps_co, te_co, 1.3, ngram_range=(1, 1), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Tco15_d, Tco15_c, Tco15_e = _build_tfidf(docs_co, caps_co, te_co, 1.55, ngram_range=(1, 1), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Tco12_d, Tco12_c, Tco12_e = _build_tfidf(docs_co, caps_co, te_co, 1.55, ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    _, Tc35_d, Tc35_c, Tc35_e = _build_tfidf(docs_w, caps_w, te_w, 1.3, analyzer="char_wb", ngram_range=(3, 5), min_df=4, sublinear_tf=True, max_features=45000)
    _, Tcr46_d, Tcr46_c, Tcr46_e = _build_tfidf(docs_w, caps_w, te_w, 1.3, analyzer="char", ngram_range=(4, 6), min_df=5, sublinear_tf=True, max_features=40000)
    _, Tsk_d, Tsk_c, Tsk_e = _build_tfidf(docs_sk, caps_sk, te_sk, 1.3, min_df=2, sublinear_tf=True, token_pattern=r"\S+")

    vb = CountVectorizer(min_df=4, binary=True, token_pattern=r"[a-z]+")
    Yb_tr = vb.fit_transform(docs_s).toarray().astype(np.float32)
    Yb_te = vb.transform(te_s).toarray().astype(np.float32)

    # Shifted-PPMI + SVD word embeddings (train + unlabeled test co-occurrence + train same-image pairs!)
    vocab_p = [w for w, c in df_cap_all.items() if c >= 4 and w not in stop_cc]
    w2i = {w: i for i, w in enumerate(vocab_p)}
    Vp = len(vocab_p)
    co = defaultdict(float)
    for toks in tr_caps_tok + te_caps_tok:
        ids = [w2i[t] for t in toks if t in w2i]
        for i, wi in enumerate(ids):
            for j in range(max(0, i - 5), min(len(ids), i + 6)):
                if i != j:
                    co[(wi, ids[j])] += 1.0
    for toks in tr_docs_tok:
        ids = list(set(w2i[t] for t in toks if t in w2i))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                co[(ids[i], ids[j])] += 0.4
                co[(ids[j], ids[i])] += 0.4
    ri = np.fromiter((k[0] for k in co), dtype=np.int32)
    ci = np.fromiter((k[1] for k in co), dtype=np.int32)
    vi = np.fromiter(co.values(), dtype=np.float32)
    M_co = sparse.csr_matrix((vi, (ri, ci)), shape=(Vp, Vp))
    tot = float(M_co.sum())
    rs = np.asarray(M_co.sum(axis=1)).ravel() + 1e-8
    cs = np.asarray(M_co.sum(axis=0)).ravel() + 1e-8
    coo = M_co.tocoo()
    pmi = np.log(coo.data * tot / (rs[coo.row] * cs[coo.col]) + 1e-12) - np.log(1.5)
    pos = pmi > 0
    M_ppmi = sparse.csr_matrix((pmi[pos].astype(np.float32), (coo.row[pos], coo.col[pos])), shape=(Vp, Vp))
    W_emb = TruncatedSVD(n_components=256, random_state=seed).fit_transform(M_ppmi).astype(np.float32)
    W_emb /= (np.linalg.norm(W_emb, axis=1, keepdims=True) + 1e-8)
    idf_p = np.array([np.log((N_tot_cap + 1.0) / (df_cap_all[w] + 1.0)) + 1.0 for w in vocab_p], dtype=np.float32)

    def pool_ppmi(tok_lists):
        out = np.zeros((len(tok_lists), 256), dtype=np.float32)
        for idx, toks in enumerate(tok_lists):
            cnt = {}
            for t in toks:
                wi = w2i.get(t)
                if wi is not None:
                    cnt[wi] = cnt.get(wi, 0) + 1
            if not cnt:
                continue
            ids = np.array(list(cnt.keys()), dtype=np.int32)
            ws = np.array([(1.0 + np.log(c)) * idf_p[i] for i, c in cnt.items()], dtype=np.float32)
            v = ws @ W_emb[ids]
            out[idx] = v / (np.linalg.norm(v) + 1e-8)
        return out

    Ep_d = pool_ppmi(tr_docs_tok)
    Ep_c = pool_ppmi(tr_caps_tok)
    Ep_e = pool_ppmi(te_caps_tok)

    if verbose:
        print(f"[models] Text + PPMI-SVD({Vp}) ready ({time.time()-t0:.1f}s)", flush=True)

    # ===== 2. STREAMING CKA-WEIGHTED MULTI-KERNEL FUSION =====
    Kt_tgt = (
        (Ts12_d @ Ts12_d.T).toarray()
        + (Tco12_d @ Tco12_d.T).toarray()
        + (Tc35_d @ Tc35_d.T).toarray()
        + (Tsk_d @ Tsk_d.T).toarray()
    ).astype(np.float32)
    rm_t = Kt_tgt.mean(axis=1, keepdims=True)
    Kt_tgt = Kt_tgt - rm_t - rm_t.T + float(Kt_tgt.mean())
    Kt_tgt /= (float(np.linalg.norm(Kt_tgt)) + 1e-8)

    a_vec = np.zeros(len(kernel_names), dtype=np.float64)
    for i, nm in enumerate(kernel_names):
        A, B = kernel_loader_fn(nm)
        _, _, At, _ = _make_lin_nl(A, B)
        a_vec[i] = float(np.sum(At * Kt_tgt)) / (float(np.linalg.norm(At)) + 1e-8)
        del A, B, At
    del Kt_tgt
    gc.collect()

    w_pow = np.maximum(a_vec, 0.0) ** 2.0
    w_pow /= (w_pow.sum() + 1e-12)
    if verbose:
        top_w = {kernel_names[i]: round(float(w_pow[i]), 3) for i in np.argsort(-w_pow)[:8]}
        print(f"[models] Top CKA^2 kernel weights: {top_w}", flush=True)

    K_lin_tr = np.zeros((n_tr_img, n_tr_img), dtype=np.float32)
    K_lin_te = np.zeros((n_te_img, n_tr_img), dtype=np.float32)
    K_b_tr = np.zeros((n_tr_img, n_tr_img), dtype=np.float32)
    K_b_te = np.zeros((n_te_img, n_tr_img), dtype=np.float32)
    for w, nm in zip(w_pow, kernel_names):
        A, B = kernel_loader_fn(nm)
        Ac, Bc, At, Bt = _make_lin_nl(A, B)
        K_lin_tr += float(w) * Ac
        K_lin_te += float(w) * Bc
        K_b_tr += float(w) * At
        K_b_te += float(w) * Bt
        del A, B, Ac, Bc, At, Bt
    gc.collect()

    Kl_tr, Kl_te = _center_norm(K_lin_tr, K_lin_te)
    Kf_tr, Kf_te = _center_norm(K_b_tr, K_b_te)
    del K_lin_tr, K_lin_te, K_b_tr, K_b_te

    da = np.diag(Kf_tr)
    d2a = np.maximum(da[:, None] + da[None, :] - 2.0 * Kf_tr, 0.0)
    d2b = np.maximum(1.0 + da[None, :] - 2.0 * Kf_te, 0.0)
    m2 = float(np.median(d2a[::4, ::4][d2a[::4, ::4] > 0])) + 1e-8
    d1a = np.sqrt(d2a)
    d1b = np.sqrt(d2b)
    m1 = float(np.median(d1a[::4, ::4][d1a[::4, ::4] > 0])) + 1e-8
    Kr_tr, Kr_te = _center_norm(np.exp(-d2a / m2).astype(np.float32), np.exp(-d2b / m2).astype(np.float32))
    Kp_tr, Kp_te = _center_norm(np.exp(-d1a / m1).astype(np.float32), np.exp(-d1b / m1).astype(np.float32))
    Kpo_tr, Kpo_te = _center_norm(((1.0 + 0.5 * Kl_tr) ** 2).astype(np.float32), ((1.0 + 0.5 * Kl_te) ** 2).astype(np.float32))
    K_mix_tr = (0.30 * Kf_tr + 0.25 * Kr_tr + 0.25 * Kp_tr + 0.20 * Kpo_tr).astype(np.float64)
    K_mix_te = (0.30 * Kf_te + 0.25 * Kr_te + 0.25 * Kp_te + 0.20 * Kpo_te).astype(np.float64)
    del d2a, d2b, d1a, d1b, Kr_tr, Kr_te, Kp_tr, Kp_te, Kpo_tr, Kpo_te, Kf_tr, Kf_te
    gc.collect()

    # ===== 3. MODEL 1: MULTI-KERNEL FULL-VOCAB IMAGE->TEXT KRR (9 text views x 4 kernel solvers!) =====
    if verbose:
        print(f"[models] Fitting KRR solvers ({time.time()-t0:.1f}s)...", flush=True)
    I_tr32 = np.eye(n_tr_img, dtype=np.float32)
    Km32 = K_mix_tr.astype(np.float32)
    Kmt32 = K_mix_te.astype(np.float32)
    W_mix1 = linalg.solve(Km32 + 0.14 * I_tr32, Kmt32.T, assume_a="pos").T
    W_mix2 = linalg.solve(Km32 + 0.42 * I_tr32, Kmt32.T, assume_a="pos").T
    W_lin1 = linalg.solve(Kl_tr + 0.14 * I_tr32, Kl_te.T, assume_a="pos").T
    W_lin2 = linalg.solve(Kl_tr + 0.42 * I_tr32, Kl_te.T, assume_a="pos").T
    del Km32, Kmt32

    tviews_krr = [
        (0.11, Tw12_d, Tw12_e),
        (0.13, Ts12_d, Ts12_e),
        (0.08, Ts13_d, Ts13_e),
        (0.10, Tco1_d, Tco1_e),
        (0.13, Tco15_d, Tco15_e),
        (0.12, Tco12_d, Tco12_e),
        (0.09, Tc35_d, Tc35_e),
        (0.10, Tcr46_d, Tcr46_e),
        (0.10, Tsk_d, Tsk_e),
        (0.04, Ep_d, Ep_e),
    ]
    S_krr_list = []
    for W in (W_mix1, W_mix2, W_lin1, W_lin2):
        sp = np.zeros((n_te_img, n_te_cap), dtype=np.float32)
        for wt, Td, Te in tviews_krr:
            sp += wt * zscore_sym(_fscore(W, Td, Te))
        S_krr_list.append(zscore_sym(sp))
    S_krr_super = zscore_sym(sum(S_krr_list) / len(S_krr_list))

    # Stacked concatenated KRR
    T_cat_d = _row_l2(sparse.hstack([
        Tw12_d * 0.75, Ts12_d * 0.95, Tco15_d * 1.15, Tco12_d * 1.05,
        Tc35_d * 0.75, Tcr46_d * 0.80, Tsk_d * 0.95, sparse.csr_matrix(Ep_d * 0.65),
    ]).tocsr())
    T_cat_c = _row_l2(sparse.hstack([
        Tw12_c * 0.75, Ts12_c * 0.95, Tco15_c * 1.15, Tco12_c * 1.05,
        Tc35_c * 0.75, Tcr46_c * 0.80, Tsk_c * 0.95, sparse.csr_matrix(Ep_c * 0.65),
    ]).tocsr())
    T_cat_e = _row_l2(sparse.hstack([
        Tw12_e * 0.75, Ts12_e * 0.95, Tco15_e * 1.15, Tco12_e * 1.05,
        Tc35_e * 0.75, Tcr46_e * 0.80, Tsk_e * 0.95, sparse.csr_matrix(Ep_e * 0.65),
    ]).tocsr())
    S_krr_cat = zscore_sym(
        0.35 * zscore_sym(_fscore(W_mix1, T_cat_d, T_cat_e))
        + 0.25 * zscore_sym(_fscore(W_mix2, T_cat_d, T_cat_e))
        + 0.25 * zscore_sym(_fscore(W_lin1, T_cat_d, T_cat_e))
        + 0.15 * zscore_sym(_fscore(W_lin2, T_cat_d, T_cat_e))
    )

    # ===== 4. MODEL 2: VISUALNESS-WEIGHTED BERNOULLI LOG-ODDS (exact Hat-Matrix LOOCV!) =====
    if verbose:
        print(f"[models] Fitting Visualness-Weighted NB ({time.time()-t0:.1f}s)...", flush=True)
    Kinv = linalg.inv((K_mix_tr.astype(np.float32) + 0.25 * I_tr32)).astype(np.float32)
    H_tr = (K_mix_tr.astype(np.float32) @ Kinv)
    h_diag = np.diag(H_tr)
    Yh_tr = (H_tr @ Yb_tr).astype(np.float32)
    Y_loo = (Yb_tr - (Yb_tr - Yh_tr) / np.maximum(1.0 - h_diag, 1e-3)[:, None]).astype(np.float32)
    p_base = Yb_tr.mean(axis=0)
    ym = Yb_tr - p_base
    lm = Y_loo - Y_loo.mean(axis=0)
    r_loo = np.clip((ym * lm).sum(axis=0) / (np.sqrt((ym * ym).sum(axis=0) * (lm * lm).sum(axis=0)) + 1e-8), 0.0, 0.99)
    W_nb = K_mix_te.astype(np.float32) @ Kinv
    del H_tr, Kinv, Yh_tr, Y_loo
    gc.collect()
    Yh_te = (W_nb @ Yb_tr).astype(np.float32)
    p0 = np.clip(p_base, 0.002, 0.998)[None, :]
    rel = np.clip(r_loo, 0.0, 1.0)[None, :]
    p_cal = np.clip(rel * np.clip(Yh_te, 0.002, 0.998) + (1.0 - rel) * p0, 0.002, 0.998)
    llr_pos = np.log(p_cal / p0)
    llr_neg = np.log((1.0 - p_cal) / (1.0 - p0))
    w_vis = (r_loo ** 1.0).astype(np.float32)
    S_nb = zscore_sym((((llr_pos - llr_neg) * w_vis[None, :]) @ Yb_te.T + (llr_neg * w_vis[None, :]).sum(axis=1, keepdims=True)).astype(np.float32))
    del Yh_te, p_cal, llr_pos, llr_neg, Yb_tr, Yb_te
    gc.collect()

    # ===== 5. MODEL 3: MULTI-KERNEL REGULARIZED KCCA (single eigendecomp per kernel!) =====
    if verbose:
        print(f"[models] Fitting KCCA (mix + lin) ({time.time()-t0:.1f}s)...", flush=True)
    Kt_d_lin = (T_cat_d @ T_cat_d.T).toarray().astype(np.float32)
    Kt_e_lin = (T_cat_e @ T_cat_d.T).toarray().astype(np.float32)
    Ut, st, Vt_t = randomized_svd(Kt_d_lin, n_components=1024, n_iter=2, random_state=seed)
    pm_t = np.sum(Ut * Vt_t.T, axis=0) > 0
    Ut = Ut[:, pm_t].astype(np.float64)
    st_p = np.maximum(st[pm_t].astype(np.float64), 1e-8)
    Zy_tr = Ut * np.sqrt(st_p)
    Zy_te = (Kt_e_lin.astype(np.float64) @ Ut) / np.sqrt(st_p)
    del Ut, Vt_t

    def get_kpca(Ktr, Kte, n_eigs=1280):
        # Symmetric PSD top-k eigenpairs via randomized subspace iteration
        U, s, Vt = randomized_svd(Ktr.astype(np.float32), n_components=n_eigs, n_iter=2, random_state=seed)
        # Keep strictly positive eigenpairs (where u_i . v_i > 0)
        pos_mask = np.sum(U * Vt.T, axis=0) > 0
        U = U[:, pos_mask].astype(np.float64)
        evp = np.maximum(s[pos_mask].astype(np.float64), 1e-8)
        return U * np.sqrt(evp), (Kte @ U) / np.sqrt(evp)

    Zx_m_tr, Zx_m_te = get_kpca(K_mix_tr, K_mix_te, 1280)
    Zx_l_tr, Zx_l_te = get_kpca(Kl_tr, Kl_te.astype(np.float64), 1280)
    del Kl_tr, Kl_te
    gc.collect()

    S_kcca_list = []
    for Zx_tr, Zx_te, cfg in [
        (Zx_m_tr, Zx_m_te, (0.3, 0.3, 640, 2.0)),
        (Zx_m_tr, Zx_m_te, (0.8, 0.4, 640, 2.0)),
        (Zx_l_tr, Zx_l_te, (0.3, 0.3, 640, 2.0)),
        (Zx_l_tr, Zx_l_te, (0.8, 0.4, 640, 2.0)),
    ]:
        S_kcca_list.append(zscore_sym(_kcca_score(Zx_tr, Zy_tr, Zx_te, Zy_te, *cfg)))
    S_kcca = zscore_sym(sum(S_kcca_list) / len(S_kcca_list))
    if verbose: print(f'[models] KCCA done ({time.time()-t0:.1f}s)', flush=True)

    # ===== 6. MODEL 4: TEXT -> IMAGE RIDGE (30k/35k single caps + 6k/7k pooled docs!) =====
    if verbose:
        print(f"[models] Fitting Text->Image Ridge ({time.time()-t0:.1f}s)...", flush=True)
    Y_img_tr = Zx_m_tr[:, :768]
    Y_img_te = Zx_m_te[:, :768]
    Y_img_te_n = Y_img_te / (np.linalg.norm(Y_img_te, axis=1, keepdims=True) + 1e-8)

    svd_sc = TruncatedSVD(n_components=768, n_iter=2, random_state=seed)
    X_sc_tr = svd_sc.fit_transform(T_cat_c.astype(np.float32)).astype(np.float64)
    X_sc_te = svd_sc.transform(T_cat_e.astype(np.float32)).astype(np.float64)
    Bt = linalg.solve(X_sc_tr.T @ X_sc_tr + 12.0 * np.eye(X_sc_tr.shape[1]), X_sc_tr.T @ Y_img_tr[tr_own], assume_a="pos")
    Yp_30k = X_sc_te @ Bt
    Yp_30k_n = Yp_30k / (np.linalg.norm(Yp_30k, axis=1, keepdims=True) + 1e-8)
    S_t2i_30k = zscore_sym((Y_img_te_n @ Yp_30k_n.T).astype(np.float32))

    # Pooled 6k/7k Text->Image KRR
    # Reuse Kt_d_lin, Kt_e_lin computed above
    dn = np.diag(Kt_d_lin)[:, None]
    en = np.asarray(T_cat_e.multiply(T_cat_e).sum(axis=1)).ravel()[:, None]
    d2_td = np.maximum(dn + dn.T - 2.0 * Kt_d_lin, 0.0)
    d2_te = np.maximum(en + dn.T - 2.0 * Kt_e_lin, 0.0)
    mt = float(np.median(d2_td[::4, ::4][d2_td[::4, ::4] > 0])) + 1e-8
    md = float(np.mean(np.diag(Kt_d_lin))) + 1e-8
    Kt_tr = (0.5 * Kt_d_lin / md + 0.5 * np.exp(-d2_td / mt)).astype(np.float64)
    Kt_te = (0.5 * Kt_e_lin / md + 0.5 * np.exp(-d2_te / mt)).astype(np.float64)
    At = linalg.solve(Kt_tr.astype(np.float32) + 0.8 * I_tr32, Y_img_tr.astype(np.float32), assume_a="pos").astype(np.float64)
    Yp_6k = Kt_te @ At
    Yp_6k_n = Yp_6k / (np.linalg.norm(Yp_6k, axis=1, keepdims=True) + 1e-8)
    S_t2i_6k = zscore_sym((Y_img_te_n @ Yp_6k_n.T).astype(np.float32))
    if verbose: print(f'[models] T2I done ({time.time()-t0:.1f}s)', flush=True)
    del Kt_d_lin, Kt_e_lin, Kt_tr, Kt_te, d2_td, d2_te, Zx_m_tr, Zx_m_te, Zx_l_tr, Zx_l_te
    gc.collect()

    # ===== 7. MODEL 5: NON-PARAMETRIC IM2TEXT KERNEL-KNN =====
    Td_knn = _row_l2(sparse.hstack([Ts12_d * 0.9, Tco15_d * 1.1, Tw12_d * 0.6, Tsk_d * 0.8]).tocsr())
    Te_knn = _row_l2(sparse.hstack([Ts12_e * 0.9, Tco15_e * 1.1, Tw12_e * 0.6, Tsk_e * 0.8]).tocsr())
    C_doc = (Te_knn @ Td_knn.T).toarray().astype(np.float32)
    K_nn = K_mix_te.astype(np.float32)
    k_nn = 80
    top_idx = np.argpartition(K_nn, n_tr_img - k_nn, axis=1)[:, -k_nn:]
    rows = np.arange(n_te_img)[:, None]
    vals = K_nn[rows, top_idx]
    vals = np.exp((vals - vals.max(axis=1, keepdims=True)) / 0.05)
    vals /= (vals.sum(axis=1, keepdims=True) + 1e-8)
    W_nn = np.zeros_like(K_nn)
    W_nn[rows, top_idx] = vals
    S_knn = zscore_sym((W_nn @ np.power(np.maximum(C_doc, 0.0), 1.5).T).astype(np.float32))
    del C_doc, W_nn, K_nn, K_mix_tr, K_mix_te
    gc.collect()

    # ===== 8. BASE ENSEMBLE =====
    S_base = (
        0.34 * S_krr_super
        + 0.14 * S_krr_cat
        + 0.22 * S_kcca
        + 0.08 * S_nb
        + 0.08 * S_t2i_30k
        + 0.08 * S_t2i_6k
        + 0.06 * S_knn
    ).astype(np.float32)
    S0 = apply_csls(S_base, k=10)

    # ===== 9. SUPERCHARGED CAPTION-CAPTION SAME-IMAGE GRAPH (Sibling Ridge + T2I + Dual + Lexical + PPMI) =====
    if verbose:
        print(f"[models] Building caption-caption graph (Sibling Ridge + T2I + Dual) ({time.time()-t0:.1f}s)...", flush=True)
    # Use unsupervised train+test TF-IDF views for clean sibling metric learning
    def build_cc_tv(tr_l, te_l, idf_pow=1.0, **kw):
        v = TfidfVectorizer(**kw)
        v.fit(tr_l + te_l)
        A, B = v.transform(tr_l), v.transform(te_l)
        if idf_pow != 1.0:
            D = sparse.diags(np.power(v.idf_, idf_pow - 1.0).astype(np.float32))
            A, B = _row_l2(A @ D), _row_l2(B @ D)
        return A.astype(np.float32), B.astype(np.float32)

    cc_co_tr = [make_co(t, stop_cc) for t in tr_caps_tok]
    cc_co_te = [make_co(t, stop_cc) for t in te_caps_tok]
    cc_sk_tr = [make_skip(t, stop_cc, 1) for t in tr_caps_tok]
    cc_sk_te = [make_skip(t, stop_cc, 1) for t in te_caps_tok]

    C_co1_tr, C_co1_te = build_cc_tv(cc_co_tr, cc_co_te, 1.0, min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    C_co16_tr, C_co16_te = build_cc_tv(cc_co_tr, cc_co_te, 1.6, min_df=2, sublinear_tf=True, token_pattern=r"[a-z]+")
    C_sk_tr, C_sk_te = build_cc_tv(cc_sk_tr, cc_sk_te, 1.2, min_df=2, sublinear_tf=True, token_pattern=r"\S+")
    C_ch_tr, C_ch_te = build_cc_tv(caps_w, te_w, 1.0, analyzer="char_wb", ngram_range=(3, 5), min_df=4, sublinear_tf=True, max_features=45000)

    X_cc_tr = sparse.hstack([C_co1_tr * 1.0, C_co16_tr * 0.7, C_sk_tr * 0.8, C_ch_tr * 0.7]).tocsr()
    X_cc_te = sparse.hstack([C_co1_te * 1.0, C_co16_te * 0.7, C_sk_te * 0.8, C_ch_te * 0.7]).tocsr()
    svd_sib = TruncatedSVD(n_components=512, n_iter=2, random_state=seed)
    Z_sib_tr = svd_sib.fit_transform(X_cc_tr.astype(np.float32)).astype(np.float64)
    Z_sib_te = svd_sib.transform(X_cc_te.astype(np.float32)).astype(np.float64)
    grp_sum = np.zeros((n_tr_img, Z_sib_tr.shape[1]), dtype=np.float64)
    np.add.at(grp_sum, tr_own, Z_sib_tr)
    Y_sib = (grp_sum[tr_own] - Z_sib_tr) / 4.0
    B_sib = linalg.solve(Z_sib_tr.T @ Z_sib_tr + 5.0 * np.eye(Z_sib_tr.shape[1]), Z_sib_tr.T @ Y_sib, assume_a="pos")
    P_sib = (Z_sib_te @ B_sib).astype(np.float32)
    P_sib_n = P_sib / (np.linalg.norm(P_sib, axis=1, keepdims=True) + 1e-8)
    Z_sib_n = Z_sib_te.astype(np.float32) / (np.linalg.norm(Z_sib_te, axis=1, keepdims=True) + 1e-8)
    S_sib_pp = (P_sib_n @ P_sib_n.T).astype(np.float32)
    S_sib_pc = (P_sib_n @ Z_sib_n.T).astype(np.float32)
    S_sib_bi = 0.5 * (S_sib_pc + S_sib_pc.T)

    # Combine lexical + PPMI + sibling + T2I visual + Dual image profile!
    S_co1 = (C_co1_te @ C_co1_te.T).toarray().astype(np.float32)
    S_co16 = (C_co16_te @ C_co16_te.T).toarray().astype(np.float32)
    S_sk = (C_sk_te @ C_sk_te.T).toarray().astype(np.float32)
    S_ch = (C_ch_te @ C_ch_te.T).toarray().astype(np.float32)
    S_ppmi = (Ep_e @ Ep_e.T).astype(np.float32)
    S_t2i_cc = (Yp_30k_n @ Yp_30k_n.T).astype(np.float32)
    Sr = S0 - S0.mean(axis=0, keepdims=True)
    Sr /= (np.linalg.norm(Sr, axis=0, keepdims=True) + 1e-8)
    S_dual = (Sr.T @ Sr).astype(np.float32)

    S_cc_raw = (
        0.22 * S_sib_pp + 0.14 * S_sib_bi + 0.14 * S_t2i_cc
        + 0.10 * S_dual + 0.10 * S_co1 + 0.08 * S_co16
        + 0.08 * S_ppmi + 0.07 * S_ch + 0.07 * S_sk
    ).astype(np.float32)
    W_cc = apply_csls(S_cc_raw, k=5, alpha=0.95)
    np.fill_diagonal(W_cc, 0.0)

    # ===== 10. ROCCHIO CAPTION-VECTOR EXPANSION + SOFT GRAPH SMOOTHING =====
    A_cc = _build_A_matrix(W_cc, k_nb=8, temp=0.07)
    T_exp = _row_l2((0.70 * T_cat_e + 0.30 * (A_cc @ T_cat_e)).tocsr())
    S_roc = zscore_sym(
        0.35 * zscore_sym(_fscore(W_mix1, T_cat_d, T_exp))
        + 0.25 * zscore_sym(_fscore(W_mix2, T_cat_d, T_exp))
        + 0.25 * zscore_sym(_fscore(W_lin1, T_cat_d, T_exp))
        + 0.15 * zscore_sym(_fscore(W_lin2, T_cat_d, T_exp))
    )
    # Also score graph-smoothed S0!
    S_sm_lin = (0.72 * S0 + 0.28 * (S0 @ A_cc.T)).astype(np.float32)
    S_combined = 0.72 * zscore_sym(S_sm_lin) + 0.28 * zscore_sym(S_roc)
    S_pre_div = apply_csls(S_combined, k=10)

    # ===== 11. T2I-SAFE BAYES SET-HIT DIVERSIFICATION (Column crowding + MMR safe demotion) =====
    c_sh = _crowd_col_shift(S_pre_div, W_cc, alpha=3.5, k_top=10, w_thr=0.15, n_rounds=4)
    S_crowd = S_pre_div + c_sh[None, :]
    S_final = _mmr_safe_demote(S_crowd, W_cc, lam_div=18.0, k_sel=10, top_scan=100)

    if verbose:
        print(f"[models] Complete pipeline finished in {time.time()-t0:.1f}s", flush=True)

    diag = {
        "S_krr_super": apply_csls(S_krr_super, 10),
        "S_krr_cat": apply_csls(S_krr_cat, 10),
        "S_kcca": apply_csls(S_kcca, 10),
        "S_nb": apply_csls(S_nb, 10),
        "S_t2i_30k": apply_csls(S_t2i_30k, 10),
        "S_t2i_6k": apply_csls(S_t2i_6k, 10),
        "S_knn": apply_csls(S_knn, 10),
        "S0": S0,
        "S_roc": apply_csls(S_roc, 10),
        "S_pre_div": S_pre_div,
        "S_crowd": S_crowd,
        "S_final": S_final,
        "W_cc": W_cc,
    }
    return S_final.astype(np.float32), diag
