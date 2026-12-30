import re
import time
from collections import Counter
import numpy as np
import scipy.sparse as sp
import scipy.linalg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from nltk.stem import SnowballStemmer, PorterStemmer

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SNOW = SnowballStemmer("english")


def tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())


def stem_tokens(toks):
    return [_SNOW.stem(t) for t in toks]


def build_vocab_and_bow(train_caps, test_caps, min_df: int = 2):
    tr_toks = [tokenize(c) for c in train_caps]
    te_toks = [tokenize(c) for c in test_caps]

    df = Counter()
    for ts in tr_toks:
        df.update(set(ts))
    vocab = {w: i for i, w in enumerate(sorted(w for w, c in df.items() if c >= min_df))}
    V = len(vocab)

    def to_csr(tok_lists, binary=False):
        rows, cols, vals = [], [], []
        for r, ts in enumerate(tok_lists):
            if binary:
                for w in set(ts):
                    wi = vocab.get(w)
                    if wi is not None:
                        rows.append(r); cols.append(wi); vals.append(1.0)
            else:
                cnt = Counter(ts)
                for w, c in cnt.items():
                    wi = vocab.get(w)
                    if wi is not None:
                        rows.append(r); cols.append(wi); vals.append(float(c))
        return sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(tok_lists), V))

    B_tr = to_csr(tr_toks, binary=True)
    B_te = to_csr(te_toks, binary=True)
    C_tr = to_csr(tr_toks, binary=False)
    C_te = to_csr(te_toks, binary=False)
    # IDF vector (smooth)
    n_docs = float(len(train_caps))
    df_arr = np.asarray(B_tr.sum(axis=0)).ravel().astype(np.float32)
    idf = np.log((n_docs + 1.0) / (df_arr + 1.0)) + 1.0
    p_bg = (df_arr + 1.0) / (n_docs + 2.0)
    return vocab, tr_toks, te_toks, B_tr, B_te, C_tr, C_te, idf, p_bg


def build_cooc_ppmi_and_llr(B_tr: sp.csr_matrix, owners_tr: np.ndarray, n_img_tr: int,
                            idf: np.ndarray, svd_dim: int = 256, smooth: float = 1.0):
    """
    Build exact cross-caption word-pair co-occurrence matrix from same-image caption pairs!
    For image i with binary caption vectors b_1..b_5:
      sum_{a != b} b_a b_b^T = (sum_a b_a)(sum_a b_a)^T - sum_a b_a b_a^T
    Exact, vectorized, takes < 0.3s!
    """
    t0 = time.time()
    n_cap, V = B_tr.shape
    owners_tr = np.asarray(owners_tr, dtype=np.int64)
    # Aggregate binary counts per image: A[i, w] = how many of image i's 5 captions contain word w
    agg = sp.csr_matrix(
        (np.ones(n_cap, dtype=np.float32), (owners_tr, np.arange(n_cap))),
        shape=(n_img_tr, n_cap),
    )
    A = (agg @ B_tr).tocsr()  # (n_img_tr, V), entries in {0..5}

    # Cross-caption ordered pair count matrix: C[u, v] = sum_i (A[i, u] * A[i, v] - sum_a b_{ia,u} b_{ia,v})
    # Note: 20 * n_img_tr ordered pairs total!
    C_same = ((A.T @ A) - (B_tr.T @ B_tr)).toarray().astype(np.float64)
    # Expected under independence: marginal count of word u across captions * 4?
    # Actually each caption participates in 4 ordered pairs per image, so marginal sum_v C_same[u, v]
    # Better: use doc frequency p_u = count(u)/n_cap; expected ordered pair count = 20 * n_img_tr * p_u * p_v
    total_pairs = float(n_img_tr * 20)
    # Wait: use empirical word marginal inside B_tr (since every image has 5 captions, sum_i A[i, u] = df[u]!)
    df_u = np.asarray(B_tr.sum(axis=0)).ravel().astype(np.float64)
    p_u = (df_u + smooth) / (n_cap + 2.0 * smooth)
    # Total expected cross-caption co-occurrences for pair (u, v) under random shuffling:
    # For fixed caption a containing u, 4 other captions randomly drawn have prob p_v each -> sum_u_docs * 4 * p_v = 20*n_img*p_u*p_v
    E_diff = total_pairs * np.outer(p_u, p_u)

    # Smoothed PMI / log-likelihood ratio of (u, v) appearing in two distinct same-image captions!
    # Also compute exact conditional P(v in cap2 | u in cap1, same) vs P(v in cap2)
    denom_u = 4.0 * df_u + 10.0  # smoothing prior strength = 10 pseudo-pairs
    p_cond_same = (C_same + 10.0 * p_u[None, :]) / denom_u[:, None]
    p_cond_same = np.clip(p_cond_same, 1e-9, 1.0 - 1e-9)

    # Raw cross-caption PMI (Laplace-smoothed with alpha = 0.5 * E_diff? No, Dirichlet prior toward independence!)
    prior_strength = 5.0
    pmi = np.log((C_same + prior_strength * np.outer(p_u, p_u) * total_pairs / (total_pairs + 1.0) + 1e-9) /
                 (E_diff + prior_strength * np.outer(p_u, p_u) * total_pairs / (total_pairs + 1.0) + 1e-9))
    # Simpler Bayesian smoothed log-ratio: log((C_same + alpha) / (E_diff + alpha))
    alpha_pmi = 2.0
    pmi_exact = np.log((C_same + alpha_pmi) / (E_diff + alpha_pmi)).astype(np.float32)

    # Exact shifted PPMI for SVD word embeddings (captures synonyms & visual co-occurrence!)
    ppmi = np.maximum(0.0, np.log((C_same + 1.0) / (E_diff + 1.0)) - 0.1).astype(np.float32)
    # Also within-caption + cross-caption PPMI? Cross-caption specifically links synonyms ("dog"<->"puppy")!
    # Because "dog" and "puppy" rarely appear in the same caption, they DO appear across captions of same image!
    # Compute SVD
    U, S, Vt = scipy.linalg.svd(ppmi, full_matrices=False)
    k = min(svd_dim, len(S))
    W_emb = (U[:, :k] * np.sqrt(S[:k])[None, :]).astype(np.float32)
    W_emb = normalize(W_emb, norm="l2")

    # Word-pair log odds ratio for Bernoulli independence model:
    # For same-image pair: P(v|u, same) vs P(v|diff). Also weight by inverse co-occur specificity later.
    # Also compute "cross-caption IDF-weighted overlap similarity matrix" + direct synonym expansion matrix
    # P(v | u, same) with strong self-weight: row-normalized PPMI / conditional excess
    excess = np.maximum(0.0, p_cond_same - p_u[None, :]).astype(np.float32)
    # Also exact smoothed log(P(v|u,same)/P(v))
    log_lift = np.log(np.maximum(p_cond_same, 1e-6) / np.maximum(p_u[None, :], 1e-6)).astype(np.float32)
    print(f"[features_text] cooc/PPMI/SVD(V={V}, k={k}) built in {time.time() - t0:.2f}s", flush=True)
    return {
        "pmi_exact": pmi_exact,
        "log_lift": log_lift,
        "p_cond_same": p_cond_same.astype(np.float32),
        "p_u": p_u.astype(np.float32),
        "ppmi": ppmi,
        "W_emb": W_emb,
        "sv": S[:k].astype(np.float32),
        "excess": excess,
        "C_same": C_same.astype(np.float32),
    }


def train_ibm1_cross_caption(B_tr: sp.csr_matrix, owners_tr: np.ndarray, n_img_tr: int,
                             p_bg: np.ndarray, n_iter: int = 8, null_prob: float = 0.15):
    """
    Exact EM (zero gradients!) for IBM Model 1 between distinct captions of the same image.
    Wait: full V x V matrix for V~4400 is only 4400^2 * 4 bytes = 77 MB!
    To keep EM super fast and clean, we iterate over sparse active pairs observed in same-image pairs!
    """
    t0 = time.time()
    n_cap, V = B_tr.shape
    owners_tr = np.asarray(owners_tr, dtype=np.int64)
    # Build image->list of caption token indices
    img_caps = [[] for _ in range(n_img_tr)]
    indptr = B_tr.indptr
    indices = B_tr.indices
    for j in range(n_cap):
        ws = indices[indptr[j]:indptr[j + 1]]
        img_caps[owners_tr[j]].append(ws)

    # Active co-occurring word pairs (u, v) from A.T @ A - B.T @ B
    agg = sp.csr_matrix(
        (np.ones(n_cap, dtype=np.float32), (owners_tr, np.arange(n_cap))),
        shape=(n_img_tr, n_cap),
    )
    A = (agg @ B_tr).tocsr()
    cooc = ((A.T @ A) - (B_tr.T @ B_tr)).tocsr()
    cooc.eliminate_zeros()
    # Actually dense float32 t[u, v] = P(target v | source u) is super fast to index with Numba!
    from numba import njit

    # Flatten all 60,000*2 = 120,000 ordered pairs? Wait: 6000*20 = 120,000 ordered pairs!
    # Flatten caption tokens into CSR
    cap_ptr = np.zeros(n_cap + 1, dtype=np.int32)
    cap_toks_list = []
    for j in range(n_cap):
        ws = indices[indptr[j]:indptr[j + 1]]
        cap_toks_list.append(ws)
        cap_ptr[j + 1] = cap_ptr[j] + len(ws)
    cap_toks = np.concatenate(cap_toks_list).astype(np.int32)

    # Build ordered pair lists (src, tgt)
    src_list = np.empty(n_img_tr * 20, dtype=np.int32)
    tgt_list = np.empty(n_img_tr * 20, dtype=np.int32)
    img_cap_ids = [[] for _ in range(n_img_tr)]
    for j in range(n_cap):
        img_cap_ids[owners_tr[j]].append(j)
    idx = 0
    for i in range(n_img_tr):
        cs = img_cap_ids[i]
        for a in range(len(cs)):
            for b in range(len(cs)):
                if a != b:
                    src_list[idx] = cs[a]
                    tgt_list[idx] = cs[b]
                    idx += 1
    src_list = src_list[:idx]
    tgt_list = tgt_list[:idx]

    @njit
    def em_step(t_mat, p_bg_arr, cap_ptr, cap_toks, src_list, tgt_list, V, null_prob, smooth):
        counts = np.zeros((V, V), dtype=np.float32)
        totals = np.zeros(V, dtype=np.float32)
        n_pairs = len(src_list)
        inv_null = 1.0 - null_prob
        for p in range(n_pairs):
            s = src_list[p]
            t = tgt_list[p]
            s0, s1 = cap_ptr[s], cap_ptr[s + 1]
            t0_, t1_ = cap_ptr[t], cap_ptr[t + 1]
            ls = s1 - s0
            if ls <= 0:
                continue
            inv_ls = inv_null / ls
            for ti in range(t0_, t1_):
                v = cap_toks[ti]
                denom = null_prob * p_bg_arr[v]
                for si in range(s0, s1):
                    u = cap_toks[si]
                    denom += inv_ls * t_mat[u, v]
                if denom <= 1e-12:
                    continue
                inv_d = inv_ls / denom
                for si in range(s0, s1):
                    u = cap_toks[si]
                    c = t_mat[u, v] * inv_d
                    counts[u, v] += c
                    totals[u] += c
        # M-step with Dirichlet smoothing toward background distribution p_bg (prevents overfitting rare words!)
        new_t = np.empty((V, V), dtype=np.float32)
        for u in range(V):
            denom = totals[u] + smooth
            for v in range(V):
                new_t[u, v] = (counts[u, v] + smooth * p_bg_arr[v]) / denom
        return new_t

    # Initialize t_mat to empirical conditional + identity boost (symmetric convex init)
    p_bg_norm = (p_bg / (p_bg.sum() + 1e-12)).astype(np.float32)
    t_mat = np.broadcast_to(p_bg_norm[None, :], (V, V)).copy()
    # Slight diagonal bump to break symmetry nicely toward self-translation
    for u in range(V):
        t_mat[u, u] = min(0.5, t_mat[u, u] + 0.05)
    t_mat /= t_mat.sum(axis=1, keepdims=True)

    # First call compiles numba
    for it in range(n_iter):
        t_mat = em_step(t_mat, p_bg_norm, cap_ptr, cap_toks, src_list, tgt_list, V, null_prob, 2.0)
    print(f"[features_text] IBM1 EM ({n_iter} iters, V={V}, pairs={idx}) in {time.time() - t0:.2f}s", flush=True)
    return t_mat, p_bg_norm


def compute_ibm1_pair_scores(B: sp.csr_matrix, t_mat: np.ndarray, p_bg_norm: np.ndarray,
                             null_prob: float = 0.25) -> np.ndarray:
    """
    Compute exact symmetric IBM1 log-likelihood ratio matrix (N, N) for gallery captions!
    For each caption pair (s, t):
      LLR(t | s) = sum_{v in t} log( (null_prob * p_bg[v] + (1-null_prob) * mean_{u in s} t_mat[u, v]) / p_bg[v] )
    Vectorized as matrix multiply! Wait:
      mean_{u in s} t_mat[u, v] = (B_row_norm @ t_mat)[s, v] = M[s, v]!
      And ratio[s, v] = log(null_prob + (1 - null_prob) * M[s, v] / p_bg[v])!
      Then LLR[s, t] = (ratio @ B.T)[s, t]!!
    OH!! That computes ALL 25,000,000 pairs of 5,000 captions in ONE BLAS matmul (~0.5 seconds)!!
    """
    t0 = time.time()
    lens = np.maximum(np.asarray(B.sum(axis=1)).ravel(), 1.0).astype(np.float32)
    B_norm = (B.multiply(1.0 / lens[:, None])).tocsr()
    # M[s, v] = average t(v | u) over u in s
    M = (B_norm @ t_mat).astype(np.float32)  # (N, V)
    ratio = np.log(null_prob + (1.0 - null_prob) * M / np.maximum(p_bg_norm[None, :], 1e-8)).astype(np.float32)
    # Wait: normalize by length or keep raw LLR? Raw LLR is exact log P(t | s) / P(t)!
    LLR = (ratio @ B.T).astype(np.float32)  # (N, N)
    S_sym = 0.5 * (LLR + LLR.T)
    np.fill_diagonal(S_sym, 0.0)
    print(f"[features_text] IBM1 pair matrix {S_sym.shape} in {time.time() - t0:.2f}s", flush=True)
    return S_sym


def build_rich_tfidf(train_caps, test_caps):
    tr_stem = [" ".join(stem_tokens(tokenize(c))) for c in train_caps]
    te_stem = [" ".join(stem_tokens(tokenize(c))) for c in test_caps]

    v_w1 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 1), min_df=2, sublinear_tf=True, dtype=np.float32)
    v_w2 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(2, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    v_w3 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(3, 3), min_df=3, sublinear_tf=True, dtype=np.float32)
    v_s1 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 1), min_df=2, sublinear_tf=True, dtype=np.float32)
    v_s2 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(2, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    v_ch = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, dtype=np.float32)

    views_tr, views_te = {}, {}
    for name, vec, a, b in [
        ("w1", v_w1, train_caps, test_caps),
        ("w2", v_w2, train_caps, test_caps),
        ("w3", v_w3, train_caps, test_caps),
        ("s1", v_s1, tr_stem, te_stem),
        ("s2", v_s2, tr_stem, te_stem),
        ("ch", v_ch, train_caps, test_caps),
    ]:
        views_tr[name] = normalize(vec.fit_transform(a).tocsr(), norm="l2")
        views_te[name] = normalize(vec.transform(b).tocsr(), norm="l2")
    return views_tr, views_te
