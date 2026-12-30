import re
from collections import Counter
import numpy as np
import scipy.sparse as sp
import scipy.linalg


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_words(text: str) -> list:
    return _TOKEN_RE.findall(text.lower())


def extract_char_wb_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list:
    """Purely statistical word-boundary character n-grams without any language dictionary."""
    words = _TOKEN_RE.findall(text.lower())
    grams = []
    for w in words:
        padded = f" {w} "
        L = len(padded)
        for n in range(n_min, n_max + 1):
            if L >= n:
                for i in range(L - n + 1):
                    grams.append(padded[i : i + n])
    return grams


class StatisticalSparseVectorizer:
    """
    Self-contained statistical sparse TF-IDF and Okapi BM25 vectorizer.
    Zero hardcoded stopwords or dictionaries.
    """

    def __init__(self, mode: str = "unigram", min_df: int = 2, max_df_ratio: float = 0.90, max_features: int = 0):
        self.mode = mode
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.max_features = max_features
        self.vocab = {}
        self.idf = None
        self.bm25_idf = None
        self.avg_dl = 1.0

    def _extract_items(self, text: str) -> list:
        if self.mode == "unigram":
            return tokenize_words(text)
        elif self.mode == "bigram":
            toks = tokenize_words(text)
            return [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        elif self.mode == "char_wb":
            return extract_char_wb_ngrams(text, 3, 5)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def fit(self, texts: list):
        n_docs = len(texts)
        max_df = int(self.max_df_ratio * n_docs)
        df_counter = Counter()
        total_len = 0
        for t in texts:
            items = self._extract_items(t)
            total_len += len(items)
            df_counter.update(set(items))

        self.avg_dl = max(1.0, float(total_len) / float(max(1, n_docs)))
        kept = [(term, c) for term, c in df_counter.items() if self.min_df <= c <= max_df]
        kept.sort(key=lambda x: (-x[1], x[0]))
        if self.max_features > 0 and len(kept) > self.max_features:
            kept = kept[: self.max_features]

        self.vocab = {term: idx for idx, (term, _) in enumerate(kept)}
        dfs = np.array([c for _, c in kept], dtype=np.float64)
        self.idf = (np.log((1.0 + n_docs) / (1.0 + dfs)) + 1.0).astype(np.float32)
        self.bm25_idf = np.maximum(
            np.log((n_docs - dfs + 0.5) / (dfs + 0.5) + 1.0), 0.05
        ).astype(np.float32)
        return self

    def transform_tfidf(self, texts: list, l2_norm: bool = True) -> sp.csr_matrix:
        n_docs = len(texts)
        v_size = len(self.vocab)
        rows, cols, vals = [], [], []
        vocab = self.vocab
        idf = self.idf

        for r, t in enumerate(texts):
            items = self._extract_items(t)
            if not items:
                continue
            counts = Counter(x for x in items if x in vocab)
            for term, tf in counts.items():
                c = vocab[term]
                w = (1.0 + np.log(float(tf))) * float(idf[c])
                rows.append(r)
                cols.append(c)
                vals.append(w)

        mat = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_docs, v_size),
            dtype=np.float32,
        )
        if l2_norm and mat.nnz > 0:
            sq = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
            inv_n = 1.0 / np.sqrt(np.maximum(sq, 1e-12))
            mat = sp.diags(inv_n.astype(np.float32)) @ mat
        return mat

    def transform_bm25(self, texts: list, k1: float = 1.5, b: float = 0.75, l2_norm: bool = True) -> sp.csr_matrix:
        n_docs = len(texts)
        v_size = len(self.vocab)
        rows, cols, vals = [], [], []
        vocab = self.vocab
        idf = self.bm25_idf
        avg_dl = self.avg_dl

        for r, t in enumerate(texts):
            items = self._extract_items(t)
            dl = float(len(items))
            if dl == 0:
                continue
            counts = Counter(x for x in items if x in vocab)
            denom_base = k1 * (1.0 - b + b * (dl / avg_dl))
            for term, tf in counts.items():
                c = vocab[term]
                tf_f = float(tf)
                w = float(idf[c]) * (tf_f * (k1 + 1.0)) / (tf_f + denom_base)
                rows.append(r)
                cols.append(c)
                vals.append(w)

        mat = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_docs, v_size),
            dtype=np.float32,
        )
        if l2_norm and mat.nnz > 0:
            sq = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
            inv_n = 1.0 / np.sqrt(np.maximum(sq, 1e-12))
            mat = sp.diags(inv_n.astype(np.float32)) @ mat
        return mat

    def transform_binary(self, texts: list) -> sp.csr_matrix:
        n_docs = len(texts)
        v_size = len(self.vocab)
        rows, cols = [], []
        vocab = self.vocab
        for r, t in enumerate(texts):
            seen = set(x for x in self._extract_items(t) if x in vocab)
            for term in seen:
                rows.append(r)
                cols.append(vocab[term])
        vals = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix(
            (vals, (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_docs, v_size),
            dtype=np.float32,
        )


def l2_normalize_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
    sq = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
    inv = 1.0 / np.sqrt(np.maximum(sq, 1e-12))
    return (sp.diags(inv.astype(np.float32)) @ mat).tocsr()


def l2_normalize_dense(arr: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(nrm, 1e-12)).astype(np.float32)


class MultiViewTextProcessor:
    """
    Fits multi-granularity statistical sparse representations + Sibling-Caption Paraphrase Subspace
    (exact Cholesky + symmetric divide-and-conquer eigensolver over co-owned training captions).
    """

    def __init__(
        self,
        reg_sibling: float = 18.0,
        n_sibling_dims: int = 1200,
        sibling_power: float = 1.25,
    ):
        self.reg_sibling = reg_sibling
        self.n_sibling_dims = n_sibling_dims
        self.sibling_power = sibling_power

        self.vec_uni = StatisticalSparseVectorizer(mode="unigram", min_df=2, max_df_ratio=0.92)
        self.vec_bi = StatisticalSparseVectorizer(mode="bigram", min_df=5, max_df_ratio=0.90, max_features=5000)
        self.vec_char = StatisticalSparseVectorizer(mode="char_wb", min_df=35, max_df_ratio=0.90, max_features=4500)

        self.mu_comb = None
        self.W_sib = None
        self.sib_eigs = None
        self.cho_L_comb = None

    def _build_combined_sparse(self, texts: list):
        u_tf = self.vec_uni.transform_tfidf(texts, l2_norm=True)
        b_tf = self.vec_bi.transform_tfidf(texts, l2_norm=True)
        c_tf = self.vec_char.transform_tfidf(texts, l2_norm=True)
        u_bm = self.vec_uni.transform_bm25(texts, l2_norm=True)
        b_bm = self.vec_bi.transform_bm25(texts, l2_norm=True)

        comb = l2_normalize_csr(sp.hstack([u_tf, 0.65 * b_tf, 0.55 * c_tf], format="csr"))
        bm25_comb = l2_normalize_csr(sp.hstack([u_bm, 0.60 * b_bm], format="csr"))
        u_bin = self.vec_uni.transform_binary(texts)
        b_bin = self.vec_bi.transform_binary(texts)
        return {
            "comb": comb,
            "bm25": bm25_comb,
            "uni_tfidf": u_tf,
            "uni_bin": u_bin,
            "bi_bin": b_bin,
        }

    def fit_transform_train(self, train_captions: list, train_owners: np.ndarray, n_train_images: int):
        scale = float(n_train_images) / 6000.0
        self.vec_uni.fit(train_captions)
        self.vec_bi.fit(train_captions)
        self.vec_char.fit(train_captions)

        feats = self._build_combined_sparse(train_captions)
        Y_all = feats["comb"]
        n_caps, D = Y_all.shape

        owners = np.asarray(train_owners, dtype=np.int32)
        counts = np.bincount(owners, minlength=n_train_images).astype(np.float32)
        inv_counts = 1.0 / np.maximum(counts, 1.0)
        P = sp.csr_matrix(
            (inv_counts[owners], (owners, np.arange(n_caps, dtype=np.int32))),
            shape=(n_train_images, n_caps),
            dtype=np.float32,
        )

        Y_bar = (P @ Y_all).toarray().astype(np.float32)
        self.mu_comb = np.asarray(Y_all.mean(axis=0)).ravel().astype(np.float32)
        Y_bar_c = Y_bar - self.mu_comb[None, :]

        YtY = (Y_all.T @ Y_all).toarray().astype(np.float32)
        YtY -= float(n_caps) * np.outer(self.mu_comb, self.mu_comb)
        YtY = 0.5 * (YtY + YtY.T)
        YtY[np.diag_indices(D)] += float(self.reg_sibling) * scale

        L, _ = scipy.linalg.cho_factor(YtY, lower=True, overwrite_a=True, check_finite=False)
        self.cho_L_comb = (L, True)
        At = scipy.linalg.solve_triangular(L, Y_bar_c.T, lower=True, check_finite=False)
        A = At.T

        G = (A @ A.T).astype(np.float64)
        G = 0.5 * (G + G.T)
        eigvals, Q = scipy.linalg.eigh(G, driver="evd")

        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        Q = Q[:, idx]
        r = min(self.n_sibling_dims, int(np.sum(eigvals > 1e-7)))
        nu = eigvals[:r]
        Q_r = Q[:, :r].astype(np.float32)

        inv_sqrt_nu = (1.0 / np.sqrt(nu)).astype(np.float32)
        U = A.T @ (Q_r * inv_sqrt_nu[None, :])
        W_raw = scipy.linalg.solve_triangular(L, U, lower=True, trans="T", check_finite=False)

        rho = np.sqrt(np.clip(5.0 * nu, 1e-8, 1.0)).astype(np.float32)
        weights = rho ** float(self.sibling_power)
        self.W_sib = (W_raw * weights[None, :]).astype(np.float32)
        self.sib_eigs = rho

        Z_caps = (Y_all @ self.W_sib) - (self.mu_comb @ self.W_sib)[None, :]
        Z_caps_norm = l2_normalize_dense(Z_caps)

        feats["sib_caps"] = Z_caps_norm
        feats["sib_img"] = l2_normalize_dense(P @ Z_caps_norm)
        feats["comb_img"] = l2_normalize_csr(sp.csr_matrix(Y_bar))
        feats["bm25_img"] = l2_normalize_csr(P @ feats["bm25"])
        feats["comb_img_rms"] = l2_normalize_csr((P @ Y_all.power(2)).sqrt())
        feats["bm25_img_rms"] = l2_normalize_csr((P @ feats["bm25"].power(2)).sqrt())
        feats["owner_avg_mat"] = P
        return feats

    def transform_test(self, test_captions: list):
        feats = self._build_combined_sparse(test_captions)
        Y_test = feats["comb"]
        Z_test = (Y_test @ self.W_sib) - (self.mu_comb @ self.W_sib)[None, :]
        feats["sib_caps"] = l2_normalize_dense(Z_test)
        return feats
