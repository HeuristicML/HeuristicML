"""Kernel CCA retrieval model with direct linear algebra only."""
import numpy as np
from scipy import linalg, sparse


def stable_topk(S, k):
    """Indices of the k largest entries per row; ties favour smaller index."""
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def recalls(S, owners, ks=(1, 5, 10)):
    """S: (n_img, n_cap). owners[j] = image index of caption j. Returns six recalls in %."""
    n_img = S.shape[0]
    out = {}
    ordr = stable_topk(S, max(ks))
    hit = (owners[ordr] == np.arange(n_img)[:, None])
    for k in ks:
        out["i2t@%d" % k] = 100.0 * hit[:, :k].any(1).mean()
    St = np.ascontiguousarray(S.T)
    ordc = stable_topk(St, max(ks))
    for k in ks:
        out["t2i@%d" % k] = 100.0 * (ordc[:, :k] == owners[:, None]).any(1).mean()
    out["mean"] = float(np.mean([out[k] for k in out]))
    return out


def gram_blocks(groups_a, groups_b, weights, gammas):
    """Sum over groups of w_g * exp(gamma_g * (Xa Xb^T - 1))  (gamma=0 -> linear)."""
    K = None
    for g, Xa in groups_a.items():
        Xb = groups_b[g]
        G = Xa @ Xb.T
        if gammas.get(g, 0.0) > 0:
            G = np.exp(gammas[g] * (G - 1.0))
        G *= weights.get(g, 1.0)
        K = G if K is None else K + G
    return K


def center_kernel(K, K_tr=None):
    """Double-centre. If K_tr is given, K is a test block centred with train statistics."""
    if K_tr is None:
        n = K.shape[0]
        rm = K.mean(1, keepdims=True)
        cm = K.mean(0, keepdims=True)
        m = K.mean()
        return K - rm - cm + m, (rm, cm, m)
    rm, cm, m = K_tr
    return K - K.mean(1, keepdims=True) - cm + m


def kernel_embed(Kc, Kc_tr=None, rank=None):
    """Eigen-decomposition of a centred kernel -> features U S^{1/2} (and projector)."""
    if Kc_tr is None:
        n = Kc.shape[0]
        if rank is None or rank >= n:
            w, U = linalg.eigh(Kc)
        else:
            w, U = linalg.eigh(Kc, subset_by_index=[n - rank, n - 1])
        keep = w > 1e-7 * w.max()
        w = w[keep]; U = U[:, keep]
        return (U * np.sqrt(w)).astype(np.float32), (U / np.sqrt(w)).astype(np.float32)
    return (Kc @ Kc_tr).astype(np.float32)


def text_embed(Y, rank):
    """Exact PCA of sparse TF-IDF matrix through the V x V covariance."""
    V = Y.shape[1]
    C = (Y.T @ Y).toarray().astype(np.float64)
    if rank >= V:
        w, U = linalg.eigh(C)
    else:
        w, U = linalg.eigh(C, subset_by_index=[V - rank, V - 1])
    keep = w > 1e-9 * w.max()
    return (Y @ U[:, keep]).astype(np.float32), U[:, keep].astype(np.float32), w[keep]


def inv_sqrt(C, lam):
    """(C + lam*tr(C)/d*I)^{-1/2} and its inverse through an eigen-decomposition."""
    d = C.shape[0]
    C = C.copy()
    C.flat[::d + 1] += lam * np.trace(C) / d
    w, U = linalg.eigh(C)
    w = np.maximum(w, 1e-12)
    return (U / np.sqrt(w)) @ U.T, (U * np.sqrt(w)) @ U.T


def fit_cca(Zx, Zy, owners, lam_x=0.1, lam_y=0.1, n_comp=256, gamma_doc=0.0):
    """Zx: (n_img, rx) centred image features; Zy: (n_cap, ry) caption features (will be centred).
    Returns projections (A, B) and canonical correlations."""
    n_img = Zx.shape[0]
    n_cap = Zy.shape[0]
    ym = Zy.mean(0, keepdims=True)
    Zy = Zy - ym
    S = sparse.csr_matrix((np.ones(n_cap), (owners, np.arange(n_cap))), shape=(n_img, n_cap))
    Zdoc = np.asarray(S @ Zy)
    Cxy = Zx.T @ Zdoc
    Cxx = 5.0 * (Zx.T @ Zx)
    Cyy = Zy.T @ Zy
    if gamma_doc > 0:
        Cyy = Cyy + gamma_doc * 5.0 * (Zdoc.T @ Zdoc)
    iSx, Sx = inv_sqrt(Cxx, lam_x)
    iSy, Sy = inv_sqrt(Cyy, lam_y)
    T = iSx @ Cxy @ iSy
    P, s, Qt = linalg.svd(T, full_matrices=False)
    k = min(n_comp, len(s))
    A = (Sx @ P[:, :k]).astype(np.float32)
    B = (iSy @ Qt[:k].T).astype(np.float32)
    return dict(A=A, B=B, rho=s[:k].astype(np.float32), ym=ym.astype(np.float32))


def score(model, Zx_te, Zy_te, power=0.0, cosine=True):
    f = Zx_te @ model["A"]
    g = (Zy_te - model["ym"]) @ model["B"]
    if power != 0.0:
        w = model["rho"] ** power
        f = f * w; g = g * w
    if cosine:
        f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    return (f @ g.T).astype(np.float64)
