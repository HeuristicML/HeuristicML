import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np                       # imported before the feature modules so BLAS threads stay multi-threaded
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
import imfeat2 as M
import imfeat3 as M3
from core import analyze

T0 = time.time()
def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

def read_caps(input_dir, owners_path=None):
    caps = json.load(open(os.path.join(input_dir, "captions.json")))
    own = None
    if owners_path is not None:
        own = np.array(json.load(open(owners_path)), dtype=np.int64)
    return caps, own

def l2rows(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

def zs(S):
    return (S - S.mean()) / (S.std() + 1e-12)

def sinkhorn_log(S, tau, iters, rowsum=5.0, colsum=1.0):
    L = S / tau
    u = np.zeros(S.shape[0]); v = np.zeros(S.shape[1])
    for _ in range(iters):
        u = np.log(rowsum) - logsumexp(L + v[None, :], axis=1)
        v = np.log(colsum) - logsumexp(L + u[:, None], axis=0)
    return L + u[:, None] + v[None, :]

def main():
    TEST_DIR = os.environ.get("TEST_DIR", "/data/test")
    FIT = [s for s in os.environ.get("FIT_SPLITS", "train,dev").split(",") if s]
    OUT = os.environ.get("OUT_PATH", "/output/scores.npy")
    CACHE = os.environ.get("SOL_CACHE_DIR")  # development-only shortcut, not used by default
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    LAM_F, LAM_R, BETA, TAU, ITERS = 0.1, 1.0, 0.5, 0.35, 20
    GAMMA = 2.0
    W = {"sift": 2.0, "col": 0.5, "gist": 0.5, "bow": 0.5, "lbp": 0.5, "hsv": 0.5, "col2": 1.0, "hsv8": 0.5}
    EXTRA = ["col2", "hsv8"]
    NEEDED = ["sift", "col", "gist", "tiny", "bow", "lbp", "hsv"] + EXTRA

    cap_tr, own_tr = read_caps("/data/train/input", "/data/train/owners.json")
    cap_dv, own_dv = read_caps("/data/dev/input", "/data/dev/owners.json")
    cap_te, _ = read_caps(TEST_DIR)
    paths_tr = M.list_paths("/data/train/input")
    paths_dv = M.list_paths("/data/dev/input")
    paths_te = M.list_paths(TEST_DIR)
    ntr, ndv, nte = len(paths_tr), len(paths_dv), len(paths_te)
    n_all = ntr + ndv + nte
    log("images", ntr, ndv, nte, "captions", len(cap_tr), len(cap_dv), len(cap_te))

    if "dev" in FIT:
        lab_img = np.arange(ntr + ndv)
        lab_caps = cap_tr + cap_dv
        lab_own = np.concatenate([own_tr, own_dv + ntr])
    else:
        lab_img = np.arange(ntr)
        lab_caps = cap_tr
        lab_own = own_tr
    nL = len(lab_img)
    E = np.arange(n_all - nte, n_all)
    L = lab_img

    if CACHE:
        F = {b: np.concatenate([np.load(f"{CACHE}/tr_{b}.npy"), np.load(f"{CACHE}/dv_{b}.npy"), np.load(f"{CACHE}/dv_{b}.npy")])
             for b in NEEDED}
    else:
        all_paths = paths_tr + paths_dv + paths_te
        M.fit_models(paths_tr, n_img=2000, n_desc=100)
        log("codebooks fitted")
        F = dict(zip(M.BLOCKS, M.extract(all_paths, procs=4)))
        log("base features extracted")
        M3.fit_col2(paths_tr)
        log("color codebook fitted")
        A2, B2 = M3.extract3(all_paths, procs=4)
        F["col2"] = A2; F["hsv8"] = B2
        log("extra features extracted")

    Kall = np.zeros((n_all, n_all), np.float64)
    for b, w in W.items():
        X = F[b].astype(np.float32)
        if b == "gist":
            X = np.sqrt(np.maximum(X, 0))
        X = X - X[L].mean(0)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        Kall += w * (X @ X.T).astype(np.float64)
    Kall /= sum(W.values())
    del F
    Kexp = np.exp(GAMMA * (Kall - 1.0))
    log("kernels built")

    vec = TfidfVectorizer(analyzer=lambda s: analyze(s, False), sublinear_tf=True, min_df=2, max_df=0.3)
    TL = vec.fit_transform(lab_caps)
    TE = vec.transform(cap_te)
    Mavg = sp.csr_matrix((np.ones(len(lab_caps)) / 5.0, (lab_own, np.arange(len(lab_caps)))),
                         shape=(nL, len(lab_caps)))
    Tbar = (Mavg @ TL).toarray()
    log("text", TL.shape, "targets", Tbar.shape)

    # forward: exponential image kernel -> caption tf-idf space, cosine scoring
    K_LL = Kexp[np.ix_(L, L)]
    K_LE = Kexp[np.ix_(L, E)]
    A = K_LL.copy(); A[np.diag_indices(nL)] += LAM_F
    alpha = cho_solve(cho_factor(A, lower=True, check_finite=False), Tbar, check_finite=False)
    del A
    P = K_LE.T @ alpha
    S_fwd = np.asarray(TE @ l2rows(P).T).T
    del K_LL, K_LE, Kexp
    # reverse: caption tf-idf -> linear image kernel regression, cosine in image feature space
    K_LL = Kall[np.ix_(L, L)]
    K_LE = Kall[np.ix_(L, E)]
    Kt_LL = Tbar @ Tbar.T
    Kt_EL = np.asarray(TE @ Tbar.T)
    B = Kt_LL.copy(); B[np.diag_indices(nL)] += LAM_R
    R = cho_solve(cho_factor(B, lower=True, check_finite=False), Kt_EL.T, check_finite=False).T
    Q = R @ K_LE
    N2 = np.einsum("ij,ij->i", R @ K_LL, R)
    S_rev = (Q / np.sqrt(np.maximum(N2, 1e-12))[:, None]).T
    log("models scored")

    S = zs(S_fwd) + BETA * zs(S_rev)
    Sk = np.asarray(sinkhorn_log(S, TAU * S.std(), ITERS), np.float64)
    assert Sk.shape == (1000, 5000) and np.all(np.isfinite(Sk)), Sk.shape
    np.save(OUT, Sk)
    log("saved", OUT, Sk.shape)

    if os.environ.get("EVAL_OWNERS") and os.path.exists(os.environ["EVAL_OWNERS"]):
        from core import recalls, fmt
        ow = np.array(json.load(open(os.environ["EVAL_OWNERS"])), dtype=np.int64)
        log("EVAL", fmt(recalls(Sk, ow)))

if __name__ == "__main__":
    main()
