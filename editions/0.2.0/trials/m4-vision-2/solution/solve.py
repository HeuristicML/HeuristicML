#!/usr/bin/env python3
"""Bidirectional image-caption retrieval.

Hand-crafted image descriptors -> neighbour transfer of caption bags-of-words
(image side and text side) -> z-scored fusion of the members -> Sinkhorn
balancing of the test gallery using its known 5:1 structure.
No neural networks and no gradient-based optimisation are used anywhere.
"""
import os, sys, json, time, argparse, tempfile
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import feats
from scipy import sparse
from pipeline import recalls, sinkhorn, load_feats
from text import TextVocab

T0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


CFG = {
    # (descriptor group, number of neighbours k, softmax temperature)
    "img_members": [("coltex", 300, 20.0), ("color2", 100, 20.0), ("color2", 5, 20.0),
                    ("lbp", 5, 20.0), ("lbp", 30, 50.0), ("lbp", 100, 35.0),
                    ("lbp2", 30, 50.0), ("lbp2", 100, 35.0), ("gist", 300, 20.0), ("corr", 300, 20.0)],
    # text-side members: nearest fit captions -> transfer of image similarity
    "txt_members": ["lbp2", "corr", "color", "color2"],
    "txt_k": 200, "txt_tau": 10.0, "txt_gam": 3.0,
    # kernel ridge regression members (closed-form linear solve, image kernel -> caption bags-of-words)
    "krr_members": ["coltex", "color2", "lbp2", "corr", "lbp", "gist", "color"],
    "krr_lam": 0.3, "krr_weight": 3.0,
    "sinkhorn_tau": 0.2, "sinkhorn_iter": 100,
}
GROUPS = sorted(set(g for g, _, _ in CFG["img_members"]) | set(CFG["txt_members"]) | set(CFG["krr_members"]))


def input_dir(d):
    return d if os.path.isdir(os.path.join(d, "images")) else os.path.join(d, "input")


def get_feats(fit_dirs, test_dir, cache):
    names = [d.rstrip("/").split("/")[-1] for d in fit_dirs] + ["test"]
    if cache:
        os.makedirs(cache, exist_ok=True)
        cb = os.path.join(cache, "cb.npz")
        outs = [os.path.join(cache, "F_%s.npz" % n) for n in names]
    else:
        tmp = tempfile.mkdtemp(prefix="retrieval_")
        cb = os.path.join(tmp, "cb.npz")
        outs = [os.path.join(tmp, "F_%s.npz" % n) for n in names]
    if not (os.path.exists(cb) and all(os.path.exists(o) for o in outs)):
        paths = []
        for d in fit_dirs:
            idir = os.path.join(d, "input", "images")
            paths += [os.path.join(idir, f) for f in sorted(os.listdir(idir)) if f.endswith(".png")]
        log("fitting colour codebooks on", len(paths), "images")
        feats.fit_codebooks(paths, cb, need_sift="sift" in GROUPS)
        os.environ["FEAT_GROUPS"] = ",".join(GROUPS)
        for d, o in zip(fit_dirs + [test_dir], outs):
            log("extracting", d)
            feats.extract_all(os.path.join(input_dir(d), "images"), cb, o)
    F = [load_feats(o) for o in outs]
    merged = {k: np.concatenate([f[k] for f in F[:-1]], axis=0) for k in F[0]}
    return merged, F[-1]


def l2n(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def zs(S):
    S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    return (S - S.mean()) / (S.std() + 1e-9)


def img_knn(G, D, Yte, k, temp):
    """Soft nearest-neighbour transfer of the fit documents to the test images."""
    idx = np.argsort(-G, axis=1)[:, :k]
    W = np.zeros_like(G)
    np.put_along_axis(W, idx, G[np.arange(len(G))[:, None], idx], axis=1)
    W = np.exp(temp * (W - W.max(1, keepdims=True)))
    W /= W.sum(1, keepdims=True)
    return (W @ D @ Yte.T).astype(np.float64)


def txt_knn(Txt, owners_fit, G, k, tau, gam):
    """Soft nearest fit captions -> weighted image similarity of their images."""
    idx = np.argsort(-Txt, axis=1)[:, :k]
    t = np.take_along_axis(Txt, idx, axis=1)
    w = np.exp(tau * (t - t.max(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    n_te = Txt.shape[0]
    M = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n_te), k), owners_fit[idx].ravel())),
                          shape=(n_te, G.shape[1]))
    return np.asarray(np.exp(gam * (G - 1.0)) @ M.T).astype(np.float64)


def krr_scores(Gtr, Gte, D, Yte, lam):
    """Kernel ridge regression from the image kernel to the caption bag-of-words space."""
    from scipy import linalg
    from pipeline import center_kernel
    Kc, stats = center_kernel(Gtr.astype(np.float64))
    Kc.flat[::len(Kc) + 1] += lam * np.trace(Kc) / len(Kc)
    c = linalg.cho_factor(Kc, overwrite_a=True, check_finite=False)
    dm = D.mean(0, keepdims=True)
    W = linalg.cho_solve(c, (D - dm).astype(np.float64), check_finite=False)
    P = center_kernel(Gte.astype(np.float64), stats) @ W + dm
    return (P @ Yte.T).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.environ.get("TEST_DIR", "/data/test"))
    ap.add_argument("--fit", default="train+dev")
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="/output/scores.npy")
    a = ap.parse_args()
    fit_dirs = ["/data/" + s for s in a.fit.split("+")]
    Ffit, Fte = get_feats(fit_dirs, a.test, a.cache)
    caps_fit, own_fit = [], []
    n_img = 0
    for d in fit_dirs:
        c = json.load(open(os.path.join(d, "input", "captions.json")))
        o = json.load(open(os.path.join(d, "owners.json")))
        caps_fit += c
        own_fit += [x + n_img for x in o]
        n_img += len(set(o))
    own_fit = np.array(own_fit)
    tdir = input_dir(a.test)
    caps_te = json.load(open(os.path.join(tdir, "captions.json")))
    log("fit images", n_img, "fit captions", len(caps_fit), "test images", len(Fte[GROUPS[0]]), "test captions", len(caps_te))
    tv = TextVocab().fit(caps_fit)
    Yfit = tv.transform(caps_fit, fit_idf=True)
    Yte = tv.transform(caps_te)
    S = sparse.csr_matrix((np.ones(len(own_fit)), (own_fit, np.arange(len(own_fit)))), shape=(n_img, len(own_fit)))
    D = np.asarray((S @ Yfit).todense(), np.float32)
    D = l2n(D)
    log("text vocab", Yfit.shape)
    G = {g: (l2n(Fte[g]) @ l2n(Ffit[g]).T).astype(np.float32) for g in GROUPS}
    log("similarities", {g: G[g].shape for g in GROUPS})
    total = np.zeros((G[GROUPS[0]].shape[0], len(caps_te)), np.float64)
    for g, k, temp in CFG["img_members"]:
        total += zs(img_knn(G[g], D, Yte, k, temp))
    log("image-side members done")
    Txt = (Yte @ Yfit.T).toarray()
    for g in CFG["txt_members"]:
        total += zs(txt_knn(Txt, own_fit, G[g], CFG["txt_k"], CFG["txt_tau"], CFG["txt_gam"]))
    log("text-side members done")
    del Txt
    Xfit = {g: l2n(Ffit[g]) for g in CFG["krr_members"]}
    for g in CFG["krr_members"]:
        Gtr = Xfit[g] @ Xfit[g].T
        total += CFG["krr_weight"] * zs(krr_scores(Gtr, G[g], D, Yte, CFG["krr_lam"]))
        del Gtr
        log("krr member", g, "done")
    del Xfit
    Sc = np.log(sinkhorn(zs(total), CFG["sinkhorn_tau"], CFG["sinkhorn_iter"]) + 1e-100)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.save(a.out, Sc.astype(np.float32))
    log("wrote", a.out, Sc.shape, "finite:", bool(np.isfinite(Sc).all()))
    own_te_path = os.path.join(os.path.dirname(tdir.rstrip("/")), "owners.json")
    if os.path.exists(own_te_path):
        own_te = np.array(json.load(open(own_te_path)))
        r = recalls(Sc, own_te)
        log("RECALLS " + " ".join("%s=%.2f" % (k, v) for k, v in r.items()))


if __name__ == "__main__":
    main()
