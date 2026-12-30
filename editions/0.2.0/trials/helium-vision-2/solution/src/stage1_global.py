import gc
import json
import os
import sys
import time
import numpy as np

from features_global import extract_global_dir
from stage1_common import load_splits


def prep_global_kernel(Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    n_tr = Xtr.shape[0]
    X_all = np.vstack([Xtr, Xte]).astype(np.float32)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    A = (X_all - mu) / sd
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    G = An @ An.T
    d2 = np.maximum(2.0 - 2.0 * G, 0.0)
    sub = d2[:n_tr:4, :n_tr:4]
    med = float(np.median(sub[sub > 0])) + 1e-8
    Krbf = np.exp(-d2 / med).astype(np.float32)
    d1 = np.sqrt(d2)
    sub1 = d1[:n_tr:4, :n_tr:4]
    med1 = float(np.median(sub1[sub1 > 0])) + 1e-8
    Klap = np.exp(-d1 / med1).astype(np.float32)

    Ar = X_all / (np.linalg.norm(X_all, axis=1, keepdims=True) + 1e-8)
    Hr = Ar @ Ar.T
    dr2 = np.maximum(2.0 - 2.0 * Hr, 0.0)
    subr = dr2[:n_tr:4, :n_tr:4]
    medr = float(np.median(subr[subr > 0])) + 1e-8
    Khr = np.exp(-np.sqrt(dr2) / np.sqrt(medr)).astype(np.float32)
    return (0.3 * Krbf + 0.3 * Klap + 0.2 * Hr + 0.2 * Khr).astype(np.float32)


def main():
    t0 = time.time()
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    train_splits, test_dir, use_dev, tr_paths, tr_caps, tr_own, te_paths, te_caps = load_splits()
    print(f"[global] n_tr={len(tr_paths)}, n_te={len(te_paths)}, use_dev={use_dev}", flush=True)

    c_tr_l, t_tr_l, h_tr_l = [], [], []
    for sp in train_splits:
        cs, ts, hs = extract_global_dir(os.path.join(sp, "input/images"), workers=4)
        c_tr_l.append(cs); t_tr_l.append(ts); h_tr_l.append(hs)
    c_te, t_te, h_te = extract_global_dir(os.path.join(test_dir, "images"), workers=4)

    np.save(os.path.join(out_dir, "color_global.npy"), prep_global_kernel(np.vstack(c_tr_l), c_te).astype(np.float16))
    del c_tr_l, c_te; gc.collect()
    np.save(os.path.join(out_dir, "texture_gist.npy"), prep_global_kernel(np.vstack(t_tr_l), t_te).astype(np.float16))
    del t_tr_l, t_te; gc.collect()
    np.save(os.path.join(out_dir, "hog_global.npy"), prep_global_kernel(np.vstack(h_tr_l), h_te).astype(np.float16))
    del h_tr_l, h_te; gc.collect()

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({
            "n_tr": len(tr_paths),
            "n_te": len(te_paths),
            "tr_caps": tr_caps,
            "tr_own": tr_own.tolist(),
            "te_caps": te_caps,
        }, f)
    print(f"[global] Done 3 global kernels + meta in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
