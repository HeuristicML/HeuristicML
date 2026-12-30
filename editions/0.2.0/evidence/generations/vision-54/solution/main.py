import os
import json
import glob
import time
import math
import pickle
import re
from joblib import Parallel, delayed

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from nltk.stem import PorterStemmer

SEED = 0
RNG = np.random.RandomState(SEED)

# Image descriptor config
IMG_SIZE = 256
DSIFT_STEP = 16
DSIFT_PATCH = 16
VOCAB_SIZE = 128
VOCAB_SAMPLE = 200_000
N_THREADS = int(os.environ.get("N_THREADS", "4"))

# Ensemble weights tuned on development data using train-only fitting.
ENSEMBLE_WEIGHTS = {
    "cca1024": 0.7022021681279453,
    "cca1536": 0.11321263577698025,
    "cca768": 0.10866735685884453,
    "i2t_ridge": 0.06511487874216063,
    "transfer": 0.010802960494069206,
}

PORTER = PorterStemmer()


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def ensure_output_dir():
    os.makedirs("/output", exist_ok=True)


def load_train_data():
    img_paths = sorted(glob.glob("/data/train/input/images/*.png"))
    captions = json.load(open("/data/train/input/captions.json", "r", encoding="utf-8"))
    owners = np.array(json.load(open("/data/train/owners.json", "r", encoding="utf-8")), dtype=np.int32)
    return img_paths, captions, owners


def load_test_data(test_dir: str):
    img_paths = sorted(glob.glob(os.path.join(test_dir, "images", "*.png")))
    captions = json.load(open(os.path.join(test_dir, "captions.json"), "r", encoding="utf-8"))
    return img_paths, captions


def build_dense_keypoints(size: int, step: int, patch: int):
    coords = []
    quadrants = []
    for y in range(patch // 2, size, step):
        for x in range(patch // 2, size, step):
            coords.append((x, y))
            q = (1 if y >= size / 2 else 0) * 2 + (1 if x >= size / 2 else 0)
            quadrants.append(q)
    return coords, np.array(quadrants, dtype=np.int32)


KEYPOINT_COORDS, QUADRANTS = build_dense_keypoints(IMG_SIZE, DSIFT_STEP, DSIFT_PATCH)


def extract_one_image(path: str):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    sift = cv2.SIFT_create()
    kps = [cv2.KeyPoint(float(x), float(y), float(DSIFT_PATCH)) for x, y in KEYPOINT_COORDS]
    _, des = sift.compute(gray, kps)
    if des is None:
        des = np.zeros((0, 128), dtype=np.float32)
    else:
        des = des.astype(np.float32)
        # RootSIFT
        des /= des.sum(axis=1, keepdims=True) + 1e-12
        des = np.sqrt(des)

    feats = []
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=(12, 4, 4),
        range=((0, 180), (0, 256), (0, 256)),
    )
    feats.append(hist.ravel())
    half = IMG_SIZE // 2
    for ys in (0, half):
        for xs in (0, half):
            patch = hsv[ys:ys + half, xs:xs + half]
            hist, _ = np.histogramdd(
                patch.reshape(-1, 3),
                bins=(8, 4, 4),
                range=((0, 180), (0, 256), (0, 256)),
            )
            feats.append(hist.ravel())
    color = np.concatenate(feats).astype(np.float32)
    return des, color


def extract_images(paths, split_name: str):
    log(f"extracting {split_name} image descriptors for {len(paths)} images")
    t0 = time.time()
    out = Parallel(n_jobs=N_THREADS, backend="threading")(
        delayed(extract_one_image)(p) for p in paths
    )
    log(f"done extracting {split_name} in {time.time() - t0:.1f}s")
    return out


def fit_visual_vocab(train_raw):
    log("sampling dense SIFT descriptors for k-means vocabulary")
    pool = np.concatenate([des for des, _ in train_raw], axis=0)
    if len(pool) > VOCAB_SAMPLE:
        sel = RNG.choice(len(pool), VOCAB_SAMPLE, replace=False)
        sample = pool[sel]
    else:
        sample = pool
    log(f"k-means on sample {sample.shape}")
    t0 = time.time()
    km = KMeans(
        n_clusters=VOCAB_SIZE,
        random_state=SEED,
        n_init=1,
        max_iter=50,
        algorithm="lloyd",
    )
    km.fit(sample)
    log(f"k-means done in {time.time() - t0:.1f}s")
    return km.cluster_centers_.astype(np.float32)


def assign_words(des, centers, centers_sq):
    if len(des) == 0:
        return np.zeros((0,), dtype=np.int32)
    des_sq = (des ** 2).sum(axis=1, keepdims=True)
    dists = des_sq + centers_sq - 2.0 * (des @ centers.T)
    return dists.argmin(axis=1).astype(np.int32)


def build_image_features(train_raw, test_raw, centers):
    log("building visual word histograms")
    centers_sq = (centers ** 2).sum(axis=1)[None, :]

    def build_hist(raw_list, split_name):
        hists = []
        colors = []
        for idx, (des, color) in enumerate(raw_list):
            words = assign_words(des, centers, centers_sq)
            hist = np.zeros((5, VOCAB_SIZE), dtype=np.float32)
            if len(words):
                hist[0] += np.bincount(words, minlength=VOCAB_SIZE)
                for q in range(4):
                    hist[1 + q] += np.bincount(words[QUADRANTS == q], minlength=VOCAB_SIZE)
            hists.append(hist.ravel())
            colors.append(color)
            if (idx + 1) % 1000 == 0 or idx + 1 == len(raw_list):
                log(f"  hist {split_name}: {idx + 1}/{len(raw_list)}")
        return np.stack(hists), np.stack(colors)

    Vtr, Ctr = build_hist(train_raw, "train")
    Vte, Cte = build_hist(test_raw, "test")

    agg = Vtr.reshape(len(Vtr), 5, VOCAB_SIZE).sum(axis=1)
    df = (agg > 0).sum(axis=0)
    idf = np.log((1.0 + len(Vtr)) / (1.0 + df)) + 1.0
    idf5 = np.tile(idf.astype(np.float32), 5)

    def finalize(V, C):
        out = []
        for hist, color in zip(V, C):
            hv = np.log1p(hist).astype(np.float32)
            hv *= idf5
            hv /= np.linalg.norm(hv) + 1e-9

            cv = np.log1p(color).astype(np.float32)
            cv /= np.linalg.norm(cv) + 1e-9

            x = np.concatenate([hv, 0.5 * cv]).astype(np.float32)
            x /= np.linalg.norm(x) + 1e-9
            out.append(x)
        return np.stack(out)

    Xtr = finalize(Vtr, Ctr)
    Xte = finalize(Vte, Cte)
    log(f"image feature shapes train={Xtr.shape} test={Xte.shape}")
    return Xtr, Xte


def analyzer(text: str):
    toks = re.findall(r"[a-z]+", text.lower())
    stems = [PORTER.stem(t) for t in toks]
    out = list(stems)
    for i in range(len(stems) - 1):
        out.append(stems[i] + "_" + stems[i + 1])
    return out


def build_text_features(train_captions, test_captions, owners, n_train_images):
    log("vectorizing captions")
    vec = TfidfVectorizer(
        analyzer=analyzer,
        min_df=2,
        max_df=0.8,
        norm="l2",
        sublinear_tf=True,
        dtype=np.float32,
    )
    Ttr = vec.fit_transform(train_captions)
    Tte = vec.transform(test_captions)
    log(f"text tf-idf shapes train={Ttr.shape} test={Tte.shape}")

    log("building train image caption prototypes")
    Ptr = sparse.lil_matrix((n_train_images, Ttr.shape[1]), dtype=np.float32)
    for j, u in enumerate(owners):
        Ptr[u] += Ttr[j]
    Ptr = Ptr.tocsr()
    counts = np.bincount(owners, minlength=n_train_images).astype(np.float32)
    Ptr = sparse.diags(1.0 / np.maximum(counts, 1.0)) @ Ptr
    Ptr = normalize(Ptr, norm="l2", copy=False)
    return vec, Ttr, Tte, Ptr


def fit_ridge(X, Y, lam):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    A = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float64)
    B = Xc.T @ Yc
    W = np.linalg.solve(A, B)
    return mx, my, W


def pred_ridge(X, model):
    mx, my, W = model
    return (np.asarray(X, dtype=np.float64) - mx) @ W + my


def fit_cca(X, Y, regx, regy, dim):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    n = X.shape[0]

    Sxx = (Xc.T @ Xc) / (n - 1) + regx * np.eye(X.shape[1], dtype=np.float64)
    Syy = (Yc.T @ Yc) / (n - 1) + regy * np.eye(Y.shape[1], dtype=np.float64)
    Sxy = (Xc.T @ Yc) / (n - 1)

    ex, Ux = np.linalg.eigh(Sxx)
    ey, Uy = np.linalg.eigh(Syy)
    ex = np.maximum(ex, 1e-10)
    ey = np.maximum(ey, 1e-10)

    Wxi = Ux @ np.diag(1.0 / np.sqrt(ex)) @ Ux.T
    Wyi = Uy @ np.diag(1.0 / np.sqrt(ey)) @ Uy.T
    M = Wxi @ Sxy @ Wyi
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    A = Wxi @ U[:, :dim]
    B = Wyi @ Vt.T[:, :dim]
    return mx, my, A, B, s[:dim]


def pred_cca_scores(X, Y, model):
    mx, my, A, B, s = model
    Xp = (np.asarray(X, dtype=np.float64) - mx) @ A
    Yp = (np.asarray(Y, dtype=np.float64) - my) @ B
    Xp *= s
    Yp *= s
    Xp = normalize(Xp)
    Yp = normalize(Yp)
    return (Xp @ Yp.T).astype(np.float32)


def topk_sparse_rows(mat: np.ndarray, k: int):
    n, m = mat.shape
    rows = []
    cols = []
    data = []
    for i in range(n):
        row = mat[i]
        if k < m:
            idx = np.argpartition(row, -k)[-k:]
        else:
            idx = np.arange(m)
        vals = row[idx]
        keep = vals > 0
        idx = idx[keep]
        vals = vals[keep]
        if vals.size:
            vals = vals / vals.sum()
        rows.extend([i] * len(idx))
        cols.extend(idx.tolist())
        data.extend(vals.astype(np.float32).tolist())
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, m), dtype=np.float32)


def rankify_matrix(S: np.ndarray):
    n_img, n_cap = S.shape
    row_order = np.argsort(-S, axis=1, kind="mergesort")
    row_rank = np.empty_like(row_order, dtype=np.int32)
    row_rank[np.arange(n_img)[:, None], row_order] = np.arange(n_cap, dtype=np.int32)[None, :]

    col_order = np.argsort(-S, axis=0, kind="mergesort")
    col_rank = np.empty_like(col_order, dtype=np.int32)
    col_rank[col_order, np.arange(n_cap)[None, :]] = np.arange(n_img, dtype=np.int32)[:, None]

    return (1.0 - row_rank / float(n_cap) + 1.0 - col_rank / float(n_img)).astype(np.float64)


def add_rank_model(final_scores: np.ndarray, raw_scores: np.ndarray, weight: float, name: str):
    log(f"rank-fusing {name} with weight {weight:.6f}")
    ranked = rankify_matrix(raw_scores)
    final_scores += weight * ranked


def run_models(Xtr, Xte, Ttr, Tte, Ptr, owners):
    final_scores = np.zeros((Xte.shape[0], Tte.shape[0]), dtype=np.float64)

    # Pairwise CCA models.
    cca_cfgs = [
        ("cca1024", 1024, 2e-4, 32),
        ("cca1536", 1536, 5e-4, 64),
        ("cca768", 768, 2e-4, 96),
    ]
    Xrep = Xtr[owners]
    for name, tdim, reg, dim in cca_cfgs:
        log(f"fitting {name}: tdim={tdim} reg={reg} dim={dim}")
        svd = TruncatedSVD(n_components=tdim, random_state=SEED)
        Ytr = normalize(svd.fit_transform(Ttr))
        Yte = normalize(svd.transform(Tte))
        model = fit_cca(Xrep, Ytr, regx=reg, regy=reg, dim=dim)
        raw = pred_cca_scores(Xte, Yte, model)
        add_rank_model(final_scores, raw, ENSEMBLE_WEIGHTS[name], name)
        del Ytr, Yte, raw, model, svd

    # Image-to-text ridge.
    name = "i2t_ridge"
    log(f"fitting {name}")
    svd = TruncatedSVD(n_components=512, random_state=SEED)
    Ytr_cap = svd.fit_transform(Ttr)
    Yte_cap = svd.transform(Tte)
    Ytr_img = svd.transform(Ptr)
    model = fit_ridge(Xtr, Ytr_img, lam=1.0)
    pred = normalize(pred_ridge(Xte, model))
    raw = (pred @ normalize(Yte_cap).T).astype(np.float32)
    add_rank_model(final_scores, raw, ENSEMBLE_WEIGHTS[name], name)
    del svd, Ytr_cap, Yte_cap, Ytr_img, model, pred, raw

    # Transfer model.
    name = "transfer"
    log(f"building {name} similarities")
    A = (Xte @ Xtr.T).astype(np.float32)
    B = (Tte @ Ptr.T).astype(np.float32)
    if sparse.issparse(B):
        B = B.toarray()
    As = topk_sparse_rows(A, 50)
    Bs = topk_sparse_rows(B, 50)
    raw = (As @ Bs.T).toarray().astype(np.float32)
    add_rank_model(final_scores, raw, ENSEMBLE_WEIGHTS[name], name)
    del A, B, As, Bs, raw

    return final_scores


def main():
    np.random.seed(SEED)
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    log("TEST_DIR =", test_dir)

    train_imgs, train_caps, owners = load_train_data()
    test_imgs, test_caps = load_test_data(test_dir)
    log(f"loaded train images={len(train_imgs)} captions={len(train_caps)}")
    log(f"loaded test images={len(test_imgs)} captions={len(test_caps)}")

    train_raw = extract_images(train_imgs, "train")
    test_raw = extract_images(test_imgs, "test")
    centers = fit_visual_vocab(train_raw)
    Xtr, Xte = build_image_features(train_raw, test_raw, centers)
    del train_raw, test_raw, centers

    _, Ttr, Tte, Ptr = build_text_features(train_caps, test_caps, owners, len(train_imgs))

    final_scores = run_models(Xtr, Xte, Ttr, Tte, Ptr, owners)

    # Deterministic tie-breaks: larger is better, so slightly favor smaller caption and image indices.
    n_img, n_cap = final_scores.shape
    final_scores -= 1e-9 * np.arange(n_cap, dtype=np.float64)[None, :]
    final_scores -= 1e-12 * np.arange(n_img, dtype=np.float64)[:, None]

    ensure_output_dir()
    out_path = "/output/scores.npy"
    np.save(out_path, final_scores)
    log("saved", out_path, "shape", final_scores.shape, "dtype", final_scores.dtype)


if __name__ == "__main__":
    main()
