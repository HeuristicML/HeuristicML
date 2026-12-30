"""Spatial color histograms and HOG, kernel ridge prediction of caption TF-IDF."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

cv2.setNumThreads(1)
hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def describe(path):
    img = cv2.resize(cv2.imread(str(path)), (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h = hog.compute(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
    blocks = [h / max(np.linalg.norm(h), 1e-6)]
    for pixels, bins, ranges, divisions in (
        (hsv, [12, 4, 4], [0, 180, 0, 256, 0, 256], 1),
        (lab, [4, 6, 6], [0, 256, 64, 192, 64, 192], 2),
    ):
        hist = []
        for row in np.split(pixels, divisions):
            for cell in np.split(row, divisions, axis=1):
                hist.append(cv2.calcHist([cell], [0, 1, 2], None, bins, ranges).ravel())
        counts = np.concatenate(hist)
        blocks.append(np.sqrt(counts / max(counts.sum(), 1)))
    return np.concatenate(blocks)


def images(path):
    return np.stack([describe(p) for p in sorted((path / "images").glob("*.png"))])


def predict(train, test):
    owners = json.loads((train / "owners.json").read_text())
    captions = json.loads((train / "input/captions.json").read_text())
    vocab = TfidfVectorizer(min_df=5, stop_words="english", dtype=np.float32)
    texts = vocab.fit_transform(captions)
    # Average the five independently normalized descriptions of each image.
    row = np.arange(len(owners))
    pool = csr_matrix((np.ones(len(row), dtype=np.float32), (owners, row)))
    targets = (pool @ texts).toarray() / 5
    targets -= targets.mean(axis=0)
    queries = vocab.transform(json.loads((test / "captions.json").read_text()))

    x = images(train / "input")
    y = images(test)
    mu = x.mean(axis=0)
    x, y = normalize(x - mu), normalize(y - mu)
    kernel = np.exp((x @ x.T) - 1)
    kernel.flat[::len(x) + 1] += 0.5
    weights = solve(kernel, targets, assume_a="pos", check_finite=False)
    pred = np.exp((y @ x.T) - 1) @ weights
    scores = (queries @ normalize(pred).T).T
    # Calibrate variation in similarities across queries using the unlabeled pool.
    for axis in (1, 0):
        scores -= scores.mean(axis=axis, keepdims=True)
        scores /= np.maximum(scores.std(axis=axis, keepdims=True), 1e-5)
    return scores


if __name__ == "__main__":
    test = Path(os.environ.get("TEST_DIR", "/data/test"))
    scores = predict(Path("/data/train"), test)
    np.save("/output/scores.npy", scores, allow_pickle=False)
