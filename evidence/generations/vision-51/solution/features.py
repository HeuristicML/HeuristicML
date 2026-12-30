import os
from typing import List

import numpy as np
from skimage import io, color, transform
from joblib import Parallel, delayed


def _extract_single_image_feature(path: str, size: int = 128) -> np.ndarray:
    """Extract a fixed-length feature vector for one image.

    Pipeline:
    - Resize to a fixed square size (size x size).
    - Compute HSV 3D color histogram with 8x8x8 bins (L1-normalised).
    - Compute HOG descriptor on grayscale image.
    - Concatenate [color_hist, hog] and L2-normalise.
    """
    img = io.imread(path)
    if img.ndim == 2:  # grayscale
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 4:  # RGBA -> RGB
        img = img[..., :3]

    # Resize to fixed resolution for consistent HOG dimensionality
    img_resized = transform.resize(
        img,
        (size, size),
        anti_aliasing=True,
    ).astype(np.float32)

    # HSV colour histogram
    hsv = color.rgb2hsv(img_resized)
    H_bins = S_bins = V_bins = 8
    H = hsv[..., 0].ravel()
    S = hsv[..., 1].ravel()
    V = hsv[..., 2].ravel()
    hb = np.clip((H * H_bins).astype(np.int32), 0, H_bins - 1)
    sb = np.clip((S * S_bins).astype(np.int32), 0, S_bins - 1)
    vb = np.clip((V * V_bins).astype(np.int32), 0, V_bins - 1)
    idx = hb * (S_bins * V_bins) + sb * V_bins + vb
    hist = np.bincount(idx, minlength=H_bins * S_bins * V_bins).astype(np.float32)
    hist /= hist.sum() + 1e-8

    # HOG
    gray = color.rgb2gray(img_resized)
    from skimage.feature import hog  # imported lazily to avoid import at module load

    hog_feat = hog(
        gray,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        orientations=8,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    feat = np.concatenate([hist, hog_feat]).astype(np.float32)
    # L2 normalise
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat /= norm
    return feat


def extract_image_features_for_dir(images_dir: str, n_jobs: int = 4) -> np.ndarray:
    """Compute image features for all images in a directory.

    Images are processed in lexicographic filename order, which must match
    the zero-based indexing used in owners.json.
    """
    filenames = sorted(f for f in os.listdir(images_dir) if f.lower().endswith('.png'))
    paths = [os.path.join(images_dir, f) for f in filenames]

    if len(paths) == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Small helper so that it can be pickled by joblib
    def _worker(p: str) -> np.ndarray:
        return _extract_single_image_feature(p)

    feats_list: List[np.ndarray] = Parallel(n_jobs=n_jobs, batch_size=8)(
        delayed(_worker)(p) for p in paths
    )
    feats = np.stack(feats_list).astype(np.float32)
    return feats
