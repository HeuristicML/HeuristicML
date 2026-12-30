import numpy as np


def compute_recalls(scores: np.ndarray, owners: np.ndarray, ks=(1, 5, 10)):
    """Exact bidirectional retrieval recall (%) matching task specification.

    Ties favor the smaller candidate index.
    """
    scores = np.asarray(scores, dtype=np.float64)
    owners = np.asarray(owners, dtype=np.int64)
    n_img, n_cap = scores.shape
    assert owners.shape == (n_cap,)
    assert np.all(np.isfinite(scores)), "Non-finite scores!"
    max_k = max(ks)

    # Image-to-text: stable argsort descending => ties favor smaller caption index
    i2t_order = np.argsort(-scores, axis=1, kind="stable")[:, :max_k]
    i2t_hit_owners = owners[i2t_order]  # (n_img, max_k)
    img_ids = np.arange(n_img)[:, None]
    i2t_match = (i2t_hit_owners == img_ids)

    # Text-to-image: stable argsort descending => ties favor smaller image index
    t2i_order = np.argsort(-scores.T, axis=1, kind="stable")[:, :max_k]  # (n_cap, max_k)
    t2i_match = (t2i_order == owners[:, None])

    res = {}
    vals = []
    for k in ks:
        r_i2t = 100.0 * float(np.any(i2t_match[:, :k], axis=1).mean())
        res[f"i2t@{k}"] = r_i2t
        vals.append(r_i2t)
    for k in ks:
        r_t2i = 100.0 * float(np.any(t2i_match[:, :k], axis=1).mean())
        res[f"t2i@{k}"] = r_t2i
        vals.append(r_t2i)
    res["mean"] = float(np.mean(vals))
    return res


def format_recalls(res: dict) -> str:
    return (
        f"I2T R@1={res['i2t@1']:.2f} R@5={res['i2t@5']:.2f} R@10={res['i2t@10']:.2f} | "
        f"T2I R@1={res['t2i@1']:.2f} R@5={res['t2i@5']:.2f} R@10={res['t2i@10']:.2f} | "
        f"MEAN={res['mean']:.3f}"
    )


def apply_csls(S: np.ndarray, k: int = 10, alpha: float = 1.0) -> np.ndarray:
    """One-pass Cross-domain Similarity Local Scaling (hubness reduction)."""
    S = S.astype(np.float32, copy=False)
    kr = min(k, S.shape[1])
    kc = min(k, S.shape[0])
    # Mean of top-k per row and per column
    r_row = np.partition(S, S.shape[1] - kr, axis=1)[:, -kr:].mean(axis=1, keepdims=True)
    r_col = np.partition(S, S.shape[0] - kc, axis=0)[-kc:, :].mean(axis=0, keepdims=True)
    return 2.0 * S - alpha * (r_row + r_col)


def zscore_sym(S: np.ndarray, w_row: float = 0.5, w_col: float = 0.5) -> np.ndarray:
    eps = 1e-8
    Sr = (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + eps)
    Sc = (S - S.mean(axis=0, keepdims=True)) / (S.std(axis=0, keepdims=True) + eps)
    return w_row * Sr + w_col * Sc


if __name__ == "__main__":
    # Synthetic sanity check including exact tie handling
    s = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]], dtype=np.float32)
    # img 0 owns cap 1,2,3 (Wait let's give 3 per img)
    o = np.array([1, 0, 0, 0, 1, 1], dtype=np.int64)
    # img 0 tie at col 0 (owner 1) and col 1 (owner 0) -> smaller index 0 wins => MISS R@1
    # img 1 tie at col 3 (owner 0) and col 4 (owner 1) -> smaller index 3 wins => MISS R@1
    r = compute_recalls(s, o, ks=(1, 2))
    print("Tie test:", r)
    assert r["i2t@1"] == 0.0 and r["i2t@2"] == 100.0
    print("All eval_metrics checks passed!")
