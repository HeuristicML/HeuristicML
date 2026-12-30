import numpy as np


def compute_recalls(scores: np.ndarray, owners: np.ndarray):
    """
    scores: (N_img, N_cap) float array; higher = stronger match.
            Ties favor smaller candidate index.
    owners: (N_cap,) int array in [0, N_img), owner image for each caption.
    Returns dict with i2t_r1, i2t_r5, i2t_r10, t2i_r1, t2i_r5, t2i_r10, mean.
    """
    scores = np.asarray(scores)
    owners = np.asarray(owners, dtype=np.int64)
    n_img, n_cap = scores.shape
    assert owners.shape == (n_cap,), f"owners shape {owners.shape} != ({n_cap},)"
    assert np.all(np.isfinite(scores)), "non-finite scores!"

    # Build owner lookup for I2T
    # Ties favor smaller index => stable sort of (-scores) puts smaller index first on ties.
    # For efficiency: check exact rank by counting strictly greater + equal-with-smaller-index.
    # Since N_img=1000, N_cap=5000, fast exact rank computation:
    # Actually argsort stable on (1000, 5000) takes ~0.08s!
    i2t_order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    i2t_hits = np.zeros(3, dtype=np.int64)
    ks = (1, 5, 10)
    # Row i hits if any top-k caption j has owners[j] == i
    top_owners = owners[i2t_order]  # (n_img, 10)
    row_ids = np.arange(n_img)[:, None]
    matches = (top_owners == row_ids)  # (n_img, 10)
    for ki, k in enumerate(ks):
        i2t_hits[ki] = np.any(matches[:, :k], axis=1).sum()

    # T2I: for each caption j, rank images by (-scores[:, j]), ties favor smaller index
    t2i_order = np.argsort(-scores, axis=0, kind="stable")[:10, :]  # (10, n_cap)
    t2i_matches = (t2i_order == owners[None, :])  # (10, n_cap)
    t2i_hits = np.zeros(3, dtype=np.int64)
    for ki, k in enumerate(ks):
        t2i_hits[ki] = np.any(t2i_matches[:k, :], axis=0).sum()

    res = {
        "i2t_r1": 100.0 * i2t_hits[0] / n_img,
        "i2t_r5": 100.0 * i2t_hits[1] / n_img,
        "i2t_r10": 100.0 * i2t_hits[2] / n_img,
        "t2i_r1": 100.0 * t2i_hits[0] / n_cap,
        "t2i_r5": 100.0 * t2i_hits[1] / n_cap,
        "t2i_r10": 100.0 * t2i_hits[2] / n_cap,
    }
    res["mean"] = float(np.mean(list(res.values())))
    return res


def format_metrics(res: dict) -> str:
    return (
        f"I2T R@1={res['i2t_r1']:.2f} R@5={res['i2t_r5']:.2f} R@10={res['i2t_r10']:.2f} | "
        f"T2I R@1={res['t2i_r1']:.2f} R@5={res['t2i_r5']:.2f} R@10={res['t2i_r10']:.2f} | "
        f"MEAN={res['mean']:.2f}"
    )


def compute_csls(sim: np.ndarray, k_row: int = 10, k_col: int = 10, alpha_row: float = 0.5, alpha_col: float = 0.5) -> np.ndarray:
    """Closed-form CSLS hubness normalization."""
    sim = sim.astype(np.float32, copy=False)
    kr = min(k_row, sim.shape[1])
    kc = min(k_col, sim.shape[0])
    # Top-k mean per row (image)
    r_part = np.partition(sim, sim.shape[1] - kr, axis=1)[:, -kr:]
    r_mean = r_part.mean(axis=1, keepdims=True)
    # Top-k mean per col (caption)
    c_part = np.partition(sim, sim.shape[0] - kc, axis=0)[-kc:, :]
    c_mean = c_part.mean(axis=0, keepdims=True)
    return sim - alpha_row * r_mean - alpha_col * c_mean


def cluster_purity_stats(assign: np.ndarray, owners: np.ndarray):
    """Given caption->cluster assign (n_cap,) with 5 per cluster, report purity & pairwise P/R/F1."""
    assign = np.asarray(assign)
    owners = np.asarray(owners)
    n_cap = len(owners)
    # Pairwise same-cluster vs same-owner
    from collections import Counter
    clusters = {}
    for j, c in enumerate(assign):
        clusters.setdefault(int(c), []).append(int(owners[j]))
    tp = 0
    fp = 0
    purities = []
    exact5 = 0
    for c, ows in clusters.items():
        cnt = Counter(ows)
        m = max(cnt.values())
        purities.append(m / len(ows))
        if m == 5 and len(ows) == 5:
            exact5 += 1
        for v in cnt.values():
            tp += v * (v - 1) // 2
        fp += len(ows) * (len(ows) - 1) // 2 - sum(v * (v - 1) // 2 for v in cnt.values())
    n_img = len(set(owners.tolist()))
    total_pos = n_img * 10  # 5 choose 2
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, total_pos)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {
        "n_clusters": len(clusters),
        "mean_purity": float(np.mean(purities)),
        "exact_5_of_5": exact5,
        "pair_prec": prec,
        "pair_rec": rec,
        "pair_f1": f1,
        "tp": tp,
        "fp": fp,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    owners = np.repeat(np.arange(1000), 5)
    rng.shuffle(owners)
    s = np.zeros((1000, 5000), dtype=np.float32)
    s[owners, np.arange(5000)] = 1.0
    print("Oracle:", format_metrics(compute_recalls(s, owners)))
    s_rand = rng.standard_normal((1000, 5000)).astype(np.float32)
    print("Random:", format_metrics(compute_recalls(s_rand, owners)))
