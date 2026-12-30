import json
import numpy as np


def compute_recalls(scores: np.ndarray, owners_list) -> dict:
    """
    Compute exact bidirectional recall@1,5,10 (%) and equal-weighted mean recall (%).
    Larger scores indicate stronger match; ties favor smaller candidate index
    (enforced via stable sort on -scores).
    """
    scores = np.asarray(scores)
    owners = np.asarray(owners_list, dtype=np.int64)
    n_img, n_cap = scores.shape
    assert owners.shape == (n_cap,), f"Expected owners len {n_cap}, got {owners.shape}"
    assert np.all(np.isfinite(scores)), "Non-finite values in scores!"

    # Image-to-Text: row i hits at K if at least one of its 5 captions appears in row i's top K
    i2t_order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    top_owners = owners[i2t_order]  # (n_img, 10)
    img_ids = np.arange(n_img, dtype=np.int64)[:, None]

    i2t_r1 = 100.0 * float(np.mean(np.any(top_owners[:, :1] == img_ids, axis=1)))
    i2t_r5 = 100.0 * float(np.mean(np.any(top_owners[:, :5] == img_ids, axis=1)))
    i2t_r10 = 100.0 * float(np.mean(np.any(top_owners[:, :10] == img_ids, axis=1)))

    # Text-to-Image: col j hits at K if its owner image appears in col j's top K
    t2i_order = np.argsort(-scores, axis=0, kind="stable")[:10, :]  # (10, n_cap)
    owner_row = owners[None, :]

    t2i_r1 = 100.0 * float(np.mean(np.any(t2i_order[:1, :] == owner_row, axis=0)))
    t2i_r5 = 100.0 * float(np.mean(np.any(t2i_order[:5, :] == owner_row, axis=0)))
    t2i_r10 = 100.0 * float(np.mean(np.any(t2i_order[:10, :] == owner_row, axis=0)))

    mean_recall = (i2t_r1 + i2t_r5 + i2t_r10 + t2i_r1 + t2i_r5 + t2i_r10) / 6.0
    return {
        "mean_recall": mean_recall,
        "i2t_r1": i2t_r1,
        "i2t_r5": i2t_r5,
        "i2t_r10": i2t_r10,
        "t2i_r1": t2i_r1,
        "t2i_r5": t2i_r5,
        "t2i_r10": t2i_r10,
    }


if __name__ == "__main__":
    import sys
    scores_path = sys.argv[1] if len(sys.argv) > 1 else "/output/scores.npy"
    owners_path = sys.argv[2] if len(sys.argv) > 2 else "/data/dev/owners.json"
    sc = np.load(scores_path)
    with open(owners_path, "r", encoding="utf-8") as f:
        ow = json.load(f)
    res = compute_recalls(sc, ow)
    print(
        f"MeanRecall: {res['mean_recall']:.3f}% | "
        f"I2T R@1/5/10: {res['i2t_r1']:.2f} / {res['i2t_r5']:.2f} / {res['i2t_r10']:.2f} | "
        f"T2I R@1/5/10: {res['t2i_r1']:.2f} / {res['t2i_r5']:.2f} / {res['t2i_r10']:.2f}"
    )
