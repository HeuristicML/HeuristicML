import json
import os
import sys
import time
import numpy as np

from pipeline_models import run_retrieval_and_ranking
from eval_metrics import compute_recalls, format_recalls

KERNEL_NAMES = [
    "color_global", "texture_gist", "hog_global",
    "dsift_gray_full", "dsift_gray_fgbg", "dsift_gray_spm",
    "dsift_opp_full", "dsift_opp_fgbg", "dsift_opp_spm",
    "patch_full", "patch_fgbg", "patch_spm",
    "bovw_opp_cos", "bovw_opp_l1",
    "rgb_sift_full", "rgb_sift_fgbg", "rgb_sift_spm",
    "rich_patch_full", "rich_patch_fgbg", "rich_patch_spm",
    "bovw_patch_cos", "bovw_patch_l1",
]


def main():
    t0 = time.time()
    k_dir = sys.argv[1]
    with open(os.path.join(k_dir, "meta.json")) as f:
        meta = json.load(f)
    n_tr = int(meta["n_tr"])
    n_te = int(meta["n_te"])
    tr_caps = meta["tr_caps"]
    tr_own = np.array(meta["tr_own"], dtype=np.int64)
    te_caps = meta["te_caps"]

    def load_k(nm):
        G = np.load(os.path.join(k_dir, f"{nm}.npy"))
        return G[:n_tr, :n_tr].astype(np.float32), G[n_tr:, :n_tr].astype(np.float32)

    S_final, diag = run_retrieval_and_ranking(
        load_k, KERNEL_NAMES, tr_caps, tr_own, te_caps, n_tr, n_te, seed=42, verbose=True
    )

    assert S_final.shape == (n_te, len(te_caps)), f"Bad shape: {S_final.shape}"
    assert np.all(np.isfinite(S_final)), "Non-finite scores!"
    os.makedirs("/output", exist_ok=True)
    np.save("/output/scores.npy", S_final.astype(np.float32))
    print(f"[stage2] Saved /output/scores.npy shape={S_final.shape} dtype=float32 finite=True elapsed={time.time()-t0:.1f}s", flush=True)

    use_dev = os.environ.get("USE_DEV", "1") == "1"
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    if not use_dev and os.path.exists("/data/dev/owners.json") and os.path.realpath(test_dir) == os.path.realpath("/data/dev/input"):
        with open("/data/dev/owners.json") as f:
            dv_own = np.array(json.load(f), dtype=np.int64)
        for k in ["S0", "S_pre_div", "S_crowd", "S_final"]:
            print(f"  DEV {k:10s}: {format_recalls(compute_recalls(diag[k], dv_own))}", flush=True)


if __name__ == "__main__":
    main()
