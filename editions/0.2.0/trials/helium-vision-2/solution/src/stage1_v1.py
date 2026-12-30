import os
import sys
import time
import numpy as np

from extract_local_v1_fast import fit_and_extract_v1_kernels
from stage1_common import load_splits


def main():
    t0 = time.time()
    out_dir = sys.argv[1]
    _, _, _, tr_paths, _, _, te_paths, _ = load_splits()
    k1 = fit_and_extract_v1_kernels(tr_paths, te_paths, workers=4, seed=42)
    for k, v in k1.items():
        np.save(os.path.join(out_dir, f"{k}.npy"), v.astype(np.float16))
    print(f"[v1] Saved 11 kernels in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
