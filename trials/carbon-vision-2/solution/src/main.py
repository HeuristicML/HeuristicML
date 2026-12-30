import os
import time
import json
import numpy as np
from scipy import linalg

from vision import fit_and_compute_visual_grams
from features_text import (
    group_text,
    build_raw_text_matrices,
    build_multiview_text_kernels_and_bm25,
)
from models import (
    center_kernels,
    solve_cka_mkl_weights,
    combine_visual_kernels,
    solve_dual_ridge_pair,
    solve_full_kcca,
)
from inference import (
    zscore_normalize,
    closed_gallery_coherence_and_bracket_mmr,
)


def list_sorted_pngs(img_dir: str) -> list[str]:
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    return [os.path.join(img_dir, f) for f in files]


def main():
    t0 = time.time()
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    real_test = os.path.realpath(test_dir)
    real_dev = os.path.realpath("/data/dev")

    use_dev_in_train = (
        os.path.exists("/data/dev/owners.json")
        and not (real_test == real_dev or real_test.startswith(real_dev + os.sep))
    )
    print(f"[main] TEST_DIR={test_dir} | use_dev_in_train={use_dev_in_train}")

    tr_paths = list_sorted_pngs("/data/train/input/images")
    with open("/data/train/input/captions.json", "r", encoding="utf-8") as f:
        tr_caps = json.load(f)
    with open("/data/train/owners.json", "r", encoding="utf-8") as f:
        tr_owners = np.asarray(json.load(f), dtype=np.int64)
    n_tr_imgs = len(tr_paths)

    if use_dev_in_train:
        dev_paths = list_sorted_pngs("/data/dev/input/images")
        with open("/data/dev/input/captions.json", "r", encoding="utf-8") as f:
            dev_caps = json.load(f)
        with open("/data/dev/owners.json", "r", encoding="utf-8") as f:
            dev_owners = np.asarray(json.load(f), dtype=np.int64)
        tr_paths = tr_paths + dev_paths
        tr_caps = tr_caps + dev_caps
        tr_owners = np.concatenate([tr_owners, dev_owners + n_tr_imgs])
        n_tr_imgs = len(tr_paths)

    te_paths = list_sorted_pngs(os.path.join(test_dir, "images"))
    with open(os.path.join(test_dir, "captions.json"), "r", encoding="utf-8") as f:
        te_caps = json.load(f)

    # 1. Fit PCA + Diagonal-GMM Fisher codebooks and compute flip-invariant 9-stream visual Gram matrices
    kc_tr_d, kc_te_d = fit_and_compute_visual_grams(
        tr_paths,
        te_paths,
        n_sample_imgs=900,
        joint_k=160,
        csift_k=128,
        col_k=128,
        sift_k=128,
        n_workers=4,
        seed=42,
    )
    t1 = time.time()
    print(f"[main] Visual 9-stream Fisher+Zoom+ColorSIFT+Pyramid Grams ({n_tr_imgs} tr, {len(te_paths)} te) built in {t1-t0:.1f}s")

    # 2. Raw multi-granularity text TF-IDF (word 1..3 + char_wb 3..5 + skip-2/3 pairs)
    x_all_tr, x_all_te = build_raw_text_matrices(tr_caps, te_caps)
    g_all_tr = group_text(x_all_tr, tr_owners, n_tr_imgs)
    kt_raw_tr, kt_raw_te = center_kernels((g_all_tr @ g_all_tr.T).toarray(), (x_all_te @ g_all_tr.T).toarray())

    # 3. Closed-form Centered Kernel Target Alignment (CKA-MKL) + 5-Stream Fisher Object Kernel
    w_cka = solve_cka_mkl_weights(kc_tr_d, kt_raw_tr, reg_ratio=0.08)
    ki_tr, ki_te = combine_visual_kernels(kc_tr_d, kc_te_d, w_cka)

    w_ifv5 = {
        "joint_ifv": 0.28,
        "fg_zoom_ifv": 0.22,
        "csift_ifv": 0.18,
        "col_ifv": 0.16,
        "sift_ifv": 0.16,
    }
    ki_ifv_tr, ki_ifv_te = combine_visual_kernels(kc_tr_d, kc_te_d, w_ifv5)

    # 4. Multi-view Visually-Grounded Excess-R^2 + PLDA + Cross-Caption SPPMI-SVD + BM25 Text Engine
    kt_comb_tr, kt_comb_te, k_bm_tr_te, sim_tt = build_multiview_text_kernels_and_bm25(
        tr_caps,
        te_caps,
        tr_owners,
        n_tr_imgs,
        x_all_tr,
        x_all_te,
        kt_raw_tr,
        kt_raw_te,
        ki_tr,
        center_kernels,
    )
    t2 = time.time()
    print(f"[main] 4-View Text Subspaces (Excess-R2, PLDA, SPPMI, BM25) built in {t2-t1:.1f}s")

    # 5. Cross-modal statistical models (Cholesky Dual Ridge + Dual Full KCCA + Specialist Fisher Streams + BM25)
    s_i2t_c, s_t2i_c, cho_ic, cho_tc = solve_dual_ridge_pair(
        ki_tr, ki_te, kt_comb_tr, kt_comb_te, reg_i=0.85, reg_t=1.15
    )
    s_i2t_f, s_t2i_f, cho_if, _ = solve_dual_ridge_pair(
        ki_ifv_tr, ki_ifv_te, kt_comb_tr, kt_comb_te, reg_i=0.85, reg_t=1.15
    )

    s_kcca_c = solve_full_kcca(
        ki_tr, ki_te, kt_comb_tr, kt_comb_te, kappa_i=2.0, kappa_t=1.8, n_components=680, eig_power=0.70
    )
    s_kcca_f = solve_full_kcca(
        ki_ifv_tr, ki_ifv_te, kt_comb_tr, kt_comb_te, kappa_i=1.6, kappa_t=1.5, n_components=550, eig_power=0.68
    )

    s_bm25 = (
        0.65 * (ki_te @ linalg.cho_solve(cho_ic, k_bm_tr_te, check_finite=False))
        + 0.35 * (ki_ifv_te @ linalg.cho_solve(cho_if, k_bm_tr_te, check_finite=False))
    ).astype(np.float64)

    s_specs = []
    for sp_name, sp_reg in [
        ("joint_ifv", 1.1),
        ("fg_zoom_ifv", 1.1),
        ("csift_ifv", 1.1),
        ("col_ifv", 1.1),
        ("sift_ifv", 1.3),
    ]:
        d_sp = np.float32(n_tr_imgs / np.trace(kc_tr_d[sp_name]))
        ks_tr = kc_tr_d[sp_name] * d_sp
        ks_te = kc_te_d[sp_name] * d_sp
        cis, lis = linalg.cho_factor(
            ks_tr + np.float32(sp_reg) * np.eye(n_tr_imgs, dtype=np.float32), lower=True, check_finite=False
        )
        si1 = (ks_te @ linalg.cho_solve((cis, lis), kt_comb_te.T, check_finite=False)).astype(np.float64)
        si2 = (kt_comb_te @ linalg.cho_solve(cho_tc, ks_te.T, check_finite=False)).T.astype(np.float64)
        s_specs.append(0.5 * zscore_normalize(si1) + 0.5 * zscore_normalize(si2))

    t3 = time.time()
    print(f"[main] Cross-modal Cholesky Ridge + 2xKCCA + Specialists + BM25 solved in {t3-t2:.1f}s")

    s_ens = (
        0.19 * zscore_normalize(s_i2t_c)
        + 0.21 * zscore_normalize(s_t2i_c)
        + 0.08 * zscore_normalize(s_i2t_f)
        + 0.08 * zscore_normalize(s_t2i_f)
        + 0.16 * zscore_normalize(s_kcca_c)
        + 0.10 * zscore_normalize(s_kcca_f)
        + 0.08 * zscore_normalize(s_bm25)
        + 0.025 * zscore_normalize(s_specs[0])
        + 0.025 * zscore_normalize(s_specs[1])
        + 0.020 * zscore_normalize(s_specs[2])
        + 0.015 * zscore_normalize(s_specs[3])
        + 0.015 * zscore_normalize(s_specs[4])
    )

    scores = closed_gallery_coherence_and_bracket_mmr(s_ens, sim_tt).astype(np.float64)
    if not np.all(np.isfinite(scores)):
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)

    out_path = "/output/scores.npy"
    np.save(out_path, scores)
    t4 = time.time()
    print(f"[main] Saved finite {scores.shape} {scores.dtype} scores to {out_path} in total {t4-t0:.1f}s")


if __name__ == "__main__":
    main()
