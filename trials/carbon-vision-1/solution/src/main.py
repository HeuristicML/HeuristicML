import os
import json
import time
import numpy as np

from src.vision import (
    extract_raw_visual_features,
    DualFisherEncoderModel,
    get_patch_grid_coords,
    get_sift_grid_coords,
)
from src.text import MultiViewTextProcessor
from src.models import (
    ModalityKernelBuilder,
    build_text_kernels,
    CrossModalRetrievalSuite,
)
from src.gallery import joint_gallery_inference


def count_png_images(img_dir: str) -> int:
    files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    n = len(files)
    for i in range(n):
        p = os.path.join(img_dir, f"{i:04d}.png")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected indexed image missing at index {i}")
    return n


def load_labeled_split(split_dir: str):
    img_dir = os.path.join(split_dir, "input", "images")
    cap_path = os.path.join(split_dir, "input", "captions.json")
    own_path = os.path.join(split_dir, "owners.json")
    n_img = count_png_images(img_dir)
    with open(cap_path, "r", encoding="utf-8") as f:
        captions = json.load(f)
    with open(own_path, "r", encoding="utf-8") as f:
        owners = np.asarray(json.load(f), dtype=np.int32)
    return img_dir, n_img, captions, owners


def concat_raw_visual(raw_list: list) -> dict:
    keys = raw_list[0].keys()
    return {k: np.concatenate([r[k] for r in raw_list], axis=0) for k in keys}


def main():
    t_start = time.time()
    np.random.seed(42)

    test_dir = os.environ.get("TEST_DIR", "/data/test")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    real_test = os.path.realpath(test_dir)
    real_dev = os.path.realpath("/data/dev")
    real_dev_in = os.path.realpath("/data/dev/input")

    # Strictly exclude /data/dev from training whenever evaluating on /data/dev/input
    is_dev_eval = (real_test == real_dev_in) or real_test.startswith(real_dev + os.sep)
    force_train_only = os.environ.get("TRAIN_ONLY", "0") == "1"
    use_dev_in_fit = (not is_dev_eval) and (not force_train_only) and os.path.exists("/data/dev/owners.json")

    print(f"[main] Starting v2 pipeline | is_dev_eval={is_dev_eval} | use_dev_in_fit={use_dev_in_fit}")

    # 1. Load training data (6,000 train images, or 7,000 train+dev images for final test inference)
    tr_img_dir, n_tr, tr_caps, tr_owners = load_labeled_split("/data/train")
    t0 = time.time()
    raw_tr = extract_raw_visual_features(tr_img_dir, n_tr, use_sift=True, n_workers=4)

    if use_dev_in_fit:
        dv_img_dir, n_dv, dv_caps, dv_owners = load_labeled_split("/data/dev")
        raw_dv = extract_raw_visual_features(dv_img_dir, n_dv, use_sift=True, n_workers=4)
        raw_train = concat_raw_visual([raw_tr, raw_dv])
        train_captions = tr_caps + dv_caps
        train_owners = np.concatenate([tr_owners, dv_owners + n_tr], axis=0)
        n_train_images = n_tr + n_dv
        del raw_tr, raw_dv
    else:
        raw_train = raw_tr
        train_captions = tr_caps
        train_owners = tr_owners
        n_train_images = n_tr

    # 2. Extract test visual features & load test captions
    te_img_dir = os.path.join(test_dir, "images")
    te_cap_path = os.path.join(test_dir, "captions.json")
    n_test_images = count_png_images(te_img_dir)
    with open(te_cap_path, "r", encoding="utf-8") as f:
        test_captions = json.load(f)
    n_test_captions = len(test_captions)

    raw_test = extract_raw_visual_features(te_img_dir, n_test_images, use_sift=True, n_workers=4)
    print(f"[main] Raw visual extraction ({n_train_images} train + {n_test_images} test) done in {time.time()-t0:.1f}s")

    # 3. Fit Closed-Form PCA + Dual-Granularity Diagonal GMM EM + Improved Fisher Vectors
    t1 = time.time()
    patch_coords = get_patch_grid_coords()
    fv_patch_enc = DualFisherEncoderModel(
        pca_dim=22, n_gmm_global=64, n_gmm_spatial=22, spatial_second_order=True, whiten_power=0.35, seed=42
    )
    fv_patch_enc.fit(raw_train["patches"])
    raw_train["fv_patch"] = fv_patch_enc.transform(raw_train["patches"], patch_coords)
    raw_test["fv_patch"] = fv_patch_enc.transform(raw_test["patches"], patch_coords)
    del raw_train["patches"], raw_test["patches"]

    sift_coords = get_sift_grid_coords()
    fv_sift_enc = DualFisherEncoderModel(
        pca_dim=48, n_gmm_global=64, n_gmm_spatial=20, spatial_second_order=False, whiten_power=0.30, seed=43
    )
    fv_sift_enc.fit(raw_train["sift"])
    raw_train["fv_sift"] = fv_sift_enc.transform(raw_train["sift"], sift_coords)
    raw_test["fv_sift"] = fv_sift_enc.transform(raw_test["sift"], sift_coords)
    del raw_train["sift"], raw_test["sift"]
    print(f"[main] DualFisher GMM-EM + encoding done in {time.time()-t1:.1f}s")

    # 4. Fit Multi-View Statistical Text Representations + Sibling-Caption Paraphrase Subspace
    t2 = time.time()
    text_proc = MultiViewTextProcessor(reg_sibling=18.0, n_sibling_dims=1200, sibling_power=1.25)
    tr_txt = text_proc.fit_transform_train(train_captions, train_owners, n_train_images)
    te_txt = text_proc.transform_test(test_captions)
    print(f"[main] Multi-view text + Sibling-Subspace done in {time.time()-t2:.1f}s")

    # 5. Build 9-Modality Full & Specialist Visual Kernels + Mean & RMS Text Kernels
    t3 = time.time()
    vis_kb = ModalityKernelBuilder()
    K_X_tr, K_Xfv_tr = vis_kb.fit_compute_train_kernels(raw_train)
    K_X_te, K_Xfv_te = vis_kb.compute_test_kernels(raw_test)
    del raw_train, raw_test

    K_Ym_tr, K_Yr_tr = build_text_kernels(tr_txt)
    K_Ym_te, K_Yr_te, K_CC_test = build_text_kernels(tr_txt, te_txt)
    print(f"[main] Multi-modality kernels computed in {time.time()-t3:.1f}s")

    # 6. Fit 5-Family Cross-Modal Statistical Retrieval Suite
    t4 = time.time()
    suite = CrossModalRetrievalSuite(max_eigs=2800)
    suite.fit(
        K_X=K_X_tr,
        K_X_fv=K_Xfv_tr,
        K_Ym=K_Ym_tr,
        K_Yr=K_Yr_tr,
        tr_txt=tr_txt,
        cho_L_comb=text_proc.cho_L_comb,
        uni_idf=text_proc.vec_uni.idf,
        bi_idf=text_proc.vec_bi.idf,
    )
    model_scores = suite.predict_individual_models(
        K_X_te=K_X_te,
        K_Xfv_te=K_Xfv_te,
        K_Ym_te=K_Ym_te,
        K_Yr_te=K_Yr_te,
        te_txt=te_txt,
    )
    print(f"[main] 5-Family Cross-Modal models fit + predict done in {time.time()-t4:.1f}s")

    # 7. Joint Gallery Inference (Per-Family DualLSE + Paraphrase QE + 5-Family Consensus Vickrey)
    t5 = time.time()
    final_scores = joint_gallery_inference(
        model_scores=model_scores,
        K_CC_test=K_CC_test,
        alpha_cc=0.22,
        k_cc=6,
        vickrey_weight=0.55,
    )
    print(f"[main] Joint gallery inference done in {time.time()-t5:.1f}s")

    assert final_scores.shape == (n_test_images, n_test_captions), (
        f"Unexpected output shape: {final_scores.shape}"
    )
    final_scores = np.nan_to_num(final_scores, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
    assert np.all(np.isfinite(final_scores)), "Non-finite scores detected!"

    out_path = os.path.join(out_dir, "scores.npy")
    np.save(out_path, final_scores)
    print(f"[main] Saved {out_path} shape={final_scores.shape} dtype={final_scores.dtype} total_time={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
