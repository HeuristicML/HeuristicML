import json
import numpy as np

from model import ModelConfig, ImageTextRetrievalModel


def compute_recalls(scores: np.ndarray, owners: np.ndarray, ks=(1, 5, 10)):
    n_images, n_caps = scores.shape
    assert owners.shape[0] == n_caps

    # Pre-compute, for each image, the list of its caption indices
    caps_for_image = [[] for _ in range(n_images)]
    for j, img_idx in enumerate(owners):
        caps_for_image[img_idx].append(j)

    # Image -> text
    recalls_i2t = {}
    # argsort in descending order
    ranked_caps = np.argsort(-scores, axis=1)  # shape (n_images, n_caps)
    for k in ks:
        hits = 0
        topk = ranked_caps[:, :k]
        for i in range(n_images):
            correct = set(caps_for_image[i])
            if not correct:
                continue
            if any(c in correct for c in topk[i]):
                hits += 1
        recalls_i2t[k] = 100.0 * hits / n_images

    # Text -> image
    recalls_t2i = {}
    ranked_imgs = np.argsort(-scores, axis=0)  # shape (n_images, n_caps)
    for k in ks:
        hits = 0
        topk = ranked_imgs[:k, :]
        for j in range(n_caps):
            correct_img = owners[j]
            column_topk = topk[:, j]
            if correct_img in column_topk:
                hits += 1
        recalls_t2i[k] = 100.0 * hits / n_caps

    return recalls_i2t, recalls_t2i


def main():
    base_dir = "/data"
    cfg = ModelConfig()
    model = ImageTextRetrievalModel(cfg)

    print("Fitting model on train split only (no dev labels)...")
    model.fit(base_dir, ["train"])

    dev_input = f"{base_dir}/dev/input"
    images_dir = f"{dev_input}/images"
    captions_path = f"{dev_input}/captions.json"

    with open(f"{base_dir}/dev/owners.json", "r", encoding="utf-8") as f:
        owners = np.array(json.load(f), dtype=np.int64)

    print("Computing scores on dev...")
    scores = model.compute_scores(images_dir, captions_path)

    print("Scores shape:", scores.shape)
    r_i2t, r_t2i = compute_recalls(scores, owners)

    ks = [1, 5, 10]
    print("Image->Text recalls:")
    for k in ks:
        print(f"  R@{k}: {r_i2t[k]:.2f}%")
    print("Text->Image recalls:")
    for k in ks:
        print(f"  R@{k}: {r_t2i[k]:.2f}%")

    all_vals = [r_i2t[k] for k in ks] + [r_t2i[k] for k in ks]
    mean_all = sum(all_vals) / len(all_vals)
    print(f"Mean recall over 6 metrics: {mean_all:.2f}%")


if __name__ == "__main__":
    main()
