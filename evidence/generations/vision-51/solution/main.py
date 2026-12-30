import os
import time

import numpy as np

from model import ModelConfig, ImageTextRetrievalModel


def main() -> None:
    start_time = time.time()
    base_dir = "/data"

    # Decide which labelled splits to use for training.
    # For fair development evaluation, set USE_DEV_IN_TRAINING=0 so that
    # dev labels are not used during fitting. For the final test run it is
    # acceptable to use both train and dev splits.
    use_dev = os.environ.get("USE_DEV_IN_TRAINING", "1") == "1"
    train_splits = ["train"] + (["dev"] if use_dev else [])

    test_dir = os.environ.get("TEST_DIR", "/data/test")
    images_dir = os.path.join(test_dir, "images")
    captions_path = os.path.join(test_dir, "captions.json")

    cfg = ModelConfig()
    model = ImageTextRetrievalModel(cfg)

    print(f"Training on splits: {train_splits}")
    model.fit(base_dir, train_splits)
    print(f"Training done in {time.time() - start_time:.1f} s")

    print(f"Embedding test data from {test_dir}")
    scores = model.compute_scores(images_dir, captions_path)
    print("Scores shape:", scores.shape)

    os.makedirs("/output", exist_ok=True)
    np.save("/output/scores.npy", scores.astype(np.float32))
    print("Saved /output/scores.npy")
    print(f"Total time: {time.time() - start_time:.1f} s")


if __name__ == "__main__":
    main()
