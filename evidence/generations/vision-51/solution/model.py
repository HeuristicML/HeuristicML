from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.decomposition import PCA

from features import extract_image_features_for_dir
from text_features import TextVectorizerLSA
from cca import LinearCCA


@dataclass
class ModelConfig:
    img_max_size: int = 128  # passed through features module implicitly
    img_pca_dim: int = 384
    text_max_features: int = 20000
    text_lsa_dim: int = 1024
    cca_dim: int = 256
    reg_x: float = 1e-3
    reg_y: float = 1e-3
    random_state: int = 0
    n_jobs: int = 4


class ImageTextRetrievalModel:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.text_vec = TextVectorizerLSA(
            max_features=config.text_max_features,
            n_components=config.text_lsa_dim,
            random_state=config.random_state,
        )
        self.img_pca = PCA(
            n_components=config.img_pca_dim,
            svd_solver="randomized",
            whiten=False,
            random_state=config.random_state,
        )
        self.cca = LinearCCA(
            n_components=config.cca_dim,
            reg_x=config.reg_x,
            reg_y=config.reg_y,
            scale_by_corr=True,
            l2_normalize=True,
        )

    # ---------------------- Training helpers ----------------------

    def _load_split(self, base_dir: str, split: str) -> tuple[np.ndarray, List[str], np.ndarray]:
        """Load images, captions and owner indices for one split.

        Returns (image_features, captions_list, owner_indices_global_unoffset).
        The owners are still 0-based indices *within* the split's images; the
        caller is responsible for applying any global offset.
        """
        input_dir = os.path.join(base_dir, split, "input")
        images_dir = os.path.join(input_dir, "images")
        captions_path = os.path.join(input_dir, "captions.json")
        owners_path = os.path.join(base_dir, split, "owners.json")

        with open(captions_path, "r", encoding="utf-8") as f:
            captions = json.load(f)
        with open(owners_path, "r", encoding="utf-8") as f:
            owners = np.array(json.load(f), dtype=np.int64)

        img_feats = extract_image_features_for_dir(images_dir, n_jobs=self.config.n_jobs)
        if img_feats.shape[0] == 0:
            raise RuntimeError(f"No images found in {images_dir}")
        if owners.max() >= img_feats.shape[0]:
            raise RuntimeError(
                f"Owners index out of range for split {split}: max owner {owners.max()} >= num images {img_feats.shape[0]}"
            )
        if len(captions) != owners.shape[0]:
            raise RuntimeError(
                f"Mismatch between number of captions and owners in split {split}: {len(captions)} vs {owners.shape[0]}"
            )
        return img_feats, captions, owners

    def fit(self, base_dir: str, train_splits: Sequence[str]) -> None:
        """Fit the full pipeline on the given training splits.

        Each split must have the Flickr-style layout under base_dir.
        """
        # 1) Load all splits, stack images and captions, and compute global owners
        img_feats_list: List[np.ndarray] = []
        all_captions: List[str] = []
        all_owners_global: List[np.ndarray] = []

        img_offset = 0
        for split in train_splits:
            img_feats_split, captions_split, owners_split = self._load_split(base_dir, split)
            n_img = img_feats_split.shape[0]
            img_feats_list.append(img_feats_split)

            all_captions.extend(captions_split)
            all_owners_global.append(owners_split + img_offset)

            img_offset += n_img

        img_feats_all = np.vstack(img_feats_list).astype(np.float32)
        owners_all = np.concatenate(all_owners_global).astype(np.int64)
        assert len(all_captions) == owners_all.shape[0]

        # 2) Text features: TF–IDF + LSA on all training captions
        cap_feats_all = self.text_vec.fit_transform(all_captions)  # (n_caps, text_lsa_dim)

        # 3) Image dimensionality reduction via PCA
        img_pca_all = self.img_pca.fit_transform(img_feats_all).astype(np.float32)

        # 4) Build paired matrices for CCA: one row per caption–image pair
        X_pairs = img_pca_all[owners_all]  # (n_caps, img_pca_dim)
        Y_pairs = cap_feats_all  # (n_caps, text_lsa_dim)

        # 5) CCA mapping into joint space
        self.cca.fit(X_pairs, Y_pairs)

    # ---------------------- Embedding and scoring ----------------------

    def embed_images_dir(self, images_dir: str) -> np.ndarray:
        img_feats = extract_image_features_for_dir(images_dir, n_jobs=self.config.n_jobs)
        img_pca = self.img_pca.transform(img_feats).astype(np.float32)
        return self.cca.transform_x(img_pca)

    def embed_captions(self, captions: List[str]) -> np.ndarray:
        cap_feats = self.text_vec.transform(captions)
        return self.cca.transform_y(cap_feats)

    def compute_scores(self, images_dir: str, captions_path: str) -> np.ndarray:
        with open(captions_path, "r", encoding="utf-8") as f:
            captions = json.load(f)
        Z_img = self.embed_images_dir(images_dir)  # (n_img, k)
        Z_cap = self.embed_captions(captions)      # (n_cap, k)
        scores = Z_img @ Z_cap.T
        return scores.astype(np.float32)
