import os
import sys
import argparse
import time
import pickle
from typing import List, Tuple, Dict

import numpy as np
from skimage import io, color
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
import xml.etree.ElementTree as ET
import cv2

CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_IDX = {c: i + 1 for i, c in enumerate(CLASSES)}  # 0 reserved for background
IDX_TO_CLASS = {i + 1: c for i, c in enumerate(CLASSES)}

# HOG configuration
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
ORIENTATIONS = 9
PATCH_SIZE = 64  # canonical pixel size for training patches
PATCH_BLOCK = PATCH_SIZE // PIXELS_PER_CELL[0] - CELLS_PER_BLOCK[0] + 1  # 7 blocks per axis


# ---------------- XML / annotation utilities ----------------


def parse_annotation(xml_path: str) -> Dict:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    image_id = root.find("filename").text
    if image_id.lower().endswith(".jpg"):
        image_id = image_id[:-4]
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        difficult = int(obj.find("difficult").text)
        bndbox = obj.find("bndbox")
        xmin = int(float(bndbox.find("xmin").text))
        ymin = int(float(bndbox.find("ymin").text))
        xmax = int(float(bndbox.find("xmax").text))
        ymax = int(float(bndbox.find("ymax").text))
        if name not in CLASS_TO_IDX:
            continue
        objects.append({
            "name": name,
            "difficult": difficult,
            "bbox": (xmin, ymin, xmax, ymax),
        })
    return {
        "image_id": image_id,
        "width": width,
        "height": height,
        "objects": objects,
    }


def load_dataset(base_dir: str) -> List[Dict]:
    ann_dir = os.path.join(base_dir, "Annotations")
    if not os.path.isdir(ann_dir):
        return []
    xml_files = [f for f in os.listdir(ann_dir) if f.endswith(".xml")]
    records = []
    for xf in xml_files:
        rec = parse_annotation(os.path.join(ann_dir, xf))
        records.append(rec)
    return records


# ---------------- Geometry utilities ----------------


def iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 < x1 or y2 < y1:
        return 0.0
    inter = (x2 - x1 + 1) * (y2 - y1 + 1)
    a1 = (box1[2] - box1[0] + 1) * (box1[3] - box1[1] + 1)
    a2 = (box2[2] - box2[0] + 1) * (box2[3] - box2[1] + 1)
    return inter / float(a1 + a2 - inter)


# ---------------- Feature extraction ----------------


def extract_patch(img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray | None:
    xmin, ymin, xmax, ymax = box
    # Ensure coordinates within image (convert 1-based to 0-based)
    h, w = img.shape[:2]
    xmin = max(0, min(xmin - 1, w - 1))
    ymin = max(0, min(ymin - 1, h - 1))
    xmax = max(0, min(xmax - 1, w - 1))
    ymax = max(0, min(ymax - 1, h - 1))
    if xmax <= xmin or ymax <= ymin:
        return None
    patch = img[ymin:ymax + 1, xmin:xmax + 1]
    if patch.size == 0:
        return None
    # Resize to PATCH_SIZE x PATCH_SIZE using OpenCV (faster than skimage)
    patch_resized = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
    # Convert to float [0,1]
    if patch_resized.dtype != np.float32 and patch_resized.dtype != np.float64:
        patch_resized = patch_resized.astype(np.float32) / 255.0
    else:
        patch_resized = np.clip(patch_resized, 0.0, 1.0).astype(np.float32)
    return patch_resized


def compute_features(patch: np.ndarray) -> np.ndarray:
    # HOG-only features; patch is float32 in [0,1]
    if patch.ndim == 3:
        gray = color.rgb2gray(patch)
    else:
        gray = patch
    hog_feat = hog(
        gray,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        feature_vector=True,
    )
    return hog_feat.astype(np.float32)


# ---------------- Training data generation ----------------


def generate_train_samples(records: List[Dict], base_dir: str, negatives_per_image: int = 10,
                            neg_iou_thresh: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12345)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    img_dir = os.path.join(base_dir, "input")

    for rec in records:
        img_path = os.path.join(img_dir, rec["image_id"] + ".jpg")
        if not os.path.isfile(img_path):
            continue
        img = io.imread(img_path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[..., :3]
        h, w = img.shape[:2]

        # Positive samples: one per annotated object
        for obj in rec["objects"]:
            cls_name = obj["name"]
            cls_idx = CLASS_TO_IDX.get(cls_name)
            if cls_idx is None:
                continue
            box = obj["bbox"]
            patch = extract_patch(img, box)
            if patch is None:
                continue
            feat = compute_features(patch)
            X_list.append(feat)
            y_list.append(cls_idx)

        # Negative samples: random windows with low IoU to any gt box
        gt_boxes = [o["bbox"] for o in rec["objects"]]
        attempts = 0
        added_neg = 0
        max_attempts = negatives_per_image * 10
        while added_neg < negatives_per_image and attempts < max_attempts:
            attempts += 1
            # Random box size between 40x40 and min(w,h)
            bw = int(rng.integers(low=40, high=max(41, w)))
            bh = int(rng.integers(low=40, high=max(41, h)))
            bw = min(bw, w)
            bh = min(bh, h)
            x1 = int(rng.integers(low=1, high=w - bw + 2))
            y1 = int(rng.integers(low=1, high=h - bh + 2))
            x2 = x1 + bw - 1
            y2 = y1 + bh - 1
            box = (x1, y1, x2, y2)
            if gt_boxes:
                max_iou = max(iou(box, gt) for gt in gt_boxes)
                if max_iou >= neg_iou_thresh:
                    continue
            patch = extract_patch(img, box)
            if patch is None:
                continue
            feat = compute_features(patch)
            X_list.append(feat)
            y_list.append(0)  # background
            added_neg += 1

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y


# ---------------- Detector (sliding window using HOG map) ----------------


def _iou_fast(x1, y1, x2, y2, xx1, yy1, xx2, yy2) -> float:
    ix1 = max(x1, xx1)
    iy1 = max(y1, yy1)
    ix2 = min(x2, xx2)
    iy2 = min(y2, yy2)
    if ix2 < ix1 or iy2 < iy1:
        return 0.0
    inter = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
    a1 = (x2 - x1 + 1) * (y2 - y1 + 1)
    a2 = (xx2 - xx1 + 1) * (yy2 - yy1 + 1)
    return inter / float(a1 + a2 - inter)


def run_detector(model: RandomForestClassifier, test_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # Ensure all 20 files exist, even if empty
    for cls_name in CLASSES:
        open(os.path.join(output_dir, f"comp3_det_test_{cls_name}.txt"), "w").close()

    # Prepare storage for detections per class
    dets: Dict[str, List[Tuple[str, float, int, int, int, int]]] = {c: [] for c in CLASSES}

    max_side = 256
    block_stride = 2  # in HOG block units -> 16 pixel stride

    img_files = [f for f in os.listdir(test_dir) if f.lower().endswith(".jpg")]
    img_files.sort()

    for idx, fname in enumerate(img_files):
        img_id = os.path.splitext(fname)[0]
        img_path = os.path.join(test_dir, fname)
        img = io.imread(img_path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[..., :3]

        orig_h, orig_w = img.shape[:2]
        # Resize keeping aspect ratio so that max side == max_side using OpenCV
        scale = max_side / float(max(orig_h, orig_w))
        if scale < 1.0:
            new_h = int(round(orig_h * scale))
            new_w = int(round(orig_w * scale))
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            img_resized = img
            new_h, new_w = orig_h, orig_w

        # Convert to float [0,1]
        if img_resized.dtype != np.float32 and img_resized.dtype != np.float64:
            img_resized = img_resized.astype(np.float32) / 255.0
        else:
            img_resized = np.clip(img_resized, 0.0, 1.0).astype(np.float32)

        gray = color.rgb2gray(img_resized)
        # Precompute HOG map for whole image
        hog_map = hog(
            gray,
            orientations=ORIENTATIONS,
            pixels_per_cell=PIXELS_PER_CELL,
            cells_per_block=CELLS_PER_BLOCK,
            feature_vector=False,
        )
        n_blocks_y, n_blocks_x = hog_map.shape[:2]

        # For mapping back to original coords
        scale_x = orig_w / float(new_w)
        scale_y = orig_h / float(new_h)

        img_dets: Dict[str, List[Tuple[float, int, int, int, int]]] = {c: [] for c in CLASSES}

        # Collect features and boxes for all sliding windows, then batch-predict
        feat_list: List[np.ndarray] = []
        box_list: List[Tuple[int, int, int, int]] = []

        # Sliding window over HOG blocks for a fixed PATCH_BLOCK x PATCH_BLOCK window
        for by in range(0, n_blocks_y - PATCH_BLOCK + 1, block_stride):
            for bx in range(0, n_blocks_x - PATCH_BLOCK + 1, block_stride):
                # Coordinate in resized image (top-left in pixels)
                y_pix = by * PIXELS_PER_CELL[0]
                x_pix = bx * PIXELS_PER_CELL[1]
                # Map to original pixel coords (1-based)
                xmin = int(round(x_pix * scale_x)) + 1
                ymin = int(round(y_pix * scale_y)) + 1
                xmax = int(round((x_pix + PATCH_SIZE - 1) * scale_x)) + 1
                ymax = int(round((y_pix + PATCH_SIZE - 1) * scale_y)) + 1
                xmin = max(1, min(xmin, orig_w))
                ymin = max(1, min(ymin, orig_h))
                xmax = max(1, min(xmax, orig_w))
                ymax = max(1, min(ymax, orig_h))
                if xmax <= xmin or ymax <= ymin:
                    continue
                block_slice = hog_map[by:by + PATCH_BLOCK, bx:bx + PATCH_BLOCK, :, :, :]
                feat_list.append(block_slice.ravel().astype(np.float32))
                box_list.append((xmin, ymin, xmax, ymax))

        if feat_list:
            X = np.vstack(feat_list).astype(np.float32)
            probs_all = model.predict_proba(X)
            for i, (xmin, ymin, xmax, ymax) in enumerate(box_list):
                probs = probs_all[i]
                bg_prob = probs[0] + 1e-6
                # Choose single best non-background class per window
                cls_probs = probs[1:]
                best_rel_idx = int(np.argmax(cls_probs))  # 0..19
                p = cls_probs[best_rel_idx]
                cls_idx = best_rel_idx + 1
                # Keep only reasonably confident detections
                if p <= 0.2 or p <= bg_prob:
                    continue
                cls_name = IDX_TO_CLASS[cls_idx]
                score = float(np.log(p / bg_prob))
                img_dets[cls_name].append((score, xmin, ymin, xmax, ymax))

        # Apply NMS per class for this image
        for cls_name in CLASSES:
            boxes = img_dets[cls_name]
            if not boxes:
                continue
            boxes.sort(key=lambda x: x[0], reverse=True)
            keep: List[Tuple[float, int, int, int, int]] = []
            for b in boxes:
                s, x1, y1, x2, y2 = b
                suppress = False
                for kb in keep:
                    _, kx1, ky1, kx2, ky2 = kb
                    if _iou_fast(x1, y1, x2, y2, kx1, ky1, kx2, ky2) >= 0.5:
                        suppress = True
                        break
                if not suppress:
                    keep.append(b)
                if len(keep) >= 50:
                    break
            for s, x1, y1, x2, y2 in keep:
                dets[cls_name].append((img_id, s, x1, y1, x2, y2))

        if (idx + 1) % 50 == 0:
            print(f"Processed {idx+1}/{len(img_files)} images", file=sys.stderr, flush=True)

    # Write result files (overwrite, now with content)
    for cls_name in CLASSES:
        out_path = os.path.join(output_dir, f"comp3_det_test_{cls_name}.txt")
        with open(out_path, "w") as f:
            for img_id, score, x1, y1, x2, y2 in dets[cls_name]:
                f.write(f"{img_id} {score:.6f} {x1} {y1} {x2} {y2}\n")


# ---------------- Main ----------------


def is_dev_run(test_dir: str) -> bool:
    td = os.path.abspath(test_dir)
    return "/data/dev" in td or td.endswith("dev/input")


def train_model(test_dir: str, use_dev_for_train: int) -> RandomForestClassifier:
    dev_mode = is_dev_run(test_dir)

    train_records = load_dataset("/data/train")
    if (not dev_mode) and use_dev_for_train:
        extra = load_dataset("/data/dev")
        print(f"Loaded {len(extra)} dev records for training", file=sys.stderr)
        dev_records = extra
    else:
        dev_records = []

    print(f"Total training images with annotations: {len(train_records) + len(dev_records)}", file=sys.stderr)

    t0 = time.time()
    X_train, y_train = generate_train_samples(train_records, "/data/train")
    if dev_records:
        X_dev, y_dev = generate_train_samples(dev_records, "/data/dev")
        X_train = np.vstack([X_train, X_dev])
        y_train = np.concatenate([y_train, y_dev])

    print(f"Training samples: {X_train.shape[0]}, feature dim: {X_train.shape[1]}", file=sys.stderr)

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=123,
    )

    clf.fit(X_train, y_train)
    t1 = time.time()
    print(f"Training finished in {t1 - t0:.1f}s", file=sys.stderr)

    return clf


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", required=True)
    parser.add_argument("--use_dev_for_train", type=int, default=1,
                        help="If 1 and test_dir is not dev, include /data/dev in training")
    parser.add_argument("--mode", choices=["train_test", "train", "test"], default="train_test")
    parser.add_argument("--model_path", type=str, default="/work/rf_model.pkl")
    args, unknown = parser.parse_known_args(argv)

    td = args.test_dir
    print(f"Test dir: {td}")
    print(f"Mode: {args.mode}")

    if args.mode in ("train", "train_test"):
        clf = train_model(td, args.use_dev_for_train)
        # Save model
        os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
        with open(args.model_path, "wb") as f:
            pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        # Load model
        with open(args.model_path, "rb") as f:
            clf = pickle.load(f)

    if args.mode in ("train_test", "test"):
        output_dir = "/output"
        run_detector(clf, td, output_dir)


if __name__ == "__main__":
    main()
