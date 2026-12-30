import os
import glob
import math
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

POSE_TO_IDX = {"Unspecified": 0, "Frontal": 1, "Rear": 2, "Left": 3, "Right": 4}


def load_split_records(split_dir, load_seg=False):
    img_dir = os.path.join(split_dir, "input")
    ann_dir = os.path.join(split_dir, "Annotations")
    seg_cls_dir = os.path.join(split_dir, "SegmentationClass")
    seg_obj_dir = os.path.join(split_dir, "SegmentationObject")
    xml_paths = sorted(glob.glob(os.path.join(ann_dir, "*.xml")))
    records = []
    for xp in xml_paths:
        stem = os.path.splitext(os.path.basename(xp))[0]
        ip = os.path.join(img_dir, stem + ".jpg")
        if not os.path.isfile(ip):
            continue
        root = ET.parse(xp).getroot()
        w = int(root.find("size/width").text)
        h = int(root.find("size/height").text)
        boxes = []
        labels = []
        difficult = []
        poses = []
        truncated = []
        for obj in root.findall("object"):
            name = obj.find("name").text
            if name not in CLS_TO_IDX:
                continue
            bb = obj.find("bndbox")
            x1 = float(bb.find("xmin").text)
            y1 = float(bb.find("ymin").text)
            x2 = float(bb.find("xmax").text)
            y2 = float(bb.find("ymax").text)
            diff = int(obj.find("difficult").text)
            pose_txt = obj.findtext("pose") or "Unspecified"
            trunc_txt = obj.findtext("truncated") or "0"
            boxes.append([x1, y1, x2, y2])
            labels.append(CLS_TO_IDX[name])
            difficult.append(diff)
            poses.append(POSE_TO_IDX.get(pose_txt, 0))
            truncated.append(int(trunc_txt))
        rec = {
            "id": stem,
            "img_path": ip,
            "w": w,
            "h": h,
            "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
            "labels": np.array(labels, dtype=np.int32),
            "difficult": np.array(difficult, dtype=np.int32),
            "poses": np.array(poses, dtype=np.int32),
            "truncated": np.array(truncated, dtype=np.int32),
        }
        if load_seg:
            sc = os.path.join(seg_cls_dir, stem + ".png")
            so = os.path.join(seg_obj_dir, stem + ".png")
            rec["seg_cls_path"] = sc if os.path.isfile(sc) else None
            rec["seg_obj_path"] = so if os.path.isfile(so) else None
        records.append(rec)
    return records


def load_test_records(test_dir):
    img_paths = sorted(glob.glob(os.path.join(test_dir, "*.jpg")))
    records = []
    for ip in img_paths:
        stem = os.path.splitext(os.path.basename(ip))[0]
        records.append({"id": stem, "img_path": ip})
    return records


def load_image_rgb(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def box_iou_matrix(a, b):
    """VOC 1-based inclusive IoU between (N,4) and (M,4) boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, x2 - x1 + 1.0)
    ih = np.maximum(0.0, y2 - y1 + 1.0)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0] + 1.0) * (a[:, 3] - a[:, 1] + 1.0)
    ab = (b[:, 2] - b[:, 0] + 1.0) * (b[:, 3] - b[:, 1] + 1.0)
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def clip_boxes(boxes, w, h):
    boxes = boxes.copy()
    boxes[:, 0] = np.clip(boxes[:, 0], 1.0, float(w))
    boxes[:, 1] = np.clip(boxes[:, 1], 1.0, float(h))
    boxes[:, 2] = np.clip(boxes[:, 2], boxes[:, 0], float(w))
    boxes[:, 3] = np.clip(boxes[:, 3], boxes[:, 1], float(h))
    return boxes


def flip_boxes(boxes, w):
    out = boxes.copy()
    out[:, 0] = w - boxes[:, 2] + 1.0
    out[:, 2] = w - boxes[:, 0] + 1.0
    return out


def write_detections(out_dir, per_class_dets, img_sizes=None):
    """Write all 20 comp3_det_test_<cls>.txt files strictly matching VOC format."""
    os.makedirs(out_dir, exist_ok=True)
    # Remove any unexpected files
    expected = {f"comp3_det_test_{c}.txt" for c in CLASSES}
    for name in os.listdir(out_dir):
        if name not in expected:
            p = os.path.join(out_dir, name)
            if os.path.isfile(p) or os.path.islink(p):
                os.unlink(p)
    for c_idx, cls in enumerate(CLASSES):
        path = os.path.join(out_dir, f"comp3_det_test_{cls}.txt")
        rows = per_class_dets[c_idx]
        lines = []
        for stem, score, x1, y1, x2, y2 in rows:
            if not all(math.isfinite(v) for v in (score, x1, y1, x2, y2)):
                continue
            if img_sizes is not None and stem in img_sizes:
                w, h = img_sizes[stem]
                x1 = max(1.0, min(float(w), float(x1)))
                y1 = max(1.0, min(float(h), float(y1)))
                x2 = max(x1, min(float(w), float(x2)))
                y2 = max(y1, min(float(h), float(y2)))
            else:
                if x2 < x1:
                    x2 = x1
                if y2 < y1:
                    y2 = y1
            lines.append(f"{stem} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")
        with open(path, "w", encoding="ascii") as f:
            f.writelines(lines)


def fast_voc_ap(scores, img_indices, boxes, gt_records, c_idx):
    """Fast exact VOC 2007 11-point AP matching score.py."""
    n_pos = 0
    gt_boxes = {}
    gt_diff = {}
    gt_used = {}
    for i, rec in enumerate(gt_records):
        mask = rec["labels"] == c_idx
        if np.any(mask):
            b = rec["boxes"][mask]
            d = rec["difficult"][mask]
            gt_boxes[i] = b
            gt_diff[i] = d
            gt_used[i] = np.zeros(len(b), dtype=np.bool_)
            n_pos += int(np.sum(d == 0))
    if n_pos == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = 0
    fp = 0
    best = np.zeros(11, dtype=np.float64)
    for k in order:
        idx = int(img_indices[k])
        if idx not in gt_boxes:
            fp += 1
            continue
        gb = gt_boxes[idx]
        bx = boxes[k]
        iw = np.maximum(0.0, np.minimum(bx[2], gb[:, 2]) - np.maximum(bx[0], gb[:, 0]) + 1.0)
        ih = np.maximum(0.0, np.minimum(bx[3], gb[:, 3]) - np.maximum(bx[1], gb[:, 1]) + 1.0)
        inter = iw * ih
        aa = (bx[2] - bx[0] + 1.0) * (bx[3] - bx[1] + 1.0)
        ab = (gb[:, 2] - gb[:, 0] + 1.0) * (gb[:, 3] - gb[:, 1] + 1.0)
        ious = np.where((iw > 0) & (ih > 0), inter / (aa + ab - inter), 0.0)
        j = int(np.argmax(ious))
        if ious[j] < 0.5:
            fp += 1
        elif gt_diff[idx][j] != 0:
            continue
        elif gt_used[idx][j]:
            fp += 1
        else:
            tp += 1
            gt_used[idx][j] = True
            rec = tp / n_pos
            prec = tp / (tp + fp)
            for lvl in range(11):
                if rec < lvl * 0.1:
                    break
                if prec > best[lvl]:
                    best[lvl] = prec
    return float(100.0 * np.mean(best))


def eval_predictions_fast(per_class_arrays, gt_records):
    """per_class_arrays: list of (scores, img_indices, boxes) per class."""
    aps = []
    for c in range(NUM_CLASSES):
        s, idx, b = per_class_arrays[c]
        aps.append(fast_voc_ap(s, idx, b, gt_records, c))
    return float(np.mean(aps)), aps
