import argparse
import ctypes
import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

from codebook import (
    fit_global_scene_models,
    fit_pca_gmm_codebook,
    fit_segmentation_color_lut,
    predict_global_scene_one,
)
from stage2 import (
    N_SUB,
    STAGE2_DIM,
    Stage2ClassModel,
    box_voting_nms,
    build_stage2_features_for_class,
    fit_subcategories_with_cholesky,
    pre_nms_indices,
)

cv2.setNumThreads(0)

CLASSES = (
    "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
    "dog horse motorbike person pottedplant sheep sofa train tvmonitor"
).split()
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
N_FOLDS = 3


class NativeLibs:
    def __init__(self, lib_dir: Path):
        self.prop_lib = ctypes.CDLL(str(lib_dir / "fast_proposals.so"))
        self.prop_lib.generate_proposals_c.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.prop_lib.generate_proposals_c.restype = ctypes.c_int

        self.hog_lib = ctypes.CDLL(str(lib_dir / "fast_hog_roi.so"))
        self.hog_lib.hog_feat_dim_c.restype = ctypes.c_int
        self.hog_lib.create_hog_pyramid_c.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.hog_lib.create_hog_pyramid_c.restype = ctypes.c_void_p
        self.hog_lib.free_hog_pyramid_c.argtypes = [ctypes.c_void_p]
        self.hog_lib.extract_pyramid_boxes_c.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.hog_dim = int(self.hog_lib.hog_feat_dim_c())

        self.fv_lib = ctypes.CDLL(str(lib_dir / "fast_fv.so"))
        self.fv_lib.fv_raw_patch_dim_c.restype = ctypes.c_int
        self.fv_lib.fv_box_dim_c.restype = ctypes.c_int
        self.fv_lib.fv_global_dim_c.restype = ctypes.c_int
        self.fv_lib.extract_dense_patches_c.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.fv_lib.extract_dense_patches_c.restype = ctypes.c_int
        self.fv_lib.create_fv_context_c.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.fv_lib.create_fv_context_c.restype = ctypes.c_void_p
        self.fv_lib.free_fv_context_c.argtypes = [ctypes.c_void_p]
        self.fv_lib.get_global_spm_fv_c.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.fv_lib.extract_boxes_fv_c.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.fv_lib.create_seg_sat_c.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.fv_lib.create_seg_sat_c.restype = ctypes.c_void_p
        self.fv_lib.free_seg_sat_c.argtypes = [ctypes.c_void_p]
        self.fv_lib.extract_boxes_seg_c.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]

        self.fv_raw_dim = int(self.fv_lib.fv_raw_patch_dim_c())
        self.fv_box_dim = int(self.fv_lib.fv_box_dim_c())
        self.fv_global_dim = int(self.fv_lib.fv_global_dim_c())

    @staticmethod
    def load_rgb(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    def proposals(self, rgb: np.ndarray, max_props: int = 2100, dedup_iou: float = 0.88) -> np.ndarray:
        h, w = rgb.shape[:2]
        buf = np.empty((max_props, 7), dtype=np.float32)
        n = self.prop_lib.generate_proposals_c(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h,
            w,
            max_props,
            ctypes.c_float(dedup_iou),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return buf[:n].copy()

    def create_hog_pyr(self, rgb: np.ndarray) -> int:
        h, w = rgb.shape[:2]
        return self.hog_lib.create_hog_pyramid_c(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), h, w
        )

    def free_hog_pyr(self, ptr: int) -> None:
        if ptr:
            self.hog_lib.free_hog_pyramid_c(ctypes.c_void_p(ptr))

    def extract_hog_from_pyr(self, ptr: int, boxes4: np.ndarray) -> np.ndarray:
        n = boxes4.shape[0]
        if n == 0:
            return np.empty((0, self.hog_dim), dtype=np.float32)
        b_c = np.ascontiguousarray(boxes4[:, :4], dtype=np.float32)
        feats = np.empty((n, self.hog_dim), dtype=np.float32)
        self.hog_lib.extract_pyramid_boxes_c(
            ctypes.c_void_p(ptr),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return feats

    def extract_hog_boxes(self, rgb: np.ndarray, boxes4: np.ndarray) -> np.ndarray:
        if boxes4.shape[0] == 0:
            return np.empty((0, self.hog_dim), dtype=np.float32)
        ptr = self.create_hog_pyr(rgb)
        try:
            return self.extract_hog_from_pyr(ptr, boxes4)
        finally:
            self.free_hog_pyr(ptr)

    def extract_dense_patches(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        cap = ((h + 5) // 6 + 1) * ((w + 5) // 6 + 1)
        buf = np.empty((cap, self.fv_raw_dim), dtype=np.float32)
        n = self.fv_lib.extract_dense_patches_c(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h,
            w,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return buf[:n].copy()

    def create_fv_ctx(self, rgb: np.ndarray, cb: dict, build_box_sat: int = 1, slot_id: int = 0) -> int:
        h, w = rgb.shape[:2]
        return self.fv_lib.create_fv_context_c(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h,
            w,
            cb["pca_mean"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["pca_proj"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_w"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_mu"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_istd"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_logc"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(build_box_sat),
            int(slot_id),
        )

    def free_fv_ctx(self, ptr: int) -> None:
        if ptr:
            self.fv_lib.free_fv_context_c(ctypes.c_void_p(ptr))

    def get_global_spm(self, ptr: int) -> np.ndarray:
        out = np.empty((self.fv_global_dim,), dtype=np.float32)
        self.fv_lib.get_global_spm_fv_c(
            ctypes.c_void_p(ptr), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return out

    def extract_fv_from_ctx(self, ptr: int, boxes4: np.ndarray) -> np.ndarray:
        n = boxes4.shape[0]
        if n == 0:
            return np.empty((0, self.fv_box_dim), dtype=np.float32)
        b_c = np.ascontiguousarray(boxes4[:, :4], dtype=np.float32)
        feats = np.empty((n, self.fv_box_dim), dtype=np.float32)
        self.fv_lib.extract_boxes_fv_c(
            ctypes.c_void_p(ptr),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return feats

    def extract_fv_boxes(self, rgb: np.ndarray, cb: dict, boxes4: np.ndarray, slot_id: int = 0) -> np.ndarray:
        if boxes4.shape[0] == 0:
            return np.empty((0, self.fv_box_dim), dtype=np.float32)
        ptr = self.create_fv_ctx(rgb, cb, build_box_sat=1, slot_id=slot_id)
        try:
            return self.extract_fv_from_ctx(ptr, boxes4)
        finally:
            self.free_fv_ctx(ptr)

    def create_seg_sat(self, rgb: np.ndarray, lut: np.ndarray) -> int:
        h, w = rgb.shape[:2]
        return self.fv_lib.create_seg_sat_c(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h,
            w,
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def free_seg_sat(self, ptr: int) -> None:
        if ptr:
            self.fv_lib.free_seg_sat_c(ctypes.c_void_p(ptr))

    def extract_seg_boxes(self, ptr: int, boxes4: np.ndarray) -> np.ndarray:
        n = boxes4.shape[0]
        if n == 0:
            return np.empty((0, 63), dtype=np.float32)
        b_c = np.ascontiguousarray(boxes4[:, :4], dtype=np.float32)
        feats = np.empty((n, 63), dtype=np.float32)
        self.fv_lib.extract_boxes_seg_c(
            ctypes.c_void_p(ptr),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return feats


def parse_voc_xml(xml_path: Path):
    tree = ElementTree.parse(xml_path)
    reg_boxes, reg_cls, diff_boxes, diff_cls = [], [], [], []
    for obj in tree.findall("object"):
        name = obj.findtext("name")
        if name not in CLASS_TO_IDX:
            continue
        c = CLASS_TO_IDX[name]
        diff = int(obj.findtext("difficult") or "0")
        box = [float(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if diff:
            diff_boxes.append(box)
            diff_cls.append(c)
        else:
            reg_boxes.append(box)
            reg_cls.append(c)
    return (
        np.array(reg_boxes, dtype=np.float32).reshape(-1, 4),
        np.array(reg_cls, dtype=np.int32),
        np.array(diff_boxes, dtype=np.float32).reshape(-1, 4),
        np.array(diff_cls, dtype=np.int32),
    )


def collect_training_items(data_root: Path, train_splits: list[str]):
    items = []
    for sp in train_splits:
        sp_dir = data_root / sp
        ann_dir = sp_dir / "Annotations"
        img_dir = sp_dir / "input"
        seg_dir = sp_dir / "SegmentationClass"
        for xml_p in sorted(ann_dir.glob("*.xml")):
            img_p = img_dir / (xml_p.stem + ".jpg")
            seg_p = seg_dir / (xml_p.stem + ".png")
            if img_p.exists():
                items.append((img_p, xml_p, seg_p if seg_p.exists() else None))
    return items


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    iw = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2]) - np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0]) + 1.0
    ih = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3]) - np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1]) + 1.0
    inter = np.maximum(0.0, iw) * np.maximum(0.0, ih)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0] + 1.0) * (boxes_a[:, 3] - boxes_a[:, 1] + 1.0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0] + 1.0) * (boxes_b[:, 3] - boxes_b[:, 1] + 1.0)
    return inter / np.maximum(1.0, area_a[:, None] + area_b[None, :] - inter)


def flip_boxes(boxes: np.ndarray, width: int) -> np.ndarray:
    if boxes.shape[0] == 0:
        return boxes.copy()
    out = boxes.copy()
    x1 = boxes[:, 0].copy()
    x2 = boxes[:, 2].copy()
    out[:, 0] = float(width) - x2 + 1.0
    out[:, 2] = float(width) - x1 + 1.0
    return out


def compute_box_targets(props: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pw = np.maximum(1.0, props[:, 2] - props[:, 0] + 1.0)
    ph = np.maximum(1.0, props[:, 3] - props[:, 1] + 1.0)
    px = props[:, 0] + 0.5 * (pw - 1.0)
    py = props[:, 1] + 0.5 * (ph - 1.0)

    gw = np.maximum(1.0, gt[:, 2] - gt[:, 0] + 1.0)
    gh = np.maximum(1.0, gt[:, 3] - gt[:, 1] + 1.0)
    gx = gt[:, 0] + 0.5 * (gw - 1.0)
    gy = gt[:, 1] + 0.5 * (gh - 1.0)

    return np.stack(
        [(gx - px) / pw, (gy - py) / ph, np.log(gw / pw), np.log(gh / ph)],
        axis=1,
    ).astype(np.float32)


def apply_box_deltas(boxes: np.ndarray, deltas: np.ndarray, width: int, height: int) -> np.ndarray:
    pw = np.maximum(1.0, boxes[:, 2] - boxes[:, 0] + 1.0)
    ph = np.maximum(1.0, boxes[:, 3] - boxes[:, 1] + 1.0)
    px = boxes[:, 0] + 0.5 * (pw - 1.0)
    py = boxes[:, 1] + 0.5 * (ph - 1.0)

    dx = np.clip(deltas[:, 0], -0.38, 0.38)
    dy = np.clip(deltas[:, 1], -0.38, 0.38)
    dw = np.clip(deltas[:, 2], -0.48, 0.48)
    dh = np.clip(deltas[:, 3], -0.48, 0.48)

    gx = px + dx * pw
    gy = py + dy * ph
    gw = pw * np.exp(dw)
    gh = ph * np.exp(dh)

    x1 = np.clip(gx - 0.5 * (gw - 1.0), 1.0, float(width))
    y1 = np.clip(gy - 0.5 * (gh - 1.0), 1.0, float(height))
    x2 = np.clip(gx + 0.5 * (gw - 1.0), 1.0, float(width))
    y2 = np.clip(gy + 0.5 * (gh - 1.0), 1.0, float(height))
    return np.stack([x1, y1, np.maximum(x1, x2), np.maximum(y1, y2)], axis=1).astype(np.float32)


def make_gt_augment_boxes(reg_boxes: np.ndarray, width: int, height: int, rng: np.random.Generator, n_jit: int = 2) -> np.ndarray:
    if reg_boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)
    rows = []
    for b in reg_boxes:
        rows.append([b[0], b[1], b[2], b[3]])
        bw = b[2] - b[0] + 1.0
        bh = b[3] - b[1] + 1.0
        for _ in range(n_jit):
            jx1 = np.clip(b[0] + rng.uniform(-0.09, 0.09) * bw, 1.0, float(width))
            jy1 = np.clip(b[1] + rng.uniform(-0.09, 0.09) * bh, 1.0, float(height))
            jx2 = np.clip(b[2] + rng.uniform(-0.09, 0.09) * bw, jx1 + 4.0, float(width))
            jy2 = np.clip(b[3] + rng.uniform(-0.09, 0.09) * bh, jy1 + 4.0, float(height))
            if jx2 <= width and jy2 <= height and jx2 >= jx1 and jy2 >= jy1:
                rows.append([jx1, jy1, jx2, jy2])
    return np.array(rows, dtype=np.float32)


def label_proposals(boxes: np.ndarray, reg_boxes: np.ndarray, reg_cls: np.ndarray, diff_boxes: np.ndarray, diff_cls: np.ndarray):
    n = boxes.shape[0]
    iou_reg = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    gt_for_cls = np.zeros((n, NUM_CLASSES, 4), dtype=np.float32)
    iou_diff = np.zeros((n, NUM_CLASSES), dtype=np.float32)

    if reg_boxes.shape[0] > 0:
        ov = pairwise_iou(boxes, reg_boxes)
        for c in range(NUM_CLASSES):
            cmask = np.where(reg_cls == c)[0]
            if cmask.size > 0:
                sub = ov[:, cmask]
                best_idx = np.argmax(sub, axis=1)
                iou_reg[:, c] = sub[np.arange(n), best_idx]
                gt_for_cls[:, c, :] = reg_boxes[cmask[best_idx]]

    if diff_boxes.shape[0] > 0:
        ovd = pairwise_iou(boxes, diff_boxes)
        for c in range(NUM_CLASSES):
            cmask = np.where(diff_cls == c)[0]
            if cmask.size > 0:
                iou_diff[:, c] = ovd[:, cmask].max(axis=1)

    return iou_reg, gt_for_cls, iou_diff


def safe_cho_factor(A: np.ndarray):
    avg_d = max(1e-4, float(np.trace(A, dtype=np.float64)) / float(max(1, A.shape[0])))
    for mult in (0.0, 0.05, 0.25, 1.0):
        try:
            if mult == 0.0:
                return scipy.linalg.cho_factor(A, overwrite_a=False, check_finite=False)
            A_work = A.copy()
            A_work[np.diag_indices_from(A_work)] += np.dtype(A.dtype).type(mult * avg_d + 1e-4)
            return scipy.linalg.cho_factor(A_work, overwrite_a=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue
    A_work = A.copy()
    A_work[np.diag_indices_from(A_work)] += np.dtype(A.dtype).type(5.0 * avg_d + 1e-2)
    return scipy.linalg.cho_factor(A_work, overwrite_a=True, check_finite=False)


def solve_centered_moments_cholesky(
    M_pos: np.ndarray,
    mu_pos: np.ndarray,
    xy_pos: np.ndarray,
    y_bar_pos: float,
    M_neg: np.ndarray,
    mu_neg: np.ndarray,
    pi_pos: float = 0.20,
    gamma_reg: float = 0.32,
):
    pi_neg = 1.0 - pi_pos
    mu_bar = pi_pos * mu_pos + pi_neg * mu_neg
    y_bar = pi_pos * y_bar_pos - pi_neg * 1.0

    C32 = (
        np.float32(pi_pos) * M_pos
        + np.float32(pi_neg) * M_neg
        - np.outer(mu_bar, mu_bar).astype(np.float32)
    )
    rhs32 = (pi_pos * xy_pos - pi_neg * mu_neg - y_bar * mu_bar).astype(np.float32)

    D = C32.shape[0]
    avg_diag = max(1e-5, float(np.trace(C32, dtype=np.float64)) / float(D))
    lam = np.float32(gamma_reg * avg_diag)
    C32[np.diag_indices_from(C32)] += lam

    cf_low = safe_cho_factor(C32)
    w = scipy.linalg.cho_solve(cf_low, rhs32, check_finite=False).astype(np.float32)
    b = float(y_bar - float(np.dot(mu_bar, w.astype(np.float64))))
    return w, np.float32(b), cf_low


def solve_centered_multitarget_ridge(X: np.ndarray, Y: np.ndarray, weights: np.ndarray, gamma_reg: float = 0.28):
    n, D = X.shape
    w_norm = (weights / max(1e-12, float(weights.sum()))).astype(np.float32)
    mu_x = (X.T @ w_norm)
    mu_y = (Y.T @ w_norm)
    sqrt_w = np.sqrt(w_norm)[:, None]
    Xc_w = (X - mu_x[None, :]) * sqrt_w
    Yc_w = (Y - mu_y[None, :]) * sqrt_w
    avg_var = max(1e-8, float(np.sum(Xc_w.astype(np.float64) ** 2)) / float(D))
    lam = np.float32(gamma_reg * avg_var)

    if n < D:
        # Exact Woodbury Dual Cholesky (n x n instead of D x D -> up to 100x faster!)
        K = (Xc_w @ Xc_w.T).astype(np.float32)
        K[np.diag_indices_from(K)] += lam
        cf_low = safe_cho_factor(K)
        U = scipy.linalg.cho_solve(cf_low, Yc_w, check_finite=False)
        W = (Xc_w.T @ U).astype(np.float32)
    else:
        C = (Xc_w.T @ Xc_w).astype(np.float32)
        C[np.diag_indices_from(C)] += lam
        cf_low = safe_cho_factor(C)
        W = scipy.linalg.cho_solve(cf_low, Xc_w.T @ Yc_w, check_finite=False).astype(np.float32)

    b = (mu_y.astype(np.float64) - mu_x.astype(np.float64) @ W.astype(np.float64)).astype(np.float32)
    return W, b


def extract_global_descriptor(libs: NativeLibs, rgb: np.ndarray, cb: dict) -> np.ndarray:
    """Flip-averaged 18816d SPM-FV + 3062d Whole-Image HOG+Color -> 21878d L2-normalized global vector."""
    h, w = rgb.shape[:2]
    whole_box = np.array([[1.0, 1.0, float(w), float(h)]], dtype=np.float32)
    rgb_f = np.ascontiguousarray(rgb[:, ::-1, :])

    ctx0 = libs.create_fv_ctx(rgb, cb, build_box_sat=0, slot_id=0)
    spm0 = libs.get_global_spm(ctx0)
    libs.free_fv_ctx(ctx0)

    ctx1 = libs.create_fv_ctx(rgb_f, cb, build_box_sat=0, slot_id=1)
    spm1 = libs.get_global_spm(ctx1)
    libs.free_fv_ctx(ctx1)

    spm = 0.5 * (spm0 + spm1)
    spm /= max(1e-8, float(np.linalg.norm(spm)))

    hog0 = libs.extract_hog_boxes(rgb, whole_box)[0]
    hog1 = libs.extract_hog_boxes(rgb_f, whole_box)[0]
    ghog = 0.5 * (hog0 + hog1)
    ghog /= max(1e-8, float(np.linalg.norm(ghog)))

    vec = np.concatenate([0.84 * spm, 0.54 * ghog]).astype(np.float32)
    vec /= max(1e-8, float(np.linalg.norm(vec)))
    return vec


def fit_modality_stage1(
    modality_name: str,
    D: int,
    extract_fn,
    train_items,
    cached_props,
    cached_anns,
    workers: int,
    fit_box_reg_and_sub: bool = False,
    gamma_reg: float = 0.33,
):
    """Unified exact closed-form Stage-1 trainer producing BOTH Full-Train models AND
    5-Fold Out-of-Fold models (preventing any Stage-2 overfitting!)."""
    t0 = time.time()
    n_train = len(train_items)
    chunk_size = 64

    G_bg = np.zeros((D, D), dtype=np.float64)
    sum_bg = np.zeros((D,), dtype=np.float64)
    total_bg = 0

    pos_X_list, pos_ir_list, pos_id_list, pos_fold_list = [], [], [], []
    pos_b_list, pos_gt_list = [], []

    def pass1_one(idx):
        img_p, _, _ = train_items[idx]
        rng = np.random.default_rng(20011 + idx)
        rgb = NativeLibs.load_rgb(img_p)
        h, w = rgb.shape[:2]
        reg_boxes, reg_cls, diff_boxes, diff_cls = cached_anns[idx]
        base_boxes = cached_props[idx][:, :4]
        gt_aug = make_gt_augment_boxes(reg_boxes, w, h, rng, n_jit=2 if fit_box_reg_and_sub else 1)
        boxes_orig = np.vstack([base_boxes, gt_aug]) if gt_aug.shape[0] > 0 else base_boxes

        out_bg, out_pos = [], []
        fold_id = idx % N_FOLDS

        # Original view: label first so we ONLY extract features on selected pos + 75 bg boxes!
        iou_reg, gt_for_cls, iou_diff = label_proposals(boxes_orig, reg_boxes, reg_cls, diff_boxes, diff_cls)
        max_any = np.maximum(iou_reg.max(axis=1), iou_diff.max(axis=1))

        pos_m = iou_reg.max(axis=1) >= 0.50
        p_idx = np.where(pos_m)[0]
        if p_idx.size > 24:
            best_u = iou_reg[p_idx].max(axis=1)
            p_idx = p_idx[np.argsort(-best_u)[:24]]

        bg_idx = np.where(max_any < 0.20)[0]
        if bg_idx.size > 75:
            sel_bg = np.concatenate([bg_idx[:25], rng.choice(bg_idx[25:], size=50, replace=False)])
        else:
            sel_bg = bg_idx

        need_idx = np.concatenate([p_idx, sel_bg])
        if need_idx.size > 0:
            feats_o = extract_fn(rgb, boxes_orig[need_idx], 0)
            n_p = p_idx.size
            if n_p > 0:
                out_pos.append((
                    feats_o[:n_p],
                    iou_reg[p_idx],
                    iou_diff[p_idx],
                    np.full(n_p, fold_id, dtype=np.int8),
                    boxes_orig[p_idx] if fit_box_reg_and_sub else None,
                    gt_for_cls[p_idx] if fit_box_reg_and_sub else None,
                ))
            if sel_bg.size > 0:
                out_bg.append(feats_o[n_p:])

        # Flipped view: extract features ONLY on the ~12 positive boxes (100x fewer boxes than 2100)!
        if p_idx.size > 0:
            rgb_f = np.ascontiguousarray(rgb[:, ::-1, :])
            p_boxes_f = flip_boxes(boxes_orig[p_idx], w)
            gt_f = gt_for_cls[p_idx].copy()
            for c_i in range(NUM_CLASSES):
                if np.any(iou_reg[p_idx, c_i] > 0):
                    gt_f[:, c_i, :] = flip_boxes(gt_f[:, c_i, :], w)
            feats_pf = extract_fn(rgb_f, p_boxes_f, 1)
            out_pos.append((
                feats_pf,
                iou_reg[p_idx],
                iou_diff[p_idx],
                np.full(p_idx.size, fold_id, dtype=np.int8),
                p_boxes_f if fit_box_reg_and_sub else None,
                gt_f if fit_box_reg_and_sub else None,
            ))

        bg_cat = np.vstack(out_bg) if out_bg else np.empty((0, D), dtype=np.float32)
        return bg_cat, out_pos

    for start in range(0, n_train, chunk_size):
        idxs = list(range(start, min(n_train, start + chunk_size)))
        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(pass1_one, idxs))
        bg_blocks = [r[0] for r in res if r[0].shape[0] > 0]
        if bg_blocks:
            with threadpool_limits(limits=workers):
                Xc = np.vstack(bg_blocks)
                G_bg += (Xc.T @ Xc).astype(np.float64)
                sum_bg += Xc.sum(axis=0, dtype=np.float64)
                total_bg += Xc.shape[0]
        for _, plist in res:
            for fx, ir, idf, fld, pb, gtc in plist:
                pos_X_list.append(fx)
                pos_ir_list.append(ir)
                pos_id_list.append(idf)
                pos_fold_list.append(fld)
                if fit_box_reg_and_sub:
                    pos_b_list.append(pb)
                    pos_gt_list.append(gtc)

    X_pos = np.vstack(pos_X_list)
    ir_pos = np.vstack(pos_ir_list)
    id_pos = np.vstack(pos_id_list)
    fold_pos = np.concatenate(pos_fold_list)
    boxes_pos = np.vstack(pos_b_list) if fit_box_reg_and_sub else None
    gt_pos = np.vstack(pos_gt_list) if fit_box_reg_and_sub else None
    del pos_X_list, pos_ir_list, pos_id_list, pos_fold_list, pos_b_list, pos_gt_list

    M_bg = (G_bg / max(1, total_bg)).astype(np.float32)
    mu_bg = sum_bg / max(1, total_bg)
    del G_bg, sum_bg

    # Direct SPD positive & inter-class moments (zero matrix subtraction -> 100% guaranteed SPD & lower RAM!)
    with threadpool_limits(limits=workers):
        n_obj_tot = X_pos.shape[0]
        sub_all = np.linspace(0, n_obj_tot - 1, min(n_obj_tot, 15000), dtype=np.int32)
        scale_all = float(n_obj_tot) / float(max(1, sub_all.size))
        G_obj_tot = (X_pos[sub_all].T @ X_pos[sub_all]) * np.float32(scale_all)
        s_obj_tot = X_pos[sub_all].sum(axis=0, dtype=np.float64) * scale_all
        G_obj_fold = None

        def compute_class_pos_inter_moments(c: int, holdout_fold: int = -1, need_cov: bool = True):
            fmask = (fold_pos != holdout_fold) if holdout_fold >= 0 else np.ones(X_pos.shape[0], dtype=bool)
            u_r = ir_pos[:, c]
            u_d = id_pos[:, c]
            pm = fmask & (u_r >= 0.52)
            if int(pm.sum()) < 8:
                pm = fmask & (u_r >= 0.50)
            inter_idx = np.where(fmask & (np.maximum(u_r, u_d) < 0.20))[0]

            Xp_c = X_pos[pm]
            if inter_idx.size > 4000:
                inter_sub = inter_idx[np.linspace(0, inter_idx.size - 1, 4000, dtype=np.int32)]
            else:
                inter_sub = inter_idx

            if inter_sub.size > 0:
                Xi_c = X_pos[inter_sub]
                mu_inter = Xi_c.mean(axis=0, dtype=np.float64)
            else:
                Xi_c = None
                mu_inter = mu_bg.copy()

            if Xp_c.shape[0] > 5000:
                sub_p = np.linspace(0, Xp_c.shape[0] - 1, 5000, dtype=np.int32)
                Xp_c = Xp_c[sub_p]
                up_c = u_r[pm][sub_p].astype(np.float64)
            else:
                up_c = u_r[pm].astype(np.float64)

            if Xp_c.shape[0] > 0:
                alpha = 0.4 + 1.6 * (((up_c - 0.50) / 0.50) ** 1.5)
                alpha /= alpha.sum()
                yp = 0.65 + 0.70 * ((up_c - 0.50) / 0.50)
                y_bar_p = float(np.dot(alpha, yp))
                mu_pos = (Xp_c.T @ alpha.astype(np.float32)).astype(np.float64)
                xy_pos = (Xp_c.T @ (alpha * yp).astype(np.float32)).astype(np.float64)
            else:
                alpha = np.empty((0,), dtype=np.float64)
                y_bar_p = 1.0
                mu_pos = np.zeros(D, dtype=np.float64)
                xy_pos = np.zeros(D, dtype=np.float64)

            if not need_cov:
                return Xp_c, up_c, pm, None, mu_pos, xy_pos, y_bar_p, None, mu_inter

            if Xp_c.shape[0] > 0:
                Xwp = Xp_c * np.sqrt(alpha)[:, None].astype(np.float32)
                M_pos = Xwp.T @ Xwp
            else:
                M_pos = M_bg.copy()

            if Xi_c is not None and Xi_c.shape[0] > 10:
                M_inter = (Xi_c.T @ Xi_c) * np.float32(1.0 / float(Xi_c.shape[0]))
            else:
                M_inter = M_bg.copy()

            return Xp_c, up_c, pm, M_pos, mu_pos, xy_pos, y_bar_p, M_inter, mu_inter

        # Solve Stage-0 OOF weights using ONE shared proposal covariance Cholesky per fold (100x faster!)
        W0_oof = np.zeros((N_FOLDS, D, NUM_CLASSES), dtype=np.float32)
        b0_oof = np.zeros((N_FOLDS, NUM_CLASSES), dtype=np.float32)
        M_obj_mean = G_obj_tot / float(max(1, n_obj_tot))
        mu_obj_mean = s_obj_tot / float(max(1, n_obj_tot))
        M_pool = 0.72 * M_bg + 0.28 * M_obj_mean
        mu_pool = 0.72 * mu_bg + 0.28 * mu_obj_mean
        C_s0 = (M_pool - np.outer(mu_pool, mu_pool)).astype(np.float32)
        C_s0[np.diag_indices_from(C_s0)] += np.float32(gamma_reg * max(1e-8, float(np.trace(C_s0, dtype=np.float64)) / float(D)))
        cf_s0 = safe_cho_factor(C_s0)
        pi_p0, pi_n0 = 0.22, 0.78
        for f in range(N_FOLDS):
            rhs_mat = np.zeros((D, NUM_CLASSES), dtype=np.float32)
            mu_bars = np.zeros((NUM_CLASSES, D), dtype=np.float64)
            y_bars = np.zeros(NUM_CLASSES, dtype=np.float64)
            for c in range(NUM_CLASSES):
                _, _, _, _, mu_p, xy_p, ybp, _, mu_i = compute_class_pos_inter_moments(c, holdout_fold=f, need_cov=False)
                mu_n = 0.70 * mu_bg + 0.30 * mu_i
                mu_b = pi_p0 * mu_p + pi_n0 * mu_n
                yb = pi_p0 * ybp - pi_n0
                mu_bars[c] = mu_b
                y_bars[c] = yb
                rhs_mat[:, c] = (pi_p0 * xy_p - pi_n0 * mu_n - yb * mu_b).astype(np.float32)
            Wf = scipy.linalg.cho_solve(cf_s0, rhs_mat, check_finite=False).astype(np.float32)
            W0_oof[f] = Wf
            for c in range(NUM_CLASSES):
                b0_oof[f, c] = np.float32(y_bars[c] - float(np.dot(mu_bars[c], Wf[:, c].astype(np.float64))))
        del C_s0, cf_s0

    print(f"[{modality_name}] Pass 1 & OOF Stage-0 done in {time.time() - t0:.1f}s (pool={X_pos.shape[0]})", flush=True)

    # Pass 2: Hard-Negative Mining scored strictly with W0_oof[idx % 5]!
    t_m = time.time()
    hard_X = [[[] for _ in range(N_FOLDS)] for _ in range(NUM_CLASSES)]

    def mine_one(idx):
        img_p, _, _ = train_items[idx]
        props_b = cached_props[idx][:, :4]
        if props_b.shape[0] == 0:
            return idx % N_FOLDS, []
        reg_boxes, reg_cls, diff_boxes, diff_cls = cached_anns[idx]
        rgb = NativeLibs.load_rgb(img_p)
        feats = extract_fn(rgb, props_b, 0)
        f = idx % N_FOLDS
        scores = feats @ W0_oof[f] + b0_oof[f][None, :]
        iou_reg, _, iou_diff = label_proposals(props_b, reg_boxes, reg_cls, diff_boxes, diff_cls)
        max_ov = np.maximum(iou_reg, iou_diff)

        mined = []
        for c in range(NUM_CLASSES):
            neg_m = np.where((max_ov[:, c] < 0.20) & (scores[:, c] > -0.45))[0]
            if neg_m.size > 0:
                ord_idx = neg_m[np.argsort(-scores[neg_m, c])[:28]]
                chosen = []
                for ci in ord_idx:
                    if len(chosen) >= 9:
                        break
                    if not chosen or pairwise_iou(props_b[ci:ci + 1], props_b[chosen]).max() < 0.50:
                        chosen.append(ci)
                mined.append((c, feats[chosen]))
        return f, mined

    for start in range(0, n_train, chunk_size):
        idxs = list(range(start, min(n_train, start + chunk_size)))
        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for f, mined_list in ex.map(mine_one, idxs):
                    for c, fx in mined_list:
                        hard_X[c][f].append(fx)

    del W0_oof, b0_oof

    # Solve Stage-1 Full + 5-Fold OOF Detectors (plus Subcategory Templates & Box Regressors if requested)
    W1_full = np.zeros((D, NUM_CLASSES), dtype=np.float32)
    b1_full = np.zeros((NUM_CLASSES,), dtype=np.float32)
    W1_oof = np.zeros((N_FOLDS, D, NUM_CLASSES), dtype=np.float32)
    b1_oof = np.zeros((N_FOLDS, NUM_CLASSES), dtype=np.float32)

    Wsub_full = np.zeros((D, NUM_CLASSES, N_SUB), dtype=np.float32) if fit_box_reg_and_sub else None
    bsub_full = np.zeros((NUM_CLASSES, N_SUB), dtype=np.float32) if fit_box_reg_and_sub else None
    Wsub_oof = np.zeros((N_FOLDS, D, NUM_CLASSES, N_SUB), dtype=np.float32) if fit_box_reg_and_sub else None
    bsub_oof = np.zeros((N_FOLDS, NUM_CLASSES, N_SUB), dtype=np.float32) if fit_box_reg_and_sub else None

    Breg_W_full = np.zeros((NUM_CLASSES, D, 4), dtype=np.float32) if fit_box_reg_and_sub else None
    Breg_b_full = np.zeros((NUM_CLASSES, 4), dtype=np.float32) if fit_box_reg_and_sub else None
    Breg_W_oof = np.zeros((N_FOLDS, NUM_CLASSES, D, 4), dtype=np.float32) if fit_box_reg_and_sub else None
    Breg_b_oof = np.zeros((N_FOLDS, NUM_CLASSES, 4), dtype=np.float32) if fit_box_reg_and_sub else None

    with threadpool_limits(limits=workers):
        for c in range(NUM_CLASSES):
            G_h_fold = np.zeros((N_FOLDS, D, D), dtype=np.float32)
            s_h_fold = np.zeros((N_FOLDS, D), dtype=np.float64)
            n_h_fold = np.zeros(N_FOLDS, dtype=np.int64)
            for f in range(N_FOLDS):
                if hard_X[c][f]:
                    Xhf = np.vstack(hard_X[c][f])
                    G_h_fold[f] = Xhf.T @ Xhf
                    s_h_fold[f] = Xhf.sum(axis=0, dtype=np.float64)
                    n_h_fold[f] = Xhf.shape[0]
                    hard_X[c][f] = []
            G_h_tot = G_h_fold.sum(axis=0)
            s_h_tot = s_h_fold.sum(axis=0)
            n_h_tot = int(n_h_fold.sum())

            for hold_f in [-1] + list(range(N_FOLDS)):
                Xp_c, up_c, _, M_p, mu_p, xy_p, ybp, M_i, mu_i = compute_class_pos_inter_moments(c, holdout_fold=hold_f)
                nh = (n_h_tot - int(n_h_fold[hold_f])) if hold_f >= 0 else n_h_tot
                if nh > 10:
                    Gh = (G_h_tot - G_h_fold[hold_f]) if hold_f >= 0 else G_h_tot
                    sh = (s_h_tot - s_h_fold[hold_f]) if hold_f >= 0 else s_h_tot
                    M_neg = (0.28 * M_bg + 0.20 * M_i) + np.float32(0.52 / float(nh)) * Gh
                    mu_neg = 0.28 * mu_bg + 0.20 * mu_i + 0.52 * (sh / float(nh))
                else:
                    M_neg = 0.65 * M_bg + 0.35 * M_i
                    mu_neg = 0.65 * mu_bg + 0.35 * mu_i

                w_c, b_c, cf_c = solve_centered_moments_cholesky(
                    M_p, mu_p, xy_p, ybp, M_neg, mu_neg, pi_pos=0.20, gamma_reg=gamma_reg
                )
                if hold_f < 0:
                    W1_full[:, c], b1_full[c] = w_c, b_c
                else:
                    W1_oof[hold_f, :, c], b1_oof[hold_f, c] = w_c, b_c

                if fit_box_reg_and_sub:
                    ws, bs = fit_subcategories_with_cholesky(
                        Xp_c, up_c, cf_c, mu_p, mu_neg, w_c, float(b_c),
                        n_sub=N_SUB, pi_pos=0.20, seed=700 + c * 13 + (hold_f + 1),
                    )
                    if hold_f < 0:
                        Wsub_full[:, c, :], bsub_full[c, :] = ws, bs
                    else:
                        Wsub_oof[hold_f, :, c, :], bsub_oof[hold_f, c, :] = ws, bs

                    fmask = (fold_pos != hold_f) if hold_f >= 0 else np.ones(X_pos.shape[0], dtype=bool)
                    rm_idx = np.where(fmask & (ir_pos[:, c] >= 0.50))[0]
                    if rm_idx.size > 3000:
                        rm_idx = rm_idx[np.linspace(0, rm_idx.size - 1, 3000, dtype=np.int32)]
                    if rm_idx.size > 0:
                        T_r = compute_box_targets(boxes_pos[rm_idx], gt_pos[rm_idx, c, :])
                        rw = ((ir_pos[rm_idx, c] - 0.40) ** 2).astype(np.float64)
                        bw_w, bw_b = solve_centered_multitarget_ridge(X_pos[rm_idx], T_r, rw, gamma_reg=0.40)
                        if hold_f < 0:
                            Breg_W_full[c], Breg_b_full[c] = bw_w, bw_b
                        else:
                            Breg_W_oof[hold_f, c], Breg_b_oof[hold_f, c] = bw_w, bw_b

    del X_pos, ir_pos, id_pos, fold_pos, boxes_pos, gt_pos, G_obj_fold, G_obj_tot, M_bg, hard_X
    gc.collect()
    print(f"[{modality_name}] Pass 2 mining & Full+OOF Stage-1 solved in {time.time() - t_m:.1f}s", flush=True)

    return {
        "W1_full": W1_full,
        "b1_full": b1_full,
        "W1_oof": W1_oof,
        "b1_oof": b1_oof,
        "Wsub_full": Wsub_full,
        "bsub_full": bsub_full,
        "Wsub_oof": Wsub_oof,
        "bsub_oof": bsub_oof,
        "Breg_W_full": Breg_W_full,
        "Breg_b_full": Breg_b_full,
        "Breg_W_oof": Breg_W_oof,
        "Breg_b_oof": Breg_b_oof,
    }


def extract_image_stage2_candidates(
    libs: NativeLibs,
    rgb: np.ndarray,
    props_meta: np.ndarray,
    cb: dict,
    seg_lut: np.ndarray,
    g_scene,
    W_hog: np.ndarray,
    b_hog: np.ndarray,
    W_sub_flat: np.ndarray,
    b_sub_flat: np.ndarray,
    Breg_W_flat: np.ndarray,
    Breg_b_flat: np.ndarray,
    W_fv: np.ndarray,
    b_fv: np.ndarray,
    max_cand_per_cls: int = 26,
    pre_thresh: float = -0.85,
    use_tta: bool = True,
    X_global_train=None,
    global_full_models=None,
):
    """Run full multi-modal Stage-1 scoring + box regression + post-regression re-scoring
    + 96-dim Stage-2 feature construction for a single image."""
    h, w = rgb.shape[:2]
    if props_meta.shape[0] == 0:
        return [
            (np.empty((0, STAGE2_DIM), dtype=np.float32), np.empty((0, 4), dtype=np.float32))
            for _ in range(NUM_CLASSES)
        ]

    props_b = props_meta[:, :4]
    pyr_o = libs.create_hog_pyr(rgb)
    fv_o = libs.create_fv_ctx(rgb, cb, build_box_sat=1, slot_id=0)
    seg_ptr = libs.create_seg_sat(rgb, seg_lut)
    pyr_f = 0
    fv_f = 0
    if use_tta:
        rgb_f = np.ascontiguousarray(rgb[:, ::-1, :])
        pyr_f = libs.create_hog_pyr(rgb_f)
        fv_f = libs.create_fv_ctx(rgb_f, cb, build_box_sat=1, slot_id=1)

    try:
        if g_scene is None:
            whole_b = np.array([[1.0, 1.0, float(w), float(h)]], dtype=np.float32)
            spm0 = libs.get_global_spm(fv_o)
            hog0 = libs.extract_hog_from_pyr(pyr_o, whole_b)[0]
            if use_tta:
                spm1 = libs.get_global_spm(fv_f)
                hog1 = libs.extract_hog_from_pyr(pyr_f, whole_b)[0]
                spm = 0.5 * (spm0 + spm1)
                ghog = 0.5 * (hog0 + hog1)
            else:
                spm = spm0
                ghog = hog0
            spm /= max(1e-8, float(np.linalg.norm(spm)))
            ghog /= max(1e-8, float(np.linalg.norm(ghog)))
            gvec = np.concatenate([0.84 * spm, 0.54 * ghog]).astype(np.float32)
            gvec /= max(1e-8, float(np.linalg.norm(gvec)))
            g_scene = predict_global_scene_one(gvec, X_global_train, global_full_models)

        hog_fo = libs.extract_hog_from_pyr(pyr_o, props_b)
        if use_tta:
            props_bf = flip_boxes(props_b, w)
            hog_ff = libs.extract_hog_from_pyr(pyr_f, props_bf)
            S_hog = 0.5 * ((hog_fo @ W_hog + b_hog[None, :]) + (hog_ff @ W_hog + b_hog[None, :]))
            S_sub = 0.5 * (
                (hog_fo @ W_sub_flat + b_sub_flat[None, :]) + (hog_ff @ W_sub_flat + b_sub_flat[None, :])
            ).reshape(-1, NUM_CLASSES, N_SUB)
            dlt_o = (hog_fo @ Breg_W_flat + Breg_b_flat[None, :]).reshape(-1, NUM_CLASSES, 4)
            dlt_f = (hog_ff @ Breg_W_flat + Breg_b_flat[None, :]).reshape(-1, NUM_CLASSES, 4)
            dlt_f[:, :, 0] = -dlt_f[:, :, 0]
            deltas = 0.5 * (dlt_o + dlt_f)
            del hog_fo, hog_ff
        else:
            S_hog = hog_fo @ W_hog + b_hog[None, :]
            S_sub = (hog_fo @ W_sub_flat + b_sub_flat[None, :]).reshape(-1, NUM_CLASSES, N_SUB)
            deltas = (hog_fo @ Breg_W_flat + Breg_b_flat[None, :]).reshape(-1, NUM_CLASSES, 4)
            del hog_fo
        S_sub_max = S_sub.max(axis=2)

        fv_fo = libs.extract_fv_from_ctx(fv_o, props_b)
        if use_tta:
            fv_ff = libs.extract_fv_from_ctx(fv_f, props_bf)
            S_fv = 0.5 * ((fv_fo @ W_fv + b_fv[None, :]) + (fv_ff @ W_fv + b_fv[None, :]))
            del fv_fo, fv_ff
        else:
            S_fv = fv_fo @ W_fv + b_fv[None, :]
            del fv_fo

        img_max_comb = (0.50 * S_hog + 0.50 * S_fv).max(axis=0)
        S_pre = 0.44 * S_hog + 0.16 * S_sub_max + 0.40 * S_fv + 0.20 * g_scene[None, :]

        rboxes_list = []
        cands_info = []
        offset = 0
        for c in range(NUM_CLASSES):
            sc_c = S_pre[:, c]
            valid_idx = np.where(sc_c > pre_thresh)[0]
            if valid_idx.size < 4:
                valid_idx = np.argsort(-sc_c)[: min(8, sc_c.size)]
            keep_rel = pre_nms_indices(props_b[valid_idx], sc_c[valid_idx], iou_thresh=0.70, max_keep=max_cand_per_cls)
            c_idx = valid_idx[keep_rel]
            if c_idx.size == 0:
                cands_info.append((c, 0, 0, c_idx, np.empty((0, 4), dtype=np.float32)))
                continue
            rb = apply_box_deltas(props_b[c_idx], deltas[c_idx, c, :], w, h)
            rboxes_list.append(rb)
            cands_info.append((c, offset, offset + rb.shape[0], c_idx, rb))
            offset += rb.shape[0]

        if not rboxes_list:
            return [
                (np.empty((0, STAGE2_DIM), dtype=np.float32), np.empty((0, 4), dtype=np.float32))
                for _ in range(NUM_CLASSES)
            ]

        all_rb = np.vstack(rboxes_list)
        rhog_o = libs.extract_hog_from_pyr(pyr_o, all_rb)
        rfv_o = libs.extract_fv_from_ctx(fv_o, all_rb)
        if use_tta:
            all_rbf = flip_boxes(all_rb, w)
            rhog_f = libs.extract_hog_from_pyr(pyr_f, all_rbf)
            rS_hog = 0.5 * ((rhog_o @ W_hog + b_hog[None, :]) + (rhog_f @ W_hog + b_hog[None, :]))
            rS_sub = 0.5 * (
                (rhog_o @ W_sub_flat + b_sub_flat[None, :]) + (rhog_f @ W_sub_flat + b_sub_flat[None, :])
            ).reshape(-1, NUM_CLASSES, N_SUB)
            del rhog_o, rhog_f
            rfv_f = libs.extract_fv_from_ctx(fv_f, all_rbf)
            rS_fv = 0.5 * ((rfv_o @ W_fv + b_fv[None, :]) + (rfv_f @ W_fv + b_fv[None, :]))
            del rfv_o, rfv_f
        else:
            rS_hog = rhog_o @ W_hog + b_hog[None, :]
            rS_sub = (rhog_o @ W_sub_flat + b_sub_flat[None, :]).reshape(-1, NUM_CLASSES, N_SUB)
            rS_fv = rfv_o @ W_fv + b_fv[None, :]
            del rhog_o, rfv_o

        r_seg63 = libs.extract_seg_boxes(seg_ptr, all_rb)

        out_per_cls = []
        for c, s_i, e_i, c_idx, rb in cands_info:
            if s_i == e_i:
                out_per_cls.append((np.empty((0, STAGE2_DIM), dtype=np.float32), rb))
                continue
            hb_c = S_hog[c_idx, c]
            fb_c = S_fv[c_idx, c]
            ha_slice = rS_hog[s_i:e_i].copy()
            fa_slice = rS_fv[s_i:e_i].copy()
            rb_out = rb.copy()

            # Self-Verifying Box Regression: if moved box degraded combined visual score, revert smoothly toward original proposal!
            cb_bef = 0.5 * hb_c + 0.5 * fb_c
            cb_aft = 0.5 * ha_slice[:, c] + 0.5 * fa_slice[:, c]
            degraded = cb_aft < (cb_bef - 0.04)
            if np.any(degraded):
                orig_b = props_b[c_idx[degraded]]
                rb_out[degraded] = 0.25 * rb_out[degraded] + 0.75 * orig_b
                ha_slice[degraded, c] = 0.30 * ha_slice[degraded, c] + 0.70 * hb_c[degraded]
                fa_slice[degraded, c] = 0.30 * fa_slice[degraded, c] + 0.70 * fb_c[degraded]

            F_c = build_stage2_features_for_class(
                c=c,
                hog_b=hb_c,
                sub_b=S_sub_max[c_idx, c],
                fv_b=fb_c,
                hog_a_all=ha_slice,
                sub_a_c=rS_sub[s_i:e_i, c, :],
                fv_a_all=fa_slice,
                seg63=r_seg63[s_i:e_i],
                g_scene=g_scene,
                img_max_comb=img_max_comb,
                dlt=deltas[c_idx, c, :],
                rboxes=rb_out,
                prio=props_meta[c_idx, 4],
                log_cons=props_meta[c_idx, 5],
                width=w,
                height=h,
            )
            out_per_cls.append((F_c, rb_out))
        return out_per_cls
    finally:
        libs.free_hog_pyr(pyr_o)
        libs.free_hog_pyr(pyr_f)
        libs.free_fv_ctx(fv_o)
        libs.free_fv_ctx(fv_f)
        libs.free_seg_sat(seg_ptr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data"))
    parser.add_argument("--train-splits", type=str, default="train,dev")
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lib-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t_start = time.time()
    libs = NativeLibs(args.lib_dir)

    splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]
    train_items = collect_training_items(args.data_root, splits)
    n_train = len(train_items)
    print(
        f"[Detector v3] Training on splits={splits} ({n_train} images), "
        f"hog_dim={libs.hog_dim}, fv_box_dim={libs.fv_box_dim}, fv_global_dim={libs.fv_global_dim}",
        flush=True,
    )

    cached_anns = [parse_voc_xml(xp) for _, xp, _ in train_items]

    # Step 1: Fit Unsupervised PCA + Diagonal GMM Codebook & Empirical Segmentation Color LUT
    t0 = time.time()
    cb = fit_pca_gmm_codebook(libs, train_items, workers=args.workers)
    seg_lut = fit_segmentation_color_lut(libs, train_items, cached_anns, num_classes=NUM_CLASSES, workers=args.workers)
    print(f"[Detector v3] Step 1 (PCA+GMM Codebook & SegColor LUT) fit in {time.time() - t0:.1f}s", flush=True)

    # Step 2: Generate & cache proposals ONCE + extract Global Image Descriptors & fit 5-fold Scene Context
    t0 = time.time()
    cached_props = [None] * n_train
    global_dim = libs.fv_global_dim + libs.hog_dim
    X_global_train = np.empty((n_train, global_dim), dtype=np.float32)

    def prop_and_global_one(idx):
        img_p, _, _ = train_items[idx]
        rgb = libs.load_rgb(img_p)
        pmeta = libs.proposals(rgb, max_props=2100, dedup_iou=0.88)
        gvec = extract_global_descriptor(libs, rgb, cb)
        return idx, pmeta, gvec

    chunk_size = 64
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for start in range(0, n_train, chunk_size):
                for idx, pmeta, gvec in ex.map(prop_and_global_one, range(start, min(n_train, start + chunk_size))):
                    cached_props[idx] = pmeta
                    X_global_train[idx] = gvec

    with threadpool_limits(limits=args.workers):
        global_oof, global_full_models = fit_global_scene_models(
            X_global_train, cached_anns, n_folds=N_FOLDS, num_classes=NUM_CLASSES
        )
    print(f"[Detector v3] Step 2 (Proposals + Global Scene Context KRR) done in {time.time() - t0:.1f}s", flush=True)

    # Step 3A: Fit Modality 1 — Multi-Scale RoI HOG+Color + 3-Subcategory Mixture + Box Regressor (Full + 5-Fold OOF)
    hog_models = fit_modality_stage1(
        modality_name="HOG+Color",
        D=libs.hog_dim,
        extract_fn=lambda rgb, boxes, slot: libs.extract_hog_boxes(rgb, boxes),
        train_items=train_items,
        cached_props=cached_props,
        cached_anns=cached_anns,
        workers=args.workers,
        fit_box_reg_and_sub=True,
        gamma_reg=0.32,
    )

    # Step 3B: Fit Modality 2 — Dense RootSIFT+Color Region+Context+Split Fisher Vector (Full + 5-Fold OOF)
    fv_models = fit_modality_stage1(
        modality_name="Region-FV",
        D=libs.fv_box_dim,
        extract_fn=lambda rgb, boxes, slot: libs.extract_fv_boxes(rgb, cb, boxes, slot_id=slot),
        train_items=train_items,
        cached_props=cached_props,
        cached_anns=cached_anns,
        workers=args.workers,
        fit_box_reg_and_sub=False,
        gamma_reg=0.36,
    )

    # Step 4: Extract Leak-Free 5-Fold OOF Stage-2 Candidates & Fit Extra-Trees + Cholesky Ridge Meta-Models
    t0 = time.time()
    W_sub_oof_flat = hog_models["Wsub_oof"].reshape(N_FOLDS, libs.hog_dim, NUM_CLASSES * N_SUB)
    b_sub_oof_flat = hog_models["bsub_oof"].reshape(N_FOLDS, NUM_CLASSES * N_SUB)
    Breg_W_oof_flat = hog_models["Breg_W_oof"].transpose(0, 2, 1, 3).reshape(N_FOLDS, libs.hog_dim, NUM_CLASSES * 4)
    Breg_b_oof_flat = hog_models["Breg_b_oof"].reshape(N_FOLDS, NUM_CLASSES * 4)

    s2_X = [[] for _ in range(NUM_CLASSES)]
    s2_ureg = [[] for _ in range(NUM_CLASSES)]
    s2_udiff = [[] for _ in range(NUM_CLASSES)]

    def build_oof_stage2_one(idx):
        img_p, _, _ = train_items[idx]
        f = idx % N_FOLDS
        rgb = libs.load_rgb(img_p)
        pmeta = cached_props[idx]
        reg_boxes, reg_cls, diff_boxes, diff_cls = cached_anns[idx]

        per_cls = extract_image_stage2_candidates(
            libs=libs,
            rgb=rgb,
            props_meta=pmeta,
            cb=cb,
            seg_lut=seg_lut,
            g_scene=global_oof[idx],
            W_hog=hog_models["W1_oof"][f],
            b_hog=hog_models["b1_oof"][f],
            W_sub_flat=W_sub_oof_flat[f],
            b_sub_flat=b_sub_oof_flat[f],
            Breg_W_flat=Breg_W_oof_flat[f],
            Breg_b_flat=Breg_b_oof_flat[f],
            W_fv=fv_models["W1_oof"][f],
            b_fv=fv_models["b1_oof"][f],
            max_cand_per_cls=18,
            pre_thresh=-0.80,
            use_tta=False,
        )

        labeled = []
        for c in range(NUM_CLASSES):
            Fc, rboxes = per_cls[c]
            if Fc.shape[0] == 0:
                continue
            rc_m = reg_cls == c
            dc_m = diff_cls == c
            ur = pairwise_iou(rboxes, reg_boxes[rc_m]).max(axis=1) if np.any(rc_m) else np.zeros(Fc.shape[0], dtype=np.float32)
            ud = pairwise_iou(rboxes, diff_boxes[dc_m]).max(axis=1) if np.any(dc_m) else np.zeros(Fc.shape[0], dtype=np.float32)
            labeled.append((c, Fc, ur, ud))
        return labeled

    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for start in range(0, n_train, chunk_size):
                for labeled in ex.map(build_oof_stage2_one, range(start, min(n_train, start + chunk_size))):
                    for c, Fc, ur, ud in labeled:
                        s2_X[c].append(Fc)
                        s2_ureg[c].append(ur)
                        s2_udiff[c].append(ud)

    # Free OOF weights & cached training proposals
    del cached_props, cached_anns, global_oof
    del hog_models["W1_oof"], hog_models["b1_oof"], hog_models["Wsub_oof"], hog_models["bsub_oof"]
    del hog_models["Breg_W_oof"], hog_models["Breg_b_oof"], fv_models["W1_oof"], fv_models["b1_oof"]
    del W_sub_oof_flat, b_sub_oof_flat, Breg_W_oof_flat, Breg_b_oof_flat
    gc.collect()

    print(f"[Detector v3] Extracted OOF Stage-2 candidate table in {time.time() - t0:.1f}s; fitting Extra-Trees...", flush=True)
    t_fit2 = time.time()
    stage2_models = []
    with threadpool_limits(limits=args.workers):
        for c in range(NUM_CLASSES):
            Xc = np.vstack(s2_X[c])
            ur_c = np.concatenate(s2_ureg[c])
            ud_c = np.concatenate(s2_udiff[c])
            s2_X[c], s2_ureg[c], s2_udiff[c] = [], [], []
            mdl = Stage2ClassModel(cls_idx=c, workers=args.workers)
            mdl.fit(Xc, ur_c, ud_c)
            stage2_models.append(mdl)
    del s2_X, s2_ureg, s2_udiff
    gc.collect()
    print(f"[Detector v3] Stage-2 Extra-Trees + Meta-Ridge fit for 20 classes in {time.time() - t_fit2:.1f}s", flush=True)

    # Step 5: Inference on TEST_DIR using Full-Train Models + Box Voting NMS
    t_inf = time.time()
    test_imgs = sorted(args.test_dir.glob("*.jpg"))
    print(f"[Detector v3] Running inference on {len(test_imgs)} images in {args.test_dir}...", flush=True)

    W_hog_full = hog_models["W1_full"]
    b_hog_full = hog_models["b1_full"]
    W_sub_full_flat = hog_models["Wsub_full"].reshape(libs.hog_dim, NUM_CLASSES * N_SUB)
    b_sub_full_flat = hog_models["bsub_full"].reshape(NUM_CLASSES * N_SUB)
    Breg_W_full_flat = hog_models["Breg_W_full"].transpose(1, 0, 2).reshape(libs.hog_dim, NUM_CLASSES * 4)
    Breg_b_full_flat = hog_models["Breg_b_full"].reshape(NUM_CLASSES * 4)
    W_fv_full = fv_models["W1_full"]
    b_fv_full = fv_models["b1_full"]

    def predict_test_one(img_p: Path):
        stem = img_p.stem
        rgb = libs.load_rgb(img_p)
        pmeta = libs.proposals(rgb, max_props=2200, dedup_iou=0.88)
        if pmeta.shape[0] == 0:
            return stem, [[] for _ in range(NUM_CLASSES)]

        per_cls = extract_image_stage2_candidates(
            libs=libs,
            rgb=rgb,
            props_meta=pmeta,
            cb=cb,
            seg_lut=seg_lut,
            g_scene=None,
            W_hog=W_hog_full,
            b_hog=b_hog_full,
            W_sub_flat=W_sub_full_flat,
            b_sub_flat=b_sub_full_flat,
            Breg_W_flat=Breg_W_full_flat,
            Breg_b_flat=Breg_b_full_flat,
            W_fv=W_fv_full,
            b_fv=b_fv_full,
            max_cand_per_cls=32,
            pre_thresh=-0.88,
            use_tta=True,
            X_global_train=X_global_train,
            global_full_models=global_full_models,
        )
        return stem, per_cls

    # Process test images in chunks of 64 so Extra-Trees batch-predicts cleanly with low overhead!
    all_dets = [[] for _ in range(NUM_CLASSES)]
    for start in range(0, len(test_imgs), chunk_size):
        batch_paths = test_imgs[start:start + chunk_size]
        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                batch_cands = list(ex.map(predict_test_one, batch_paths))

        # Batch Stage-2 Extra-Trees prediction per class across the 64-image chunk!
        for c in range(NUM_CLASSES):
            non_empty = [(i, batch_cands[i][0], batch_cands[i][1][c][0], batch_cands[i][1][c][1])
                         for i in range(len(batch_cands)) if batch_cands[i][1][c][0].shape[0] > 0]
            if not non_empty:
                continue
            X_cat = np.vstack([x[2] for x in non_empty])
            scores_cat = stage2_models[c].predict(X_cat)
            cur = 0
            for _, stem, Fc, rboxes in non_empty:
                k = Fc.shape[0]
                sc_img = scores_cat[cur:cur + k]
                cur += k
                kb, ks = box_voting_nms(rboxes, sc_img, nms_iou=0.38, vote_iou=0.65, max_keep=20)
                for j in range(kb.shape[0]):
                    all_dets[c].append((float(ks[j]), stem, float(kb[j, 0]), float(kb[j, 1]), float(kb[j, 2]), float(kb[j, 3])))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for existing in args.out_dir.iterdir():
        if existing.is_file() or existing.is_symlink():
            existing.unlink()

    for c, cls_name in enumerate(CLASSES):
        rows = all_dets[c]
        rows.sort(key=lambda r: -r[0])
        if len(rows) > 25000:
            rows = rows[:25000]
        out_path = args.out_dir / f"comp3_det_test_{cls_name}.txt"
        with out_path.open("w", encoding="ascii") as f:
            for sc, stem, x1, y1, x2, y2 in rows:
                if all(map(math.isfinite, (sc, x1, y1, x2, y2))):
                    x2 = max(x1, x2)
                    y2 = max(y1, y2)
                    f.write(f"{stem} {sc:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")

    print(
        f"[Detector v3] Inference done in {time.time() - t_inf:.1f}s; "
        f"Total pipeline time = {time.time() - t_start:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
