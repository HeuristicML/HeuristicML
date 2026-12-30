import os
import ctypes
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcvcore.so")
_LIB = ctypes.CDLL(_LIB_PATH)

c_u8_p = ctypes.POINTER(ctypes.c_uint8)
c_f32_p = ctypes.POINTER(ctypes.c_float)
c_i32_p = ctypes.POINTER(ctypes.c_int32)
c_int = ctypes.c_int
c_float = ctypes.c_float

_LIB.selective_search.argtypes = [c_u8_p, c_int, c_int, c_int, c_int, c_f32_p, c_int]
_LIB.selective_search.restype = c_int

_LIB.nms_boxes.argtypes = [c_f32_p, c_f32_p, c_int, c_float, c_int, c_i32_p]
_LIB.nms_boxes.restype = c_int

_LIB.soft_nms_boxes.argtypes = [c_f32_p, c_f32_p, c_int, c_float, c_float, c_int, c_float, c_int, c_i32_p, c_f32_p]
_LIB.soft_nms_boxes.restype = c_int

_LIB.compute_color_edge_map.argtypes = [c_u8_p, c_int, c_int, c_f32_p, c_f32_p]
_LIB.compute_color_edge_map.restype = None

_LIB.edge_boxes.argtypes = [c_f32_p, c_f32_p, c_int, c_int, c_int, c_float, c_float, c_float, c_int, c_f32_p]
_LIB.edge_boxes.restype = c_int

_LIB.compute_edge_box_features.argtypes = [c_f32_p, c_f32_p, c_int, c_int, c_f32_p, c_int, c_f32_p]
_LIB.compute_edge_box_features.restype = None

_LIB.compute_fhog.argtypes = [c_u8_p, c_int, c_int, c_int, c_f32_p, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
_LIB.compute_fhog.restype = None

_LIB.pool_fhog_rois.argtypes = [c_f32_p, c_int, c_int, c_int, c_f32_p, c_int, c_int, c_int, c_float, c_f32_p]
_LIB.pool_fhog_rois.restype = None

_LIB.compute_dense_sift.argtypes = [c_u8_p, c_int, c_int, c_int, c_int, c_int, c_f32_p, c_f32_p, c_int]
_LIB.compute_dense_sift.restype = c_int

_LIB.compute_dense_color_desc.argtypes = [c_u8_p, c_int, c_int, c_int, c_int, c_int, c_f32_p, c_f32_p, c_int]
_LIB.compute_dense_color_desc.restype = c_int

_LIB.compute_roi_color_texture_features.argtypes = [c_u8_p, c_int, c_int, c_f32_p, c_int, c_f32_p]
_LIB.compute_roi_color_texture_features.restype = None

_LIB.compute_roi_cov_matrices.argtypes = [c_u8_p, c_int, c_int, c_f32_p, c_int, c_f32_p, c_f32_p]
_LIB.compute_roi_cov_matrices.restype = None

_LIB.gmm_assign_topk.argtypes = [c_f32_p, c_int, c_int, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_i32_p, c_f32_p]
_LIB.gmm_assign_topk.restype = None

_LIB.fv_pool_rois.argtypes = [
    c_f32_p, c_i32_p, c_f32_p, c_f32_p, c_int, c_int, c_int,
    c_f32_p, c_f32_p, c_f32_p, c_int,
    c_f32_p, c_int, c_int, c_int, c_int, c_float, c_f32_p
]
_LIB.fv_pool_rois.restype = None

_LIB.fv_score_rois.argtypes = [
    c_f32_p, c_i32_p, c_f32_p, c_f32_p, c_int, c_int, c_int,
    c_f32_p, c_f32_p, c_f32_p, c_int,
    c_f32_p, c_int, c_int, c_int, c_int, c_float,
    c_f32_p, c_f32_p, c_int, c_f32_p
]
_LIB.fv_score_rois.restype = None

_LIB.iou_matrix_c.argtypes = [c_f32_p, c_int, c_f32_p, c_int, c_f32_p]
_LIB.iou_matrix_c.restype = None

_LIB.conv_fhog_template.argtypes = [c_f32_p, c_int, c_int, c_f32_p, c_int, c_int, c_f32_p]
_LIB.conv_fhog_template.restype = None



_LIB.fv_score_rois_fast.argtypes = [
    c_f32_p, c_i32_p, c_f32_p, c_f32_p, c_int, c_int, c_int,
    c_f32_p, c_f32_p, c_f32_p, c_int,
    c_f32_p, c_int, c_int, c_int, c_int, c_float,
    c_f32_p, c_f32_p, c_int, c_f32_p
]
_LIB.fv_score_rois_fast.restype = None

def selective_search(rgb, work_max_dim=280, mode=0, max_out=800):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W, _ = rgb.shape
    out = np.empty((max_out, 6), dtype=np.float32)
    n = _LIB.selective_search(
        rgb.ctypes.data_as(c_u8_p), H, W, int(work_max_dim), int(mode),
        out.ctypes.data_as(c_f32_p), int(max_out)
    )
    return out[:n]


def compute_color_edge_map(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W, _ = rgb.shape
    mag = np.empty((H, W), dtype=np.float32)
    ori = np.empty((H, W), dtype=np.float32)
    _LIB.compute_color_edge_map(rgb.ctypes.data_as(c_u8_p), H, W,
                                mag.ctypes.data_as(c_f32_p), ori.ctypes.data_as(c_f32_p))
    return mag, ori


def edge_boxes(mag, ori, work_max_dim=320, alpha=0.65, beta=0.72, min_score=0.01, max_out=500):
    mag = np.ascontiguousarray(mag, dtype=np.float32)
    ori = np.ascontiguousarray(ori, dtype=np.float32)
    H, W = mag.shape
    out = np.empty((max_out, 5), dtype=np.float32)
    n = _LIB.edge_boxes(
        mag.ctypes.data_as(c_f32_p), ori.ctypes.data_as(c_f32_p), H, W,
        int(work_max_dim), float(alpha), float(beta), float(min_score), int(max_out),
        out.ctypes.data_as(c_f32_p)
    )
    return out[:n]


def compute_edge_box_features(mag, ori, boxes):
    mag = np.ascontiguousarray(mag, dtype=np.float32)
    ori = np.ascontiguousarray(ori, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    H, W = mag.shape
    N = len(boxes)
    out = np.empty((N, 10), dtype=np.float32)
    if N > 0:
        _LIB.compute_edge_box_features(
            mag.ctypes.data_as(c_f32_p), ori.ctypes.data_as(c_f32_p), H, W,
            boxes.ctypes.data_as(c_f32_p), N, out.ctypes.data_as(c_f32_p)
        )
    return out


def nms(boxes, scores, iou_thresh=0.35, max_keep=100):
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    scores = np.ascontiguousarray(scores, dtype=np.float32)
    N = len(boxes)
    if N == 0:
        return np.empty(0, dtype=np.int32)
    out = np.empty(min(max_keep, N), dtype=np.int32)
    k = _LIB.nms_boxes(boxes.ctypes.data_as(c_f32_p), scores.ctypes.data_as(c_f32_p),
                       N, float(iou_thresh), int(max_keep), out.ctypes.data_as(c_i32_p))
    return out[:k]


def soft_nms(boxes, scores, sigma=0.45, score_thresh=-10.0, method=1, iou_thresh=0.35, max_keep=100):
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    scores = np.ascontiguousarray(scores, dtype=np.float32)
    N = len(boxes)
    if N == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    out_i = np.empty(min(max_keep, N), dtype=np.int32)
    out_s = np.empty(min(max_keep, N), dtype=np.float32)
    k = _LIB.soft_nms_boxes(
        boxes.ctypes.data_as(c_f32_p), scores.ctypes.data_as(c_f32_p), N,
        float(sigma), float(score_thresh), int(method), float(iou_thresh), int(max_keep),
        out_i.ctypes.data_as(c_i32_p), out_s.ctypes.data_as(c_f32_p)
    )
    return out_i[:k], out_s[:k]


def compute_fhog(rgb, cell=8):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W, _ = rgb.shape
    bh, bw = H // cell, W // cell
    if bh < 3 or bw < 3:
        return np.zeros((0, 0, 31), dtype=np.float32)
    out = np.empty((bh - 2, bw - 2, 31), dtype=np.float32)
    oh = c_int(0)
    ow = c_int(0)
    _LIB.compute_fhog(rgb.ctypes.data_as(c_u8_p), H, W, int(cell),
                      out.ctypes.data_as(c_f32_p), ctypes.byref(oh), ctypes.byref(ow))
    return out[:oh.value, :ow.value]


def pool_fhog_rois(fhog, cell, boxes, gh=8, gw=8, pad_frac=0.0):
    fhog = np.ascontiguousarray(fhog, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    N = len(boxes)
    if N == 0 or fhog.shape[0] == 0 or fhog.shape[1] == 0:
        return np.zeros((N, gh * gw * 31), dtype=np.float32)
    out = np.empty((N, gh * gw * 31), dtype=np.float32)
    _LIB.pool_fhog_rois(
        fhog.ctypes.data_as(c_f32_p), fhog.shape[0], fhog.shape[1], int(cell),
        boxes.ctypes.data_as(c_f32_p), N, int(gh), int(gw), float(pad_frac),
        out.ctypes.data_as(c_f32_p)
    )
    return out


def compute_dense_sift(rgb, bin_size=6, stride=6, root_norm=1, max_pts=6000):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W, _ = rgb.shape
    desc = np.empty((max_pts, 128), dtype=np.float32)
    xy = np.empty((max_pts, 2), dtype=np.float32)
    n = _LIB.compute_dense_sift(
        rgb.ctypes.data_as(c_u8_p), H, W, int(bin_size), int(stride), int(root_norm),
        desc.ctypes.data_as(c_f32_p), xy.ctypes.data_as(c_f32_p), int(max_pts)
    )
    return desc[:n], xy[:n]


def compute_dense_color_desc(rgb, bin_size=8, stride=8, cspace=3, max_pts=6000):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W, _ = rgb.shape
    desc = np.empty((max_pts, 120), dtype=np.float32)
    xy = np.empty((max_pts, 2), dtype=np.float32)
    n = _LIB.compute_dense_color_desc(
        rgb.ctypes.data_as(c_u8_p), H, W, int(bin_size), int(stride), int(cspace),
        desc.ctypes.data_as(c_f32_p), xy.ctypes.data_as(c_f32_p), int(max_pts)
    )
    return desc[:n], xy[:n]


def compute_roi_color_texture_features(rgb, boxes):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    H, W, _ = rgb.shape
    N = len(boxes)
    out = np.empty((N, 178), dtype=np.float32)
    if N > 0:
        _LIB.compute_roi_color_texture_features(
            rgb.ctypes.data_as(c_u8_p), H, W,
            boxes.ctypes.data_as(c_f32_p), N, out.ctypes.data_as(c_f32_p)
        )
    return out


def compute_roi_cov_matrices(rgb, boxes):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    H, W, _ = rgb.shape
    N = len(boxes)
    out_cov = np.empty((N, 78), dtype=np.float32)
    out_mean = np.empty((N, 12), dtype=np.float32)
    if N > 0:
        _LIB.compute_roi_cov_matrices(
            rgb.ctypes.data_as(c_u8_p), H, W,
            boxes.ctypes.data_as(c_f32_p), N,
            out_cov.ctypes.data_as(c_f32_p), out_mean.ctypes.data_as(c_f32_p)
        )
    return out_cov, out_mean


def gmm_assign_topk(xp, means, inv_var, log_const, top_m=3):
    xp = np.ascontiguousarray(xp, dtype=np.float32)
    means = np.ascontiguousarray(means, dtype=np.float32)
    inv_var = np.ascontiguousarray(inv_var, dtype=np.float32)
    log_const = np.ascontiguousarray(log_const, dtype=np.float32)
    M, D = xp.shape
    K = means.shape[0]
    if M == 0:
        return np.empty((0, top_m), dtype=np.int32), np.empty((0, top_m), dtype=np.float32)
    out_k = np.empty((M, top_m), dtype=np.int32)
    out_q = np.empty((M, top_m), dtype=np.float32)
    _LIB.gmm_assign_topk(
        xp.ctypes.data_as(c_f32_p), M, D,
        means.ctypes.data_as(c_f32_p), inv_var.ctypes.data_as(c_f32_p), log_const.ctypes.data_as(c_f32_p),
        K, int(top_m), out_k.ctypes.data_as(c_i32_p), out_q.ctypes.data_as(c_f32_p)
    )
    return out_k, out_q


def fv_pool_rois(xy, kidx, q, xp, means, inv_std, sqrt_w, boxes,
                 pyr_mode=1, order_mode=1, include_ring=0, ring_expand=0.25):
    xy = np.ascontiguousarray(xy, dtype=np.float32)
    kidx = np.ascontiguousarray(kidx, dtype=np.int32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    xp = np.ascontiguousarray(xp, dtype=np.float32)
    means = np.ascontiguousarray(means, dtype=np.float32)
    inv_std = np.ascontiguousarray(inv_std, dtype=np.float32)
    sqrt_w = np.ascontiguousarray(sqrt_w, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    M, D = xp.shape
    top_m = kidx.shape[1]
    K = means.shape[0]
    N_roi = len(boxes)
    n_cells = {0: 1, 1: 5, 2: 4, 3: 8}[pyr_mode]
    total_cells = n_cells + (1 if include_ring else 0)
    total_dim = total_cells * (2 if order_mode else 1) * K * D
    out = np.empty((N_roi, total_dim), dtype=np.float32)
    if N_roi > 0:
        _LIB.fv_pool_rois(
            xy.ctypes.data_as(c_f32_p), kidx.ctypes.data_as(c_i32_p),
            q.ctypes.data_as(c_f32_p), xp.ctypes.data_as(c_f32_p),
            M, D, top_m,
            means.ctypes.data_as(c_f32_p), inv_std.ctypes.data_as(c_f32_p), sqrt_w.ctypes.data_as(c_f32_p), K,
            boxes.ctypes.data_as(c_f32_p), N_roi,
            int(pyr_mode), int(order_mode), int(include_ring), float(ring_expand),
            out.ctypes.data_as(c_f32_p)
        )
    return out


def fv_score_rois(xy, kidx, q, xp, means, inv_std, sqrt_w, boxes, W, b,
                  pyr_mode=1, order_mode=1, include_ring=0, ring_expand=0.25):
    xy = np.ascontiguousarray(xy, dtype=np.float32)
    kidx = np.ascontiguousarray(kidx, dtype=np.int32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    xp = np.ascontiguousarray(xp, dtype=np.float32)
    means = np.ascontiguousarray(means, dtype=np.float32)
    inv_std = np.ascontiguousarray(inv_std, dtype=np.float32)
    sqrt_w = np.ascontiguousarray(sqrt_w, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    M, D = xp.shape
    top_m = kidx.shape[1]
    K = means.shape[0]
    N_roi = len(boxes)
    n_cls = W.shape[0]
    out = np.empty((N_roi, n_cls), dtype=np.float32)
    if N_roi > 0:
        _LIB.fv_score_rois(
            xy.ctypes.data_as(c_f32_p), kidx.ctypes.data_as(c_i32_p),
            q.ctypes.data_as(c_f32_p), xp.ctypes.data_as(c_f32_p),
            M, D, top_m,
            means.ctypes.data_as(c_f32_p), inv_std.ctypes.data_as(c_f32_p), sqrt_w.ctypes.data_as(c_f32_p), K,
            boxes.ctypes.data_as(c_f32_p), N_roi,
            int(pyr_mode), int(order_mode), int(include_ring), float(ring_expand),
            W.ctypes.data_as(c_f32_p), b.ctypes.data_as(c_f32_p), n_cls,
            out.ctypes.data_as(c_f32_p)
        )
    return out



def fv_score_rois_fast(xy, kidx, q, xp, means, inv_std, sqrt_w, boxes, W_T, b,
                       pyr_mode=1, order_mode=1, include_ring=0, ring_expand=0.25):
    xy = np.ascontiguousarray(xy, dtype=np.float32)
    kidx = np.ascontiguousarray(kidx, dtype=np.int32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    xp = np.ascontiguousarray(xp, dtype=np.float32)
    means = np.ascontiguousarray(means, dtype=np.float32)
    inv_std = np.ascontiguousarray(inv_std, dtype=np.float32)
    sqrt_w = np.ascontiguousarray(sqrt_w, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    W_T = np.ascontiguousarray(W_T, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    M, D = xp.shape
    top_m = kidx.shape[1]
    K = means.shape[0]
    N_roi = len(boxes)
    n_cls = W_T.shape[1]
    out = np.empty((N_roi, n_cls), dtype=np.float32)
    if N_roi > 0:
        _LIB.fv_score_rois_fast(
            xy.ctypes.data_as(c_f32_p), kidx.ctypes.data_as(c_i32_p),
            q.ctypes.data_as(c_f32_p), xp.ctypes.data_as(c_f32_p),
            M, D, top_m,
            means.ctypes.data_as(c_f32_p), inv_std.ctypes.data_as(c_f32_p), sqrt_w.ctypes.data_as(c_f32_p), K,
            boxes.ctypes.data_as(c_f32_p), N_roi,
            int(pyr_mode), int(order_mode), int(include_ring), float(ring_expand),
            W_T.ctypes.data_as(c_f32_p), b.ctypes.data_as(c_f32_p), n_cls,
            out.ctypes.data_as(c_f32_p)
        )
    return out

def conv_fhog_template(fhog, tmpl):
    fhog = np.ascontiguousarray(fhog, dtype=np.float32)
    tmpl = np.ascontiguousarray(tmpl, dtype=np.float32)
    fH, fW, _ = fhog.shape
    tH, tW, _ = tmpl.shape
    if fH < tH or fW < tW:
        return np.zeros((0, 0), dtype=np.float32)
    out = np.empty((fH - tH + 1, fW - tW + 1), dtype=np.float32)
    _LIB.conv_fhog_template(fhog.ctypes.data_as(c_f32_p), fH, fW,
                            tmpl.ctypes.data_as(c_f32_p), tH, tW,
                            out.ctypes.data_as(c_f32_p))
    return out
