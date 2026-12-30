import os, glob, numpy as np
from xml.etree import ElementTree

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
C2I = {c: i for i, c in enumerate(CLASSES)}
NC = len(CLASSES)

def load_ann(ann_dir):
    """id -> (K,5) array [cls, difficult, x1,y1,x2,y2] 0-based half-open."""
    out = {}
    for p in sorted(glob.glob(os.path.join(ann_dir, '*.xml'))):
        objs = []
        for o in ElementTree.parse(p).findall('object'):
            b = [float(o.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            objs.append([C2I[o.findtext('name')], float(o.findtext('difficult')),
                         b[0] - 1, b[1] - 1, b[2], b[3]])
        out[os.path.splitext(os.path.basename(p))[0]] = np.array(objs, np.float32).reshape(-1, 6)
    return out

def list_images(d):
    fs = sorted(glob.glob(os.path.join(d, '*.jpg')))
    return fs

def iou_mat(A, B):
    """A (n,4) B (m,4) x1y1x2y2 half-open -> (n,m)"""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), np.float32)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    w = np.clip(x2 - x1, 0, None); h = np.clip(y2 - y1, 0, None)
    inter = w * h
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)

def nms(boxes, scores, thr):
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(x2 - x1, 1) * np.maximum(y2 - y1, 1)
    order = np.argsort(-scores, kind='stable'); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        w = np.clip(xx2 - xx1, 0, None); h = np.clip(yy2 - yy1, 0, None)
        inter = w * h
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[iou <= thr]
    return np.array(keep, np.int64)
