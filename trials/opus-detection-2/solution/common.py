import os, glob, numpy as np, xml.etree.ElementTree as ET
CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
CI = {c: i for i, c in enumerate(CLASSES)}
def load_ann(d):
    out = {}
    for f in sorted(glob.glob(d + '/*.xml')):
        b, c, df = [], [], []
        for o in ET.parse(f).findall('object'):
            bb = o.find('bndbox')
            b.append([float(bb.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')])
            c.append(CI[o.findtext('name')]); df.append(int(o.findtext('difficult')))
        out[os.path.basename(f)[:-4]] = (np.array(b, np.float32).reshape(-1, 4), np.array(c, np.int32), np.array(df, np.int32))
    return out
def iou_mat(a, b):
    # inclusive pixel boxes
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0, x1 - x0 + 1); ih = np.maximum(0, y1 - y0 + 1); I = iw * ih
    A = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1); B = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return I / (A[:, None] + B[None] - I)
