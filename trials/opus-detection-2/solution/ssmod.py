import ctypes, numpy as np, cv2, os
cv2.setNumThreads(0)
_d = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(os.path.join(_d, 'libss.so'))
def P(a): return a.ctypes.data_as(ctypes.c_void_p)
def run_ss(bgr, ks=(50., 100.), minside=14, sigma=0.8, spaces=('lab', 'hsv')):
    H, W = bgr.shape[:2]
    ims = []
    for s in spaces:
        if s == 'lab': ims.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
        elif s == 'hsv': ims.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL))
        else: ims.append(bgr)
    im = np.ascontiguousarray(np.stack(ims))
    ks = np.array(ks, np.float32)
    nh = len(ims) * len(ks) * 2
    mb = 8000; mm = 60000
    boxes = np.empty((mb, 6), np.int32); mer = np.empty((mm, 2), np.int32)
    nl = np.zeros(nh, np.int32); nm = np.zeros(nh, np.int32)
    lw, lh = W // 4 + 1, H // 4 + 1
    lab = np.empty((nh // 2, lh, lw), np.uint16)
    n = L.ss_run(P(im), len(ims), W, H, P(ks), len(ks), ctypes.c_float(sigma), minside, P(boxes), mb, P(mer), mm, P(nl), P(nm), P(lab), lw, lh)
    tot = int(nm.sum())
    return dict(boxes=boxes[:n].copy(), mer=mer[:tot].astype(np.uint16), nl=nl, nm=nm, lab=lab)
