"""Core utilities: optical flow, semi-Lagrangian advection, contingency tables."""
import numpy as np, cv2, os, glob
cv2.setNumThreads(1)
H = W = 384
THR = np.array([16, 74, 133, 160, 181, 219])

def list_split(d, sub='input'):
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, sub, '*.npy')))

_dis = {}
def flow_pair(a, b, blur=2.0):
    """Dense optical flow u with a(x) ~ b(x+u(x)); a is the earlier frame, b the later one.
    Classical DIS variational flow (OpenCV) on blurred, square-root compressed VIL."""
    if blur > 0:
        a = cv2.GaussianBlur(a, (0, 0), blur); b = cv2.GaussianBlur(b, (0, 0), blur)
    A = np.clip(np.sqrt(a.astype(np.float32) / 255.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    B = np.clip(np.sqrt(b.astype(np.float32) / 255.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if 'fast' not in _dis:
        _dis['fast'] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    return _dis['fast'].calc(A, B, None)

XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

def mean_flow(frames, K=4, decay=0.7):
    """Time-weighted Lagrangian mean flow attached to the particles of the last frame."""
    T = len(frames)
    acc = np.zeros((H, W, 2), np.float32); wsum = 0.0
    x = XX.copy(); y = YY.copy()
    w = 1.0
    for k in range(K):
        t = T - 1 - k
        if t - 1 < 0: break
        u = flow_pair(frames[t - 1], frames[t])
        acc += w * u; wsum += w
        if k < K - 1:
            x = x - cv2.remap(u[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            y = y - cv2.remap(u[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w *= decay
    return acc / wsum

def backward_map(flow, tau, iters=2):
    """Source coordinates for target pixel (x,y): solve x + tau*flow(x) = y by fixed-point iteration."""
    x = XX - tau * flow[..., 0]; y = YY - tau * flow[..., 1]
    for _ in range(iters):
        fx = cv2.remap(flow[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fy = cv2.remap(flow[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x = XX - tau * fx; y = YY - tau * fy
    return x, y

def warp(img, x, y, interp=cv2.INTER_LINEAR, border=0):
    return cv2.remap(img, x, y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

def lagrangian_fields(frames, KL=3, K=4, decay=0.7):
    """Returns J (KL+1,H,W): frames t0, t0-1, .. t0-KL traced back along the flow and resampled on the
    t0 grid, and the mean flow on the t0 grid."""
    fl = mean_flow(frames, K, decay)
    T = len(frames); J = np.zeros((KL + 1, H, W), np.float32)
    x = XX.copy(); y = YY.copy()
    for k in range(KL + 1):
        J[k] = warp(frames[T - 1 - k].astype(np.float32), x, y)
        if k < KL and T - 2 - k >= 0:
            u = flow_pair(frames[T - 2 - k], frames[T - 1 - k])
            x = x - cv2.remap(u[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            y = y - cv2.remap(u[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return J, fl

def advect_leads(J, fl):
    """Forward advection of every Lagrangian field to leads 1..12: (12, KL+1, H, W)."""
    out = np.zeros((12, J.shape[0], H, W), np.float32)
    for k in range(12):
        bx, by = backward_map(fl, k + 1)
        for j in range(J.shape[0]):
            out[k, j] = warp(J[j], bx, by)
    return out
