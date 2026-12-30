import numpy as np, cv2
H = W = 384
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
def build_feats(x13, nlead=12, version=2):
    """x13: uint8 (13,H,W). returns (H*W, nf) float32 and feature names."""
    x = x13.astype(np.float32)
    last = x[12]
    fl = cv2.calcOpticalFlowFarneback(np.ascontiguousarray(x13[8]), np.ascontiguousarray(x13[12]), None,
                                      0.5, 4, 21, 5, 7, 1.5, 0)
    V = fl / 4.0
    V = cv2.blur(V, (9, 9))
    vx = np.ascontiguousarray(V[..., 0]); vy = np.ascontiguousarray(V[..., 1])
    advs = []
    for s in range(1, nlead + 1):
        mx = (_xx - s * vx).astype(np.float32); my = (_yy - s * vy).astype(np.float32)
        advs.append(cv2.remap(last, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    advs = np.stack(advs)
    cols = []; names = []
    def add(name, m):
        cols.append(np.asarray(m, np.float32).reshape(-1)); names.append(name)
    add('x12', last)
    add('x11', x[11]); add('x9', x[9]); add('x7', x[7]); add('x3', x[3]); add('x0', x[0])
    for l in range(nlead):
        add(f'adv{l+1}', advs[l])
    for k in [3, 7, 15, 31, 63]:
        add(f'mean{k}', cv2.blur(last, (k, k)))
    m2 = cv2.blur(last * last, (7, 7)); m1 = cv2.blur(last, (7, 7))
    add('std7', np.sqrt(np.maximum(m2 - m1 * m1, 0)))
    add('trend15', cv2.blur(last - x[7], (15, 15)))
    add('trend5', cv2.blur(last - x[11], (5, 5)))
    mean13 = x.mean(0)
    add('mean13_7', cv2.blur(mean13, (7, 7)))
    add('max5', cv2.dilate(last, np.ones((5, 5), np.uint8)))
    add('max15', cv2.dilate(last, np.ones((15, 15), np.uint8)))
    add('max31', cv2.dilate(last, np.ones((31, 31), np.uint8)))
    add('vx', vx); add('vy', vy)
    spd = np.sqrt(vx * vx + vy * vy)
    add('spd', spd)
    add('spd_m15', cv2.blur(spd, (15, 15)))
    dvx = np.gradient(vx, axis=1); dvy = np.gradient(vy, axis=0)
    add('div', cv2.blur(dvx + dvy, (9, 9)))
    add('advmax', advs.max(0))
    add('advmean', advs.mean(0))
    fr = (last >= 16).mean(); fr74 = (last >= 74).mean()
    fr_first = (x[0] >= 16).mean(); fr_mid = (x[6] >= 16).mean()
    add('w_frac16', np.full((H, W), fr, np.float32))
    add('w_frac74', np.full((H, W), fr74, np.float32))
    add('w_growth', np.full((H, W), fr - fr_first, np.float32))
    add('w_growth2', np.full((H, W), fr - fr_mid, np.float32))
    add('w_mean', np.full((H, W), last.mean(), np.float32))
    if version >= 2:
        def src(frame, s):
            mx = (_xx - s * vx).astype(np.float32); my = (_yy - s * vy).astype(np.float32)
            return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        s1 = src(x[11], 1); s2 = src(x[10], 2); s3 = src(x[9], 3)
        add('src1', s1); add('src2', s2); add('src3', s3)
        add('g1', last - s1); add('g2', last - s2)
        add('g1s', cv2.blur(last - s1, (5, 5)))
        b16 = (last < 16).astype(np.uint8); b74 = (last < 74).astype(np.uint8)
        d16 = cv2.distanceTransform(b16, cv2.DIST_L2, 5); d74 = cv2.distanceTransform(b74, cv2.DIST_L2, 5)
        add('dist16', np.minimum(d16, 200)); add('dist74', np.minimum(d74, 200))
        ind = (last >= 16).astype(np.float32)
        add('frac16_15', cv2.blur(ind, (15, 15))); add('frac16_63', cv2.blur(ind, (63, 63)))
    if version >= 3:
        for l in [2, 5, 8, 11]:
            a = advs[l]
            add(f'd5_{l+1}', cv2.dilate(a, np.ones((5, 5), np.uint8)))
            add(f'd11_{l+1}', cv2.dilate(a, np.ones((11, 11), np.uint8)))
            add(f'b9_{l+1}', cv2.blur(a, (9, 9)))
        fl31 = cv2.calcOpticalFlowFarneback(np.ascontiguousarray(x13[8]), np.ascontiguousarray(x13[12]), None,
                                            0.5, 4, 31, 5, 7, 1.5, 0)
        V31 = cv2.blur(fl31 / 4.0, (9, 9))
        vx31 = np.ascontiguousarray(V31[..., 0]); vy31 = np.ascontiguousarray(V31[..., 1])
        for s in [3, 6, 12]:
            mx = (_xx - s * vx31).astype(np.float32); my = (_yy - s * vy31).astype(np.float32)
            add(f'w31_{s}', cv2.remap(last, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    if version >= 4:
        Ls = [last]
        for k in range(1, 13):
            mx = (_xx - k * vx).astype(np.float32); my = (_yy - k * vy).astype(np.float32)
            Ls.append(cv2.remap(x[12 - k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        Lk = np.stack(Ls)
        kk = np.arange(len(Ls), dtype=np.float32); kc = kk - kk.mean()
        slope = np.tensordot(kc, Lk, axes=(0, 0)) / np.sum(kc * kc)
        add('path_slope', -slope)
        add('path_max', Lk.max(0)); add('path_min', Lk.min(0)); add('path_mean', Lk.mean(0))
        add('path_L3', Lk[3]); add('path_L6', Lk[6]); add('path_L12', Lk[12])
    F = np.stack(cols, axis=1)
    return F, names
