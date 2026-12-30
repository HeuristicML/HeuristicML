"""Fast selective-search-style proposals: Felzenszwalb segmentation (numba union-find)
+ hierarchical similarity merging (colour/texture/size/fill). No learned components."""
import numpy as np, heapq, cv2
from numba import njit

@njit(cache=True)
def _uf(eu, ev, ew, n, scale, min_size):
    cnt = eu.shape[0]
    hist = np.zeros(256, np.int64)
    for k in range(cnt):
        hist[ew[k]] += 1
    pos = np.zeros(256, np.int64)
    acc = 0
    for t in range(256):
        pos[t] = acc; acc += hist[t]
    order = np.empty(cnt, np.int32)
    cur = pos.copy()
    for k in range(cnt):
        t = ew[k]; order[cur[t]] = k; cur[t] += 1
    parent = np.arange(n, dtype=np.int32)
    size = np.ones(n, np.int32)
    tau = np.full(n, float(scale), np.float64)
    for oi in range(cnt):
        k = order[oi]
        a = eu[k]; b = ev[k]
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]; b = parent[b]
        if a != b:
            wt = ew[k]
            lim = tau[a] if tau[a] < tau[b] else tau[b]
            if wt <= lim:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
                tau[a] = scale / size[a] + wt
    for oi in range(cnt):
        k = order[oi]
        a = eu[k]; b = ev[k]
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]; b = parent[b]
        if a != b and (size[a] < min_size or size[b] < min_size):
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a; size[a] += size[b]
    labels = np.empty(n, np.int32)
    remap = np.full(n, -1, np.int32)
    R = 0
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        if remap[r] < 0:
            remap[r] = R; R += 1
        labels[i] = remap[r]
    return labels, R

def _fz(img, scale, min_size):
    H, W, _ = img.shape
    ii = np.arange(H * W, dtype=np.int32).reshape(H, W)
    us = []; vs = []; ws = []
    def add(u, v, a, b):
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(2).astype(np.int32)
        us.append(u.ravel()); vs.append(v.ravel()); ws.append(d.ravel())
    add(ii[:, :-1], ii[:, 1:], img[:, :-1], img[:, 1:])
    add(ii[:-1, :], ii[1:, :], img[:-1, :], img[1:, :])
    add(ii[:-1, :-1], ii[1:, 1:], img[:-1, :-1], img[1:, 1:])
    add(ii[:-1, 1:], ii[1:, :-1], img[:-1, 1:], img[1:, :-1])
    eu = np.concatenate(us); ev = np.concatenate(vs); ew = np.concatenate(ws)
    lab, R = _uf(eu, ev, ew, H * W, scale, min_size)
    return lab.reshape(H, W), R

@njit(cache=True)
def _stats(img, labels, R, gx, gy):
    H, W, _ = img.shape
    sizes = np.zeros(R, np.float64)
    boxes = np.empty((R, 4), np.float64)
    for r in range(R):
        boxes[r, 0] = W; boxes[r, 1] = H; boxes[r, 2] = -1; boxes[r, 3] = -1
    col = np.zeros((R, 48), np.float64)
    tex = np.zeros((R, 8), np.float64)
    for y in range(H):
        for x in range(W):
            r = labels[y, x]
            sizes[r] += 1
            if x < boxes[r, 0]: boxes[r, 0] = x
            if y < boxes[r, 1]: boxes[r, 1] = y
            if x > boxes[r, 2]: boxes[r, 2] = x
            if y > boxes[r, 3]: boxes[r, 3] = y
            col[r, img[y, x, 0] >> 4] += 1
            col[r, 16 + (img[y, x, 1] >> 4)] += 1
            col[r, 32 + (img[y, x, 2] >> 4)] += 1
            mag = np.sqrt(gx[y, x] ** 2 + gy[y, x] ** 2)
            b = int((np.arctan2(gy[y, x], gx[y, x]) + np.pi) * (8 / (2 * np.pi))) & 7
            tex[r, b] += mag
    for r in range(R):
        for c in range(3):
            s = 0.0
            for k in range(16):
                s += col[r, c * 16 + k]
            if s > 0:
                for k in range(16):
                    col[r, c * 16 + k] /= s
        s = 0.0
        for k in range(8):
            s += tex[r, k]
        if s > 0:
            for k in range(8):
                tex[r, k] /= s
    return sizes, boxes, col, tex

def proposals(img, max_boxes=700, min_side=12, fz_scale=100.0, fz_min=30, sigma=0.8):
    H, W = img.shape[:2]
    imsize = float(H * W)
    img_s = cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img
    labels, R = _fz(np.ascontiguousarray(img_s), fz_scale, fz_min)
    g = img.astype(np.float32).mean(2)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]; gy[1:-1, :] = g[2:, :] - g[:-2, :]
    sizes_a, boxes_a, col_a, tex_a = _stats(np.ascontiguousarray(img), labels, R, gx, gy)
    MR = 2 * R + 4
    sizes = np.zeros(MR); boxes = np.zeros((MR, 4)); col = np.zeros((MR, 48)); tex = np.zeros((MR, 8))
    sizes[:R] = sizes_a; boxes[:R] = boxes_a; col[:R] = col_a; tex[:R] = tex_a
    a = labels[:, :-1].ravel(); b = labels[:, 1:].ravel()
    c = labels[:-1, :].ravel(); d = labels[1:, :].ravel()
    p = np.concatenate([a, c]); q = np.concatenate([b, d])
    m = p != q
    lo = np.minimum(p[m], q[m]); hi = np.maximum(p[m], q[m])
    pairs = np.unique(lo.astype(np.int64) * (R + 1) + hi)
    neigh = [set() for _ in range(MR)]
    heap = []
    def push_sims(k, nk):
        if not nk:
            return
        nk = np.fromiter(nk, np.int32, len(nk))
        s = 2.0 - (sizes[k] + sizes[nk]) / imsize
        bx1 = np.minimum(boxes[k, 0], boxes[nk, 0]); by1 = np.minimum(boxes[k, 1], boxes[nk, 1])
        bx2 = np.maximum(boxes[k, 2], boxes[nk, 2]); by2 = np.maximum(boxes[k, 3], boxes[nk, 3])
        bb = (bx2 - bx1 + 1) * (by2 - by1 + 1)
        s += 1.0 - (bb - sizes[k] - sizes[nk]) / imsize
        s += np.minimum(col[k], col[nk]).sum(1)
        s += np.minimum(tex[k], tex[nk]).sum(1)
        for t, st in zip(nk, s):
            if k < t:
                heapq.heappush(heap, (-st, k, int(t)))
            else:
                heapq.heappush(heap, (-st, int(t), k))
    for pq in pairs:
        i = int(pq // (R + 1)); j = int(pq % (R + 1))
        neigh[i].add(j); neigh[j].add(i)
    for i in range(R):
        push_sims(i, {j for j in neigh[i] if j > i})
    ver = np.zeros(MR, np.int8)
    out = []
    for i in range(R):
        if sizes[i] >= 20:
            out.append(boxes[i].copy())
    cur = R
    while heap and cur < MR:
        ns, i, j = heapq.heappop(heap)
        if ver[i] or ver[j]:
            continue
        k = cur; cur += 1
        si, sj = sizes[i], sizes[j]; sk = si + sj
        sizes[k] = sk
        boxes[k, 0] = min(boxes[i, 0], boxes[j, 0]); boxes[k, 1] = min(boxes[i, 1], boxes[j, 1])
        boxes[k, 2] = max(boxes[i, 2], boxes[j, 2]); boxes[k, 3] = max(boxes[i, 3], boxes[j, 3])
        col[k] = (col[i] * si + col[j] * sj) / sk
        tex[k] = (tex[i] * si + tex[j] * sj) / sk
        nk = (neigh[i] | neigh[j]) - {i, j}
        neigh[k] = nk
        ver[i] = 1; ver[j] = 1
        for t in nk:
            neigh[t].discard(i); neigh[t].discard(j); neigh[t].add(k)
        push_sims(k, nk)
        out.append(boxes[k].copy())
    if not out:
        return np.zeros((0, 4), np.float32)
    B = np.array(out, np.float32)
    keep = (B[:, 2] - B[:, 0] >= min_side) & (B[:, 3] - B[:, 1] >= min_side)
    B = B[keep]
    areas = (B[:, 2] - B[:, 0] + 1) * (B[:, 3] - B[:, 1] + 1)
    selB = np.empty((min(len(B), max_boxes * 2), 4), np.float32)
    selA = np.empty(len(selB), np.float32)
    ns = 0
    for idx in range(len(B)):
        b = B[idx]
        lo = max(0, ns - 40)
        if ns > lo:
            KB = selB[lo:ns]; KA = selA[lo:ns]
            xx1 = np.maximum(b[0], KB[:, 0]); yy1 = np.maximum(b[1], KB[:, 1])
            xx2 = np.minimum(b[2], KB[:, 2]); yy2 = np.minimum(b[3], KB[:, 3])
            inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
            iou = inter / (areas[idx] + KA - inter)
            if iou.max() > 0.92:
                continue
        selB[ns] = b; selA[ns] = areas[idx]; ns += 1
        if ns >= len(selB):
            break
    B = selB[:ns]
    if len(B) > max_boxes:
        idx = np.linspace(0, len(B) - 1, max_boxes).astype(int)
        B = B[idx]
    return np.ascontiguousarray(B)
