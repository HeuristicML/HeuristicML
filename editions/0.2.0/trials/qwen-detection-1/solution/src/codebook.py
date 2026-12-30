"""Visual codebook via Lloyd k-means (discrete assignment + closed-form means)."""
import numpy as np, cv2
from siftfeat import image_sift
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def build_codebook(paths, K=256, seed=0):
    rng = np.random.RandomState(seed)
    sel = paths[::max(1,len(paths)//160)][:160]
    des_l = []
    for f in sel:
        img = cv2.imread(f)
        if img is None: continue
        pts, des = image_sift(img, 700)
        if len(des): des_l.append(des)
    D = np.concatenate(des_l)
    D = D/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-6)
    if len(D) > 60000: D = D[rng.choice(len(D),60000,replace=False)]
    with threadpool_limits(limits=1, user_api='blas'):
        km = KMeans(n_clusters=K, n_init=1, max_iter=25, random_state=seed, algorithm='lloyd').fit(D)
    cb = km.cluster_centers_
    cb = cb/np.maximum(np.linalg.norm(cb,axis=1,keepdims=True),1e-6)
    return cb.astype(np.float32)
