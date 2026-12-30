import os, sys, json, glob, time, hashlib, re, warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, eigh, svd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.mixture import GaussianMixture
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from sklearn.ensemble import ExtraTreesRegressor
from nltk.stem import PorterStemmer
from skimage.feature import hog
import cv2

SEED = 81723
N_VISUAL_WORDS = 256
FEATURE_VERSION = 'flickr8k-hand-v6-k256-vlad-fisher'


def log(*x):
    print(time.strftime('%H:%M:%S'), *x, flush=True)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def image_files(folder):
    files = glob.glob(os.path.join(folder, '*.png'))
    return sorted(files, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def get_thread_sift():
    import threading
    if not hasattr(get_thread_sift, 'local'):
        get_thread_sift.local = threading.local()
    s = getattr(get_thread_sift.local, 'sift', None)
    if s is None:
        s = cv2.SIFT_create(nfeatures=360, contrastThreshold=0.02, edgeThreshold=12)
        get_thread_sift.local.sift = s
    return s


def extract_one(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError('image read failed')
    h, w = im.shape[:2]
    small = cv2.resize(im, (320, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kp, desc = get_thread_sift().detectAndCompute(gray, None)
    if desc is None:
        desc = np.zeros((0, 128), np.float32)
        xy = np.zeros((0, 2), np.float32)
    else:
        desc = np.asarray(desc, dtype=np.float32)
        xy = np.asarray([k.pt for k in kp], dtype=np.float32)
        xy[:, 0] /= float(gray.shape[1])
        xy[:, 1] /= float(gray.shape[0])
        xy = np.clip(xy, 0.0, 0.999999)

    # Spatial histograms of quantized HSV colors.
    color_im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(color_im, cv2.COLOR_BGR2HSV)
    hbin = (hsv[:, :, 0].astype(np.int32) * 8 // 180).clip(0, 7)
    sbin = (hsv[:, :, 1].astype(np.int32) * 4 // 256).clip(0, 3)
    vbin = (hsv[:, :, 2].astype(np.int32) * 2 // 256).clip(0, 1)
    ccode = ((hbin * 4 + sbin) * 2 + vbin).astype(np.int32)
    color = np.zeros((21, 64), np.float32)
    pos = 0
    for level in (1, 2, 4):
        ys = (np.arange(128, dtype=np.int32) * level // 128)[:, None]
        xs = (np.arange(128, dtype=np.int32) * level // 128)[None, :]
        cell = ys * level + xs
        ids = (cell * 64 + ccode).reshape(-1)
        hist = np.bincount(ids, minlength=level * level * 64).reshape(level * level, 64)
        color[pos:pos + level * level] = hist
        pos += level * level

    gray128 = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    hf = hog(gray128, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
             block_norm='L2-Hys', transform_sqrt=True, feature_vector=True)
    hf = np.asarray(hf, dtype=np.float32)
    return desc, xy, color, hf


def _unit_rows(a):
    a = np.asarray(a, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    a /= np.maximum(n, 1e-12)
    return a


def get_visual(paths):
    roots = (os.path.abspath(os.path.dirname(paths[0])), os.path.abspath(os.path.dirname(paths[-1])))
    tag = hashlib.sha1((FEATURE_VERSION + str(len(paths)) + roots[0] + roots[1]).encode()).hexdigest()[:16]
    cache_dir = os.environ.get('F8K_CACHE', '/work/.f8k_cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, 'features_' + tag + '.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        bow = z['bow']
        col = z['color']
        hg = z['hog']
        vlad = z['vlad']
        fisher = z['fisher']
        log('loaded visual cache', bow.shape, col.shape, hg.shape, vlad.shape, fisher.shape)
        return bow, col, hg, vlad, fisher

    log('extracting handcrafted features from', len(paths), 'images')
    t0 = time.time()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(extract_one, paths, chunksize=8))
    descs = [d[0] for d in data]
    points = [d[1] for d in data]
    color_counts = np.stack([d[2] for d in data]).astype(np.float32)
    hg = _unit_rows(np.stack([d[3] for d in data]).astype(np.float32))
    log('extracted', 'SIFT descriptors', sum(len(x) for x in descs), 'seconds', round(time.time()-t0, 1))

    # Unsupervised visual vocabulary learned only from supplied images.
    rng = np.random.default_rng(SEED)
    sample_parts = []
    for d in descs:
        if len(d):
            q = min(32, len(d))
            ix = rng.choice(len(d), q, replace=False)
            sample_parts.append(d[ix])
    sample = np.concatenate(sample_parts, axis=0).astype(np.float32, copy=False)
    log('fitting descriptor PCA and visual-word k-means on', len(sample), 'sampled descriptors')
    pca = PCA(n_components=32, svd_solver='randomized', random_state=SEED, n_oversamples=10, iterated_power=4)
    pca.fit(sample)
    pc = pca.components_.astype(np.float32)
    sample_pc = pca.transform(sample).astype(np.float32)
    gmm = GaussianMixture(n_components=64, covariance_type='diag', reg_covar=0.01,
                          max_iter=50, n_init=1, init_params='kmeans', random_state=SEED,
                          tol=1e-3)
    gmm.fit(sample_pc)
    del sample_pc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        km = MiniBatchKMeans(n_clusters=N_VISUAL_WORDS, random_state=SEED, batch_size=2048,
                             max_iter=70, n_init=2, reassignment_ratio=0.01,
                             max_no_improvement=12, tol=0.0)
        km.fit(sample)
    centers = km.cluster_centers_.astype(np.float32, copy=True)
    del sample, sample_parts
    log('visual vocabulary fitted in', round(time.time()-t0, 1), 'seconds')

    n = len(paths)
    k = N_VISUAL_WORDS
    bow_counts = np.zeros((n, 21, k), dtype=np.float32)
    lengths = [len(x) for x in descs]
    starts = np.zeros(n + 1, np.int64)
    starts[1:] = np.cumsum(lengths)
    all_desc = np.concatenate(descs, axis=0).astype(np.float32, copy=False) if starts[-1] else np.zeros((0,128),np.float32)
    all_xy = np.concatenate(points, axis=0).astype(np.float32, copy=False) if starts[-1] else np.zeros((0,2),np.float32)
    del descs, points, data
    labels = np.empty(starts[-1], dtype=np.int32)
    for a in range(0, len(all_desc), 18000):
        b = min(len(all_desc), a + 18000)
        labels[a:b] = km.predict(all_desc[a:b])

    # Intra-normalized, signed-square-root VLAD residual aggregation.
    vlad3 = np.zeros((n, k, pc.shape[0]), dtype=np.float32)
    for i in range(n):
        a, b = int(starts[i]), int(starts[i+1])
        if b > a:
            labs = labels[a:b]
            residual = (all_desc[a:b] - centers[labs]) @ pc.T
            np.add.at(vlad3[i], labs, residual)
    norms = np.linalg.norm(vlad3, axis=2, keepdims=True)
    vlad3 /= np.maximum(norms, 1e-12)
    vlad3 = np.sign(vlad3) * np.sqrt(np.abs(vlad3))
    vlad = _unit_rows(vlad3.reshape(n, -1))

    # Diagonal-GMM Fisher vectors from the same projected local descriptors.
    nw = np.maximum(gmm.weights_.astype(np.float32), 1e-8)
    mu = gmm.means_.astype(np.float32)
    sd = np.sqrt(np.maximum(gmm.covariances_.astype(np.float32), 1e-8))
    fisher = np.zeros((n, 2 * len(nw) * pc.shape[0]), dtype=np.float32)
    for i in range(n):
        a, b = int(starts[i]), int(starts[i+1])
        if b <= a:
            continue
        z = (all_desc[a:b] - pca.mean_.astype(np.float32)) @ pc.T
        resp = gmm.predict_proba(z).astype(np.float32, copy=False)
        dnorm = (z[:, None, :] - mu[None, :, :]) / sd[None, :, :]
        first = np.einsum('nk,nkd->kd', resp, dnorm, optimize=True) / float(len(z))
        second = np.einsum('nk,nkd->kd', resp, dnorm*dnorm - 1.0, optimize=True) / float(len(z) * np.sqrt(2.0))
        first /= np.sqrt(nw)[:, None]
        second /= np.sqrt(nw)[:, None]
        fv = np.concatenate([first.reshape(-1), second.reshape(-1)])
        fisher[i] = np.sign(fv) * np.sqrt(np.abs(fv))
    fisher = _unit_rows(fisher)
    del vlad3, norms, all_desc, km, pca, centers, pc, gmm

    for i in range(n):
        a, b = int(starts[i]), int(starts[i+1])
        if b <= a:
            continue
        xy = all_xy[a:b]
        words = labels[a:b]
        for li, level in enumerate((1, 2, 4)):
            cx = np.minimum((xy[:, 0] * level).astype(np.int32), level-1)
            cy = np.minimum((xy[:, 1] * level).astype(np.int32), level-1)
            cell = cy * level + cx
            hist = np.bincount(cell * k + words, minlength=level*level*k)
            bow_counts[i, sum(x*x for x in (1,2,4)[:li]):sum(x*x for x in (1,2,4)[:li+1])] = hist.reshape(level*level,k)
    del all_xy, labels

    # Image-level inverse document frequencies for visual and color words.
    df_b = np.count_nonzero(np.sum(bow_counts[:, :1, :], axis=1) > 0, axis=0)
    idf_b = np.log((n + 1.0) / (df_b + 1.0)) + 1.0
    df_c = np.count_nonzero(color_counts[:, :1, :] > 0, axis=(0, 1))
    idf_c = np.log((n + 1.0) / (df_c + 1.0)) + 1.0

    bow_flat = bow_counts.reshape(n, 21*k)
    color_flat = color_counts.reshape(n, 21*64)
    bow = np.zeros((n, 21*k), np.float32)
    col = np.zeros((n, 21*64), np.float32)
    levw = (1.0, 0.68, 0.46)
    pos_b = pos_c = 0
    for level, weight in zip((1,2,4), levw):
        nb = level*level*k
        bc = bow_flat[:, pos_b:pos_b+nb].copy().reshape(n, level*level, k)
        bc *= idf_b[None, None, :]
        sums = bc.sum(axis=(1,2), keepdims=True)
        bc = np.sqrt(bc / np.maximum(sums, 1e-12)) * weight
        bow[:, pos_b:pos_b+nb] = bc.reshape(n, nb)
        pos_b += nb

        nc = level*level*64
        cc = color_flat[:, pos_c:pos_c+nc].copy().reshape(n, level*level, 64)
        cc *= idf_c[None, None, :]
        sums = cc.sum(axis=(1,2), keepdims=True)
        cc = np.sqrt(cc / np.maximum(sums, 1e-12)) * weight
        col[:, pos_c:pos_c+nc] = cc.reshape(n, nc)
        pos_c += nc
    bow = _unit_rows(bow)
    col = _unit_rows(col)
    hg = _unit_rows(hg)
    log('visual feature shapes', bow.shape, col.shape, hg.shape, vlad.shape, fisher.shape, 'seconds', round(time.time()-t0, 1))
    np.savez(cache, bow=bow, color=col, hog=hg, vlad=vlad, fisher=fisher)
    return bow, col, hg, vlad, fisher


_stem = PorterStemmer()
_stop = set(ENGLISH_STOP_WORDS) - {
    'on','under','over','near','beside','behind','inside','outside','into','onto','with',
    'without','around','through','against','along','between','at','by','of','to','from',
    'off','up','down','across','while','as','after','before','above','below','among'
}
_word_re = re.compile(r"[a-z]+(?:'[a-z]+)?")

def tokenize(s):
    out = []
    for w in _word_re.findall(s.lower()):
        if w not in _stop and len(w) > 1:
            out.append(_stem.stem(w))
    return out


def text_features(train_caps, test_caps, owners, ntrain):
    log('vectorizing', len(train_caps), 'fit captions and', len(test_caps), 'gallery captions')
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                          ngram_range=(1,2), min_df=2, max_df=0.72, max_features=4500,
                          sublinear_tf=True, norm='l2', dtype=np.float32)
    both = vec.fit_transform(list(train_caps) + list(test_caps)).tocsr().astype(np.float32)
    nt = len(train_caps)
    trcap = both[:nt]
    tecap = both[nt:]
    own = np.asarray(owners, dtype=np.int64)
    counts = np.bincount(own, minlength=ntrain).astype(np.float32)
    if np.any(counts == 0):
        raise RuntimeError('an image has no training caption')
    aggmat = sp.csr_matrix((np.ones(len(own), np.float32), (own, np.arange(len(own)))),
                           shape=(ntrain, len(own)), dtype=np.float32)
    doc = (sp.diags(1.0 / counts) @ aggmat @ trcap).tocsr()
    doc = normalize(doc, norm='l2', axis=1, copy=False).astype(np.float32)
    log('text matrix', doc.shape, 'nnz', doc.nnz, 'candidate nnz', tecap.nnz)
    return doc, tecap, vec


def _score_z(q):
    q = np.asarray(q, dtype=np.float32)
    rz = (q - q.mean(axis=1, keepdims=True)) / np.maximum(q.std(axis=1, keepdims=True), 1e-6)
    cz = (q - q.mean(axis=0, keepdims=True)) / np.maximum(q.std(axis=0, keepdims=True), 1e-6)
    return rz, cz


def _add_diagonal(a, value):
    b = np.array(a, dtype=np.float64, order='F', copy=True)
    b.flat[::b.shape[0] + 1] += value
    return b


def score_pool(train_visual, test_visual, doc, captions, feature_names):
    bowtr, coltr, hgtr, vladtr, fishertr = train_visual
    bowte, colte, hgte, vladte, fisherte = test_visual
    ntrain = len(bowtr)
    ntest = len(bowte)
    ncap = captions.shape[0]

    # Soft local label propagation over handcrafted visual neighbors.
    sim = (0.40 * (bowte @ bowtr.T) +
           0.20 * (colte @ coltr.T) +
           0.12 * (hgte @ hgtr.T) +
           0.10 * (vladte @ vladtr.T) +
           0.18 * (fisherte @ fishertr.T)).astype(np.float32)
    nneigh = min(25, ntrain)
    inds = np.argpartition(-sim, nneigh - 1, axis=1)[:, :nneigh]
    vals = np.take_along_axis(sim, inds, axis=1)
    weights = np.exp(np.clip((vals - vals.max(axis=1, keepdims=True)) / 0.055, -30, 0))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    rows = np.repeat(np.arange(ntest), nneigh)
    W = sp.csr_matrix((weights.reshape(-1), (rows, inds.reshape(-1))),
                      shape=(ntest, ntrain), dtype=np.float32)

    y0 = doc.toarray().astype(np.float64)
    t0 = captions.toarray().astype(np.float64)
    p_knn = normalize(W @ y0.astype(np.float32), norm='l2', axis=1, copy=False)
    q_knn = np.asarray(captions @ p_knn.T, dtype=np.float32).T

    # Multimodal, centered visual and caption features for closed-form ridge and CCA.
    x = np.concatenate([np.sqrt(0.58) * bowtr,
                        np.sqrt(0.24) * coltr,
                        np.sqrt(0.18) * hgtr], axis=1).astype(np.float64)
    xt = np.concatenate([np.sqrt(0.58) * bowte,
                         np.sqrt(0.24) * colte,
                         np.sqrt(0.18) * hgte], axis=1).astype(np.float64)
    mx = x.mean(axis=0)
    my = y0.mean(axis=0)
    x -= mx
    xt -= mx
    y = y0 - my
    t = t0 - my
    log('forming closed-form multimodal covariance matrices', x.shape, y.shape)
    cxx = x.T @ x
    cyy = y.T @ y
    cxy = x.T @ y

    # Direct multivariate ridge in each retrieval direction.
    coef_i = cho_solve(cho_factor(_add_diagonal(cxx, 5.0), lower=True, check_finite=False),
                       cxy, check_finite=False)
    p_i = normalize((xt @ coef_i).astype(np.float32), norm='l2', axis=1, copy=False)
    t_norm = normalize(t.astype(np.float32), norm='l2', axis=1, copy=False)
    q_image = p_i @ t_norm.T
    del coef_i, p_i, t_norm

    coef_t = cho_solve(cho_factor(_add_diagonal(cyy, 5.0), lower=True, check_finite=False),
                       cxy.T, check_finite=False).T
    p_t = normalize((t @ coef_t.T).astype(np.float32), norm='l2', axis=1, copy=False)
    x_norm = normalize(xt.astype(np.float32), norm='l2', axis=1, copy=False)
    q_text = (p_t @ x_norm.T).T
    del coef_t, p_t, x_norm

    # Regularized CCA uses a generalized eigen-whitening and direct SVD.
    log('solving regularized CCA eigenproblem')
    ex, ux = eigh(cxx, check_finite=False, overwrite_a=False, driver='evd')
    ey, uy = eigh(cyy, check_finite=False, overwrite_a=False, driver='evd')
    m0 = ux.T @ cxy @ uy
    reg = 15.0
    sx = 1.0 / np.sqrt(np.maximum(ex + reg, 1e-8))
    sy = 1.0 / np.sqrt(np.maximum(ey + reg, 1e-8))
    cross = (sx[:, None] * m0) * sy[None, :]
    uc, _, vt = svd(cross, full_matrices=False, check_finite=False, lapack_driver='gesdd')
    vc = vt.T
    ncomp = min(64, uc.shape[1])
    zx = (xt @ ux) * sx
    zy = (t @ uy) * sy
    px = normalize((zx @ uc[:, :ncomp]).astype(np.float32), norm='l2', axis=1, copy=False)
    py = normalize((zy @ vc[:, :ncomp]).astype(np.float32), norm='l2', axis=1, copy=False)
    q_cca = px @ py.T
    del ux, uy, m0, cross, uc, vc, vt, zx, zy, px, py, ex, ey, sx, sy

    # Multi-output extremely randomized trees, trained on frequent unigrams selected from data.
    names = list(feature_names)
    df = np.asarray((doc > 0).sum(axis=0)).ravel()
    ids = np.asarray([j for j, term in enumerate(names)
                      if ' ' not in term and 20 <= df[j] <= 3000], dtype=np.int64)
    ids = ids[np.argsort(-df[ids])[:300]]
    target = (doc[:, ids] > 0).astype(np.float32).toarray()
    forest_x = np.concatenate([bowtr, coltr, hgtr], axis=1)
    forest_xt = np.concatenate([bowte, colte, hgte], axis=1)
    forest = ExtraTreesRegressor(n_estimators=50, max_features=0.10,
                                 min_samples_leaf=8, max_depth=18,
                                 criterion='squared_error', n_jobs=4,
                                 random_state=SEED)
    forest.fit(forest_x, target)
    pred = normalize(forest.predict(forest_xt).astype(np.float32), norm='l2', axis=1)
    q_forest = np.asarray(captions[:, ids] @ pred.T, dtype=np.float32).T
    del forest, forest_x, forest_xt, pred, target

    # Calibrate both retrieval directions, then apply the known five-captions-per-image
    # gallery constraint with a discrete maximum-weight assignment.
    z_knn = _score_z(q_knn)
    z_image = _score_z(q_image)
    z_text = _score_z(q_text)
    z_cca = _score_z(q_cca)
    z_forest = _score_z(q_forest)
    denom = 1.4
    zr = (0.20 * z_knn[0] + 0.40 * z_image[0] + 0.40 * z_text[0] +
          0.20 * z_cca[0] + 0.20 * z_forest[0]) / denom
    zc = (0.20 * z_knn[1] + 0.40 * z_image[1] + 0.40 * z_text[1] +
          0.20 * z_cca[1] + 0.20 * z_forest[1]) / denom
    scores = (0.15 * zr + 0.85 * zc).astype(np.float32)

    if ncap == 5 * ntest:
        # A square assignment creates five image slots per image and one owner per caption.
        expanded = np.ascontiguousarray(scores.T[:, np.repeat(np.arange(ntest), 5)], dtype=np.float64)
        _, slots = linear_sum_assignment(expanded, maximize=True)
        assigned_image = slots // 5
        scores[assigned_image, np.arange(ncap)] += np.float32(0.25)
        log('joint five-slot assignment completed')

    return scores, q_image, q_text, sim


def load_training_parts(use_dev):
    dirs = ['/data/train']
    if use_dev and os.path.isdir('/data/dev/input/images') and os.path.isfile('/data/dev/owners.json'):
        dirs.append('/data/dev')
    caps_all, owners_all, paths_all = [], [], []
    offset = 0
    for root in dirs:
        caps = read_json(os.path.join(root, 'input', 'captions.json'))
        owners = read_json(os.path.join(root, 'owners.json'))
        paths = image_files(os.path.join(root, 'input', 'images'))
        caps_all.extend(caps)
        owners_all.extend([int(x) + offset for x in owners])
        paths_all.extend(paths)
        offset += len(paths)
        log('loaded fit split', os.path.basename(root), 'images', len(paths), 'captions', len(caps))
    return paths_all, caps_all, owners_all, offset


def main():
    t_all = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    test_dir = os.path.abspath(test_dir)
    is_dev_rehearsal = os.path.normpath(test_dir) == os.path.normpath('/data/dev/input')
    train_paths, train_caps, owners, ntrain = load_training_parts(not is_dev_rehearsal)
    test_paths = image_files(os.path.join(test_dir, 'images'))
    test_caps = read_json(os.path.join(test_dir, 'captions.json'))
    if len(test_paths) != 1000 or len(test_caps) != 5000:
        raise RuntimeError('unexpected gallery shape')
    if len(train_paths) not in (6000, 7000):
        raise RuntimeError('unexpected fit shape')
    all_paths = train_paths + test_paths
    visual = get_visual(all_paths)
    ntest = len(test_paths)
    bow, col, hg, vlad, fisher = visual
    train_visual = (bow[:ntrain], col[:ntrain], hg[:ntrain], vlad[:ntrain], fisher[:ntrain])
    test_visual = (bow[ntrain:ntrain+ntest], col[ntrain:ntrain+ntest], hg[ntrain:ntrain+ntest], vlad[ntrain:ntrain+ntest], fisher[ntrain:ntrain+ntest])
    doc, test_text, text_vectorizer = text_features(train_caps, test_caps, owners, ntrain)
    scores, slin, sloc, sim = score_pool(train_visual, test_visual, doc, test_text, text_vectorizer.get_feature_names_out())
    os.makedirs('/output', exist_ok=True)
    out = np.asarray(scores, dtype=np.float32)
    if out.shape != (1000, 5000) or not np.isfinite(out).all():
        raise RuntimeError('invalid output scores')
    np.save('/output/scores.npy', out)
    log('saved score array', out.shape, 'range', float(out.min()), float(out.max()),
        'seconds total', round(time.time()-t_all, 1))
    log('model score diagnostics', 'image ridge mean/std', float(slin.mean()), float(slin.std()),
        'text ridge mean/std', float(sloc.mean()), float(sloc.std()),
        'visual mean/std', float(sim.mean()), float(sim.std()))

if __name__ == '__main__':
    main()
