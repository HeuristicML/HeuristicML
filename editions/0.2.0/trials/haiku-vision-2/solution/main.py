import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
import extract

T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, file=sys.stderr, flush=True)


def load_caps(d):
    return json.load(open(os.path.join(d, 'captions.json')))


def load_owners(d):
    return np.array(json.load(open(os.path.join(d, 'owners.json'))), dtype=np.int64)


def csls(S, k):
    rI = np.sort(S, axis=1)[:, -k:].mean(1, keepdims=True)
    rC = np.sort(S, axis=0)[-k:, :].mean(0, keepdims=True)
    return 2 * S - rI - rC


def zs(S):
    return (S - S.mean()) / (S.std() + 1e-12)


def sinkhorn_scores(S, tau_rel=0.5, iters=10, rowsum=5.0, colsum=1.0):
    from scipy.special import logsumexp
    L = (S - S.max()) / (tau_rel * S.std())
    lu = np.zeros(L.shape[0]); lv = np.zeros(L.shape[1])
    for _ in range(iters):
        lu = np.log(rowsum) - logsumexp(L + lv[None, :], axis=1)
        lv = np.log(colsum) - logsumexp(L + lu[:, None], axis=0)
    return L + lu[:, None] + lv[None, :]


def fit_predict(Ftr, caps_tr, own_tr, Fte, caps_te, P=None):
    """Closed-form cross-modal scoring. Ftr/Fte: Fisher vectors (pyramid blocks concatenated)."""
    P = dict(lam_i2t=1.0, lam_t2i=0.1, m_img=1024, d_txt=500, k_cca=192, r_cca=0.3, csls_k=5,
             min_df=2, w_cca=0.5) if P is None else P
    n = Ftr.shape[0]
    m_te = Fte.shape[0]
    # ---- image kernels (pyramid = average of block linear kernels = full dot / nblocks)
    nb = 5
    P_ = Ftr.shape[1]
    CH = 20000
    Ktt = np.zeros((n, n), np.float32)
    Kte = np.zeros((Fte.shape[0], n), np.float32)
    for c0 in range(0, P_, CH):
        Fc = Ftr[:, c0:c0 + CH].astype(np.float32)
        Ktt += Fc @ Fc.T
        Kte += Fte[:, c0:c0 + CH].astype(np.float32) @ Fc.T
        del Fc
    Ktt /= nb
    Kte /= nb
    log('kernels', Ktt.shape, Kte.shape)
    # ---- text features (fit on training captions only)
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z]+", sublinear_tf=True,
                          min_df=P['min_df'], dtype=np.float32)
    Ttr = vec.fit_transform(caps_tr).tocsr()
    Tte = vec.transform(caps_te).tocsr()
    V = Ttr.shape[1]
    A = sp.csr_matrix((np.ones(len(own_tr), np.float32), (own_tr, np.arange(len(own_tr)))), shape=(n, len(own_tr)))
    D = np.asarray((A @ Ttr).todense(), np.float32)  # n x V image documents
    Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    TtT = np.asarray((Ttr.T @ Ttr).todense(), np.float64)
    log('text', Ttr.shape, Tte.shape)
    # ---- image -> text: kernel ridge onto normalized doc vectors, cosine to captions
    lam = P['lam_i2t'] * np.mean(np.diag(Ktt))
    alpha = sla.solve(Ktt.astype(np.float64) + lam * np.eye(n), Dn.astype(np.float64), assume_a='pos')
    Pm = Kte.astype(np.float64) @ alpha
    Pm /= (np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-9)
    Tte_d = np.asarray(Tte.todense(), np.float64)
    S_i2t = Pm @ Tte_d.T
    log('i2t done')
    # ---- text -> image: linear ridge in text space, scored by linear image kernel
    lt = P['lam_t2i'] * np.trace(TtT) / V
    M = sla.solve(TtT + lt * np.eye(V), D.T.astype(np.float64), assume_a='pos')  # V x n
    Q = Tte_d @ M  # captions x n
    S_t2i = (Q @ Kte.T.astype(np.float64)).T  # images x captions
    log('t2i done')
    # ---- CCA between kernel-PCA image projection and text LSA
    m = P['m_img']
    H1 = np.mean(Ktt, axis=0)
    H0 = float(H1.mean())
    Kc = Ktt - H1[None, :] - H1[:, None] + H0
    ev, U = sla.eigh(Kc.astype(np.float64), subset_by_index=[n - m, n - 1])
    ev = ev[::-1]; U = U[:, ::-1]
    lam_e = np.maximum(ev, 1e-9)
    Ztr = U * np.sqrt(lam_e)[None, :]
    Kte_c = Kte - Kte.mean(1, keepdims=True) - H1[None, :] + H0
    Zte = Kte_c.astype(np.float64) @ U / np.sqrt(lam_e)[None, :]
    evt, Vt = np.linalg.eigh(TtT)
    Vt = Vt[:, ::-1][:, :P['d_txt']]
    Yt_tr = np.asarray(Ttr @ Vt, np.float64)
    Yt_te = np.asarray(Tte @ Vt, np.float64)
    Xp = Ztr[own_tr]
    Yp = Yt_tr
    Xm = Xp.mean(0); Ym = Yp.mean(0)
    Xp = Xp - Xm; Yp = Yp - Ym
    nn = Xp.shape[0]
    Cxx = Xp.T @ Xp / nn; Cyy = Yp.T @ Yp / nn; Cxy = Xp.T @ Yp / nn
    r = P['r_cca']
    Cxx += r * np.trace(Cxx) / Cxx.shape[0] * np.eye(Cxx.shape[0])
    Cyy += r * np.trace(Cyy) / Cyy.shape[0] * np.eye(Cyy.shape[0])

    def isq(C):
        e, E = np.linalg.eigh(C)
        e = np.maximum(e, 1e-10)
        return (E / np.sqrt(e)) @ E.T
    Wx = isq(Cxx); Wy = isq(Cyy)
    Uu, s, Vv = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    k = P['k_cca']
    Px = (Zte - Xm) @ (Wx @ Uu[:, :k])
    Py = (Yt_te - Ym) @ (Wy @ Vv[:k].T)
    Px /= np.linalg.norm(Px, axis=1, keepdims=True) + 1e-12
    Py /= np.linalg.norm(Py, axis=1, keepdims=True) + 1e-12
    S_cca = Px @ Py.T
    log('cca done')
    S = zs(S_i2t) + zs(S_t2i) + P['w_cca'] * zs(S_cca)
    dbg = os.environ.get('DEBUG_DIR')
    if dbg:
        os.makedirs(dbg, exist_ok=True)
        np.save(os.path.join(dbg, 'raw_S.npy'), S.astype(np.float32))
    S = sinkhorn_scores(S, P.get('sink_tau', 0.5), P.get('sink_iters', 10))
    return S.astype(np.float32)


def main():
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    fit_splits = os.environ.get('FIT_SPLITS', 'train,dev').split(',')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)
    fit_dirs, caps_tr, own_tr = [], [], []
    off = 0
    for s in fit_splits:
        d = f'/data/{s}/input'
        fit_dirs.append(d)
        c = load_caps(d)
        o = load_owners(f'/data/{s}')
        caps_tr += c
        own_tr.append(o + off)
        off += len(os.listdir(os.path.join(d, 'images')))
    own_tr = np.concatenate(own_tr)
    log('fit splits', fit_splits, 'images', off, 'captions', len(caps_tr))
    caps_te = load_caps(test_dir)
    log('test captions', len(caps_te))
    KC = int(os.environ.get('KCOMP', '256'))
    outs = extract.build(fit_dirs, fit_dirs + [test_dir], K=KC, pyr=True, log=log)
    Ftr = np.concatenate([outs[d] for d in fit_dirs]) if len(fit_dirs) > 1 else outs[fit_dirs[0]]
    Fte = outs[test_dir]
    del outs
    log('features', Ftr.shape, Fte.shape)
    if os.environ.get('SAVE_FV'):
        os.makedirs(os.environ['SAVE_FV'], exist_ok=True)
        np.save(os.path.join(os.environ['SAVE_FV'], 'Ftr.npy'), Ftr)
        np.save(os.path.join(os.environ['SAVE_FV'], 'Fte.npy'), Fte)
        np.save(os.path.join(os.environ['SAVE_FV'], 'own_tr.npy'), own_tr)
    S = fit_predict(Ftr, caps_tr, own_tr, Fte, caps_te)
    np.save(os.path.join(out_dir, 'scores.npy'), S)
    log('saved', S.shape, S.dtype, 'finite', bool(np.isfinite(S).all()))


if __name__ == '__main__':
    main()
