import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time, multiprocessing as mp
import numpy as np
import soundfile as sf
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from dsp_utils import SR, periodic_hann, remove_dc, stft_fast, istft_fast, make_mel_fb

LOG_EPS = 1e-10
LOG_FLOOR = -18.0

def make_cfg(n_fft=512, hop=128, n_mels=24, fmin=50.0, fmax=3950.0):
    win = np.sqrt(periodic_hann(n_fft))
    fb, fb_avg, fb_interp = make_mel_fb(n_mels, n_fft, SR, fmin=fmin, fmax=fmax)
    return {'n_fft': n_fft, 'hop': hop, 'n_mels': n_mels, 'win': win,
            'fb': fb, 'fb_avg': fb_avg, 'fb_interp': fb_interp}

def extract_logmel_cfg(x, cfg):
    x = remove_dc(x)
    x = x / (np.sqrt(np.mean(x * x)) + 1e-8)
    X = stft_fast(x, cfg['n_fft'], cfg['hop'], cfg['win'])
    P = X.real * X.real + X.imag * X.imag
    E = cfg['fb_avg'] @ P
    Y = np.maximum(np.log(E + LOG_EPS), LOG_FLOOR)
    return X, Y.T.astype(np.float32)

def build_sym_table(mu, var, sir_db=0.0, v_obs=4.0):
    """Exact upper-triangular symmetric table (m1 <= m2) for 0 dB; full table for non-zero sir_db."""
    M, D = mu.shape
    if abs(sir_db) < 1e-6:
        m1_f, m2_f = np.triu_indices(M)
    else:
        m1_idx, m2_idx = np.meshgrid(np.arange(M), np.arange(M), indexing='ij')
        m1_f = m1_idx.ravel(); m2_f = m2_idx.ravel()
    m1_f = m1_f.astype(np.int32); m2_f = m2_f.astype(np.int32)
    r = 10.0 ** (sir_db / 10.0)
    d1 = np.log(r / (1.0 + r)); d2 = np.log(1.0 / (1.0 + r))
    e1 = np.exp(mu[m1_f] + d1); e2 = np.exp(mu[m2_f] + d2)
    es = e1 + e2
    w = (e1 / es).astype(np.float32)
    omw = 1.0 - w
    vv = w * w * var[m1_f] + omw * omw * var[m2_f] + v_obs
    mu_m = np.log(es) + 0.5 * w * omw * (var[m1_f] + var[m2_f])
    inv_v = 1.0 / vv
    A = (-0.5 * inv_v).astype(np.float32)
    B = (mu_m * inv_v).astype(np.float32)
    c = (-0.5 * np.sum(mu_m * mu_m * inv_v + np.log(vv), axis=1)).astype(np.float32)
    return {'A_T': np.ascontiguousarray(A.T), 'B_T': np.ascontiguousarray(B.T),
            'c': c, 'W': w, 'm1': m1_f, 'm2': m2_f, 'sym': (abs(sir_db) < 1e-6)}

def frame_ll_f32(Y, tab):
    return (Y * Y) @ tab['A_T'] + Y @ tab['B_T'] + tab['c'][None, :]

def fit_fgmm_v5(train_dir='/data/train', n_fft=512, hop=128, n_mels=24, M=160,
                n_spk_clusters=32, max_utts=1800, max_frames=220000, v_obs=4.0, seed=42,
                use_dev_train=False):
    t0 = time.time()
    rng = np.random.RandomState(seed)
    cfg = make_cfg(n_fft, hop, n_mels)
    sources = [(train_dir, max_utts)]
    if use_dev_train and os.path.exists('/data/dev/ids.csv'):
        sources.append(('/data/dev', 1500))
    feats_list = []
    for sdir, mxu in sources:
        df = pd.read_csv(os.path.join(sdir, 'ids.csv'))
        idxs = rng.choice(len(df), size=min(mxu, len(df)), replace=False)
        for idx in idxs:
            row = df.iloc[idx]
            f = str(row['filename'])
            if not f.endswith('.wav'): f += '.wav'
            for col in ['s1', 's2']:
                spk = os.path.basename(sdir) + '_' + str(row[col]).split('-')[0]
                s, _ = sf.read(os.path.join(sdir, col, f), dtype='float64')
                _, Y = extract_logmel_cfg(s, cfg)
                step = max(1, len(Y) // 100)
                feats_list.append((spk, Y[::step]))
    X_fit = np.vstack([y for _, y in feats_list])
    if len(X_fit) > max_frames:
        X_fit = X_fit[rng.choice(len(X_fit), size=max_frames, replace=False)]
    # Exact Lloyd k-means init (100% allowed!) + diagonal GMM EM!
    km_init = KMeans(n_clusters=M, max_iter=15, n_init=1, random_state=seed, algorithm='lloyd')
    km_init.fit(X_fit)
    gmm = GaussianMixture(n_components=M, covariance_type='diag', reg_covar=0.05,
                          max_iter=20, tol=1e-2, random_state=seed,
                          means_init=km_init.cluster_centers_)
    gmm.fit(X_fit)
    mu = gmm.means_.astype(np.float32)
    var = np.maximum(gmm.covariances_.astype(np.float32), 0.1)
    uni = gmm.weights_.astype(np.float64)

    spk_counts = {}
    for spk, Y in feats_list:
        probs = gmm.predict_proba(Y)
        if spk not in spk_counts:
            spk_counts[spk] = np.zeros(M, dtype=np.float64)
        spk_counts[spk] += probs.sum(axis=0)
    spks = sorted(spk_counts.keys())
    W_all = np.vstack([spk_counts[k] for k in spks])
    W_all = W_all + 2.0 * uni[None, :]
    W_all = W_all / W_all.sum(axis=1, keepdims=True)
    if n_spk_clusters > 0 and len(spks) > n_spk_clusters:
        km = KMeans(n_clusters=n_spk_clusters, random_state=seed, n_init=10)
        lab = km.fit_predict(np.sqrt(W_all))
        W_spk = np.vstack([W_all[lab == c].mean(axis=0) for c in range(n_spk_clusters)])
    else:
        W_spk = W_all
    # Only build 0 dB symmetric + +6 dB full? Wait: for 0 dB symmetric, +6 dB is 2x size -> build (-6, -3, 0, 3, 6) ON DEMAND or cache 0/+3/+6!
    # Notice symmetry! LL(y | m1, m2, -sir) == LL(y | m2, m1, +sir) with W -> 1-W!!
    # So we ONLY EVER need sir_db in (0.0, 3.0, 6.0, 9.0) — half the RAM & half the compute!!
    tab0 = build_sym_table(mu, var, 0.0, v_obs)
    tab3 = build_sym_table(mu, var, 3.0, v_obs)
    tab6 = build_sym_table(mu, var, 6.0, v_obs)
    tab9 = build_sym_table(mu, var, 9.0, v_obs)
    print(f'fGMM_v5 M={M} mel={n_mels} K={len(W_spk)} v={v_obs} (from {len(spks)} spks) in {time.time()-t0:.1f}s', flush=True)
    return {'cfg': cfg, 'mu': mu, 'var': var, 'W_spk': W_spk.astype(np.float32),
            'uni': uni.astype(np.float32), 'M': M, 'v_obs': v_obs,
            'tabs': {0.0: tab0, 3.0: tab3, 6.0: tab6, 9.0: tab9}}

def infer_fgmm_v5(x, model, n_sir_pair=2, return_wav=True, return_conf=False):
    cfg = model['cfg']; M = model['M']; W_spk = model['W_spk']; K = W_spk.shape[0]
    tabs = model['tabs']
    X, Y = extract_logmel_cfg(x, cfg)
    T = Y.shape[0]
    step = max(1, T // 64)
    Y_sub = Y[::step]; T_sub = len(Y_sub)
    m1_0 = tabs[0.0]['m1']; m2_0 = tabs[0.0]['m2']

    # Stage 1: Speaker-pair selection using symmetric 0 dB (+ optional +6 dB) via fast bilinear GEMM!
    best_sc = -1e30; bs1 = 0; bs2 = 1; bsir = 0.0
    # 0 dB (symmetric!)
    LL0 = frame_ll_f32(Y_sub, tabs[0.0])  # (T_sub, M*(M+1)/2)
    mx0 = np.max(LL0, axis=1, keepdims=True)
    P_tri = np.exp(np.maximum(LL0 - mx0, -25.0))
    P0 = np.zeros((T_sub, M, M), dtype=np.float32)
    P0[:, m1_0, m2_0] = P_tri
    P0[:, m2_0, m1_0] = P_tri
    tmp = (P0.reshape(T_sub * M, M) @ W_spk.T).reshape(T_sub, M, K)
    S_tkk = np.einsum('im,tmk->tik', W_spk, tmp, optimize=True)
    pll = np.sum(np.log(np.maximum(S_tkk, 1e-30)), axis=0) + float(np.sum(mx0))
    np.fill_diagonal(pll, -1e30)
    fb = int(np.argmax(pll))
    best_sc = float(pll.ravel()[fb]); bs1 = fb // K; bs2 = fb % K; bsir = 0.0

    # Also test +6 dB (which covers BOTH +6 and -6 via swap (i,j) <-> (j,i)!)
    if n_sir_pair >= 2:
        LL6 = frame_ll_f32(Y_sub, tabs[6.0])
        mx6 = np.max(LL6, axis=1, keepdims=True)
        P6 = np.exp(np.maximum(LL6 - mx6, -25.0)).reshape(T_sub, M, M)
        tmp6 = (P6.reshape(T_sub * M, M) @ W_spk.T).reshape(T_sub, M, K)
        S6 = np.einsum('im,tmk->tik', W_spk, tmp6, optimize=True)
        pll6 = np.sum(np.log(np.maximum(S6, 1e-30)), axis=0) + float(np.sum(mx6))
        np.fill_diagonal(pll6, -1e30)
        fb6 = int(np.argmax(pll6))
        if pll6.ravel()[fb6] > best_sc:
            best_sc = float(pll6.ravel()[fb6]); bs1 = fb6 // K; bs2 = fb6 % K; bsir = 6.0

    # Stage 2: Exact SIR selection in [-9, -6, -3, 0, +3, +6, +9] using symmetry (+sir with (w1,w2) vs (w2,w1))!
    w1 = W_spk[bs1]; w2 = W_spk[bs2]
    lw1 = np.log(np.maximum(w1, 1e-8)); lw2 = np.log(np.maximum(w2, 1e-8))
    best_ll = -1e30; best_sir_abs = 0.0; best_flip = False
    for sabs in (0.0, 3.0, 6.0, 9.0):
        tb = tabs[sabs]
        LLs = frame_ll_f32(Y_sub, tb)
        if tb['sym']:
            lp = lw1[m1_0] + lw2[m2_0]
            # Off-diagonal pairs count BOTH (m1,m2) and (m2,m1) in symmetric log-sum!
            lp_sw = lw2[m1_0] + lw1[m2_0]
            # log(exp(lp) + exp(lp_sw)) on off-diag, lp on diag
            same_d = (m1_0 == m2_0)
            lp_tot = np.where(same_d, lp, np.logaddexp(lp, lp_sw))
            v = LLs + lp_tot[None, :]
            mx = np.max(v, axis=1, keepdims=True)
            ll = float(np.sum(mx + np.log(np.sum(np.exp(np.maximum(v - mx, -25.0)), axis=1, keepdims=True) + 1e-30)))
            if ll > best_ll: best_ll = ll; best_sir_abs = 0.0; best_flip = False
        else:
            for fl in (False, True):
                lp = (lw2[:, None] + lw1[None, :]).ravel() if fl else (lw1[:, None] + lw2[None, :]).ravel()
                v = LLs + lp[None, :]
                mx = np.max(v, axis=1, keepdims=True)
                ll = float(np.sum(mx + np.log(np.sum(np.exp(np.maximum(v - mx, -25.0)), axis=1, keepdims=True) + 1e-30)))
                if ll > best_ll: best_ll = ll; best_sir_abs = sabs; best_flip = fl

    if best_flip:
        w1, w2 = w2, w1; lw1, lw2 = lw2, lw1

    # Stage 3: Full-utterance exact MMSE Wiener mask (chunked over frames for small peak RAM!)
    tb = tabs[best_sir_abs]
    mask = np.zeros((T, cfg['n_mels']), dtype=np.float32)
    W_t = tb['W']
    if tb['sym']:
        # Compute BOTH (m1, m2) with weight w1[m1]*w2[m2] and (m2, m1) with weight w2[m1]*w1[m2]!
        lp_a = lw1[m1_0] + lw2[m2_0]
        lp_b = lw2[m1_0] + lw1[m2_0]
        # Weighted mask for pair (m1,m2) = (pa * W + pb * (1 - W)) / (pa + pb)
        same_d = (m1_0 == m2_0)
        p_a = np.exp(lp_a - np.maximum(lp_a, lp_b))
        p_b = np.exp(lp_b - np.maximum(lp_a, lp_b))
        f_ab = (p_a / (p_a + p_b))[:, None].astype(np.float32)
        lp_tot = np.where(same_d, lp_a, np.logaddexp(lp_a, lp_b)).astype(np.float32)
        # Note: E[w] = f_ab * W + (1 - f_ab) * (1 - W) = (1 - f_ab) + (2*f_ab - 1) * W!
        c_mix = (2.0 * f_ab - 1.0)
        o_mix = (1.0 - f_ab)
        # Compute per chunk of 40 frames for L3 cache locality
        for s in range(0, T, 40):
            e = min(T, s + 40)
            LL = frame_ll_f32(Y[s:e], tb) + lp_tot[None, :]
            mx = np.max(LL, axis=1, keepdims=True)
            G = np.exp(np.maximum(LL - mx, -20.0))
            G /= np.sum(G, axis=1, keepdims=True) + 1e-30
            mask[s:e] = (G * o_mix.T[:, :1]).sum(axis=1, keepdims=True) * 0  # placeholder
            # Exact: sum_p G[t,p] * (o_mix[p] + c_mix[p] * W_t[p, b])
            mask[s:e] = G @ (o_mix + c_mix * W_t)
    else:
        lp = (lw1[:, None] + lw2[None, :]).ravel().astype(np.float32)
        for s in range(0, T, 40):
            e = min(T, s + 40)
            LL = frame_ll_f32(Y[s:e], tb) + lp[None, :]
            mx = np.max(LL, axis=1, keepdims=True)
            G = np.exp(np.maximum(LL - mx, -20.0))
            G /= np.sum(G, axis=1, keepdims=True) + 1e-30
            mask[s:e] = G @ W_t

    M_lin = cfg['fb_interp'].T @ mask.T
    if not return_wav:
        return M_lin, X
    e1 = istft_fast(M_lin * X, len(x), cfg['n_fft'], cfg['hop'], cfg['win'])
    e2 = istft_fast((1.0 - M_lin) * X, len(x), cfg['n_fft'], cfg['hop'], cfg['win'])
    rms = np.sqrt(np.mean(remove_dc(x) ** 2)) + 1e-8
    if return_conf:
        return e1 * rms, e2 * rms, best_sir_abs, best_flip
    return e1 * rms, e2 * rms

_GM = None
def _init_w(m):
    global _GM; _GM = m
def _run_w(f):
    x, _ = sf.read(f'/data/dev/input/{f}', dtype='float64')
    s1, _ = sf.read(f'/data/dev/s1/{f}', dtype='float64')
    s2, _ = sf.read(f'/data/dev/s2/{f}', dtype='float64')
    e1, e2 = infer_fgmm_v5(x, _GM, n_sir_pair=2)
    from eval_utils import pair_sisdri
    return pair_sisdri(s1, s2, e1, e2, x)

if __name__ == '__main__':
    from eval_utils import report_scores
    meta = np.load('/work/dev_meta.npz')
    fnames, pt, idx = meta['fnames'], meta['pair_type'], meta['sub_idx']
    flist = [str(fnames[i]) for i in idx]
    ctx = mp.get_context('spawn')

    for M, nm, K, vo in [
        (128, 24, 32, 4.0),
        (160, 24, 32, 4.0),
        (192, 24, 32, 4.0),
        (224, 24, 32, 4.0),
        (192, 24, 24, 4.0),
        (192, 24, 48, 4.0),
        (192, 32, 32, 4.0),
        (192, 24, 32, 2.5),
    ]:
        mod = fit_fgmm_v5('/data/train', 512, 128, nm, M=M, n_spk_clusters=K,
                          max_utts=1800, max_frames=200000, v_obs=vo)
        t0 = time.time()
        with ctx.Pool(4, initializer=_init_w, initargs=(mod,)) as pool:
            sc = pool.map(_run_w, flist, chunksize=8)
        dt = time.time() - t0
        report_scores(sc, pt[idx], label=f'v5_M{M}_m{nm}_K{K}_v{vo} ({dt:.1f}s -> {15*dt:.0f}s/3k)')
