import os, sys, glob, time, gc
import numpy as np
from scipy import signal
import soundfile as sf
from multiprocessing import Pool

# ---------------- STFT / ISTFT ----------------
def _window(n):
    return np.sqrt(signal.get_window('hann', n, fftbins=True))

def stft(x, n_fft, hop):
    x = np.asarray(x, dtype=np.float64)
    w = _window(n_fft)
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode='constant')
    if len(xp) < n_fft:
        xp = np.pad(xp, (0, n_fft - len(xp)))
    nf = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nf)[:, None]
    frames = xp[idx] * w[None, :]
    return np.fft.rfft(frames, axis=1), w

def istft(X, w, n_fft, hop, length):
    frames = np.fft.irfft(X, n=n_fft, axis=1) * w[None, :]
    T = frames.shape[0]
    outlen = (T - 1) * hop + n_fft
    y = np.zeros(outlen, dtype=np.float64)
    ws = np.zeros(outlen, dtype=np.float64)
    for t in range(T):
        s = t * hop
        y[s:s + n_fft] += frames[t]
        ws[s:s + n_fft] += w * w
    y /= np.maximum(ws, 1e-8)
    pad = n_fft // 2
    y = y[pad:pad + length]
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y

# ---------------- mel filter + features ----------------
def mel_filter(F, sr=8000, nfft=512, nbands=48, fmin=0.0, fmax=4000.0):
    def h2m(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def m2h(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mpts = np.linspace(h2m(fmin), h2m(fmax), nbands + 2)
    hz = m2h(mpts)
    bins = hz * nfft / sr
    fb = np.zeros((F, nbands), dtype=np.float64)
    for b in range(nbands):
        l, c, r = bins[b], bins[b + 1], bins[b + 2]
        c = max(c, 1e-6)
        for f in range(F):
            if l <= f <= c:
                fb[f, b] = max(0.0, (f - l) / (c - l + 1e-12))
            elif c < f <= r:
                fb[f, b] = max(0.0, (r - f) / (r - c + 1e-12))
        ss = fb[:, b].sum()
        if ss > 0:
            fb[:, b] /= ss
    return fb

def make_maps(nfft, B):
    fb = mel_filter(nfft // 2 + 1, nfft=nfft, nbands=B)
    centers = np.argmax(fb, axis=0)
    bf = np.interp(np.arange(nfft // 2 + 1), centers, np.arange(B))
    lo = np.clip(np.floor(bf).astype(int), 0, B - 1)
    hi = np.clip(np.ceil(bf).astype(int), 0, B - 1)
    frac = (bf - lo)[None, :]
    return fb, lo, hi, frac

def band_features(P, B):
    T = len(P)
    L = np.log(P + 1e-8)
    Lc = L - L.mean(axis=1, keepdims=True)
    feats = []
    for dt in range(-2, 3):
        feats.append(Lc[np.clip(np.arange(T) + dt, 0, T - 1)])
    for df in [1, 2, 4, 8]:
        feats.append(np.roll(Lc, df, axis=1) - Lc)
        feats.append(np.roll(Lc, -df, axis=1) - Lc)
    d1 = np.zeros_like(Lc); d1[1:] = Lc[1:] - Lc[:-1]
    d2 = np.zeros_like(Lc); d2[:-1] = Lc[:-1] - Lc[1:]
    feats.extend([d1, d2])
    e = P.sum(axis=1)
    act = e > np.percentile(e, 50)
    gm = Lc[act].mean(axis=0) if act.any() else Lc.mean(axis=0)
    feats.append(np.tile(gm[None, :], (T, 1)))
    le = np.log(e + 1e-8)
    le = le - np.median(le)
    feats.append(np.tile(le[:, None], (1, B)))
    return np.concatenate(feats, axis=1).astype(np.float32)

# ---------------- clean-source YIN only for training target ordering ----------------
def yin_f0(x, sr=8000, frame_len=512, hop=128, fmin=60, fmax=400, threshold=0.15):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    nf = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(nf)[:, None]
    fr = x[idx]
    tmin = max(2, int(sr / fmax)); tmax = min(frame_len // 2, int(sr / fmin))
    fftn = 1 << int(np.ceil(np.log2(2 * frame_len)))
    F = np.fft.rfft(fr, n=fftn, axis=1)
    ac = np.fft.irfft(F * np.conj(F), n=fftn, axis=1)[:, :frame_len]
    cs = np.cumsum(fr * fr, axis=1); tot = cs[:, -1]
    taus = np.arange(tmax + 1)
    Etau = np.zeros((nf, tmax + 1)); Etau[:, 0] = tot
    Etau[:, 1:] = tot[:, None] - cs[:, taus[1:] - 1]
    d = np.maximum(tot[:, None] + Etau - 2 * ac[:, :tmax + 1], 0)
    cm = np.ones_like(d); cum = np.cumsum(d[:, 1:], axis=1)
    cm[:, 1:] = d[:, 1:] * np.arange(1, tmax + 1)[None, :] / (cum + 1e-12)
    f0 = np.zeros(nf); conf = np.zeros(nf)
    for t in range(nf):
        seg = cm[t, tmin:tmax + 1]
        below = np.where(seg < threshold)[0]
        if len(below):
            k = below[0] + tmin
            while k + 1 <= tmax and cm[t, k + 1] < cm[t, k]:
                k += 1
        else:
            k = int(np.argmin(seg)) + tmin
        if k > tmin and k < tmax:
            a, b, c = cm[t, k - 1], cm[t, k], cm[t, k + 1]
            den = a - 2 * b + c
            off = np.clip(0.5 * (a - c) / den, -0.5, 0.5) if abs(den) > 1e-12 else 0.0
        else:
            off = 0.0
        f0[t] = sr / (k + off); conf[t] = max(0.0, 1.0 - cm[t, k])
    en = tot / frame_len
    return f0, conf, en

def source_med_f0(x):
    f0, conf, en = yin_f0(x)
    act = en > np.maximum(np.percentile(en, 70) * 0.05, 1e-8)
    good = act & (conf > 0.35) & (f0 > 60) & (f0 < 400)
    if good.sum() < 3:
        return 150.0
    return float(np.median(f0[good]))

# ---------------- worker functions ----------------
CFG = {}

def init_fit_worker(nfft, hop, B, step):
    fb, lo, hi, frac = make_maps(nfft, B)
    CFG.clear(); CFG.update(nfft=nfft, hop=hop, B=B, fb=fb, step=step)

def fit_one(name):
    nfft = CFG['nfft']; hop = CFG['hop']; B = CFG['B']; fb = CFG['fb']; step = CFG['step']
    root = '/data/train'
    mix, _ = sf.read(f'{root}/input/{name}', dtype='float64')
    s1, _ = sf.read(f'{root}/s1/{name}', dtype='float64')
    s2, _ = sf.read(f'{root}/s2/{name}', dtype='float64')
    Xm, _ = stft(mix, nfft, hop)
    P = (np.abs(Xm) ** 2) @ fb
    X = band_features(P, B)
    S1, _ = stft(s1, nfft, hop); S2, _ = stft(s2, nfft, hop)
    P1 = (np.abs(S1) ** 2) @ fb; P2 = (np.abs(S2) ** 2) @ fb
    if source_med_f0(s1) >= source_med_f0(s2):
        Y1, Y2, Sc1 = P1, P2, S1
    else:
        Y1, Y2, Sc1 = P2, P1, S2
    Yi = (Y1 / (Y1 + Y2 + 1e-9)).astype(np.float32)
    cr = np.real(Sc1 * np.conj(Xm)) @ fb
    Yp = np.clip(cr / (P + 1e-9), -0.5, 2.0).astype(np.float32)
    return X[::step], Yi[::step], Yp[::step]


def fit_bags(nfft, hop, B, files, configs, step=4):
    t0 = time.time()
    with Pool(4, initializer=init_fit_worker, initargs=(nfft, hop, B, step)) as pool:
        res = pool.map(fit_one, files)
    X = np.concatenate([r[0] for r in res], axis=0)
    Yi = np.concatenate([r[1] for r in res], axis=0)
    Yp = np.concatenate([r[2] for r in res], axis=0)
    del res; gc.collect()
    mu = X.mean(axis=0).astype(np.float32)
    sd = (X.std(axis=0) + 1e-6).astype(np.float32)
    X -= mu[None, :]; X /= sd[None, :]
    N = len(X)
    fb, lo, hi, frac = make_maps(nfft, B)
    bags = []
    for seed, gs, lam in configs:
        rng = np.random.default_rng(seed)
        M = min(4000, N)
        L = X[rng.choice(N, M, replace=False)].copy()
        l2 = np.sum(L * L, axis=1)[None, :].astype(np.float32)
        D2 = np.empty((N, M), dtype=np.float32)
        for s0 in range(0, N, 5000):
            A = X[s0:s0 + 5000]
            D2[s0:s0 + 5000] = np.sum(A * A, axis=1)[:, None] + l2 - 2.0 * (A @ L.T)
        sub = np.random.default_rng(1).choice(N, min(3000, N), replace=False)
        med = float(np.median(D2[sub]))
        gamma = float(gs * np.log(2.0) / max(med, 1e-9))
        G = np.zeros((M, M), dtype=np.float64)
        Bi = np.zeros((M, Yi.shape[1]), dtype=np.float64)
        Bp = np.zeros((M, Yp.shape[1]), dtype=np.float64)
        for s0 in range(0, N, 20000):
            Z = np.exp(-gamma * np.maximum(D2[s0:s0 + 20000], 0.0)).astype(np.float32)
            G += (Z.T @ Z).astype(np.float64)
            Bi += (Z.T @ Yi[s0:s0 + 20000]).astype(np.float64)
            Bp += (Z.T @ Yp[s0:s0 + 20000]).astype(np.float64)
        A = G + lam * np.eye(M, dtype=np.float64)
        Wi = np.linalg.solve(A, Bi).astype(np.float32)
        Wp = np.linalg.solve(A, Bp).astype(np.float32)
        bags.append({'L': L, 'gamma': gamma, 'Wi': Wi, 'Wp': Wp})
        del D2, G, Bi, Bp, A; gc.collect()
    del X, Yi, Yp; gc.collect()
    print(f'fit {nfft}/{hop}/{B}: bags={len(bags)} N={N} time={time.time()-t0:.1f}s', file=sys.stderr)
    return {'nfft': nfft, 'hop': hop, 'B': B, 'mu': mu, 'sd': sd,
            'lo': lo, 'hi': hi, 'frac': frac, 'bags': bags}

MODELS = []

def init_infer_worker(models):
    global MODELS
    MODELS = models

def predict_group_mask(X, group):
    A = ((X - group['mu'][None, :]) / group['sd'][None, :]).astype(np.float32)
    T = len(A)
    B = group['B']
    acc = np.zeros((T, B), dtype=np.float32)
    for bag in group['bags']:
        L = bag['L']; M = len(L)
        l2 = np.sum(L * L, axis=1)[None, :].astype(np.float32)
        Wi = bag['Wi']; Wp = bag['Wp']
        for s0 in range(0, T, 256):
            a = A[s0:s0 + 256]
            d2 = np.sum(a * a, axis=1)[:, None] + l2 - 2.0 * (a @ L.T)
            Z = np.exp(-bag['gamma'] * np.maximum(d2, 0.0)).astype(np.float32)
            acc[s0:s0 + 256] += 0.5 * (np.clip(Z @ Wi, 0.0, 1.0) + np.clip(Z @ Wp, 0.0, 1.0))
    Mb = acc / max(1, len(group['bags']))
    Mb = np.clip(Mb, 0.0, 1.0)
    pw = 1.7
    Mp = np.power(Mb, pw)
    return Mp / (Mp + np.power(1.0 - Mb, pw) + 1e-12)

def process_one(args):
    inp, outp = args
    mix, sr = sf.read(inp, dtype='float64')
    if mix.ndim > 1:
        mix = mix.mean(axis=1)
    L = len(mix)
    ests = []
    for group in MODELS:
        nfft = group['nfft']; hop = group['hop']; B = group['B']
        fb, _, _, _ = make_maps(nfft, B)
        Xm, w = stft(mix, nfft, hop)
        Pm = (np.abs(Xm) ** 2) @ fb
        X = band_features(Pm, B)
        Mb = predict_group_mask(X, group)
        M = Mb[:, group['lo']] * (1.0 - group['frac']) + Mb[:, group['hi']] * group['frac']
        e1 = istft(M * Xm, w, nfft, hop, L)
        e2 = istft((1.0 - M) * Xm, w, nfft, hop, L)
        ests.append((e1, e2))
    weights = [0.4, 0.6] if len(ests) == 2 else [1.0 / len(ests)] * len(ests)
    e1 = sum(w * e[0] for w, e in zip(weights, ests))
    e2 = sum(w * e[1] for w, e in zip(weights, ests))
    e1 = np.nan_to_num(e1, nan=0.0, posinf=0.0, neginf=0.0)
    e2 = np.nan_to_num(e2, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.stack([e1[:L], e2[:L]]).astype('<f4')
    out.tofile(outp)
    return L

def main():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)
    files_train = sorted(os.listdir('/data/train/input'))
    cfgs512 = [(11, 1.6, 0.1), (23, 1.8, 0.1), (31, 1.8, 0.2)]
    cfgs1024 = [(11, 1.8, 0.05), (23, 1.8, 0.05), (31, 2.1, 0.1)]
    g512 = fit_bags(512, 128, 48, files_train, cfgs512, step=4)
    g1024 = fit_bags(1024, 256, 64, files_train, cfgs1024, step=4)
    models = [g512, g1024]
    print(f'total fit time {time.time()-t0:.1f}s', file=sys.stderr)
    files = sorted(glob.glob(os.path.join(test_dir, 'input', '*.wav')))
    tasks = [(f, os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + '.f32')) for f in files]
    with Pool(4, initializer=init_infer_worker, initargs=(models,)) as pool:
        for _ in pool.imap_unordered(process_one, tasks, chunksize=2):
            pass
    print(f'processed {len(tasks)} files total {time.time()-t0:.1f}s', file=sys.stderr)

if __name__ == '__main__':
    main()
