"""Generate supervised TF training samples (empirical targets from clean sources)."""
import numpy as np, soundfile as sf, glob, os, sys, time
from multiprocessing import Pool
from core import stft
import pitch as P
from features import build_features

BINS = 2200
PNFFT = 512


def pitches(x, mag, mode, rng):
    import sep
    return sep.get_pitches(x, mag)


def one(args):
    path, seed, mode = args
    rng = np.random.default_rng(seed)
    b = os.path.basename(path)
    root = os.path.dirname(os.path.dirname(path))
    x, _ = sf.read(path)
    a, _ = sf.read(os.path.join(root, 's1', b))
    c, _ = sf.read(os.path.join(root, 's2', b))
    X = stft(x); A = stft(a); C = stft(c)
    mag = np.abs(X); ma = np.abs(A); mc = np.abs(C)
    X5 = stft(x, nfft=PNFFT); A5 = stft(a, nfft=PNFFT); C5 = stft(c, nfft=PNFFT)
    fa, sa, _ = P.track_pitch(np.abs(A5), PNFFT, pos=True)
    fc, sc, _ = P.track_pitch(np.abs(C5), PNFFT, pos=True)
    T = mag.shape[1]
    fa = fa[:T]; fc = fc[:T]; sa = sa[:T]; sc = sc[:T]
    if mode in ('true', 'single_true'):
        pa, pb, qa, qb = fa.copy(), fc.copy(), sa.copy(), sc.copy()
    elif mode in ('mix', 'single', 'real', 'single_reg'):
        ea, eb, qea, qeb = pitches(x, mag, mode, rng)
        ea = ea[:T]; eb = eb[:T]; qea = qea[:T]; qeb = qeb[:T]
        def pick(est, qest, tru, qtru):
            ok = (est > 0) & (tru > 0) & (np.abs(np.log(np.maximum(est, 1) / np.maximum(tru, 1))) < 0.04)
            return np.where(ok, est, tru), np.where(ok, qest, qtru)
        pa, qa = pick(ea, qea, fa, sa)
        pb, qb = pick(eb, qeb, fc, sc)
        if mode == 'real':
            compa, compsa = eb, qeb
            compb, compsb = ea, qea
        else:
            compa, compsa = pb, qb
            compb, compsb = pa, qa
        # also try swapped assignment of estimated tracks
        ok2 = (eb > 0) & (fa > 0) & (np.abs(np.log(np.maximum(eb, 1) / np.maximum(fa, 1))) < 0.04)
        pa = np.where(ok2, eb, pa); qa = np.where(ok2, qeb, qa)
        ok3 = (ea > 0) & (fc > 0) & (np.abs(np.log(np.maximum(ea, 1) / np.maximum(fc, 1))) < 0.04)
        pb = np.where(ok3, ea, pb); qb = np.where(ok3, qea, qb)
    else:
        pa, pb, qa, qb = pitches(x, mag, mode, rng)
        pa = pa[:T]; pb = pb[:T]; qa = qa[:T]; qb = qb[:T]
        ta = np.zeros(len(pa), bool); tb = np.zeros(len(pb), bool)
        for t in range(T):
            for arr, fl in ((pa, ta), (pb, tb)):
                p = arr[t]
                cand = []
                for k, (f, s) in enumerate(((fa[t], sa[t]), (fc[t], sc[t]))):
                    if f > 0 and p > 0:
                        cand.append((abs(np.log(p / f)), k))
                if cand:
                    cand.sort(); fl[t] = cand[0][1] == 0
                else:
                    fl[t] = False
    if mode in ('jit', 'est', 'mix'):
        pa = pa * np.where(pa > 0, np.exp(rng.normal(0, 0.010, len(pa))), 1.0)
        pb = pb * np.where(pb > 0, np.exp(rng.normal(0, 0.010, len(pb))), 1.0)
    F, T = mag.shape
    denom = ma ** 2 + mc ** 2 + 1e-12
    ya = (ma ** 2 / denom).ravel(); yc = (mc ** 2 / denom).ravel()
    e = (mag ** 2).ravel()
    act = (mag ** 2).sum(0) > 1e-5 * (mag ** 2).sum(0).max()
    w = np.where(np.repeat(act, F), e ** 0.3, 0.0); w /= w.sum()
    idx = rng.choice(len(w), size=BINS, replace=False, p=w)
    if mode.startswith('single'):
        z = np.zeros_like(pa); zs = np.zeros_like(qa)
        if mode == 'single_reg':
            bad = rng.random(len(pa)) < 0.22
            pa = np.where(bad, pa * np.where(pa > 0, np.exp(rng.normal(0, 0.35, len(pa))), 1.0), pa)
            pb = np.where(bad, pb * np.where(pb > 0, np.exp(rng.normal(0, 0.35, len(pb))), 1.0), pb)
        Xa, names = build_features(mag, pa, z, qa, zs)
        Xc, _ = build_features(mag, pb, z, qb, zs)
    elif mode == 'real':
        Xa, names = build_features(mag, pa, compa, qa, compsa)
        Xc, _ = build_features(mag, pb, compb, qb, compsb)
    else:
        Xa, names = build_features(mag, pa, pb, qa, qb)
        Xc, _ = build_features(mag, pb, pa, qb, qa)
    if mode in ('true', 'mix', 'single', 'single_true', 'real', 'single_reg'):
        y1 = ya[idx]; y2 = yc[idx]
    else:
        # target for candidate a: source selected by ta ; competitor gets the other
        sel = np.repeat(ta, F)[idx]
        y1 = np.where(sel, ya[idx], yc[idx])
        selb = np.repeat(tb, F)[idx]
        y2 = np.where(selb, ya[idx], yc[idx])
    yy = np.concatenate([y1, y2]).astype(np.float32)
    if mode == 'single_reg':
        bb = np.repeat(bad, F)[idx]
        yy = np.where(np.concatenate([bb, bb]), 0.5, yy)
    return np.concatenate([Xa[idx], Xc[idx]]).astype(np.float32), yy


def main():
    split = sys.argv[1]; n = int(sys.argv[2]); out = sys.argv[3]
    mode = sys.argv[4] if len(sys.argv) > 4 else 'true'
    files = sorted(glob.glob('/data/%s/input/*.wav' % split))
    rng = np.random.default_rng(12345)
    files = list(rng.permutation(files))[:n]
    t0 = time.time()
    with Pool(4) as p:
        res = p.map(one, [(f, 1000 + i, mode) for i, f in enumerate(files)])
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    np.savez(out, X=X, y=y)
    print('saved', X.shape, y.shape, 'mean y %.3f' % y.mean(), 'time %.1f' % (time.time() - t0))


if __name__ == '__main__':
    main()
