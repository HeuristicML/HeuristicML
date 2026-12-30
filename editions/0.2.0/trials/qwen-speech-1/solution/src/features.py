"""TF features conditioned on a candidate pitch. Vectorised numpy, no learning here."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from core import NFFT, SR

DF = SR / NFFT
NF = NFFT // 2 + 1
FREQ = np.arange(NF) * DF
EPS = 1e-10


def logspec(mag, ref=None):
    if ref is None:
        ref = max(np.percentile(mag, 99), 1e-8)
    return np.log(mag + 1e-4 * ref)


def smooth_time(A, k):
    return uniform_filter1d(A, size=k, axis=1, mode='nearest')


def corr_time(A, b, k=11):
    """correlation of each row of A (F,T) with 1-d signal b over local window k"""
    ma = smooth_time(A, k)
    mb = smooth_time(b[None, :], k)[0]
    va = np.maximum(smooth_time(A * A, k) - ma * ma, 1e-8)
    vb = np.maximum(smooth_time((b * b)[None, :], k)[0] - mb * mb, 1e-8)
    cov = smooth_time(A * b[None, :], k) - ma * mb[None, :]
    return cov / np.sqrt(va * vb[None, :])


def harm_info(f0, nf=NF):
    """per-frame harmonic index / distance arrays: (F,T)"""
    T = len(f0)
    voiced = f0 > 0
    f0s = np.where(voiced, f0, 200.0)
    r = FREQ[:, None] / f0s[None, :]
    h = np.round(r)
    d = (FREQ[:, None] - h * f0s[None, :]) / DF   # signed distance in bins
    d = np.where(voiced[None, :], d, 8.0)
    h = np.where(voiced[None, :], h, 0.0)
    return h, d, voiced


def comb_energy(W, f0, nh=20):
    """energy of the harmonic comb near each bin's harmonic neighbourhood + comb envelope"""
    F, T = W.shape
    h, d, voiced = harm_info(f0)
    f0s = np.where(f0 > 0, f0, 200.0)
    # whitened spectrum value at nearest harmonic
    pos = np.clip(h * f0s[None, :] / DF, 0, F - 1.001)
    i0 = pos.astype(np.int32); fr = pos - i0
    i1 = np.minimum(i0 + 1, F - 1)
    tt = np.arange(T)[None, :]
    Wn = W[i0, tt] * (1 - fr) + W[i1, tt] * fr
    # local average over neighbouring harmonics
    acc = Wn.copy(); wsum = np.ones_like(Wn)
    for dh in (-2, -1, 1, 2):
        p = np.clip((h + dh) * f0s[None, :] / DF, 0, F - 1.001)
        j0 = p.astype(np.int32); f2 = p - j0; j1 = np.minimum(j0 + 1, F - 1)
        v = W[j0, tt] * (1 - f2) + W[j1, tt] * f2
        w = 1.0 / (1 + abs(dh))
        acc += w * v; wsum += w
    comb_local = acc / wsum
    # comb envelope over time (weighted mean of whitened spectrum at harmonics), vectorised
    hh = np.arange(1, nh + 1)[:, None] * np.where(voiced, f0, 200.0)[None, :] / DF
    valid = hh < (F - 1)
    hh = np.clip(hh, 0, F - 1.001)
    j = hh.astype(np.int32); f2 = hh - j
    tt2 = np.arange(T)[None, :]
    v = W[j, tt2] * (1 - f2) + W[j + 1, tt2] * f2
    w = (1.0 / np.sqrt(np.arange(1, nh + 1)))[:, None] * valid
    env = np.sum(w * v, axis=0) / np.maximum(np.sum(w, axis=0), 1e-6)
    env = np.where(voiced, env, 0.0)
    return comb_local, Wn, env, h, d, voiced


def build_features(mag, f0a, f0b, sala, salb, extra=None):
    """returns (F*T, D) float32 for candidate a (competitor b)."""
    F, T = mag.shape
    L = logspec(mag)
    env13 = uniform_filter1d(L, size=13, axis=0, mode='nearest')
    env5 = uniform_filter1d(L, size=5, axis=0, mode='nearest')
    W = L - env13
    W5 = L - env5
    fmax = L.max(0)
    rel = L - fmax[None, :]
    ca, Wa, enva, ha, da, va = comb_energy(W, f0a)
    cb, Wb, envb, hb, db, vb = comb_energy(W, f0b)
    cora = corr_time(L, enva, 11)
    corb = corr_time(L, envb, 11)
    cora5 = corr_time(L, enva, 5)
    corb5 = corr_time(L, envb, 5)
    feats = []
    names = []

    def add(name, A):
        if np.isscalar(A) or A.ndim == 0:
            A = np.full((F, T), float(A))
        elif A.ndim == 1:
            A = np.broadcast_to(A[None, :], (F, T))
        feats.append(A.astype(np.float32).ravel()); names.append(name)

    add('rel', rel)
    add('W', W)
    add('W5', W5)
    add('freq', np.broadcast_to((FREQ / (SR / 2))[:, None], (F, T)))
    add('logfreq', np.broadcast_to((np.log(FREQ + 30) / 8)[:, None], (F, T)))
    for d in (-4, -3, -2, -1, 1, 2, 3, 4):
        sh = np.roll(L, -d, axis=0)
        if d > 0:
            sh[-d:] = L[-1:]
        else:
            sh[:-d] = L[0]
        add('df%d' % d, sh - L)
    for d in (-4, -2, -1, 1, 2, 4):
        sh = np.roll(L, -d, axis=1)
        add('dt%d' % d, sh - L)
    add('f0a', np.log(np.maximum(f0a, 1.0)) / 6)
    add('f0b', np.log(np.maximum(f0b, 1.0)) / 6)
    add('sala', sala); add('salb', salb)
    add('va', va.astype(float)); add('vb', vb.astype(float))
    add('ha', np.minimum(ha, 25) / 10)
    add('hb', np.minimum(hb, 25) / 10)
    add('da', np.clip(da, -8, 8))
    add('db', np.clip(db, -8, 8))
    add('ada', np.abs(np.clip(da, -8, 8)))
    add('adb', np.abs(np.clip(db, -8, 8)))
    add('dadvdb', np.abs(np.clip(da, -8, 8)) - np.abs(np.clip(db, -8, 8)))
    add('ca', ca); add('cb', cb)
    add('Wa', Wa); add('Wb', Wb)
    add('cadvcb', ca - cb)
    add('WadvWb', Wa - Wb)
    add('cora', cora); add('corb', corb)
    add('cora5', cora5); add('corb5', corb5)
    add('coradvcorb', cora - corb)
    add('enva', enva); add('envb', envb)
    add('f0ratio', np.log(np.maximum(f0a, 1.0) / np.maximum(f0b, 1.0)))
    if extra is not None:
        for k, v in extra.items():
            add(k, v)
    X = np.stack(feats, axis=1)
    return X, names
