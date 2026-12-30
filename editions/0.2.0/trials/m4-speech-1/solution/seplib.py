"""Standalone two-speaker separation: mel-band mask prediction with bagged trees.
No neural networks, no gradient descent.  All assets are rebuilt at run time."""
import os, glob
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft

SR = 8000
WIN = 256
HOP = 128
NFFT = 256
NMEL = 48
NBIN = NFFT // 2 + 1
EPS = 1e-7


def mel_filterbank(sr=SR, nfft=NFFT, nmel=NMEL, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2.0
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    imel = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mpts = np.linspace(mel(fmin), mel(fmax), nmel + 2)
    fpts = imel(mpts)
    freqs = np.linspace(0.0, sr / 2.0, nfft // 2 + 1)
    fb = np.zeros((nfft // 2 + 1, nmel), np.float64)
    for i in range(nmel):
        lo, ce, hi = fpts[i], fpts[i + 1], fpts[i + 2]
        up = (freqs - lo) / (ce - lo)
        dn = (hi - freqs) / (hi - ce)
        fb[:, i] = np.maximum(0.0, np.minimum(up, dn))
    fb /= fb.sum(0, keepdims=True) + 1e-12
    centers = fpts[1:-1]
    return fb.astype(np.float32), centers


FB, MEL_CENTERS = mel_filterbank()
_FFT_FREQS = np.linspace(0.0, SR / 2.0, NBIN)
# matrix that maps mel-band masks to full-resolution masks (linear interp between centres)
_M = np.zeros((NMEL, NBIN), np.float32)
for _b in range(NBIN):
    _f = _FFT_FREQS[_b]
    if _f <= MEL_CENTERS[0]:
        _M[0, _b] = 1.0
    elif _f >= MEL_CENTERS[-1]:
        _M[-1, _b] = 1.0
    else:
        j = int(np.searchsorted(MEL_CENTERS, _f)) - 1
        w = (_f - MEL_CENTERS[j]) / (MEL_CENTERS[j + 1] - MEL_CENTERS[j])
        _M[j, _b] = 1.0 - w
        _M[j + 1, _b] = w
UP = _M.T.copy()  # (NBIN, NMEL)

_WIN = np.hanning(WIN + 1)[:WIN]


def wav_stft(x):
    """x: float array length T -> complex (frames, NBIN)"""
    f, t, Z = stft(x, fs=SR, window=_WIN, nperseg=WIN, noverlap=WIN - HOP,
                   nfft=NFFT, boundary='zeros', padded=True)
    return Z.T.astype(np.complex64)


def wav_istft(Zf, T):
    """Zf: (frames, NBIN) -> waveform length T"""
    _, Z = istft(Zf.T, fs=SR, window=_WIN, nperseg=WIN, noverlap=WIN - HOP,
                 nfft=NFFT, boundary=True)
    y = Z[:T]
    if len(y) < T:
        y = np.pad(y, (0, T - len(y)))
    return y


def mel_power(Z):
    P = (Z.real.astype(np.float32) ** 2 + Z.imag.astype(np.float32) ** 2)
    return P @ FB


def logmel_ref(mp):
    """log mel power, normalised by a per-mixture reference level"""
    lm = np.log(mp + EPS)
    thr = np.quantile(mp, 0.90)
    ref = lm[mp >= thr].mean()
    return lm - ref


def box_means(lm, lo, hi):
    """mean of lm over frames [t+lo, t+hi) (clipped), for every t -> (F, NMEL)"""
    F = lm.shape[0]
    cs = np.concatenate([np.zeros((1, lm.shape[1]), np.float32), np.cumsum(lm, 0, dtype=np.float64)], 0)
    idx = np.arange(F)
    a = np.clip(idx + lo, 0, F)
    b = np.clip(idx + hi, 0, F)
    cnt = np.maximum(b - a, 1)[:, None]
    return ((cs[b] - cs[a]) / cnt).astype(np.float32)


def build_feats(lm, ctx=4, long1=(13, 40), long2=(41, 100)):
    """lm: (F, NMEL) -> per-frame feature blocks list and a function to assemble rows.
    Row layout for band b at frame t: band index, context, long1, long2."""
    F = lm.shape[0]
    pad = np.pad(lm, ((ctx, ctx), (0, 0)), mode='edge')
    ctxf = np.lib.stride_tricks.sliding_window_view(pad, 2 * ctx + 1, axis=0)  # (F, NMEL, 2c+1)
    ctxf = ctxf.transpose(0, 2, 1).reshape(F, -1)
    blocks = [ctxf]
    if long1:
        blocks.append(box_means(lm, -long1[1], -long1[0]))
        blocks.append(box_means(lm, long1[0], long1[1]))
    if long2:
        blocks.append(box_means(lm, -long2[1], -long2[0]))
        blocks.append(box_means(lm, long2[0], long2[1]))
    return np.concatenate(blocks, 1).astype(np.float32)


def assemble(frame_feats, t_idx, b_idx):
    n = len(t_idx)
    out = np.empty((n, frame_feats.shape[1] + 1), np.float32)
    out[:, 0] = b_idx
    out[:, 1:] = frame_feats[t_idx]
    return out


def read_wav(path):
    x, sr = sf.read(path, dtype='float32')
    assert sr == SR, sr
    if x.ndim > 1:
        x = x.mean(1)
    return x


def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s * y) / (np.sum(s * s) + 1e-8))
    return 10 * np.log10(np.sum(projected ** 2) / (np.sum((y - projected) ** 2) + 1e-8) + 1e-8)


def si_sdri_pair(ref1, ref2, est1, est2):
    m1 = si_sdr(ref1, ref1 + ref2); m2 = si_sdr(ref2, ref1 + ref2)
    a = si_sdr(ref1, est1) + si_sdr(ref2, est2)
    b = si_sdr(ref1, est2) + si_sdr(ref2, est1)
    return (max(a, b) - m1 - m2) / 2.0
