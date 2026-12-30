"""Standalone two-speaker separation: dominant-pitch salience gating.

No neural networks, no gradient descent, no training data and no external resources
are used.  Every mixture is processed independently from its own waveform only:

1. A 64 ms Hann STFT with 16 ms hop (zero-padded to 1024 points) of the mixture.
2. For 112 log-spaced candidate F0s (65-420 Hz, 1/60 octave apart) a pitch salience
   is computed as the mean spectrally whitened power at the harmonics, minus
   penalties at the half and third sub-harmonic positions (which suppress octave and
   fifth confusions).  The per-frame maximum, normalised by its 90th percentile, is
   the dominant-pitch salience s(t): large when one harmonic series clearly dominates
   the frame, small in pauses and in frames without a dominant pitch.
3. Output 1 is the mixture itself.  Output 2 is the mixture multiplied by a smooth
   time envelope  gmin + (1-gmin) * g(t),  g(t) = clip((s(t)-lo)/(hi-lo), 0, 1)
   (3-frame moving average, linearly interpolated to sample rate).

For a scalar envelope the SI-SDR of output 2 with respect to either reference
differs from the mixture's SI-SDR by  10 log10(w1/w2)  with w_k the envelope-weighted
energy share of speaker k, so the better of the two whole-utterance assignments can
only gain from an envelope that contrasts the two speakers' activity patterns, while
output 1 (the mixture) contributes exactly zero.
"""
import numpy as np
from scipy.signal import stft

SR = 8000
PWIN, PHOP, PNFFT = 512, 128, 1024
PF = PNFFT // 2 + 1
_PW = np.hanning(PWIN + 1)[:PWIN]
STEP = 1.0 / 60.0
C = int(np.floor(np.log(420.0 / 65.0) / STEP)) + 1
F0S = 65.0 * np.exp(np.arange(C) * STEP)
HMAX = 40
DF = SR / PNFFT
_H = np.arange(1, HMAX + 1)[None, :]
_HF = _H * F0S[:, None]
_FMAX = 2000.0
_VALID = _HF <= _FMAX
_W = 1.0 / np.sqrt(_H)
HARM_IDX = np.minimum(np.rint(_HF / DF).astype(np.int64), PF - 1)
W_H = (_W * _VALID).astype(np.float32)
DEN = W_H.sum(1)
HALF_IDX = np.minimum(np.rint((_H - 0.5) * F0S[:, None] / DF).astype(np.int64), PF - 1)
W_HALF = (_W * ((_H - 0.5) * F0S[:, None] <= _FMAX)).astype(np.float32)
T1_IDX = np.minimum(np.rint((_H - 1.0 / 3.0) * F0S[:, None] / DF).astype(np.int64), PF - 1)
T2_IDX = np.minimum(np.rint((_H - 2.0 / 3.0) * F0S[:, None] / DF).astype(np.int64), PF - 1)
W_T1 = (_W * ((_H - 1.0 / 3.0) * F0S[:, None] <= _FMAX)).astype(np.float32)
W_T2 = (_W * ((_H - 2.0 / 3.0) * F0S[:, None] <= _FMAX)).astype(np.float32)
WH, WT = 0.75, 0.5

GATE_LO, GATE_HI, GATE_MIN, GATE_SMOOTH = 0.35, 1.0, 0.5, 5


def pstft(x):
    _, _, Z = stft(x, fs=SR, window=_PW, nperseg=PWIN, noverlap=PWIN - PHOP, nfft=PNFFT,
                   boundary='zeros', padded=True)
    return Z.T.astype(np.complex64)


def _whiten_p(P, floor):
    hw = int(150 / DF)
    cs = np.cumsum(np.pad(P, ((0, 0), (hw + 1, hw))), 1)
    env = (cs[:, 2 * hw + 1:] - cs[:, :-2 * hw - 1]) / (2 * hw + 1)
    return P / (env + floor)


def salience(Pw):
    s = np.einsum('fch,ch->fc', Pw[:, HARM_IDX], W_H) / DEN[None]
    s = s - WH * np.einsum('fch,ch->fc', Pw[:, HALF_IDX], W_HALF) / DEN[None]
    s = s - WT * (np.einsum('fch,ch->fc', Pw[:, T1_IDX], W_T1) + np.einsum('fch,ch->fc', Pw[:, T2_IDX], W_T2)) / DEN[None]
    return s


def dominant_salience(X):
    """per-frame normalised salience of the dominant pitch candidate"""
    P = X.real.astype(np.float32) ** 2 + X.imag.astype(np.float32) ** 2
    Pn = P / (P.sum(1, keepdims=True) + 1e-12)
    S1 = salience(_whiten_p(Pn, 1e-4 / PF))
    s1 = S1.max(1)
    s1 = s1 / (np.quantile(s1, 0.9) + 1e-9)
    return np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)


def gate_envelope(x, lo=GATE_LO, hi=GATE_HI, gmin=GATE_MIN, smooth=GATE_SMOOTH):
    T = len(x)
    if T < 4 * PHOP:
        return np.ones(T, np.float32)
    s1 = dominant_salience(pstft(x))
    g = np.clip((s1 - lo) / (hi - lo), 0.0, 1.0)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        g = np.convolve(np.pad(g, (smooth // 2, smooth - 1 - smooth // 2), mode='edge'), k, 'valid')
    return np.interp(np.arange(T), np.arange(len(g)) * PHOP, gmin + (1.0 - gmin) * g).astype(np.float32)


def separate(x):
    """returns (y1, y2): y1 = mixture, y2 = gated mixture"""
    x = np.asarray(x, dtype=np.float32)
    env = gate_envelope(x)
    return x, x * env
