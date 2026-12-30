"""Separation: two-pitch tracking + learned pitch-conditioned masking + identity linking."""
import numpy as np
from core import stft, istft
import pitch as P
from features import build_features
from link import descriptors, link

PNFFT = 512
PBTHR = 0.30


def get_pitches(x, mag):
    X5 = stft(x, nfft=PNFFT)
    m5 = np.abs(X5)
    fa, sa, _ = P.track_pitch(m5, PNFFT, pos=True)
    fb, sb = P.second_pitch(m5, fa, PNFFT, width_hz=25.0)
    T = mag.shape[1]
    fa = fa[:T]; sa = sa[:T]; fb = fb[:T]; sb = sb[:T]
    fb = np.where(sb > PBTHR, fb, 0.0)
    sb = np.where(sb > PBTHR, sb, 0.0)
    return fa, fb, sa, sb


def predict_pair(mag, pa, pb, sa, sb, model):
    Fa, _ = build_features(mag, pa, pb, sa, sb)
    ma = model.predict(Fa).reshape(mag.shape)
    Fb, _ = build_features(mag, pb, pa, sb, sa)
    mb = model.predict(Fb).reshape(mag.shape)
    ma = np.clip(ma, 1e-3, 1.0); mb = np.clip(mb, 1e-3, 1.0)
    return ma / (ma + mb)


def separate(x, model, do_link=1, ret_extra=False):
    X = stft(x); mag = np.abs(X)
    fa, fb, sa, sb = get_pitches(x, mag)
    M = predict_pair(mag, fa, fb, sa, sb, model)
    if do_link:
        E = descriptors(X, M, 1 - M, fa, fb)
        sw = link(E, fa, fb, sa, sb)
        M = np.where(sw[None, :] > 0, 1 - M, M)
    e1 = istft(X * M, length=len(x)); e2 = istft(X * (1 - M), length=len(x))
    if ret_extra:
        return e1, e2, dict(fa=fa, fb=fb, sa=sa, sb=sb, M=M, X=X)
    return e1, e2
