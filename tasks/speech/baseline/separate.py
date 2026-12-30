"""A two-register harmonic mask, independently fitted to each mixture."""
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

RATE = 8000
WINDOW = 384
HOP = 80
FFT = 512
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
F0 = np.geomspace(72, 340, 128)
LOG_F0 = np.log(F0)
PHASE = 2 * np.pi * FREQ[None] / F0[:, None]
COMB = np.cos(PHASE)
# Lower pitches have fewer analysis cycles per window.
WEIGHTS = (1 + 0.45 * (105 / F0) ** 2)[:, None]
TEMPLATE = np.exp((COMB - 1) * (F0[:, None] / (2 * np.pi * (24 + FREQ[None] / 75))) ** 2)
BAND = np.clip((FREQ - 40) / 50, 0, 1) * np.clip(2 - FREQ / 1600, 0, 1)


def separate(x):
    params = dict(fs=RATE, nperseg=WINDOW, noverlap=WINDOW - HOP, nfft=FFT)
    _, _, z = signal.stft(x, **params)
    power = (abs(z) ** 0.8) * BAND[:, None]
    salience = (COMB @ power) * WEIGHTS / (power.sum(0) + 1e-10)
    salience = gaussian_filter1d(salience, 1, axis=1)
    best = salience.argmax(0)
    confidence = salience.max(0).clip(min=0)
    # Estimate the two usual pitch ranges by weighted clustering in log Hz.
    peaks = LOG_F0[best]
    weights = confidence ** 2 * np.linalg.norm(z, axis=0) + 1e-12
    lo, hi = np.log(115), np.log(205)
    for _ in range(8):
        split = (lo + hi) * 0.5
        lo = np.average(peaks, weights=weights * ((peaks < split) + 1e-4))
        hi = np.average(peaks, weights=weights * ((peaks >= split) + 1e-4))
    assignment = expit(((lo + hi) / 2 - LOG_F0) / 0.045)
    # Pool harmonic evidence over plausible pitches for each speaker.
    likelihood = np.exp(10 * (salience - salience.max(0)))
    likelihood /= likelihood.sum(0)
    low = TEMPLATE.T @ (likelihood * assignment[:, None])
    high = TEMPLATE.T @ (likelihood * (1 - assignment[:, None]))
    # Blend more of the mixture back in when the pitch ranges overlap.
    strength = 0.55 * np.clip((hi - lo - 0.1) / 0.4, 0.25, 1)
    mask = 0.5 + strength * (low - high) / (low + high + 0.1)
    a = signal.istft(z * mask, **params)[1][:len(x)]
    return np.stack([a, x - a])


if __name__ == "__main__":
    base = Path(os.getenv("TEST_DIR", "/data/test"))
    out = Path(os.getenv("OUTPUT_DIR", "/output"))
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((base / "input").glob("*.wav")):
        x, rate = sf.read(path)
        if rate != RATE:
            raise ValueError(f"Expected 8 kHz input at {path}")
        separate(x).astype("<f4").tofile(out / f"{path.stem}.f32")
