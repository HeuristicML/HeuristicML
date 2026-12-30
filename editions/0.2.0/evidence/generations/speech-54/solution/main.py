import os
import sys
import time
import glob
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft, medfilt
from scipy.ndimage import median_filter, maximum_filter1d, gaussian_filter

SR = 8000
NFFT = 512
HOP = 128
FREQS = np.fft.rfftfreq(NFFT, 1.0 / SR).astype(np.float32)
PITCH_CANDS = np.geomspace(80.0, 320.0, 80).astype(np.float32)
LOG_CANDS = np.log(PITCH_CANDS)
NHARM = 10
HARM_NUMS = np.arange(1, NHARM + 1, dtype=np.float32)

# Tuned parameters.
PITCH_MED = 9
WIDTH_SCALE = 0.05
WIDTH_ADD = 20.0
RAW_OFFSET = 0.05
RAW_DENOM_ADD = 0.1
CONF_CLOSETH = 1.10
CONF_CLOSESC = 0.45
CONF_SALTH = 1.5
CONF_SALSCALE = 3.5
CONF_POW = 2.5
SMOOTH_SIGMA_T = 3.0
SMOOTH_SIGMA_F = 1.0
MASK_POW = 1.5
EPS = 1e-8


def _build_tables():
    k = len(PITCH_CANDS)
    harm_idx = np.zeros((k, NHARM), dtype=np.int32)
    harm_valid = np.zeros((k, NHARM), dtype=np.float32)
    harm_weight = np.zeros((k, NHARM), dtype=np.float32)
    nyq_guard = FREQS[-1] - 20.0
    for i, f0 in enumerate(PITCH_CANDS):
        for h in range(1, NHARM + 1):
            fh = h * float(f0)
            if fh > nyq_guard:
                break
            harm_idx[i, h - 1] = int(np.argmin(np.abs(FREQS - fh)))
            harm_valid[i, h - 1] = 1.0
            harm_weight[i, h - 1] = 1.0 / np.sqrt(float(h))

    suppress = np.ones((k, k), dtype=np.float32)
    for i, f0 in enumerate(PITCH_CANDS):
        lfi = np.log(float(f0))
        pen = np.ones(k, dtype=np.float32)
        for lr in (0.0, np.log(2.0), np.log(3.0), np.log(4.0)):
            pen *= 1.0 - 0.7 * np.exp(-0.5 * ((LOG_CANDS - (lfi + lr)) / 0.12) ** 2)
            pen *= 1.0 - 0.7 * np.exp(-0.5 * ((LOG_CANDS - (lfi - lr)) / 0.12) ** 2)
        suppress[i] = pen.astype(np.float32)
    return harm_idx, harm_valid, harm_weight, suppress


HARM_IDX, HARM_VALID, HARM_WEIGHT, SUPPRESS = _build_tables()


def detect_two_pitches(magnitude_t_f: np.ndarray):
    log_mag = np.log(magnitude_t_f + 1e-4, dtype=np.float32)
    envelope = median_filter(log_mag, size=(1, 9), mode='nearest')
    whitened = np.maximum(log_mag - envelope, 0.0)
    peak_enhanced = maximum_filter1d(whitened, size=3, axis=1, mode='nearest')

    gathered = peak_enhanced[:, HARM_IDX]  # [T, K, H]
    salience = np.sum(gathered * HARM_WEIGHT[None, :, :] * HARM_VALID[None, :, :], axis=2)

    first_idx = np.argmax(salience, axis=1)
    first_sal = salience[np.arange(len(salience)), first_idx]

    second_scores = salience * SUPPRESS[first_idx]
    second_idx = np.argmax(second_scores, axis=1)
    second_sal = second_scores[np.arange(len(second_scores)), second_idx]

    first_pitch = PITCH_CANDS[first_idx]
    second_pitch = PITCH_CANDS[second_idx]
    low_pitch = np.minimum(first_pitch, second_pitch)
    high_pitch = np.maximum(first_pitch, second_pitch)
    return low_pitch, high_pitch, first_sal, second_sal


def harmonic_strength(pitches: np.ndarray) -> np.ndarray:
    centers = pitches[:, None] * HARM_NUMS[None, :]
    widths = WIDTH_SCALE * centers[:, :, None] + WIDTH_ADD
    diff = FREQS[None, None, :] - centers[:, :, None]
    valid = (centers <= (FREQS[-1] + 20.0)).astype(np.float32)
    strength = np.exp(-0.5 * (diff / widths) ** 2, dtype=np.float32)
    strength *= valid[:, :, None] / HARM_NUMS[None, :, None]
    return np.sum(strength, axis=1, dtype=np.float32)


def raw_mask_from_pitches(low_pitch: np.ndarray, high_pitch: np.ndarray) -> np.ndarray:
    low_strength = harmonic_strength(low_pitch)
    high_strength = harmonic_strength(high_pitch)
    return (low_strength + RAW_OFFSET) / (low_strength + high_strength + RAW_DENOM_ADD)


def separate_waveform(x: np.ndarray):
    _, _, Z = stft(
        x,
        fs=SR,
        window='hann',
        nperseg=NFFT,
        noverlap=NFFT - HOP,
    )
    magnitude_t_f = np.abs(Z).T.astype(np.float32, copy=False)

    low_pitch, high_pitch, sal1, sal2 = detect_two_pitches(magnitude_t_f)

    if PITCH_MED > 1 and len(low_pitch) >= PITCH_MED:
        low_pitch = np.exp(medfilt(np.log(low_pitch), kernel_size=PITCH_MED)).astype(np.float32)
        high_pitch = np.exp(medfilt(np.log(high_pitch), kernel_size=PITCH_MED)).astype(np.float32)

    raw_mask = raw_mask_from_pitches(low_pitch, high_pitch)

    conf = np.clip((sal1 + sal2 - CONF_SALTH) / CONF_SALSCALE, 0.0, 1.0)
    conf *= np.clip((high_pitch / np.maximum(low_pitch, 1e-6) - CONF_CLOSETH) / CONF_CLOSESC, 0.0, 1.0)
    conf = conf.astype(np.float32) ** CONF_POW

    mask1 = 0.5 + (raw_mask - 0.5) * conf[:, None]
    mag1 = gaussian_filter(mask1 * magnitude_t_f, sigma=(SMOOTH_SIGMA_T, SMOOTH_SIGMA_F))
    mag2 = gaussian_filter((1.0 - mask1) * magnitude_t_f, sigma=(SMOOTH_SIGMA_T, SMOOTH_SIGMA_F))
    mag1 = np.maximum(mag1, 0.0) ** MASK_POW
    mag2 = np.maximum(mag2, 0.0) ** MASK_POW
    mask1 = mag1 / (mag1 + mag2 + EPS)

    est1_stft = Z * mask1.T
    est2_stft = Z * (1.0 - mask1).T

    _, est1 = istft(
        est1_stft,
        fs=SR,
        window='hann',
        nperseg=NFFT,
        noverlap=NFFT - HOP,
    )
    _, est2 = istft(
        est2_stft,
        fs=SR,
        window='hann',
        nperseg=NFFT,
        noverlap=NFFT - HOP,
    )

    n = len(x)
    est1 = np.asarray(est1[:n], dtype=np.float32)
    est2 = np.asarray(est2[:n], dtype=np.float32)
    if len(est1) < n:
        est1 = np.pad(est1, (0, n - len(est1)))
    if len(est2) < n:
        est2 = np.pad(est2, (0, n - len(est2)))
    return est1, est2


def process_file(in_path: str, out_path: str):
    x, sr = sf.read(in_path, dtype='float32')
    if sr != SR:
        raise ValueError(f'Expected {SR} Hz, got {sr} for {in_path}')
    if x.ndim != 1:
        x = np.asarray(x).reshape(-1)
    e1, e2 = separate_waveform(x)
    out = np.stack([e1, e2], axis=0).astype('<f4', copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f'Non-finite output for {in_path}')
    out.tofile(out_path)


def main():
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    input_dir = os.path.join(test_dir, 'input')
    output_dir = os.environ.get('OUTPUT_DIR', '/output')
    os.makedirs(output_dir, exist_ok=True)

    wavs = sorted(glob.glob(os.path.join(input_dir, '*.wav')))
    if not wavs:
        raise SystemExit(f'No wav files found in {input_dir}')

    t0 = time.time()
    for i, wav_path in enumerate(wavs, 1):
        base = os.path.splitext(os.path.basename(wav_path))[0]
        out_path = os.path.join(output_dir, base + '.f32')
        process_file(wav_path, out_path)
        if i % 100 == 0 or i == len(wavs):
            elapsed = time.time() - t0
            print(f'processed {i}/{len(wavs)} in {elapsed:.1f}s', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
