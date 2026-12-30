import argparse
import os
import time

import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import RandomForestRegressor

# Global configuration
SR = 8000
N_FFT = 512
HOP = 256
WINDOW = 'hann'
EPS = 1e-8
GAMMA = 2.0  # mask sharpening exponent selected on dev


def stft_complex(x: np.ndarray):
    f, t, Zxx = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP,
                     window=WINDOW, boundary='zeros', padded=True)
    return Zxx


def compute_features(V: np.ndarray) -> np.ndarray:
    """Compute simple local spectro-temporal features for each TF bin.

    V: magnitude spectrogram, shape (F, T)
    Returns: features array, shape (F, T, D)
    """
    V = np.maximum(V, EPS)
    F, T = V.shape
    logV = np.log10(V)

    # Normalized frequency index
    freq_idx = (np.arange(F, dtype=np.float32) / max(F - 1, 1))[:, None]
    freq_feat = np.repeat(freq_idx, T, axis=1)

    # Gradients of log-magnitude along frequency and time
    logV_fshift = np.roll(logV, 1, axis=0)
    logV_tshift = np.roll(logV, 1, axis=1)
    dF = logV - logV_fshift
    dT = logV - logV_tshift

    # Frame and band energies (log power)
    frame_energy = np.log10((V ** 2).sum(axis=0, keepdims=True) + EPS)  # (1, T)
    frame_feat = np.repeat(frame_energy, F, axis=0)
    band_energy = np.log10((V ** 2).sum(axis=1, keepdims=True) + EPS)   # (F, 1)
    band_feat = np.repeat(band_energy, T, axis=1)

    # Normalized local magnitude: remove part of overall frame level
    norm_logV = logV - 0.5 * frame_feat

    feats = np.stack([
        freq_feat.astype(np.float32),
        logV.astype(np.float32),
        dF.astype(np.float32),
        dT.astype(np.float32),
        frame_feat.astype(np.float32),
        band_feat.astype(np.float32),
        norm_logV.astype(np.float32),
    ], axis=-1)
    return feats


def build_training_data(max_samples: int = 200_000,
                        sample_prob: float = 0.03,
                        seed: int = 0,
                        max_files: int = 1000):
    """Collect supervised TF samples from the training set.

    We randomly subsample TF bins from up to max_files mixtures,
    focusing on energetic bins, and store simple local features
    together with the ideal power ratio mask for source 1.
    """
    rng = np.random.default_rng(seed)

    base = '/data/train'
    in_dir = os.path.join(base, 'input')
    s1_dir = os.path.join(base, 's1')
    s2_dir = os.path.join(base, 's2')
    files = sorted(f for f in os.listdir(in_dir) if f.endswith('.wav'))[:max_files]

    X_list = []
    y_list = []
    total = 0

    for i, fname in enumerate(files):
        mix, sr = sf.read(os.path.join(in_dir, fname))
        s1, _ = sf.read(os.path.join(s1_dir, fname))
        s2, _ = sf.read(os.path.join(s2_dir, fname))
        if sr != SR:
            raise RuntimeError(f'Unexpected sample rate {sr} in {fname}')

        Zmix = stft_complex(mix)
        Z1 = stft_complex(s1)
        Z2 = stft_complex(s2)
        Vmix = np.abs(Zmix)
        V1 = np.abs(Z1)
        V2 = np.abs(Z2)

        F, T = Vmix.shape
        V1 = V1[:, :T]
        V2 = V2[:, :T]

        P1 = V1 ** 2
        P2 = V2 ** 2
        ratio = P1 / (P1 + P2 + EPS)

        feats = compute_features(Vmix)

        # focus on reasonably energetic bins to avoid pure silence
        active = Vmix > (0.01 * Vmix.max())
        prob = rng.random(Vmix.shape) < sample_prob
        sel = active & prob
        if not np.any(sel):
            continue

        X_sel = feats[sel]
        y_sel = ratio[sel]
        X_list.append(X_sel)
        y_list.append(y_sel.reshape(-1))
        total += X_sel.shape[0]

        # keep log output modest but informative
        if (i % 50) == 0:
            print(f'train file {i}: added {X_sel.shape[0]}, total {total}', flush=True)

        if total >= max_samples:
            break
        if total >= 2 * max_samples:
            break

    if not X_list:
        raise RuntimeError('No training samples collected')

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    print('Training samples:', X.shape[0])
    return X, y


def train_forest(X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
    """Train a RandomForest regressor to predict power ratio masks."""
    rf = RandomForestRegressor(
        n_estimators=40,
        max_depth=12,
        min_samples_leaf=100,
        n_jobs=-1,
        random_state=0,
        oob_score=False,
        verbose=1,
    )
    t0 = time.time()
    rf.fit(X, y)
    t1 = time.time()
    print(f'RandomForest training time: {t1 - t0:.1f} s')
    return rf


def separate_one(mix: np.ndarray, rf: RandomForestRegressor, gamma: float = GAMMA) -> np.ndarray:
    """Separate a single mixture using a trained forest and mask sharpening.

    Returns array of shape (2, T) in time domain.
    """
    # STFT of mixture
    f, t, Zxx = stft(mix, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP,
                     window=WINDOW, boundary='zeros', padded=True)
    Vmix = np.abs(Zxx)
    F, T = Vmix.shape

    feats = compute_features(Vmix)

    # Predict only on energetic bins; assign 0.5 elsewhere
    thr = 0.01 * Vmix.max()
    active = Vmix > thr

    feats_flat = feats.reshape(-1, feats.shape[-1])
    Vflat = Vmix.reshape(-1)
    active_flat = active.reshape(-1)

    ratios = np.full(Vflat.shape, 0.5, dtype=np.float32)
    if np.any(active_flat):
        X_active = feats_flat[active_flat]
        y_pred = rf.predict(X_active).astype(np.float32)
        # Clip away from exact 0/1 to keep masks well-behaved
        y_pred = np.clip(y_pred, 0.02, 0.98)
        if gamma != 1.0:
            a = np.clip(y_pred, 1e-3, 1.0 - 1e-3)
            a_g = a ** gamma
            b_g = (1.0 - a) ** gamma
            y_pred = a_g / (a_g + b_g)
        ratios[active_flat] = y_pred

    ratio_mat = ratios.reshape(F, T)
    M1 = ratio_mat
    M2 = 1.0 - ratio_mat

    Y1 = Zxx * M1
    Y2 = Zxx * M2

    _, y1 = istft(Y1, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP,
                  window=WINDOW, boundary='zeros')
    _, y2 = istft(Y2, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP,
                  window=WINDOW, boundary='zeros')

    L = len(mix)
    y1 = y1[:L]
    y2 = y2[:L]
    if len(y1) < L:
        y1 = np.pad(y1, (0, L - len(y1)))
        y2 = np.pad(y2, (0, L - len(y2)))

    return np.stack([y1.astype(np.float32), y2.astype(np.float32)], axis=0)


def process_dataset(test_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    print('Building training data...')
    X, y = build_training_data(max_samples=200_000, sample_prob=0.03,
                               seed=0, max_files=1000)
    print('Training forest...')
    rf = train_forest(X, y)

    in_dir = os.path.join(test_dir, 'input')
    files = sorted(f for f in os.listdir(in_dir) if f.endswith('.wav'))
    print(f'Processing {len(files)} mixtures from {in_dir}')

    for i, fname in enumerate(files):
        path = os.path.join(in_dir, fname)
        mix, sr = sf.read(path)
        if sr != SR:
            raise RuntimeError(f'Unexpected sample rate {sr} in {fname}')
        est = separate_one(mix, rf, gamma=GAMMA)
        # Write two stacked waveforms as raw float32 little-endian
        out_name = os.path.splitext(fname)[0] + '.f32'
        out_path = os.path.join(out_dir, out_name)
        est.astype('<f4').tofile(out_path)
        if (i + 1) % 100 == 0:
            print(f'  processed {i + 1} / {len(files)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='RandomForest-based monaural speech separation')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Directory with input/ subdirectory containing mixtures')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to write .f32 outputs')
    args = parser.parse_args()

    process_dataset(args.test_dir, args.output_dir)


if __name__ == '__main__':
    main()
