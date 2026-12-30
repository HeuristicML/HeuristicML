import cv2
import numpy as np


def compute_saliency_map(rgb_u8: np.ndarray, lab_f32: np.ndarray = None) -> np.ndarray:
    """Pure classical signal-processing foreground saliency map in [0, 1].

    Combines:
      1. Spectral residual saliency (2D FFT log-amplitude residual, Hou & Zhang 2007)
      2. Border-background CIELab color contrast
      3. Local sharpness (blurred squared Laplacian)
      4. Mild center Gaussian prior
    """
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 1. Spectral residual on small grid (64x64)
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    fft = np.fft.fft2(g64)
    amp = np.abs(fft) + 1e-8
    log_amp = np.log(amp)
    phase = np.angle(fft)
    sr = log_amp - cv2.boxFilter(log_amp, -1, (3, 3))
    sal_fft = np.abs(np.fft.ifft2(np.exp(sr + 1j * phase))) ** 2
    sal_fft = cv2.GaussianBlur(sal_fft.astype(np.float32), (9, 9), 2.5)
    sal_fft = cv2.resize(sal_fft, (w, h), interpolation=cv2.INTER_LINEAR)
    sal_fft = (sal_fft - sal_fft.min()) / (sal_fft.max() - sal_fft.min() + 1e-8)

    # 2. Border color contrast in Lab
    if lab_f32 is None:
        lab_f32 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(4, min(h, w) // 16)
    border_pixels = np.concatenate([
        lab_f32[:b, :].reshape(-1, 3),
        lab_f32[-b:, :].reshape(-1, 3),
        lab_f32[:, :b].reshape(-1, 3),
        lab_f32[:, -b:].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_pixels, axis=0)
    # Weight chromatic channels slightly higher
    diff = (lab_f32 - bg_med) * np.array([0.7, 1.2, 1.2], dtype=np.float32)
    sal_col = np.sqrt(np.sum(diff * diff, axis=2))
    sal_col = cv2.GaussianBlur(sal_col, (9, 9), 2.0)
    sal_col = (sal_col - sal_col.min()) / (sal_col.max() - sal_col.min() + 1e-8)

    # 3. Local sharpness (Laplacian energy)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sal_sharp = cv2.GaussianBlur(lap * lap, (15, 15), 4.0)
    p95 = float(np.percentile(sal_sharp, 95)) + 1e-8
    sal_sharp = np.clip(sal_sharp / p95, 0.0, 1.0)

    # 4. Mild center prior
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    center = np.exp(-(xx * xx + yy * yy) / 1.1)

    sal = (0.35 * sal_fft + 0.35 * sal_col + 0.30 * sal_sharp) * (0.4 + 0.6 * center)
    sal = cv2.GaussianBlur(sal.astype(np.float32), (7, 7), 1.5)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal.astype(np.float32)
