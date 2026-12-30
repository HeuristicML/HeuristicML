import os
import sys
import numpy as np
from numpy.fft import fft2, ifft2

# Global constant scale factor tuned on training data (no gradient descent)
ALPHA = 1.05


def estimate_shift(f1: np.ndarray, f2: np.ndarray) -> tuple[float, float]:
    """Estimate global translation (dy, dx) from f1 to f2 using phase correlation.

    dy, dx are in pixels per 5-minute step.
    """
    # Convert to float32 for FFT performance
    f1 = f1.astype(np.float32, copy=False)
    f2 = f2.astype(np.float32, copy=False)
    h, w = f1.shape

    # Apply separable Hanning window to reduce edge effects
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    win = wy * wx

    F1 = fft2(f1 * win)
    F2 = fft2(f2 * win)

    # Cross-power spectrum
    R = F2 * np.conj(F1)
    denom = np.abs(R)
    denom[denom < 1e-9] = 1e-9
    R /= denom

    # Inverse FFT gives correlation surface, peak is translation
    r = np.abs(ifft2(R))
    peak_y, peak_x = np.unravel_index(np.argmax(r), r.shape)

    # Convert from wrapped indices to signed shift
    if peak_y > h // 2:
        peak_y -= h
    if peak_x > w // 2:
        peak_x -= w

    return float(peak_y), float(peak_x)


def warp_bilinear(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Warp image by (dy, dx) using backward bilinear interpolation.

    img: 2D array float32
    Returns float32 array with same shape.
    """
    img = img.astype(np.float32, copy=False)
    h, w = img.shape

    # Target grid
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32),
                         np.arange(w, dtype=np.float32),
                         indexing="ij")

    # Source coordinates corresponding to each target pixel
    sy = yy - dy
    sx = xx - dx

    sy0 = np.floor(sy).astype(np.int32)
    sx0 = np.floor(sx).astype(np.int32)
    sy1 = sy0 + 1
    sx1 = sx0 + 1

    wy = sy - sy0
    wx = sx - sx0

    out = np.zeros_like(img, dtype=np.float32)

    # Four neighbors' contributions
    for ay, ax, wgt in (
        (sy0, sx0, (1.0 - wy) * (1.0 - wx)),
        (sy0, sx1, (1.0 - wy) * wx),
        (sy1, sx0, wy * (1.0 - wx)),
        (sy1, sx1, wy * wx),
    ):
        mask = (ay >= 0) & (ay < h) & (ax >= 0) & (ax < w)
        if not np.any(mask):
            continue
        out[mask] += img[ay[mask], ax[mask]] * wgt[mask]

    return out


def forecast_sequence(x: np.ndarray) -> np.ndarray:
    """Forecast next 12 frames from 13-frame input using global advection.

    x: uint8 array of shape (13, H, W)
    Returns float32 array of shape (12, H, W).
    """
    if x.ndim != 3 or x.shape[0] != 13:
        raise ValueError(f"Unexpected input shape {x.shape}, expected (13, H, W)")

    # Use last 4 frames (indices 9..12) to estimate average velocity
    v_list: list[tuple[float, float]] = []
    for i in range(9, 12):  # pairs (9,10), (10,11), (11,12)
        dy, dx = estimate_shift(x[i], x[i + 1])
        v_list.append((dy, dx))

    dy = float(np.mean([v[0] for v in v_list]))
    dx = float(np.mean([v[1] for v in v_list]))

    last = x[-1].astype(np.float32)
    preds = []
    for k in range(1, 13):  # leads +5 .. +60 min
        frame = warp_bilinear(last, k * dy, k * dx)
        frame = ALPHA * frame
        preds.append(frame)

    return np.stack(preds, axis=0)


def main(test_dir: str) -> None:
    input_dir = os.path.join(test_dir, "input")
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".npy"))
    for fname in files:
        in_path = os.path.join(input_dir, fname)
        x = np.load(in_path)  # (13, H, W), uint8
        pred = forecast_sequence(x)
        # Clip and cast to uint8 as required
        pred_clipped = np.clip(pred, 0.0, 255.0).astype(np.uint8)

        out_path = os.path.join(out_dir, fname)
        np.save(out_path, pred_clipped)


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        test_dir = sys.argv[1]
    else:
        test_dir = "/data/test"
    main(test_dir)
