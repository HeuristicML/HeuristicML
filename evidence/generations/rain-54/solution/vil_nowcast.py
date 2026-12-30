import glob
import os
import sys
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

# Tuned on the provided development split.
GAPS = (3, 4, 5)
WEIGHTS = {3: 0.2, 4: 0.6, 5: 0.2}
FLOW_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=51,
    iterations=2,
    poly_n=7,
    poly_sigma=1.5,
    flags=0,
)
STEP_MULT = 1.005
SOURCE_BLEND = 0.03
DILATE_SIZE = 4

_GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def get_grids(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    key = (h, w)
    grids = _GRID_CACHE.get(key)
    if grids is None:
        gx, gy = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        grids = (gx, gy)
        _GRID_CACHE[key] = grids
    return grids


def forecast_one(x: np.ndarray) -> np.ndarray:
    # x: (13, H, W), uint8
    last = x[-1].astype(np.float32)
    h, w = last.shape
    grid_x, grid_y = get_grids(h, w)

    combined = np.zeros((12, h, w), dtype=np.float32)

    for gap in GAPS:
        flow = cv2.calcOpticalFlowFarneback(
            x[-1 - gap], x[-1], None, **FLOW_PARAMS
        ).astype(np.float32)
        flow /= float(gap)

        map_x = grid_x - flow[..., 0]
        map_y = grid_y - flow[..., 1]

        cur = last.copy()
        seq = np.empty((12, h, w), dtype=np.float32)
        for t in range(12):
            cur = cv2.remap(
                cur,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            cur *= STEP_MULT
            pred = (1.0 - SOURCE_BLEND) * cur + SOURCE_BLEND * last
            np.clip(pred, 0.0, 255.0, out=pred)
            seq[t] = pred
            cur = pred

        combined += np.float32(WEIGHTS[gap]) * seq

    combined = maximum_filter(combined, size=(1, DILATE_SIZE, DILATE_SIZE))
    np.clip(combined, 0.0, 255.0, out=combined)
    return combined.astype(np.float32, copy=False)


def main(test_dir: str) -> None:
    input_dir = os.path.join(test_dir, "input")
    files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
    if not files:
        return

    # Deterministic OpenCV behavior.
    try:
        cv2.setRNGSeed(0)
    except Exception:
        pass

    for path in files:
        x = np.load(path)
        yhat = forecast_one(x)
        out_path = os.path.join("/output", os.path.basename(path))
        np.save(out_path, yhat)


if __name__ == "__main__":
    test_dir = sys.argv[1] if len(sys.argv) > 1 else "/data/test"
    main(test_dir)
