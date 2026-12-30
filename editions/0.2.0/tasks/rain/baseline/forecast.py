"""Classical dense motion extrapolation of SEVIR radar echoes."""
import os
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def forecast(history):
    last = history[-1]
    # Backward displacement per step from local quadratic polynomial fits.
    motion = []
    for lag in (1, 2, 3):
        flow = cv2.calcOpticalFlowFarneback(last, history[-1-lag], None,
                                            0.5, 4, 29, 4, 7, 1.5, 0)
        motion.append(flow / lag)
    velocity = cv2.GaussianBlur(np.mean(motion, axis=0), (0, 0), 6)
    y, x = np.indices(last.shape, dtype=np.float32)
    pos = np.stack([x, y], axis=-1)
    # Integrate trajectories through a stationary velocity field. Always
    # sample the original observation to avoid repeated interpolation.
    result = []
    for _ in range(12):
        pos += cv2.remap(velocity, pos, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        result.append(cv2.remap(last, pos, None, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE))
    return np.stack(result)


if __name__ == '__main__':
    test = Path(os.getenv('TEST_DIR', '/data/test'))
    out = Path(os.getenv('OUTPUT_DIR', '/output'))
    out.mkdir(exist_ok=True, parents=True)
    for item in sorted((test / 'input').glob('*.npy')):
        np.save(out / item.name, forecast(np.load(item, allow_pickle=False)))
