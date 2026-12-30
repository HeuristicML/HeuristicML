"""Check persistence against Earthformer Table 6 via independent VIL histograms."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from prepare import select, read_event, windows


def summarize(hist):
    csi = {}
    for t in (16, 74, 133, 160, 181, 219):
        hits = hist[t:, t:].sum()
        union = hist.sum() - hist[:t, :t].sum()
        csi[t] = float(hits / (union + 0.0001))
    x, y = np.indices(hist.shape)
    pixels = int(hist.sum())
    mse = np.sum(hist * (x-y)**2) / (255**2 * pixels)
    return dict(metric='CSI-M', score=float(np.mean(list(csi.values()))),
                n=pixels // (12 * 384 * 384), csi=csi, mse=float(mse), pixels=pixels)


def evaluate(cache, pilot=False):
    rows = select(cache, 'pilot' if pilot else 'full-test')['test']
    rows.sort(key=lambda row: row['id'])  # Earthformer's pandas groupby order
    # Bin (last observed intensity, future intensity) pairs over all leads.
    hist = np.zeros((256, 256), dtype=np.int64)
    adjustment = np.zeros_like(hist)
    n = 0
    for i, row in enumerate(rows, 1):
        vil, _ = read_event(cache, row)
        starts = windows('test', row['id'], 0) if pilot else [0, 12, 24]
        for start in starts:
            last = vil[start + 12].astype(np.uint16)
            gold = vil[start + 13:start + 25]
            index = 256 * last + gold
            part = np.bincount(index.ravel(), minlength=65536).reshape(256, 256)
            hist += part
            # Sensitivity only. A loader with batch size 16 truncates 15 windows.
            # DistributedSampler(shuffle=False, num_replicas=2) pads 759 batches to 760.
            if not pilot and n < 16:
                adjustment += part
            if not pilot and n >= 12144:
                adjustment -= part
            n += 1
        if i % 250 == 0:
            print(f'{i}/{len(rows)} events', file=sys.stderr, flush=True)
    assert hist.sum() == n * 12 * 384 * 384
    result = summarize(hist)
    if not pilot:
        assert n == 12159
        result['batch16_sensitivity'] = summarize(hist + adjustment)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    print(json.dumps(evaluate(args.cache, args.pilot), indent=2))
