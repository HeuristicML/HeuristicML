"""Bridge to native block matching and feature measurements."""
import ctypes as ct
import numpy as np
import windows
from trees import point

pipe = ct.CDLL('./pipeline.so')
pipe.reconstruct.restype = None
buf = ct.create_string_buffer(100000)
F = pipe.columns(buf)
assert F == 611
S = 384 * 384


def sample(rec, seed, ratio, fs):
    x, y = windows.pair(rec)
    assert fs.flags.c_contiguous and fs.dtype == np.int32 and fs.max() < F
    # These buffers have a worst-case capacity but are only touched
    # according to the actual subsample size.
    rows = np.empty((S*12, len(fs)), np.uint8)
    indices = np.empty(S*12, np.int32)
    n = pipe.make_rows(point(x), point(fs), len(fs), None, int(seed),
                       ct.c_float(ratio), point(rows), point(indices))
    return rows[:n].copy(), y.ravel()[indices[:n]]


def test_grid(x, sizes, fs):
    raw = np.empty((np.sum(sizes**2), len(fs)), np.uint8)
    n = pipe.make_rows(point(x), point(fs), len(fs), point(sizes),
                       0, ct.c_float(0), point(raw), None)
    assert n == len(raw)
    return raw


def render(p, sizes, cut):
    assert p.dtype == cut.dtype == np.float32 and p.flags.c_contiguous and cut.flags.c_contiguous
    out = np.empty((12, 384, 384), np.uint8)
    pipe.reconstruct(point(p), point(sizes), point(cut), point(out))
    return out
