"""Reads every *.wav in $TEST_DIR/input (default /data/test) and writes
/output/<id>.f32 with two float32 waveforms of the same length (source 1 then source 2)."""
import os, sys, glob
import numpy as np
import soundfile as sf
import multiprocessing as mp

OUT = '/output'


def process(path):
    import separator as sp
    x, sr = sf.read(path, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    y1, y2 = sp.separate(x)
    out = np.stack([y1, y2]).astype('<f4')
    out[~np.isfinite(out)] = 0.0
    out.tofile(os.path.join(OUT, os.path.basename(path)[:-4] + '.f32'))
    return len(x)


def main():
    td = os.environ.get('TEST_DIR', '/data/test')
    files = sorted(glob.glob(os.path.join(td, 'input', '*.wav')))
    os.makedirs(OUT, exist_ok=True)
    nw = min(4, len(os.sched_getaffinity(0))) if hasattr(os, 'sched_getaffinity') else 4
    with mp.Pool(max(1, nw)) as pool:
        for n in pool.imap_unordered(process, files, chunksize=8):
            pass
    print('wrote %d files to %s' % (len(files), OUT))


if __name__ == '__main__':
    main()
