import os, sys, json, time, mmap, glob
import numpy as np
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cv2
import features as F
from text import tokens, recalls, fmt
from model import learn_and_rank
T0 = time.time()
def log(*a): print('[%6.0fs]' % (time.time() - T0), *a, flush=True)
DATA = os.environ.get('DATA_DIR', '/data'); TEST = os.environ.get('TEST_DIR', '/data/test'); OUT = os.environ.get('OUT_DIR', '/output')
NAMES = ['fine', 'part', 'lcs', 'sift', 'csift']; K = 256  # most informative channels first

def shared(shape):
    return np.frombuffer(mmap.mmap(-1, int(np.prod(shape)) * 2), np.float16).reshape(shape)

def image_kernel(paths, n_code, names, group=3):
    ctx = mp.get_context('fork'); G = 0; F.lib()
    for a in range(0, len(names), group):
        if a and time.time() - T0 > 1800: log('slow machine, remaining channels skipped'); break
        ns = names[a:a + group]
        with ctx.Pool(4, initializer=F._enc_init, initargs=(None, ns, None)) as pool: M = F.fit_codebooks(paths[:n_code], ns, K, pool, log=log)
        bufs = {k: shared((len(paths), 2 * K * (F.CHANNELS[k]['dim'] + 3))) for k in ns}
        with ctx.Pool(4, initializer=F._enc_init, initargs=(M, ns, bufs)) as pool:
            for n, _ in enumerate(pool.imap_unordered(F._enc_job, list(enumerate(paths)), chunksize=8)):
                if n % 2000 == 1999: log(ns, 'encoded', n + 1)
        for k in ns: G = G + F.fv_kernel(bufs.pop(k), K); log('kernel', k)
    return G / G[0, 0]

def main():
    cv2.setNumThreads(1)
    lab = ['train', 'dev']
    if os.path.realpath(TEST) == os.path.realpath(DATA + '/dev/input'): lab = ['train']; log('rehearsal on dev: dev labels are not used for fitting')
    lab = [s for s in lab if os.path.exists('%s/%s/owners.json' % (DATA, s))]
    paths, caps, own = [], [], []
    for s in lab:
        o = json.load(open('%s/%s/owners.json' % (DATA, s))); c = json.load(open('%s/%s/input/captions.json' % (DATA, s))); n = len(o) // 5
        own += [x + len(paths) for x in o]; caps += c; paths += ['%s/%s/input/images/%04d.png' % (DATA, s, i) for i in range(n)]
    n_lab = len(paths); own = np.array(own); tc = json.load(open(TEST + '/captions.json')); n_test = len(tc) // 5
    paths += ['%s/images/%04d.png' % (TEST, i) for i in range(n_test)]; log('labelled', n_lab, 'test', n_test, len(tc))
    cache = os.environ.get('KERNEL_CACHE')  # development shortcut only
    if cache and os.path.exists(cache): G = np.load(cache)
    else:
        G = image_kernel(paths, 6000, NAMES)
        if cache: np.save(cache, G)
    os.makedirs(OUT, exist_ok=True)
    R, P, Q = learn_and_rank(G, own, [tokens(c) for c in caps], [tokens(c) for c in tc], log)
    os.makedirs(OUT, exist_ok=True); np.save(OUT + '/scores.npy', R.astype(np.float64)); log('saved', R.shape, np.isfinite(R).all())
if __name__ == '__main__': main()
