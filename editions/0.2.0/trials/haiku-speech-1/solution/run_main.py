import os, sys, time, glob, traceback, warnings
warnings.filterwarnings('ignore')
import numpy as np
T_START = time.time()
def log(*a):
    print('[%.0fs]' % (time.time()-T_START), *a, file=sys.stderr, flush=True)
from common import read_wav, list_split
TEST_DIR = os.environ.get('TEST_DIR', '/data/test')
OUT = '/output'
os.makedirs(OUT, exist_ok=True)
FIT_LIMIT = float(os.environ.get('FIT_LIMIT', '1500'))      # seconds allowed for fitting
TOTAL_LIMIT = float(os.environ.get('TOTAL_LIMIT', '3300'))  # stop separating after this
def write_fallback(path, mix):
    np.stack([mix, mix]).astype('<f4').tofile(path)
MODEL = None
def work(f):
    uid = os.path.basename(f)[:-4]
    path = os.path.join(OUT, uid + '.f32')
    try:
        if time.time() - T_START > TOTAL_LIMIT:
            write_fallback(path, read_wav(f)); return uid
        from sep_final import separate_with
        mix = read_wav(f)
        e1, e2 = separate_with(mix, MODEL)
        e1 = np.nan_to_num(np.asarray(e1, float))[:len(mix)]; e2 = np.nan_to_num(np.asarray(e2, float))[:len(mix)]
        if len(e1) != len(mix) or len(e2) != len(mix): raise ValueError('length')
        np.stack([e1, e2]).astype('<f4').tofile(path)
    except Exception as ex:
        log('fallback', uid, repr(ex)[:200])
        try: write_fallback(path, read_wav(f))
        except Exception: pass
    return uid
if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(TEST_DIR, 'input', '*.wav')))
    log('test files', len(files))
    fit_ok = False
    try:
        from fit_final import fit_all
        import acfsys
        uids = sorted([os.path.basename(p)[:-4] for p in glob.glob('/data/train/input/*.wav')])
        rng = np.random.default_rng(0); rng.shuffle(uids)
        sal, mask = fit_all(uids, n_sal=int(os.environ.get('N_SAL','120')), n_mask=int(os.environ.get('N_MASK','240')), log=log)
        acfsys.SAL = sal
        MODEL = mask
        fit_ok = True
        log('fit done')
    except Exception as ex:
        log('FIT FAILED', repr(ex)[:300]); traceback.print_exc()
    if not fit_ok:
        for f in files:
            uid = os.path.basename(f)[:-4]
            write_fallback(os.path.join(OUT, uid + '.f32'), read_wav(f))
        log('wrote fallback outputs'); sys.exit(0)
    from multiprocessing import get_context
    ctx = get_context('fork')
    with ctx.Pool(4) as pool:
        for i, uid in enumerate(pool.imap_unordered(work, files, chunksize=4)):
            if i % 500 == 0: log('done', i)
    log('all done', len(os.listdir(OUT)))
