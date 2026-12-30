import argparse, os, time, numpy as np
from extract import extract
from model import fit_split
from detect import detect
from codebook import build_codebook
from common import list_images

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit_dirs', nargs='+', default=['/data/train','/data/dev'])
    ap.add_argument('--test_dir', default='/data/test')
    ap.add_argument('--out', default='/output')
    ap.add_argument('--tmp', default='/output/_work')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cache_fit', default=None)
    ap.add_argument('--cache_test', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--cb', default=None)
    ap.add_argument('--lam', type=float, default=300.0)
    ap.add_argument('--neg_w', type=float, default=0.15)
    ap.add_argument('--pos_thr', type=float, default=0.55)
    ap.add_argument('--nms', type=float, default=0.5)
    ap.add_argument('--rounds', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True); os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    fit_paths = list_images(args.fit_dirs)
    cb_path = args.cb or os.path.join(args.tmp, 'cb.npy')
    if args.cb and os.path.exists(args.cb):
        cb = np.load(args.cb)
    else:
        cb = build_codebook(fit_paths)
        np.save(cb_path, cb)
    print('codebook done', round(time.time()-t0,1), flush=True)
    fit_cache = args.cache_fit or os.path.join(args.tmp, 'fit')
    paths, mm, meta = extract(args.fit_dirs, fit_cache, cb, args.workers)
    print('fit extract done', round(time.time()-t0,1), flush=True)
    if args.model and os.path.exists(args.model):
        model = dict(np.load(args.model))
    else:
        model = fit_split(paths, mm, meta, lam=args.lam, neg_w=args.neg_w, pos_thr=args.pos_thr,
                          mine_rounds=args.rounds, copy_ram=False)
        np.savez(args.model or os.path.join(args.tmp,'model.npz'), **model)
    print('fit done', round(time.time()-t0,1), flush=True)
    test_cache = args.cache_test or os.path.join(args.tmp, 'test')
    tpaths, tmm, tmeta = extract([args.test_dir], test_cache, cb, args.workers, direct=True)
    print('test extract done', round(time.time()-t0,1), flush=True)
    detect(tpaths, tmm, tmeta, model, args.out, nms_thr=args.nms)
    print('all done', round(time.time()-t0,1), flush=True)

if __name__ == '__main__':
    main()
