import os, sys, glob, time
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_core import build_hist, select_choices, predict_window, flow_params_window, FILTER_NAMES

OUT_DIR='/output'
def _worker_predict(args):
    path, choices = args
    cv2.setNumThreads(1)
    x=np.load(path)
    pars=flow_params_window(x)
    pred=predict_window(x,pars,choices)
    basename=os.path.basename(path)
    np.save(os.path.join(OUT_DIR,basename),pred.astype(np.uint8))
    return basename

def main():
    test_dir=os.environ.get('TEST_DIR','/data/test')
    os.makedirs(OUT_DIR,exist_ok=True)
    # gather training files
    fit_files=sorted(glob.glob('/data/train/input/*.npy'))
    fit_weights=[1.0]*len(fit_files)
    use_dev=os.environ.get('USE_DEV','1')=='1'
    dev_files=sorted(glob.glob('/data/dev/input/*.npy'))
    if use_dev:
        dev_ok=[f for f in dev_files if os.path.exists(f.replace('/input/','/target/'))]
        wdev=float(os.environ.get('DEV_WEIGHT','1.0'))
        fit_files.extend(dev_ok)
        fit_weights.extend([wdev]*len(dev_ok))
    nproc=min(4, os.cpu_count() or 1)
    if nproc<1: nproc=1
    t0=time.time()
    H=build_hist(fit_files,fit_weights,nproc=nproc)
    choices=select_choices(H,rounds=4)
    print('fit done',round(time.time()-t0,1),'sec on',len(fit_files),'windows',flush=True)
    # predict test
    test_files=sorted(glob.glob(os.path.join(test_dir,'input','*.npy')))
    # remove any pre-existing outputs to avoid stale files? only target names should be written by us
    tasks=[(f,choices) for f in test_files]
    cv2.setNumThreads(1)
    if nproc>1 and len(tasks)>1:
        from multiprocessing import Pool
        try:
            with Pool(min(nproc,len(tasks))) as pool:
                for _ in pool.imap_unordered(_worker_predict,tasks):
                    pass
        except Exception:
            for t in tasks:
                _worker_predict(t)
    else:
        for t in tasks:
            _worker_predict(t)
    print('pred done',len(test_files),round(time.time()-t0,1),'sec',flush=True)

if __name__=='__main__':
    main()
