"""Fit all models from the labelled mixtures, then separate every test mixture independently."""
import sys, os, glob, time, shutil
import stages
from stages import *
TEST=os.environ.get('TEST_DIR','/data/test'); OUT=os.environ.get('OUT_DIR','/output'); SC=float(os.environ.get('SEP_SCALE','1'))
START=float(os.environ.get('SEP_T0',time.time())); BUDGET=float(os.environ.get('SEP_BUDGET','3150'))   # seconds after which no further averaging pass is started
SHIFTS=(0,64,32,96)   # frame-grid offsets (samples) whose estimates are averaged for each mixture
def shifted(x,s):
    """first source estimate computed on a frame grid delayed by s samples (the other source is x minus it)"""
    return separate(np.concatenate([np.zeros(s,np.float32),x]) if s else x)[0][s:s+len(x)]
def merge(x,old,new,k):
    """running average of k earlier estimates with a new one after resolving the source permutation"""
    h=0.5*x; return (k*old+(new if np.dot(old-h,new-h)>=0 else x-new))/(k+1)
def _inf(a):
    f,k=a
    if k and time.time()-START>BUDGET: return 0
    x=sf.read(f,dtype='float32')[0]; x=x[:,0] if x.ndim>1 else x; o=os.path.join(OUT,os.path.splitext(os.path.basename(f))[0]+'.f32')
    try:
        e=shifted(x,SHIFTS[k])
        if k: e=merge(x,np.fromfile(o,'<f4').reshape(2,-1)[0],e,k)
        if not (np.isfinite(e).all() and np.abs(e).max()>0 and np.abs(x-e).max()>0): raise ValueError('degenerate output')
    except Exception as err:
        print('fallback',repr(err)[:200],flush=True)
        if k: return 0
        e=x*0.5
    np.stack([e,x-e]).astype('<f4').tofile(o); return 1
def heldout(): fs=ids('dev'); return [fs[i] for i in np.random.RandomState(0).permutation(len(fs))[:240]]   # never used for fitting
def fit():
    ft=ids('train'); pr=np.random.RandomState(5).permutation(len(ft)); n=lambda k:max(24,int(k*SC)); T=lambda a,b:[ft[i] for i in pr[a:b]][:n(b-a)]
    fd=ids('dev'); pd_=np.random.RandomState(0).permutation(len(fd))[240:]; D=lambda a,b:[fd[i] for i in pd_[a:b]][:n(b-a)]
    fit_clean(make_jobs('train',T(0,1000),24000,96000,1)); log('clean stats'); init_templates(cp('templ.npz')); fit_bias(make_jobs('train',T(1000,1120),40000,40000,2))
    fit_cand(make_jobs('dev',D(0,400),24000,48000,3)); fit_mask(make_jobs('train',T(0,300),24000,80000,4)+make_jobs('dev',D(400,800),24000,64000,4),nfr=110)
    fit_group3(make_jobs('train',T(300,2048),26000,60000,5),make_jobs('dev',D(800,2100),24000,70000,6)+make_jobs('dev',D(0,800),24000,70000,8)); G.clear(); load_models(); G.pop('CX',None); G.pop('CX2',None); G.pop('CX3',None)
    if not stages.FE: stages.FE=cp('fe'); os.makedirs(stages.FE,exist_ok=True)   # the same crops are visited by every context level
    fit_ctx(make_jobs('dev',D(2100,2760),24000,70000,7)); stages.FE=''; shutil.rmtree(cp('fe'),ignore_errors=True)
if __name__=='__main__':
    if '--infer-only' not in sys.argv: fit()
    G.clear(); load_models(); fs=sorted(glob.glob(TEST+'/input/*.wav')); os.makedirs(OUT,exist_ok=True)
    for k in range(len(SHIFTS)):
        # only start a pass that can be expected to finish; every mixture keeps the estimate of its completed passes
        if k and time.time()-START>BUDGET: break
        with Pool(4) as p: n=sum(p.imap_unordered(_inf,[(f,k) for f in fs],chunksize=4))
        log('pass',k,'done',n,'elapsed %.0f'%(time.time()-START))
