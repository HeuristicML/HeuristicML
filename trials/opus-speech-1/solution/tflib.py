import os, ctypes, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(name='tf.cpp'):
    """compile the C++ kernels into the first directory that is writable and allows executable mappings"""
    src = os.path.join(HERE,name); err = None
    for d in (HERE, '/output', '/work', os.getcwd(), '/dev/shm', os.environ.get('TMPDIR','/tmp'), '/var/tmp', os.path.expanduser('~')):
        so = os.path.join(d, '.k%d_%s.so' % (os.getpid(), name.split('.')[0]))
        try:
            for flags in (['-march=native'], []):
                r = subprocess.run(['g++','-O3',*flags,'-ffast-math','-fopenmp','-shared','-fPIC','-o',so,src], capture_output=True, text=True)
                if r.returncode == 0: break
            if r.returncode: err = r.stderr[-500:]; continue
            return ctypes.CDLL(so)
        except OSError as e: err = e
        finally:
            if os.path.exists(so): os.remove(so)
    raise RuntimeError('cannot build kernels: %s' % err)
L = load()
def P(a): return None if a is None else a.ctypes.data_as(ctypes.c_void_p)
i64 = ctypes.c_int64; flt = ctypes.c_float
NB = 256; NP = L.n_cand()
NODE = np.dtype([('left','<i4'),('feat','u1'),('thr','u1'),('pad','<u2'),('val','<f4')])
def salience(y):
    S = np.zeros((len(y),NP),np.float32); L.salience(P(y),len(y),P(S)); return S
def pitch_path(S, mean, sd=30., lam=0.5, smooth=0.8):
    p = np.zeros(len(S),np.int32); L.pitch_path(P(S),len(S),flt(mean),flt(sd),flt(lam),flt(smooth),P(p)); return p
def features(y, prof, prev=None, prev2=None, act=None):
    """one row per active time-frequency unit"""
    nf = L.n_feat(0 if prev is None else 1); act = np.ascontiguousarray(act,np.uint8); F = np.zeros((int(act.sum()),nf),np.float32)
    L.tf_features(P(y),len(y),P(prof),P(prev),P(prev2),P(act),P(F)); return F
def edges(F):
    q = np.quantile(F, np.arange(1,64)/64., axis=0).T.astype(np.float32); return np.ascontiguousarray(q)
def quantise(F, e):
    buf = np.zeros(F.size+8,np.uint8); X = buf[:F.size].reshape(F.shape); L.quantise(P(F),i64(len(F)),F.shape[1],P(e),P(X)); return X
class Forest:
    def fit(self, X, y, w, nt=40, mtry=22, maxdepth=18, minleaf=30, frac=0.5, seed=0, nth=4):
        cap = int(2*len(X)*frac/minleaf)+1000; out = np.zeros((nt,cap),NODE); sz = np.zeros(nt,np.int64)
        L.train_forest(P(X),P(y),P(w),i64(len(X)),X.shape[1],nt,mtry,maxdepth,minleaf,flt(frac),seed,P(out),i64(cap),P(sz),nth)
        self.start = np.concatenate([[0],np.cumsum(sz)[:-1]]).astype(np.int64); self.nodes = np.concatenate([out[k,:sz[k]] for k in range(nt)]); self.nt = nt; return self
    def predict(self, X):
        o = np.zeros(len(X),np.float32); L.predict_forest(P(X),i64(len(X)),X.shape[1],P(self.nodes),P(self.start),self.nt,P(o)); return o

def fill(m, act, y):
    m = np.ascontiguousarray(m,np.float32); L.fill_inactive(P(m),P(np.ascontiguousarray(act,np.uint8)),P(y),len(m)); return m
