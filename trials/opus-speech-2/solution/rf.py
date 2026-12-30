from core import *
ND=np.dtype([('l','<i4'),('f','<i2'),('thr','u1'),('pad','u1'),('v','<f4')])
def make_edges(X,ns=200000,seed=0):
    r=np.random.RandomState(seed); s=X[r.randint(0,len(X),min(ns,len(X)*2))] if len(X)>ns else X
    q=np.quantile(s,np.linspace(0,1,257)[1:-1],axis=0).astype(np.float32); return np.ascontiguousarray(q.T)
def quant(X,edges):
    X=np.ascontiguousarray(X,dtype=np.float32); o=np.empty(X.shape,np.uint8)
    lib.quantise(P(X),ctypes.c_int64(len(X)),X.shape[1],P(edges),P(o)); return o
class RF:
    def fit(s,X,y,w=None,ntree=48,mtry=None,frac=0.5,minw=0.,minn=20,maxdepth=16,maxnodes=60000,seed=1,nthr=4,edges=None):
        d=X.shape[1]; s.d=d; s.edges=make_edges(X) if edges is None else edges
        Xb=np.ascontiguousarray(quant(X,s.edges).T); y=np.ascontiguousarray(y,dtype=np.float32); w=np.ones(len(y),np.float32) if w is None else np.ascontiguousarray(w,dtype=np.float32)
        mtry=mtry or max(1,d//3); nodes=np.zeros((ntree,maxnodes),ND); nn=np.zeros(ntree,np.int32); D=ctypes.c_double
        lib.rf_train(P(Xb),ctypes.c_int64(len(y)),d,P(y),P(w),ntree,mtry,D(frac),D(minw),minn,maxdepth,maxnodes,ctypes.c_uint64(seed),nthr,P(nodes),P(nn))
        s.off=np.concatenate([[0],np.cumsum(nn[:-1])]).astype(np.int64); s.nodes=np.concatenate([nodes[i,:nn[i]] for i in range(ntree)]); s.nt=ntree; s.nn=nn; return s
    def predict(s,X):
        q=quant(X,s.edges); o=np.empty(len(q),np.float32)
        if not hasattr(s,'n8'): s.n8=np.empty(len(s.nodes)*8,np.uint8); lib.rf_pack(P(s.nodes),ctypes.c_int64(len(s.nodes)),P(s.n8))
        lib.rf_eval8(P(s.n8),P(s.off),s.nt,P(q),ctypes.c_int64(len(q)),s.d,P(o)); return o
    def __getstate__(s): return {k:v for k,v in s.__dict__.items() if k!='n8'}
    def imp(s,names=None):
        c=np.bincount(s.nodes['f'][s.nodes['f']>=0],minlength=s.d); return c
