"""Clean-speech codebook, codeword transitions and speaker-discriminative codeword embedding (k-means, counts, eigenproblems)."""
from orient import *
from concurrent.futures import ThreadPoolExecutor
def src_feats(a):
    root,fn=a; x=read_wav(f'{root}/input/{fn}'); g=1/np.sqrt(np.mean(x**2)+1e-12); return [q8(ydb(st.fwd(read_wav(f'{root}/{s}/{fn}')*g))) for s in ('s1','s2')]
def fit_codebook(items,spk,K=4096,seed=0,dim=150,seg=190,log=print):
    """items: (root, filename); spk: pair of speaker labels per item"""
    import scipy.sparse as sp
    t0=time.time()
    with Pool(4) as p: r=p.map(src_feats,items,chunksize=8)
    U=[a[k] for a in r for k in (0,1)]; us=[s[k] for s in spk for k in (0,1)]; names=sorted(set(us)); ui=np.array([names.index(s) for s in us],np.int32)
    off=np.concatenate([[0],np.cumsum([len(u) for u in U])]).astype(np.int64); X=np.concatenate(U); del U,r
    rng=np.random.default_rng(seed); s=X[np.sort(rng.choice(len(X),min(400000,len(X)),replace=False))]; s=s[s.sum(1,dtype=np.int64)>512]
    C,_=lib.kmeans(s,K,6,seed); C[0]=0; log('kmeans',len(s),round(time.time()-t0))
    idx,d=lib.topn(X,C,4); wt=np.exp(-(d-d[:,:1])/300.).astype(np.float32); wt/=wt.sum(1,keepdims=True)
    H,A=lib.soft_counts(idx,wt,off,ui,len(names),K)
    segs=[];ss=[]
    for u in range(len(ui)):
        n=max(1,int(round((off[u+1]-off[u])/seg))); e=np.linspace(off[u],off[u+1],n+1).astype(np.int64); segs+=list(e[:-1]); ss+=[ui[u]]*n
    segs=np.array(segs+[off[-1]],np.int64); ss=np.array(ss); ns=len(ss); Hs,_=lib.soft_counts(idx,wt,segs,np.arange(ns,dtype=np.int32),ns,K,trans=False)
    nn,nd=lib.topn(C,C,16); kw=np.exp(-nd/400.).astype(np.float32); kw/=kw.sum(1,keepdims=True)
    S=sp.csr_matrix((kw.ravel(),(np.repeat(np.arange(K),16),nn.ravel())),shape=(K,K)); Hs=np.asarray((S.T@Hs.T).T,np.float32)
    wg=Hs.sum(0)+1; wg/=wg.sum(); n=Hs.sum(1,keepdims=True)+1e-6; Z=((Hs/n-wg)/np.sqrt(wg)).astype(np.float32)
    Q=rng.standard_normal((K,dim+30)).astype(np.float32)
    for _ in range(5): Q,_r=np.linalg.qr(Z.T@(Z@Q))
    G=Z@Q; ev,V=np.linalg.eigh(G.T@G); V=(Q@V[:,::-1])[:,:dim]; Z=Z@V
    cn=np.bincount(ss,minlength=len(names)); ms=np.stack([Z[ss==k].mean(0) for k in range(len(names))]); R=Z-ms[ss]; Ws=R.T@R/(ns-len(names)); B=np.cov(ms.T)-Ws/cn.mean()
    e,Ev=np.linalg.eigh(B); B=(Ev*np.maximum(e,1e-3*e.max()))@Ev.T
    E=np.asarray(S@(V/np.sqrt(wg)[:,None]),np.float64)-np.sqrt(wg)@V; log('codebook ready',X.shape,round(time.time()-t0),flush=True)
    return make_cb(C,H,A,E,B.astype(np.float64),(Ws*n.mean()).astype(np.float64))
