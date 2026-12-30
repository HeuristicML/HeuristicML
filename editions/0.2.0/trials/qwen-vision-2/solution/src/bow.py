import numpy as np
from sklearn.cluster import KMeans
def rootsift(d):
    d=d.astype(np.float32); d=d/(d.sum(1,keepdims=True)+1e-8); return np.sqrt(d)
def build_vocab(descs,K=1024,sample=150000,seed=0):
    rng=np.random.RandomState(seed)
    pool=np.concatenate([d for d in descs if len(d)])
    if len(pool)>sample: pool=pool[rng.choice(len(pool),sample,replace=False)]
    pool=rootsift(pool)
    km=KMeans(n_clusters=K,n_init=1,max_iter=40,random_state=seed).fit(pool)
    return km.cluster_centers_.astype(np.float32)
def bow_batch(descs,xys,centers,idf):
    K=len(centers); c2=(centers*centers).sum(1); n=len(descs)
    out=np.zeros((n,5*K),np.float32)
    for i,(d,xy) in enumerate(zip(descs,xys)):
        if len(d)==0: continue
        dr=rootsift(d); dist=c2[None,:]-2.0*dr@centers.T; lab=dist.argmin(1)
        cx=np.clip((xy[:,0]*2).astype(int),0,1); cy=np.clip((xy[:,1]*2).astype(int),0,1); cell=cy*2+cx
        h=np.zeros((5,K),np.float32); np.add.at(h[0],lab,1.0)
        for c in range(4):
            m=cell==c
            if m.any(): np.add.at(h[c+1],lab[m],1.0)
        out[i]=h.ravel()
    out=out*idf[None,:]
    for b in range(5):
        sl=out[:,b*K:(b+1)*K]; s=sl.sum(1,keepdims=True)+1e-8; sl/=s; np.sqrt(sl,out=sl)
    return out
def bow_idf(descs,xys,centers):
    tmp=bow_batch(descs,xys,centers,np.ones(5*len(centers),np.float32))
    df=(tmp>0).sum(0)
    return (np.log((1+len(descs))/(1+df))+1.0).astype(np.float32)
