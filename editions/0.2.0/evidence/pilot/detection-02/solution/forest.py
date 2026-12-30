"""Python interface to the histogram regression forest; optional group-level bagging."""
from common import *
fit=libfun('trees','trainrf');pred=libfun('trees','predrf')
# OOB tree predictions when a group assignment is provided
def trainrf(x,y,nt=64,seed=32,leaf=24,depth=18,trials=20,bagsize=90000,fold=None,frac=.65):
    n,d=x.shape; x=np.ascontiguousarray(x,'f');y=np.ascontiguousarray(y,'f');indices=np.arange(n,dtype='i')
    assert y.shape==(n,) and np.isfinite(y).all() and np.isfinite(x).all()
    if fold is not None:nfold=fold.max()+1
    def tree(i):
        rng=np.random.default_rng(seed+i)
        if fold is not None:
            mask=rng.random(nfold)>=frac;sel=indices[~mask[fold]]
        else:mask=None;sel=indices
        ind=rng.choice(sel,size=min(bagsize,len(sel)),replace=False)
        nodes=np.empty((len(ind)//leaf*2+1,4),'f')
        t=fit(n,d,x,y,nodes,(seed+i)*373,len(ind),ind,leaf,depth,trials)
        return mask,nodes[:t].copy()
    return pmap(tree,range(nt))

def predictrf(trees,x,k=None):
    x=np.ascontiguousarray(x,'f');out=np.empty(len(x),'f');nodes=np.array([tr.ctypes.data for mask,tr in trees if k is None or mask[k]],dtype='uint64')
    assert len(nodes)>0
    pred(len(x),x.shape[1],x,out,len(nodes),nodes)
    return out
