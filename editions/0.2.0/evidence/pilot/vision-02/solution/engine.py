from words import *
import time
start=time.time()
def log(*args):print('%.1fs'%(time.time()-start),*args,flush=True)

def splitmat(c,V):
    train=V[:c.count]
    Z=(c.g@train).toarray();m=Z.mean(0)
    b=V[c.count:].toarray()
    return Z-m,b-m, m, train


def noise_cca(c,B,S,t=3.6,noise=1.):
    # G measures second moments between image-level averages; M between
    # individual captions. M-G estimates the variability due to the observer.
    # Whiten with a shrinkage estimate including part of this latter variance.
    Z,b,m,tr=splitmat(c,B)
    Fh,P=S
    G=Z.T@Z
    M=(tr.T@tr).toarray()*.2-c.n*m[:,None]*m[None,:]
    H=Z.T@(P@Z)
    B=G+(M-G)*(.25*noise)
    B.ravel()[::len(B)+1]+=t
    U=Fh@Z
    W=linalg.solve_triangular(linalg.cholesky(B,overwrite_a=True),np.eye(len(B),dtype=F))
    # The canonical correlations squared are the eigenvalues of W.T @ H @ W.
    # Apply the corresponding spectral weighting without an explicit EVD.
    V=W@(W.T@H@W)
    i=U@V;j=b@V
    return i@j.T,np.einsum('ij,ij->i',i,i),np.einsum('ij,ij->i',j,j)


def visual(names):
    sets={}
    for tag in ['ds','co','mx','op','pt']:
        if tag not in names:continue
        sets[tag]=view(tag,(.42,.30,.28) if tag in ('mx','op','pt') else (.48,.25,.27))
    sets['cl']=mix({'cl_acc':.46,'cl_obj':.34,'cl_lay':.20})
    return sets


def design(c,columns):
    # (feature, minimum count, relative scale, idf exponent)
    feats=[]
    for name,mc,wt,idf in columns:
        q=c.matrix(name,mc)[0] if name!='st' or mc>1 else c.V
        feats.append(c.weighted(q,idf)*F(wt))
    return c.scale(sparse.hstack(feats,format='csr'))

def matched(sets,c):
    weights=dict(ds=.13,co=.13,mx=.22,op=.25,pt=.17,cl=.10)
    return combined(sets,c.n,tuple(weights[k] for k in sets),.64)


def tagger(c,sets,S,n_trees=60):
    bank={'main':S}
    for name,k,t in [('color','cl',1.3),('shape','ds',1.45),('color_shape','op',1.3)]:
        if k not in sets:continue
        bank[name]=kernel(center(sets[k],c.n),c.n,t)
    V,w=c.matrix(mc=8)
    raw,b=calibrate(c,bank,V,n_trees=n_trees,verbose=log)
    return wscore(raw,c,V,.075,.22,.46,.03),raw
