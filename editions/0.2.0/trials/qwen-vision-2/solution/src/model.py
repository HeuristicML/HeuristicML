import numpy as np
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from scipy.linalg import eigh
def prep(tr,dv,keys,pd=512,seed=0):
    Xtr=np.concatenate([normalize(tr[k]) for k in keys],1); Xdv=np.concatenate([normalize(dv[k]) for k in keys],1)
    sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xdv=sc.transform(Xdv)
    pca=PCA(n_components=min(pd,Xtr.shape[1]),svd_solver='randomized',random_state=seed)
    Xtr=pca.fit_transform(Xtr); Xdv=pca.transform(Xdv)
    return normalize(Xtr),normalize(Xdv)
def cca(Xtr,Xdv,Ytf,Tgt,nc=64,reg=0.001,p=1.0):
    X=Xtr-Xtr.mean(0); Y=Ytf-Ytf.mean(0); n=len(X)
    Cxx=X.T@X/n+reg*np.eye(X.shape[1]); Cyy=Y.T@Y/n+reg*np.eye(Y.shape[1]); Cxy=X.T@Y/n
    ex,Ux=eigh(Cxx); ex=np.maximum(ex,1e-8); Wx=Ux/np.sqrt(ex)[None,:]
    ey,Uy=eigh(Cyy); ey=np.maximum(ey,1e-8); Wy=Uy/np.sqrt(ey)[None,:]
    M=Wx.T@Cxy@Wy; u,s,vt=np.linalg.svd(M,full_matrices=False)
    Px=Wx@u[:,:nc]; Py=Wy@vt[:nc,:].T
    A=np.asarray((Xdv-Xtr.mean(0))@Px); B=np.asarray((Tgt-Ytf.mean(0))@Py)
    w=s[:nc]**p; A*=w[None,:]; B*=w[None,:]
    return normalize(A)@normalize(B).T
def znorm(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-8)
def sinkhorn(S,tau=0.45,iters=15):
    P=np.exp((S-S.max())/tau)
    for _ in range(iters):
        P*=5.0/(P.sum(1,keepdims=True)+1e-12); P*=1.0/(P.sum(0,keepdims=True)+1e-12)
    return np.log(P+1e-12)
VIEWS=[['cf','cb','tf','fv','bow'],['cf','cb'],['tf','fv','bow'],['cf','cb','tf'],['fv','bow']]
def ensemble_scores(tr,dv,Ytf,Tgt,tau=0.45):
    Ss=[]
    for keys in VIEWS:
        Xtr,Xdv=prep(tr,dv,keys)
        Ss.append(cca(Xtr,Xdv,Ytf,Tgt,64,0.001,1.0))
    E=np.mean([znorm(s) for s in Ss],0)
    return sinkhorn(E,tau)
