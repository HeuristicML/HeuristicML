import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

def recalls(S, owners, Ks=(1,5,10)):
    n,m=S.shape
    # image->text: row topK contains any of 5 owners
    res=[]
    order=np.argsort(-S,axis=1,kind='stable')
    ownset=owners
    for K in Ks:
        top=order[:,:K]
        hit=(owners[top]==np.arange(n)[:,None]).any(1)
        res.append(hit.mean()*100)
    # text->image: col topK
    orderc=np.argsort(-S,axis=0,kind='stable')
    for K in Ks:
        top=orderc[:K,:]
        hit=(top==owners[None,:]).any(0)
        res.append(hit.mean()*100)
    return res, np.mean(res)

def hellinger(X):
    X=np.maximum(X,0)
    return np.sqrt(X/(X.sum(1,keepdims=True)+1e-9))

def l2(X):
    return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
