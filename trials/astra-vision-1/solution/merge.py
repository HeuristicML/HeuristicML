import numpy as np

def diversify(A,P,lam=.75,ex=.7,upto=20,kind=0,k=100):
    # For each image: diversity relative to earlier selections
    n,m=A.shape
    I=np.arange(n)[:,None]
    top=np.argpartition(A,-k,axis=1)[:,-k:]
    V=A[I,top].copy()
    R=A.copy()
    for t in range(upto):
        j=V.argmax(1)[:,None]
        c=top[I,j]
        R[I,c]=V[I,j]
        V[I,j]=-1e12
        cost=P[c,top]**ex
        if kind==1:cost=-np.log(1.-.98*cost)
        V-=lam*cost
    sel=V>-1e10
    R[np.broadcast_to(I,top.shape)[sel],top[sel]]=V[sel]
    return R
