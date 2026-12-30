"""Fit region and scene classifiers with closed-form regularized least squares."""
from common import *
import scipy.linalg as la
import fv
from threadpoolctl import threadpool_limits
import gc
NF=4
# folds exclude all data from a held-out image

def images(tr):
    Y=np.zeros((len(tr),20),'f')
    for i,m in enumerate(tr):
        for b in m.gt:
            c=int(b[4]);Y[i,c]=max(Y[i,c],1-.20*b[5])
    return Y

def examples(tr,pp,desired=4.72):
    # keep boxes on real objects and diverse, confusing windows on the same images
    rng=np.random.default_rng(319)
    boxes=[];y=[];reg=[];folds=[]
    for i,(m,p) in enumerate(zip(tr,pp)):
        b=m.gt
        keep=(b[:,5]==0)|((area(b)>840)&(rng.random(len(b))<.54))
        keep&=area(b)>=90
        q=iou(p,b);mx=q.max(1)
        cand=np.where(mx<=.51)[0]
        prob=(1/(3+cand.astype('d'))**.64)*(.72+1.48*mx[cand])
        # adapt # background per image very slightly
        n=2+int(rng.random()<desired-4.69)
        sel=rng.choice(cand,min(len(cand),n),p=prob/prob.sum(),replace=False) if len(cand) else []
        a=b[keep,:4]; c=p[sel,:4]
        z=np.vstack([a,c]);boxes.append(z);folds.extend([i%NF]*len(z))
        v=iou(z,b)
        lab=np.zeros((len(z),20),'f')
        for j,g in enumerate(b):
            cls=int(g[4]);lab[:,cls]=np.maximum(lab[:,cls],np.clip((v[:,j]-.40)/.44,0,1)*(1-g[5]*.15))
        y.append(lab)
        reg.extend(np.r_[1.+b[keep,5]*.8,np.full(len(c),1.42)])
    return boxes,np.vstack(y),np.array(reg,'f'),np.array(folds)

def solve(k,y,d,folds,nf=NF,full=False):
    # closed form kernel ridge regression with a free bias
    n=len(y); r=nf+1 if full else nf
    A=np.zeros((r,n,y.shape[1]),'f');B=np.empty((r,y.shape[1]),'f')
    k.flat[::n+1]+=d
    for j in range(r):
        idx=np.where(folds!=j)[0]
        # form the sub-Gram matrix and Cholesky factor
        M=np.ascontiguousarray(k[np.ix_(idx,idx)],dtype='f').T
        L=la.cho_factor(M,lower=True,overwrite_a=True,check_finite=False)
        a=la.cho_solve(L,np.column_stack([y[idx],np.ones(len(idx),'f')]),check_finite=False)
        del L,M
        bias=a[:,:-1].sum(0,dtype='d')/a[:,-1].sum(dtype='d')
        A[j,idx]=a[:,:-1]-a[:,[-1]]*bias; B[j]=bias
        if n>10000:say('  solved',j+1,'of',r)
    k.flat[::n+1]-=d
    return A,B

def ridge(X,y,fold,lam,dim,wts):
    n,d=X.shape
    say('KRR',n,d)
    edges=np.r_[0,np.cumsum(dim)];norm=np.repeat(np.sqrt(np.array(wts,'f')),dim)
    assert norm.shape==(d,)
    with threadpool_limits(limits=4,user_api='blas'):
        X*=norm
        K=X@X.T
        say('Gram',K.shape,'diag',K.diagonal().mean())
        # fits on 3/4 of the images for OOF scores, full fit for final predictions
        a,b=solve(K,y,lam,fold,full=True)
        del K
        w=(a.transpose(0,2,1).reshape(-1,n)@X).reshape(len(a),y.shape[1],d).transpose(0,2,1)
        u=X.mean(axis=0,dtype='f')
        model=[]
        for v,bias in zip(w,b):
            ws=[];bs=[]
            for l,r in zip(edges[:-1],edges[1:]):
                ws.append(np.ascontiguousarray(v[l:r]*norm[l]))
                bs.append(u[l:r]@v[l:r])
            model.append((ws,np.stack(bs),bias+np.sum(bs,axis=0)))
    return model

def predict(model,features):
    ws,mu,bias=model
    scores=[];i=0
    for fe in features:
        l=0
        while l<fe.shape[1]:
            w=ws[i];r=l+len(w)
            scores.append((fe[:,l:r]@w)-mu[i])
            l=r;i+=1
    return np.stack(scores,1)

# Pyramid and histogram spacing in pixels
SCALES=(3.7,5.0,6.8,9.,12.,16.,22.,30.)
STEP=8.

def build(tr,boxes,models):
    N=sum(map(len,boxes));D=sum(q.d*q.k for q in models)
    ranges=np.r_[0,np.cumsum(list(map(len,boxes)))]
    X=np.empty((N,6*D),'f');G=np.empty((len(tr),8*D),'f')
    def trainvec(i):
        vals=fv.get(models,tr[i],boxes[i],True,SCALES,STEP)
        u=v=0
        for out,g in vals:
            j=len(g)//3
            X[ranges[i]:ranges[i+1],u:u+6*j]=out[:-1];u+=6*j
            G[i,v:v+j]=out[-1,:j];G[i,v+j:v+5*j]=out[-1,2*j:];G[i,v+5*j:v+8*j]=g;v+=8*j
    pmap(trainvec,range(len(tr)),400)
    say('training features done')
    return X,G

def geometry_targets(tr,y,boxes=None):
    """Residual log aspect and log relative area, within each category."""
    data=np.zeros((len(y),2,20),'f');r=0
    for i,m in enumerate(tr):
        b=m.gt
        gw=b[:,2]-b[:,0];gh=b[:,3]-b[:,1]
        asp=np.log(gw/gh);size=.5*np.log(gw*gh/(m.w*m.h))
        sim=iou(boxes[i],b) if boxes is not None else (gw*gh)[None,:]
        for c in np.unique(b[:,4].astype('i')):
            j=(sim*(b[None,:,4]==c)).argmax(1)
            data[r:r+len(j),0,c]=asp[j];data[r:r+len(j),1,c]=size[j]
        r+=len(sim)
    cnt=y.sum(0)
    extra=[]
    for i in range(2):
        t=data[:,i]
        d=t-(t*y).sum(0)/cnt
        sd=np.sqrt((d*d*y).sum(0)/cnt)
        extra.append(y*np.clip(d/sd.clip(.20),-1.7,1.7))
    return np.hstack([y]+extra)

def collapse(scores):
    # only retain the sum for auxiliary responses
    shape=scores.shape
    aux=scores[...,20:].sum(-2).reshape(shape[:-2]+(2,20))
    return np.concatenate([scores[...,:20],aux],axis=-2)

def det(tr,ts,pp,models):
    say('FV train')
    boxes,y,reg,fold=examples(tr,pp)
    say('examples',y.shape, 'per class',y.sum(0).round())
    dims=np.array([m.k*m.d for m in models])
    X,G=build(tr,boxes,models)
    def dimsfor(d):return (dims[:,None]*np.array(d)).ravel()
    def weights(w):return (np.array([.76,.24])[:,None]*np.array(w)).ravel()
    glob=ridge(G,geometry_targets(tr,images(tr)),np.arange(len(tr))%NF,.24,dimsfor([1,4,3]),weights([.35,.39,.26]))
    del G
    obj=ridge(X,geometry_targets(tr,y,boxes),fold,.35*reg,dimsfor([1,1,4]),weights([.388,.127,.485]))
    del X
    gc.collect()
    say('FV predict')
    ms=tr+ts
    def predictvec(i):
        f=i%NF if i<len(tr) else NF
        vals=fv.get(models,ms[i],pp[i],True,SCALES,STEP)
        local=predict(obj[f],[v[:-1] for v,g in vals])
        full=predict(glob[f],[np.r_[v[-1,:len(g)//3],v[-1,2*len(g)//3:],g][None,:] for v,g in vals])[0]
        return collapse(local),collapse(full)
    pred=pmap(predictvec,range(len(ms)),400)
    say('FV scores done')
    return pred

def fv_detector(tr,ts,pp):
    models=fv.train(tr)
    return det(tr,ts,pp,models)

