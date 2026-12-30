import os, sys, json, glob, time
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import feat, bow, fast, textfeat, model
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
t0=time.time()
def log(*a): print(*a,flush=True)
def color_layout(bgrs):
    n=len(bgrs); out=np.zeros((n,192),np.float32)
    for i,bgr in enumerate(bgrs):
        lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2Lab).astype(np.float32)
        hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV).astype(np.float32)
        v=[]
        for cy in range(4):
            for cx in range(4):
                l=lab[cy*48:(cy+1)*48,cx*48:(cx+1)*48].reshape(-1,3).astype(np.float32)
                h=hsv[cy*48:(cy+1)*48,cx*48:(cx+1)*48].reshape(-1,3).astype(np.float32)
                v.extend([l.mean(0),l.std(0),h.mean(0),h.std(0)])
        out[i]=np.concatenate(v)/255.
    return out
import cv2
def main():
    test_dir=os.environ.get('TEST_DIR','/data/test/input')
    use_dev=os.environ.get('USE_DEV','1')=='1'
    fit_splits=['train']
    if use_dev and os.path.exists('/data/dev/owners.json') and os.path.abspath(test_dir)!=os.path.abspath('/data/dev/input'):
        fit_splits.append('dev')
    log('fit splits',fit_splits,'test',test_dir)
    fit_paths=[]; fit_caps=[]; fit_own=[]; off=0
    for s in fit_splits:
        ps=sorted(glob.glob(f'/data/{s}/input/images/*.png'))
        caps=json.load(open(f'/data/{s}/input/captions.json')); own=np.array(json.load(open(f'/data/{s}/owners.json')))+off
        fit_paths+=ps; fit_caps+=caps; fit_own.append(own); off+=len(ps)
    fit_own=np.concatenate(fit_own); nfit=len(fit_paths)
    test_paths=sorted(glob.glob(os.path.join(test_dir,'images/*.png')))
    test_caps=json.load(open(os.path.join(test_dir,'captions.json')))
    ntest=len(test_paths); ncap=len(test_caps)
    log('nfit',nfit,'ntest',ntest,'ncap',ncap,'t',round(time.time()-t0,1))
    # extract
    cf_f,tf_f,desc_f,xy_f,bgr_f=feat.extract_split(fit_paths,4)
    cf_t,tf_t,desc_t,xy_t,bgr_t=feat.extract_split(test_paths,4)
    log('extracted',round(time.time()-t0,1))
    # flatten descriptors
    def flat(descs,xys):
        offs=np.zeros(len(descs)+1,np.int64); tot=sum(len(d) for d in descs)
        D=np.zeros((tot,128),np.uint8); XY=np.zeros((tot,2),np.float32)
        for i,(d,xy) in enumerate(zip(descs,xys)):
            offs[i+1]=offs[i]+len(d)
            if len(d): D[offs[i]:offs[i+1]]=d; XY[offs[i]:offs[i+1]]=xy
        return D,XY,offs
    Df,XYf,offf=flat(desc_f,xy_f); Dt,XYt,offt=flat(desc_t,xy_t)
    # vocab + gmm + color centers
    with threadpool_limits(limits=1):
        centers=bow.build_vocab(desc_f,1024,150000,0)
    idf=bow.bow_idf(desc_f,xy_f,centers)
    pool=np.concatenate([d for d in desc_f if len(d)]); rng=np.random.RandomState(0)
    if len(pool)>120000: pool=pool[rng.choice(len(pool),120000,replace=False)]
    pool=feat.rootsift(pool)
    with threadpool_limits(limits=1):
        gm=GaussianMixture(n_components=64,covariance_type='diag',max_iter=100,reg_covar=1e-3,tol=1e-3,random_state=0,n_init=1).fit(pool)
    mu=gm.means_.astype(np.float32); invsig=(1.0/np.sqrt(gm.covariances_)).astype(np.float32)
    logw=np.log(gm.weights_).astype(np.float32); sqrtw=np.sqrt(gm.weights_).astype(np.float32)
    # color centers
    pix=[]; per=max(1,200000//nfit); rng_c=np.random.RandomState(0)
    for bgr in bgr_f:
        lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2Lab).astype(np.float32)
        p=lab.reshape(-1,3); idx=rng_c.choice(len(p),min(per,len(p)),replace=False); pix.append(p[idx])
    pix=np.concatenate(pix)
    with threadpool_limits(limits=1):
        ccent=KMeans(n_clusters=512,n_init=1,max_iter=40,random_state=0).fit(pix).cluster_centers_.astype(np.float32)
    log('models built',round(time.time()-t0,1))
    # features
    def build(descs,xys,D,XY,offs,bgrs,cf,tf):
        b=bow.bow_batch(descs,xys,centers,idf)
        f=fast.fv_batch(D,offs,mu,invsig,logw,sqrtw,64,128)
        labs=np.stack([cv2.cvtColor(b,cv2.COLOR_BGR2Lab).astype(np.float32) for b in bgrs])
        ch=fast.color_hist_batch(labs,ccent)
        cl=color_layout(bgrs)
        cb=np.concatenate([cl,ch],1)
        return dict(cf=cf,tf=tf,bow=b,fv=f,cb=cb)
    tr=build(desc_f,xy_f,Df,XYf,offf,bgr_f,cf_f,tf_f)
    dv=build(desc_t,xy_t,Dt,XYt,offt,bgr_t,cf_t,tf_t)
    log('features built',round(time.time()-t0,1))
    # text
    vocab=textfeat.build_vocab(fit_caps,min_df=2)
    Mtr,idf_t=textfeat.tfidf_matrix(fit_caps,vocab)
    Mdv,_=textfeat.tfidf_matrix(test_caps,vocab,idf_t)
    Ytf=np.asarray(textfeat.image_text(Mtr,fit_own,nfit).todense())
    Tgt=np.asarray(Mdv.todense())
    log('text',len(vocab),round(time.time()-t0,1))
    S=model.ensemble_scores(tr,dv,Ytf,Tgt,tau=0.45)
    S=np.asarray(S,dtype=np.float32)
    assert S.shape==(ntest,ncap) and np.isfinite(S).all()
    os.makedirs('/output',exist_ok=True)
    np.save('/output/scores.npy',S)
    log('done',S.shape,round(time.time()-t0,1))
if __name__=='__main__': main()
