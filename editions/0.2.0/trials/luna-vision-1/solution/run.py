import os, glob, json, time, re
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import scipy.linalg
import scipy.sparse as sp
import cv2
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
from skimage.feature import local_binary_pattern
from nltk.stem import SnowballStemmer

SEED=17
cv2.setNumThreads(1)
_STEMMER=SnowballStemmer('english')
_STOP=set(ENGLISH_STOP_WORDS)
_TOKEN_RE=re.compile(r"[a-z]+(?:'[a-z]+)?")


def say(msg):
    print(msg,flush=True)


def stem_tokenizer(doc):
    tokens=_TOKEN_RE.findall(doc.lower())
    return [_STEMMER.stem(t) for t in tokens if t not in _STOP]


def load_split(root,with_labels=True):
    inp=os.path.join(root,'input')
    with open(os.path.join(inp,'captions.json'),encoding='utf8') as f:
        captions=json.load(f)
    images=sorted(glob.glob(os.path.join(inp,'images','*.png')))
    if not images:
        raise RuntimeError('no images found')
    owners=None
    if with_labels:
        with open(os.path.join(root,'owners.json'),encoding='utf8') as f:
            owners=np.asarray(json.load(f),dtype=np.int32)
    return images,captions,owners


def unit(v):
    v=np.asarray(v,dtype=np.float32).reshape(-1)
    n=float(np.linalg.norm(v))
    if n>1e-12:
        v/=n
    return v


def normrows(a):
    a=np.asarray(a,dtype=np.float32)
    n=np.linalg.norm(a,axis=1,keepdims=True)
    return a/np.maximum(n,1e-8)


def grid_hist(channels,bins,ranges,levels=(1,2,4),level_weights=(1.0,0.75,0.5)):
    # Hellinger-normalized color/texture histograms at three spatial-pyramid levels.
    h,w=channels[0].shape
    out=[]
    for lev,lw in zip(levels,level_weights):
        nr=lev*lev
        for gy in range(lev):
            y0=(gy*h)//lev; y1=((gy+1)*h)//lev
            for gx in range(lev):
                x0=(gx*w)//lev; x1=((gx+1)*w)//lev
                pieces=[]
                for a,nb,rg in zip(channels,bins,ranges):
                    q=a[y0:y1,x0:x1].reshape(-1).astype(np.int32)
                    if rg==180:
                        ix=np.minimum(nb-1,(q*nb)//180)
                    else:
                        ix=np.minimum(nb-1,(q*nb)//256)
                    hh=np.bincount(ix,minlength=nb).astype(np.float32)
                    pieces.append(np.sqrt(hh/max(1.0,float(hh.sum()))))
                out.append(np.concatenate(pieces)*(lw/np.sqrt(nr)))
    return np.concatenate(out).astype(np.float32)


def one_image(path,hog128,hog64,sift):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError('failed image read')
    im=cv2.resize(bgr,(128,128),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    color=grid_hist([hsv[:,:,0],hsv[:,:,1],hsv[:,:,2],lab[:,:,0],lab[:,:,1],lab[:,:,2]],
                    [12,8,8,8,8,8],[180,256,256,256,256,256])
    lbp=local_binary_pattern(gray,8,1,method='uniform').astype(np.uint8)
    texture=grid_hist([lbp],[10],[256])
    h1=unit(hog128.compute(gray).reshape(-1))
    h2=unit(hog64.compute(cv2.resize(gray,(64,64),interpolation=cv2.INTER_AREA)).reshape(-1))
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    raw=cv2.resize(rgb,(24,24),interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)/255.0
    raw=unit(raw-0.5)
    kp,des=sift.detectAndCompute(gray,None)
    if des is None or len(kp)==0:
        des=np.empty((0,128),dtype=np.float32)
        pos=np.empty((0,2),dtype=np.float32)
    else:
        pos=np.asarray([[p.pt[0]/128.0,p.pt[1]/128.0] for p in kp],dtype=np.float32)
        des=np.asarray(des,dtype=np.float32)
    return h1,h2,color,texture,raw,des,pos


def visual_features(train_paths,query_paths):
    started=time.time()
    hog128=cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)
    hog64=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
    sift=cv2.SIFT_create(nfeatures=int(os.environ.get('SIFT_FEATURES','250')),contrastThreshold=0.018,edgeThreshold=12)
    paths=list(train_paths)+list(query_paths)
    blocks=[[] for _ in range(5)]
    descs=[]; positions=[]
    for i,path in enumerate(paths):
        h1,h2,color,texture,raw,des,pos=one_image(path,hog128,hog64,sift)
        blocks[0].append(h1); blocks[1].append(h2); blocks[2].append(color)
        blocks[3].append(texture); blocks[4].append(raw)
        descs.append(des); positions.append(pos)
        if (i+1)%2000==0:
            say('features %d/%d'%(i+1,len(paths)))
    ntrain=len(train_paths)
    rng=np.random.default_rng(SEED)
    sample_parts=[]
    for des in descs[:ntrain]:
        if len(des):
            take=min(24,len(des))
            ids=rng.choice(len(des),size=take,replace=False) if len(des)>take else np.arange(len(des))
            sample_parts.append(des[ids])
    if sample_parts:
        sample=np.concatenate(sample_parts).astype(np.float32,copy=False)
        if len(sample)>100000:
            sample=sample[rng.choice(len(sample),100000,replace=False)]
        nwords=min(192,max(32,len(sample)//50))
        quantizer=MiniBatchKMeans(n_clusters=nwords,random_state=SEED,batch_size=2048,
                                  n_init=3,max_iter=80,reassignment_ratio=0.01)
        quantizer.fit(sample)
        dfs=np.zeros(nwords,dtype=np.float64)
        assignments=[]
        for des in descs:
            if len(des):
                labels=quantizer.predict(des)
                assignments.append(labels)
                dfs[np.unique(labels)]+=1
            else:
                assignments.append(np.empty(0,dtype=np.int32))
        idf=np.log((ntrain+1.0)/(dfs+1.0))+1.0
        bows=[]
        for labels,pos in zip(assignments,positions):
            pieces=[]
            for lev,lw in ((1,1.0),(2,0.75),(4,0.5)):
                nr=lev*lev
                if len(labels)==0:
                    pieces.append(np.zeros(nr*nwords,dtype=np.float32)); continue
                cx=np.minimum(lev-1,(pos[:,0]*lev).astype(np.int32))
                cy=np.minimum(lev-1,(pos[:,1]*lev).astype(np.int32))
                cell=cy*lev+cx
                histgrid=np.zeros((nr,nwords),dtype=np.float32)
                for c in range(nr):
                    vals=labels[cell==c]
                    if len(vals):
                        hist=np.bincount(vals,minlength=nwords).astype(np.float32)
                        histgrid[c]=np.sqrt(hist/max(1.0,float(hist.sum())))*idf
                histgrid*=lw/np.sqrt(nr)
                pieces.append(histgrid.reshape(-1))
            bows.append(unit(np.concatenate(pieces)))
        bow=np.asarray(bows,dtype=np.float32)
    else:
        bow=np.zeros((len(paths),32*21),dtype=np.float32)
    parts=[np.asarray(v,dtype=np.float32) for v in blocks]
    weights=[0.30,0.08,0.18,0.06,0.08,0.30]
    arrays=[normrows(parts[0]),normrows(parts[1]),normrows(parts[2]),
            normrows(parts[3]),normrows(parts[4]),normrows(bow)]
    x=np.concatenate([a*np.sqrt(w) for a,w in zip(arrays,weights)],axis=1).astype(np.float32)
    x=normrows(x)
    say('visual feature matrix %s; elapsed %.1fs'%(str(x.shape),time.time()-started))
    return x[:ntrain],x[ntrain:]


def aggregate_captions(T,owners,nimages):
    nc=T.shape[0]
    owner_matrix=sp.csr_matrix((np.full(nc,0.2,dtype=np.float32),(owners,np.arange(nc))),
                               shape=(nimages,nc),dtype=np.float32)
    mean=(owner_matrix@T).tocsr()
    norms=np.sqrt(np.asarray(mean.multiply(mean).sum(axis=1)).ravel())
    mean=(sp.diags(1.0/np.maximum(norms,1e-8),format='csr')@mean).tocsr()
    return mean


def rbf_from_linear(k,gamma=5.0):
    return np.exp(gamma*(np.clip(k,-1.0,1.0)-1.0)).astype(np.float32)


def cca_scores(xtrain,xquery,T,Q,owners,ncomp=48,xdim=256,tdim=192,regscale=0.08):
    # Reduced-rank regularized CCA fitted from the labeled paired observations.
    nx=min(xdim,xtrain.shape[0]-1,xtrain.shape[1]-1)
    nt=min(tdim,T.shape[0]-1,T.shape[1]-1)
    sx=TruncatedSVD(n_components=nx,n_iter=4,random_state=SEED)
    zx=sx.fit_transform(xtrain).astype(np.float64)
    zq=sx.transform(xquery).astype(np.float64)
    st=TruncatedSVD(n_components=nt,n_iter=5,random_state=SEED+1)
    yt=st.fit_transform(T).astype(np.float64)
    pairx=zx[owners]
    mx=pairx.mean(axis=0); my=yt.mean(axis=0)
    pairx-=mx; yt-=my
    scale=1.0/len(owners)
    cxx=(pairx.T@pairx)*scale
    cyy=(yt.T@yt)*scale
    cxy=(pairx.T@yt)*scale
    ex,ux=np.linalg.eigh(cxx); ey,uy=np.linalg.eigh(cyy)
    rx=regscale*max(float(np.mean(ex)),1e-8)
    ry=regscale*max(float(np.mean(ey)),1e-8)
    wx=(ux*(1.0/np.sqrt(np.maximum(ex,0)+rx)))@ux.T
    wy=(uy*(1.0/np.sqrt(np.maximum(ey,0)+ry)))@uy.T
    u,s,vt=np.linalg.svd(wx@cxy@wy,full_matrices=False)
    kk=min(ncomp,len(s))
    wt=np.sqrt(np.maximum(s[:kk],0))
    a=((zq-mx)@(wx@u[:,:kk]))*wt
    b=((st.transform(Q)-my)@(wy@vt[:kk,:].T))*wt
    return normrows(a.astype(np.float32))@normrows(b.astype(np.float32)).T


def kernel_cca_scores(kx,kxq,Y,Q,ncomp=64,rank=512,regscale=0.12):
    # Sample-space regularized kernel CCA; the image and text kernels are both PSD.
    n=kx.shape[0]
    mx=kx.mean(axis=0,dtype=np.float64); gx=float(kx.mean())
    kxc=kx.astype(np.float64)-mx[None,:]-mx[:,None]+gx
    kxqc=kxq.astype(np.float64)-kxq.mean(axis=1,keepdims=True)-mx[None,:]+gx
    ky=(Y@Y.T).toarray().astype(np.float64)
    kyq=(Q@Y.T).toarray().astype(np.float64)
    my=ky.mean(axis=0,dtype=np.float64); gy=float(ky.mean())
    kyc=ky-my[None,:]-my[:,None]+gy
    kyqc=kyq-kyq.mean(axis=1,keepdims=True)-my[None,:]+gy
    r=min(rank,n-1)
    dx,ux=scipy.linalg.eigh(kxc,subset_by_index=(n-r,n-1),check_finite=False,driver='evr')
    dy,uy=scipy.linalg.eigh(kyc,subset_by_index=(n-r,n-1),check_finite=False,driver='evr')
    dx=np.maximum(dx[::-1],1e-9); ux=ux[:,::-1]
    dy=np.maximum(dy[::-1],1e-9); uy=uy[:,::-1]
    rx=regscale*max(float(np.trace(kxc)/n),1e-8)
    ry=regscale*max(float(np.trace(kyc)/n),1e-8)
    fx=np.sqrt(dx/(dx+rx)); fy=np.sqrt(dy/(dy+ry))
    u,s,vt=np.linalg.svd((fx[:,None]*(ux.T@uy))*fy[None,:],full_matrices=False)
    kk=min(ncomp,len(s)); wt=np.sqrt(np.maximum(s[:kk],0))
    px=(kxqc@ux)*(1.0/np.sqrt(dx*(dx+rx)))[None,:]
    py=(kyqc@uy)*(1.0/np.sqrt(dy*(dy+ry)))[None,:]
    a=(px@u[:,:kk])*wt
    b=(py@vt[:kk,:].T)*wt
    return normrows(a.astype(np.float32))@normrows(b.astype(np.float32)).T


def make_vectorizer(stemmed):
    if stemmed:
        return TfidfVectorizer(lowercase=False,strip_accents='unicode',tokenizer=stem_tokenizer,
            token_pattern=None,stop_words=None,ngram_range=(1,2),min_df=2,max_df=0.88,
            max_features=9000,sublinear_tf=True,norm='l2',dtype=np.float32)
    return TfidfVectorizer(lowercase=True,strip_accents='unicode',stop_words='english',
        ngram_range=(1,2),min_df=2,max_df=0.88,max_features=9000,
        sublinear_tf=True,norm='l2',dtype=np.float32,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")


def standardize_score(s):
    s=np.asarray(s,dtype=np.float32)
    s-=float(s.mean())
    sd=float(s.std())
    if sd>1e-8:
        s/=sd
    return s


def score_text_variant(stemmed,xtr,xq,k,kq,zx,zq,train_caps,train_owners,query_caps,nimages):
    started=time.time()
    vec=make_vectorizer(stemmed)
    T=vec.fit_transform(train_caps).tocsr().astype(np.float32)
    Q=vec.transform(query_caps).tocsr().astype(np.float32)
    Y=aggregate_captions(T,train_owners,nimages)
    say(('stemmed' if stemmed else 'plain')+' text matrix %s, mean concepts %s'%(str(T.shape),str(Y.shape)))
    # Kernel ridge from image appearance to the five-caption TF-IDF centroid.
    yd=Y.toarray().astype(np.float64)
    reg=0.10
    system=k.astype(np.float64,copy=True)
    system.flat[::nimages+1]+=reg
    alpha=scipy.linalg.solve(system,yd,assume_a='pos',check_finite=False,overwrite_a=True).astype(np.float32)
    captrain=(Q@alpha.T).astype(np.float32)
    s_visual=(kq@captrain.T).astype(np.float32)
    del yd,system,alpha,captrain
    # Text-kernel ridge from image-level text centroids to reduced handcrafted visual coordinates.
    kt=(Y@Y.T).toarray().astype(np.float32)
    system=kt.astype(np.float64,copy=True)
    system.flat[::nimages+1]+=0.42
    beta=scipy.linalg.solve(system,zx.astype(np.float64),assume_a='pos',check_finite=False,overwrite_a=True).astype(np.float32)
    qtrain=(Q@Y.T).toarray().astype(np.float32)
    pred=qtrain@beta
    s_meantext=(pred@zq.T).T.astype(np.float32)
    del kt,system,beta,qtrain,pred
    # Direct caption-level least-squares mapping uses all five image-caption observations.
    gram=(T.T@T).toarray().astype(np.float64)
    rhs=(T.T@zx[train_owners]).astype(np.float64)
    gram.flat[::gram.shape[0]+1]+=2.0
    w=scipy.linalg.solve(gram,rhs,assume_a='pos',check_finite=False,overwrite_a=True).astype(np.float32)
    pred=(Q@w).astype(np.float32)
    s_pair=(normrows(pred)@normrows(zq).T).T.astype(np.float32)
    del gram,rhs,w,pred
    # Reduced-rank regularized CCA over individual paired captions.
    s_cca=cca_scores(xtr,xq,T,Q,train_owners,ncomp=48,xdim=256,tdim=192,regscale=0.08)
    # Kernel CCA over image and per-image caption-centroid kernels.
    s_kcca=kernel_cca_scores(k,kq,Y,Q,ncomp=64,rank=512,regscale=0.12)
    out=[standardize_score(s) for s in (s_visual,s_meantext,s_cca,s_pair,s_kcca)]
    say(('stemmed' if stemmed else 'plain')+' text models elapsed %.1fs'%(time.time()-started))
    return out


def score_all(xtr,xq,train_caps,train_owners,query_caps,nimages):
    # Shared visual kernels and compact image coordinates.
    lin=(xtr@xtr.T).astype(np.float32)
    cross=(xq@xtr.T).astype(np.float32)
    k=(0.58*lin+0.42*rbf_from_linear(lin,5.0)).astype(np.float32)
    kq=(0.58*cross+0.42*rbf_from_linear(cross,5.0)).astype(np.float32)
    svx=TruncatedSVD(n_components=min(256,nimages-1,xtr.shape[1]-1),n_iter=4,random_state=SEED+2)
    zx=svx.fit_transform(xtr).astype(np.float32)
    zq=svx.transform(xq).astype(np.float32)
    plain=score_text_variant(False,xtr,xq,k,kq,zx,zq,train_caps,train_owners,query_caps,nimages)
    stem=score_text_variant(True,xtr,xq,k,kq,zx,zq,train_caps,train_owners,query_caps,nimages)
    # Lexical and stemmed views are complementary bag-of-words descriptions of the same training pairs.
    mixed=[0.5*(a+b) for a,b in zip(plain,stem)]
    base=0.35*mixed[0]+0.30*mixed[1]+0.15*mixed[2]+0.20*mixed[3]+0.05*mixed[4]
    # Unlabeled cross-domain local scaling reduces image and caption hubs in both retrieval directions.
    kk=min(80,base.shape[0],base.shape[1])
    row=np.mean(np.partition(base,-kk,axis=1)[:,-kk:],axis=1)
    col=np.mean(np.partition(base,-kk,axis=0)[-kk:,:],axis=0)
    score=base-0.30*row[:,None]-col[None,:]
    say('final scored matrix %s; finite=%s'%(str(score.shape),str(bool(np.isfinite(score).all()))))
    return np.asarray(score,dtype=np.float32)


def main():
    test_root=os.environ.get('TEST_DIR','/data/test')
    if test_root.endswith('/input'):
        test_root=test_root[:-6].rstrip('/')
    test_root=os.path.abspath(test_root)
    devroot=os.path.abspath('/data/dev')
    held_dev=(test_root==devroot or test_root==os.path.join(devroot,'input'))
    train_roots=['/data/train']
    if not held_dev and os.path.isdir('/data/dev/input/images'):
        train_roots.append('/data/dev')
    train_paths=[]; train_caps=[]; owners=[]; offset=0
    for root in train_roots:
        paths,caps,own=load_split(root,True)
        train_paths.extend(paths); train_caps.extend(caps)
        owners.extend((own+offset).tolist())
        offset+=len(paths)
    query_paths,query_caps,_=load_split(test_root,False)
    owners=np.asarray(owners,dtype=np.int32)
    say('fit images %d, fit captions %d, query images %d, query captions %d'%
        (len(train_paths),len(train_caps),len(query_paths),len(query_caps)))
    with threadpool_limits(limits=4):
        xtr,xq=visual_features(train_paths,query_paths)
        scores=score_all(xtr,xq,train_caps,owners,query_caps,len(train_paths))
    os.makedirs('/output',exist_ok=True)
    np.save('/output/scores.npy',scores,allow_pickle=False)
    say('wrote /output/scores.npy')

if __name__=='__main__':
    main()
