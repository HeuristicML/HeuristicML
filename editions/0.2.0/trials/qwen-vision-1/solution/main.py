import os, sys, json, time, re, gc
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem import PorterStemmer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),'src'))
import features as F, bow2, textfeat as T
from retrieval import l2

def log(*a): print(*a, flush=True)

def split_paths(s, test_dir):
    if s=='test':
        return os.path.join(test_dir,'images'), os.path.join(test_dir,'captions.json'), None
    return f'/data/{s}/input/images', f'/data/{s}/input/captions.json', f'/data/{s}/owners.json'

def read_split(imgdir, capfile, ownfile):
    caps=json.load(open(capfile))
    own=np.array(json.load(open(ownfile))) if ownfile and os.path.exists(ownfile) else None
    return caps, own

def topk(K,k):
    if k>=K.shape[1]: return K
    idx=np.argpartition(-K,k,axis=1)[:,:k]
    mask=np.zeros_like(K,bool); np.put_along_axis(mask,idx,True,axis=1)
    return K*mask

def topk_sym(K,k):
    idx=np.argpartition(-K,k,axis=1)[:,:k]
    mask=np.zeros_like(K,bool); np.put_along_axis(mask,idx,True,axis=1)
    mask=mask|mask.T
    return K*mask

def z(S): return (S-S.mean())/(S.std()+1e-9)

def sinkhorn(S,temp=1.0,iters=150):
    P=np.exp((S-S.max())/temp)
    for _ in range(iters):
        P*=(5.0/P.sum(1,keepdims=True))
        P*=(1.0/P.sum(0,keepdims=True))
    return P

def cca_score(Xtr, Xdv, Ytr, Ydv, k, reg=1e-3):
    x=Xtr-Xtr.mean(0); xd=Xdv-Xtr.mean(0)
    y=Ytr-Ytr.mean(0); yd=Ydv-Ytr.mean(0)
    Cxx=x.T@x/len(x)+reg*np.eye(x.shape[1],dtype=np.float32)
    Cyy=y.T@y/len(y)+reg*np.eye(y.shape[1],dtype=np.float32)
    Cxy=x.T@y/len(x)
    def isqrt(C):
        w,V=np.linalg.eigh(C); w=np.maximum(w,1e-8); return (V/np.sqrt(w))@V.T
    Wx=isqrt(Cxx); Wy=isqrt(Cyy)
    U,s,Vt=np.linalg.svd(Wx@Cxy@Wy,full_matrices=False)
    return l2(xd@(Wx@U[:,:k]))@l2(yd@(Wy@Vt[:k].T)).T

def main():
    t=time.time()
    test_dir=os.environ.get('TEST_DIR','/data/test')
    is_dev = os.path.realpath(test_dir)==os.path.realpath('/data/dev/input')
    lab_splits=['train'] + ([] if is_dev else ['dev'])
    splits=lab_splits+['test']
    data={}
    for s in splits:
        imgdir,capfile,ownfile=split_paths(s,test_dir)
        descs,pts,col,hog,lbp,sizes=F.extract_all(imgdir,384)
        caps,own=read_split(imgdir,capfile,ownfile)
        data[s]=dict(descs=descs,pts=pts,col=col,hog=hog,lbp=lbp,sizes=sizes,caps=caps,own=own)
        log('extracted',s,len(caps),f'{time.time()-t:.1f}s')
    # vocab from all images (unlabeled)
    alld=[]
    for s in splits: alld+=data[s]['descs']
    centers=F.build_vocab(alld,k=1024,sample=200000,seed=0)
    del alld; gc.collect()
    for s in splits:
        dd=data[s]
        B=bow2.bow(dd['descs'],dd['pts'],dd['sizes'],centers,levels=(0,1),soft=3,temp=0.1)
        dd['X']=np.hstack([B,dd['col'],dd['hog'],dd['lbp']]).astype(np.float32)
        del dd['descs'],dd['pts'],dd['col'],dd['hog'],dd['lbp'],dd['sizes'],B
    gc.collect()
    log('bow done',f'{time.time()-t:.1f}s')
    # text: nonstem + stem, fit on all captions (unlabeled)
    allcaps=[]
    for s in splits: allcaps+=data[s]['caps']
    v=T.build_vectorizer(allcaps,min_df=3,ngram=(1,2))
    st=PorterStemmer(); tok=re.compile(r"[a-z]+")
    def stemtok(s): return [st.stem(w) for w in tok.findall(s.lower())]
    vs=TfidfVectorizer(tokenizer=stemtok,token_pattern=None,min_df=3,ngram_range=(1,2),sublinear_tf=True,norm='l2')
    vs.fit(allcaps)
    for s in splits:
        data[s]['txt']=T.transform(v,data[s]['caps'])
        data[s]['stxt']=vs.transform(data[s]['caps']).astype(np.float32)
    alltxt=sparse.vstack([data[s]['txt'] for s in splits])
    sv=TruncatedSVD(n_components=1024,random_state=0); sv.fit(alltxt)
    allstxt=sparse.vstack([data[s]['stxt'] for s in splits])
    svs=TruncatedSVD(n_components=2000,random_state=0); svs.fit(allstxt)
    for s in splits:
        data[s]['T']=sv.transform(data[s]['txt']).astype(np.float32)
        data[s]['ST']=svs.transform(data[s]['stxt']).astype(np.float32)
    del alltxt,allstxt; gc.collect()
    log('text done',f'{time.time()-t:.1f}s')
    # labeled matrices
    Xlab=np.vstack([data[s]['X'] for s in lab_splits])
    Tlab=np.vstack([data[s]['T'] for s in lab_splits])
    STlab=np.vstack([data[s]['ST'] for s in lab_splits])
    txtlab=sparse.vstack([data[s]['txt'] for s in lab_splits])
    nlab=Xlab.shape[0]
    owns=[]; off=0
    for s in lab_splits:
        owns.append(data[s]['own']+off); off+=data[s]['X'].shape[0]
    own=np.concatenate(owns)
    M5=sparse.csr_matrix((np.ones(len(own))/5.0,(own,np.arange(len(own)))),shape=(nlab,len(own)))
    M1=sparse.csr_matrix((np.ones(len(own)),(own,np.arange(len(own)))),shape=(nlab,len(own)))
    Ytr=(M5@Tlab).astype(np.float32)
    Ystr=(M5@STlab).astype(np.float32)
    # visual PCA
    sc=StandardScaler().fit(Xlab)
    Xlab_p=sc.transform(Xlab); Xte_p=sc.transform(data['test']['X'])
    pca=PCA(n_components=512,whiten=True,random_state=0)
    Xlab_p=pca.fit_transform(Xlab_p).astype(np.float32); Xte_p=pca.transform(Xte_p).astype(np.float32)
    del Xlab; gc.collect()
    # CCA members
    Sns=np.mean([cca_score(Xlab_p,Xte_p,Ytr,data['test']['T'],k) for k in [24,48]],axis=0)
    Sst=cca_score(Xlab_p,Xte_p,Ystr,data['test']['ST'],48)
    cca_mix=0.6*z(Sns)+0.4*z(Sst)
    # kNN kernel member
    Xtrn=l2(Xlab_p); Xdvn=l2(Xte_p)
    Ttrn=l2(Tlab); Tdvn=l2(data['test']['T'])
    Kvis=Xdvn@Xtrn.T; Ktxt=Tdvn@Ttrn.T
    Sknn=topk(Kvis,50)@(M5@topk(Ktxt,200).T)
    log('cca+knn done',f'{time.time()-t:.1f}s')
    # ExtraTrees attribute member (tf-idf regression)
    vocab=v.vocabulary_
    uni={w:i for w,i in vocab.items() if ' ' not in w}
    words=sorted(uni,key=lambda w:-txtlab[:,uni[w]].getnnz())
    N=2500; cols=[uni[w] for w in words[:N]]
    Y_et=(M1@txtlab[:,cols]).toarray().astype(np.float32)
    et=ExtraTreesRegressor(n_estimators=250,max_features=0.3,min_samples_leaf=6,n_jobs=2,random_state=0)
    et.fit(Xlab_p,Y_et)
    Pred=et.predict(Xte_p)
    del et,Y_et; gc.collect()
    idf=np.asarray(v.idf_)[cols]
    Dmask=(data['test']['txt'][:,cols].toarray()>0).astype(np.float32)
    Pz=(Pred-Pred.mean(0))/(Pred.std(0)+1e-6)
    SET=Pz@(Dmask*idf).T
    log('ET done',f'{time.time()-t:.1f}s')
    # ensemble
    S=0.55*z(cca_mix)+0.3*z(SET)+0.15*z(Sknn)
    # transductive image smoothing + sinkhorn
    Cimg=Xdvn@Xdvn.T
    Ci=topk_sym(Cimg,5); Ci=Ci/(Ci.sum(1,keepdims=True)+1e-9)
    S=S+0.2*(Ci@S)
    P=sinkhorn(S,0.65,150)
    os.makedirs('/output',exist_ok=True)
    np.save('/output/scores.npy', P.astype(np.float32))
    log('scores',P.shape,'total',f'{time.time()-t:.1f}s')

if __name__=='__main__':
    main()
