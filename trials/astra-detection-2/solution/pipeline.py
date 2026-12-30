from fit import *
import hog


# Cross-fitted detectors. Fold id -1 selects the model using all fitting data.
class Data:
    def __init__(self,nfolds=4):
        self.train,self.test=files_for_run()
        self.n=len(self.train);self.files=self.train+self.test
        self.folds=np.random.default_rng(827).permutation(self.n).astype(i32)%nfolds
        self.apply=np.r_[self.folds,np.full(len(self.test),-1,i32)]
        self.targets=[read_ann(f,True)[2] for f in self.train]
        log('files',self.n,len(self.test))
    def batch(self,name,fun):
        result=[]
        for i,v in enumerate(parallel(fun,range(len(self.files)))):
            result.append(v)
            if (i+1)%1000==0:log(name,i+1)
        log(name,len(result))
        return result
    def candidates(self):
        training=hog.prepare(self.train,nneg=14)
        bank=hog.trainhog(self.train,training,self.folds,alpha=.158,signed=.6)
        del training
        self.hogs=self.batch('HOG',lambda i:bank[self.apply[i]+1].detect(load(self.files[i])))
        self.P=self.batch('proposals',lambda i:propose(load(self.files[i]),self.hogs[i]))
        self.boxes=[b for b,o in self.P]
        log('candidates',np.mean([len(x) for x in self.boxes]))

    def fisher(self,name,vocab,bg=2,**kw):
        book=vocab(self.train)
        boxes,Y=regions(self.train,bg=bg)
        X=tr_feats(book,self.train,boxes,kw.get('spm',SPM))
        models=crossfit(book,X,boxes,Y,self.folds,**kw)
        del X
        def predict(i):
            img=load(self.files[i]);fi=self.apply[i]+1
            return extract(book,models,fi,img,self.boxes[i])
        return self.batch('mixture '+name,predict)


def propose(img,hogd,K=480,maxh=65,k=1.788,st=.313,t=.604,sz=400):
    H,W=img.shape[:2]
    r=min(1.,sz/max(H,W))
    w,h=round(W*r),round(H*r)
    lab=cv2.cvtColor(cv2.resize(img,(w,h)),cv2.COLOR_BGR2Lab)
    lab=cv2.GaussianBlur(lab,(5,5),.85)
    # a few large, central or partially clipped windows
    anchors=[[0,0,w,h]]
    for a,b,x,y in ((.76,.84,1,1),(.62,.64,1,1),(.95,.5,1,2),(.5,.99,2,1),(.65,.75,2,2),(.99,.76,1,2),(.8,.96,2,1),(.4,.73,3,1),(.61,.39,1,2)):
        for i in range(x):
            for j in range(y):
                l=(1-a)*w*(.5 if x==1 else i/(x-1));u=(1-b)*h*(.5 if y==1 else j/(y-1))
                anchors.append([l,u,l+a*w,u+b*h])
    init=len(anchors);out=np.zeros((init+K+maxh,5),f32);out[:init,:4]=anchors
    stats=np.zeros((len(out),26),f32)
    extra=hogd[:,:5]*np.array([w/W,h/H,w/W,h/H,1],f32)
    n=lib.proposals(w,h,p(lab),K,F(k),F(st),F(t),p(out),init,maxh,p(extra),len(extra),p(stats),26)
    out=out[:n];out[:,:4]*=[W/w,H/h,W/w,H/h]
    out[0,:4]=[0,0,W,H];return out,stats[:n]


def crossridge(X,Y,fold,wt,reg,bias=.2):
    # Linear ridge via the dual. Consume X, keep only one Gram matrix
    # and one Cholesky workspace (on an index subset) at a time.
    n=len(X)
    with threadpool_limits(4):
        f=np.sqrt(wt);X*=f
        K=la.blas.ssyrk(1.,X.T,trans=1,lower=1)
        K+=bias
        K.ravel(order='K')[::n+1]+=reg
        log('kernel',n)
        W=[]
        for j in range(int(fold.max()),-2,-1):
            if j>=0:
                idx=np.where(fold!=j)[0]
                # K in Fortran order, get lower triangle without transposing it
                mat=K.T[idx[:,None],idx].T
                yy=Y[idx]
            else:mat=K;yy=Y
            cf=la.cho_factor(mat,lower=True,overwrite_a=True,check_finite=False)
            a=la.cho_solve(cf,yy,check_finite=False)
            del cf,mat
            al=np.zeros_like(Y)
            if j<0:al=a
            else:al[idx]=a
            coeff=(X.T@al)*f[:,None]
            W.append((np.ascontiguousarray(coeff),bias*a.sum(0)))
        log('solved',X.shape)
    return W[::-1]

def crossfit(book,X,boxes,Y,folds,spm=SPM,wt=WEIGHTS,reg=.28):
    weights=spmweights(book,spm,wt)
    global_=np.zeros(len(X),bool);global_[np.cumsum([0]+[len(b) for b in boxes[:-1]])]=True
    gx=len(weights)-book.dim*(spm[-1]=="ring")
    g=crossridge(X[global_,:gx],Y[global_],folds,weights[:gx],reg)
    fold=np.repeat(folds,[len(b)-1 for b in boxes])
    keep=np.where(~global_)[0]
    # pack region features in-place
    for i in range(0,len(keep),512): X[i:i+min(512,len(keep)-i)]=X[keep[i:i+512]]
    z=crossridge(X[:len(keep)],Y[~global_],fold,weights,reg)
    return g,z,spm

def extract(book,models,fi,img,boxes):
    g,z,spm=models;wg,bg=g[fi];w,b=z[fi]
    h,width=img.shape[:2]
    enc=book.encode(*book.desc(img))
    x,s=book.score(enc,width,h,boxes,spm,w)
    return x[:len(wg)]@wg+bg,s

def colbook(tr):
    b=Codebook();b.grid=7.75;b.temp=.9
    b.dkw=dict(color=True,nscale=7,bmin=4,dense=3)
    return b.fit(tr,k=104,d=48,ns=548,it=18,seed=157)

def gray2(tr):
    b=Codebook();b.grid=6.5;b.temp=.78
    b.dkw=dict(nscale=8,bmin=3.38,dense=3)
    return b.fit(tr,k=144,d=64,ns=600,num=830,seed=811,it=20)



def joint(tr):
    b=Codebook();b.grid=7;b.temp=.81
    b.dkw=dict(nscale=7,bmin=4.,dense=3,color=2)
    return b.fit(tr,k=80,d=48,ns=495,num=750,seed=1304,it=18)
