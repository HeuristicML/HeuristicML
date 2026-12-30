from layout import *
flib=ct.CDLL('./fisher.so')
mode=1
DIMS=[(64,48),(32,24),(192,64),(64,40)]
FD=sum(k*d*f for (k,d),f in zip(DIMS,[22,6]));FS=np.sqrt(FD)*14
GD=sum(k*d*8 for k,d in DIMS[2:])

def sample(t):
 i,p,n=t
 a=cv2.imread(p);s=np.empty((n,128),'f');c=np.empty((n,96),'f');lab=cv2.cvtColor(a,cv2.COLOR_BGR2Lab)
 call(flib.sample,a.shape[1],a.shape[0],lab,n,i,s,c,mode)
 return s,c

def makegmm(X,K,D):
 # PCA, with exact reflection symmetry
 rng=np.random.default_rng(211+K)
 n,I=X.shape
 perm=np.arange(I).reshape(4,4,-1)[:,::-1,:]
 if I==128:perm=perm[:,:,(4-np.arange(8))%8]
 f=perm.flatten()
 mean=X.mean(0);mean=(mean+mean[f])*.5
 x=X-mean
 C=(x.T@x)/len(x);C=(C+C[:,f][f,:])/2
 v,U=np.linalg.eigh(C.astype('d'))
 P=U[:,-D:][:,::-1].T.copy();v=v[-D:][::-1];sg=np.sign((P*P[:,f]).sum(1))
 P=(P+sg[:,None]*P[:,f])*.5/np.sqrt(v[:,None]+v[0]*.00025)
 bias=-P@mean
 x=np.clip(x@P.T.astype('f'),-5,5)
 sg=sg.astype('f');n=len(x);k=K//2
 smp=rng.choice(n,k,replace=False);mu=x[smp].copy();var=np.ones_like(mu);pr=np.ones(k,'f')/K
 def params(mu,var,pr):
  w=np.concatenate([mu/var,-.5/var],axis=1);b=np.log(pr)-.5*(np.log(var)+mu*mu/var).sum(1)
  wf=w.copy();wf[:,:D]*=sg
  return np.vstack([w,wf]),np.tile(b,2)
 for it in range(30):
  w,b=params(mu,var,pr)
  sz=min(n,(24000 if it<7 else 65000 if it<17 else n))
  sm=np.zeros((k,D*2),'f');cnt=np.zeros(k,'f');ll=0.
  for j in range(0,sz,16384):
   a=x[j:min(j+16384,sz)];a=np.hstack([a,a*a]);s=a@w.T+b
   u=s.max(1);s-=u[:,None]
   if it<7:
    # Lloyd iterations
    z=s.argmax(1);s.fill(0);s[np.arange(len(s)),z]=1
   else:
    np.maximum(s,-55,out=s);np.exp(s,out=s);t=s.sum(1);s/=t[:,None];u+=np.log(t)
   ll+=u.sum();r=s.T@a;r[k:,:D]*=sg;sm+=r[:k]+r[k:];cnt+=s[:,:k].sum(0)+s[:,k:].sum(0)
  m=sm/np.maximum(1,cnt[:,None]);mu=m[:,:D].copy();var=np.maximum(.06,m[:,D:]-mu*mu)
  dead=cnt<=3
  if dead.any():mu[dead]=x[rng.integers(n,size=dead.sum())];var[dead]=1
  pr=(cnt+20)/(cnt.sum()+20*k)*.5
  if it<6:var[:]=1;pr[:]=1/K
  if it in (6,29):log('fit',K,D,it,round(ll/sz,3),dead.sum(),np.round(np.percentile(pr,[1,50,99])*K,2))
 w,b=params(mu,var,pr)
 coef=(np.tile(pr,2)*K).clip(.12,5)**(-.45)
 return np.concatenate([np.ravel(t) for t in ([I,D,K],P,bias,sg,w,b,np.vstack([mu,mu*sg]),np.tile(var**(-.5),(2,1)),coef)]).astype('f')

def learn(train):
 log('sampling')
 r=jobs(sample,[(i,p,400) for i,p in enumerate(train[:560])]);x=[np.vstack(v) for v in zip(*r)];del r
 log('GMM',len(x[0]))
 ps=jobs(lambda i:makegmm(x[i%2],*DIMS[i]),range(4));np.savez('gmm.npz',*ps)
 return ps

def load():return list(np.load('gmm.npz').values())
def features(p,b,ps,image=True,resize=1.):
 im=cv2.imread(p)
 if resize<.99:
  H,W=im.shape[:2];im=cv2.resize(im,None,fx=resize,fy=resize,interpolation=cv2.INTER_AREA)
  if b is not None:
   h,w=im.shape[:2];b=b[:,:4]*[w/W,h/H,w/W,h/H]
 lab=cv2.cvtColor(im,cv2.COLOR_BGR2Lab)
 g=np.empty(GD,'f') if image else None
 x=np.empty((len(b),FD),np.uint8) if b is not None else None
 call(flib.extract,im.shape[1],im.shape[0],lab,None if b is None else np.ascontiguousarray(b[:,:4],'f'),0 if b is None else len(b),*ps,mode,x,g,float(FS))
 return x,g

if __name__=="__main__":
 learn(paths()[0])
