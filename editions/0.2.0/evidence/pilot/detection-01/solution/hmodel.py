from detect import *
from layout import *
import lin
# symmetric feature permutation for left-right data augmentation and latent reflection
ori=np.r_[(9-np.arange(18))%18,18+(-np.arange(9))%9,29,30,27,28,31]
flip=np.arange(hd,dtype='i').reshape(side,side,32)[:,::-1,ori].flatten()

def buildbank(train,gs,nb):
 rng=np.random.default_rng(123)
 B=[];L=[];ob=[];imgs=[];total=0
 for i,(p,g) in enumerate(zip(train,gs)):
  b=read(p)
  good=g[(g[:,5]==0)&(area(g[:,1:5])>200)]
  r=min(nb//2,len(b));idx=np.r_[np.arange(r),rng.choice(len(b)-r,min(nb,len(b))-r,replace=False)+r]
  t=jitter(good[:,1:5],b[0,-2:],rng,10)
  bb=np.vstack((t,b[idx,:4]));B.append(bb);imgs.append(np.full(len(bb),i,np.int32))
  y=np.zeros((20,len(bb)),bool)
  if len(g):
   u=iou(g[:,None,1:5],bb)
   for j,c in enumerate(g[:,0].astype(int)):y[c,u[j]>.31]=1
  L.append(y)
  if len(good):
   u=iou(good[:,None,1:5],bb)
   for j,z in enumerate(good):
    o=np.where(u[j]>.62)[0]
    ob.append((i,int(z[0]),int(z[-1]),np.log((z[3]-z[1])/(z[4]-z[2])),o+total,u[j,o]))
  total+=len(bb)
 valid=np.concatenate(L,axis=1);Bcat=np.concatenate(B);imgs=np.concatenate(imgs)
 x=np.empty((total,hd),np.uint8);log('bank',x.shape,len(ob))
 at=np.cumsum([0]+list(map(len,B)))
 def fill(i):gethog(cv2.imread(train[i]),B[i],x[at[i]:at[i+1]])
 jobs(fill,range(len(train)))
 y=x[:18000].astype('f');mu=y.mean(0);mu=(mu+mu[flip])*.5
 scale=1/np.mean(np.linalg.norm(y-mu,axis=1))
 return x,asp(Bcat),valid,imgs,ob,mu,scale

mixtures=[3,3,2,2,2,3,4,2,2,2,1,2,3,3,5,2,1,2,3,2]
class Component:
 def __init__(self,c,ob,lo,hi,sym):
  self.c=c;self.lo=lo;self.hi=hi;self.sym=sym
  oo=[(ix,q,v) for _,_,v,r,ix,q in ob if lo-.065<r<hi+.065]
  if not oo:oo=[(ix,q,v) for _,_,v,r,ix,q in ob]
  self.pos=oo;self.cache=np.empty(0,'i')
 def penalty(self,asp):
  return np.minimum(0,np.minimum(asp-self.lo,self.hi-asp)+.04)*.80
 def step(self,rng,x,mu,scale,aspect,bad,ismine,m,stage):
  npos=len(self.pos);pool=self.cache
  pos=[]
  for ix,q,v in self.pos:
   if stage==0:
    i=ix[np.argsort(-q+.20*rng.random(len(ix)))[:3 if not self.sym else 2]]
    if self.sym or v>=2:pos.append(np.r_[i,~i])
    elif v==0:pos.append(i)
    else:pos.append(~i)
   else:
    a=m[ix]
    bonus=.7*(q-.7)
    if self.sym:
     i=ix[np.argsort(-a[:,0]-bonus)[:2]]
     pos.append(np.r_[i,~i])
    else:
     b=(np.max(a,axis=0) + (.15*(v==0)*np.array([1,0]) if v==0 else np.array([0,.15*(v==1)])))
     j=int(b[1]>b[0]);i=ix[np.argsort(-a[:,j]-bonus)[:3]]
     pos.append(i if not j else ~i)
  pos=np.concatenate(pos)
  if not stage:
   iz=rng.integers(len(x),size=min(120000,2*len(x)))
   ok=ismine[iz]&(~bad[iz])&(aspect[iz]>self.lo-.39)&(aspect[iz]<self.hi+.39)
   neg=iz[ok][:min(8000,3300+2*len(pos))]
   neg=np.where(rng.random(len(neg))>.5,neg,~neg)
  else:
   s=np.maximum(m[:,0],m[:,1])
   s+=self.penalty(aspect)
   s[(~ismine)|bad]=-100
   k=min(3200+min(5700,npos*7),len(m)//8)
   j=np.argpartition(s,-k)[-k:];j=j[s[j]>-3]
   neg=np.where(m[j,0]>=m[j,1],j,~j)
   neg=np.unique(np.r_[neg,pool])
  ix=np.r_[pos,neg]
  cost=np.empty(len(ix),'f');cost[:len(pos)]=min(1.5,1.35*(250./npos)**.38) if stage else .85;cost[len(pos):]=.155
  w,al=lin.fit(x,ix,cost,len(pos),mu,scale,epochs=14 if stage else 10,bias=.106,ridge=.10,perm=flip,seed=rng.integers(1000000),retalpha=True)
  self.cache=neg[al[len(pos):]>.003]
  if self.sym:
   w[:-1]=.5*(w[:-1]+w[flip]);self.cache=np.r_[self.cache,~self.cache]
  return w

class HModel:
 def __init__(self,bank,mask,epochs):
  x,aspect,bad,imgs,ob,mu,scale=bank;ob=[u for u in ob if mask[u[0]]];ismine=mask[imgs]
  model=[]
  for c in range(20):
   oo=[u for u in ob if u[1]==c];r=np.array([u[3] for u in oo]);k=min(mixtures[c],len(r)//14+1)
   if not len(oo):continue
   z=np.quantile(r,np.linspace(.03,.97,k+1));z[0]-=.08;z[-1]+=.08
   model.append(Component(c,oo,z[0],z[-1],True))
   for t in range(k):model.append(Component(c,oo,z[t],z[t+1],False))
  scores=None
  log('train',len(model),'HOG components')
  for stage in range(epochs+1):
   def fit(i):
    return model[i].step(np.random.default_rng(1337+i+200*stage),x,mu,scale,aspect,bad[model[i].c],ismine,None if not stage else scores[:,i*2:i*2+2],stage)
   w=np.array(jobs(fit,range(len(model))))
   log('  HOG',stage,'sv',sum(len(u.cache) for u in model),'Wnorm',round(np.mean(np.linalg.norm(w,axis=1)),2),'bias',round(np.mean(w[:,-1]),2))
   ww=np.repeat(w,2,axis=0);ww[1::2,:-1]=w[:,flip];self.predict=lin.Mat(ww,mu,scale)
   scores=None
   if stage<epochs:scores=self.predict.par(x)
  self.members=model
 def __call__(self,b,hog):
  r=asp(b);m=self.predict(hog);s=np.maximum(m[:,::2],m[:,1::2]);z=np.full((len(b),40),-5.,'f')
  for i,u in enumerate(self.members):
   a=u.c+(20 if u.sym else 0);z[:,a]=np.maximum(z[:,a],s[:,i]+u.penalty(r))
  return z

def infer(model,p):
 b=read(p);m=model(b,gethog(cv2.imread(p),b));save(p,m.astype('e'),'hs')

def run():
 train,test,gs=pathdata();os.makedirs('hs',exist_ok=True)
 bank=buildbank(train,gs,int(os.getenv('NB','286')));log('feats complete')
 nfold=int(os.getenv('KF','3'));fold=folds(len(train),max(nfold,1))
 for k in list(range(nfold))+[-1]:
  mask=fold!=k
  model=HModel(bank,mask,int(os.getenv('HR','3')))
  jobs(lambda p:infer(model,p),test if k<0 else np.array(train)[~mask]);log('scored',k)
if __name__=='__main__':run()
