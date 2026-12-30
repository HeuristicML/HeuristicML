from bank import *
from fvec import FD,FS

import gc
QUICK=os.getenv('QUICK')=='1'
KF=int(os.getenv('KF','3'))

def cache(stage):return np.memmap(stage+'.bin',mode='r',dtype=np.uint8).reshape(-1,FD//2)

def index(train,gs):
 ns=np.load('tr-n.npy');N=int(ns.sum())
 ignore=np.zeros((N,20),np.bool_);img=np.repeat(np.arange(len(train),dtype='i'),ns);B=np.zeros((N,4),'f');support=np.zeros(N,bool)
 rg=np.zeros(N,bool);positive=[[] for _ in range(20)];rng=np.random.default_rng(444)
 start=0
 for i,(p,g) in enumerate(zip(train,gs)):
  z=read(p,'rg');n=len(z);good=g[(g[:,5]==0)&(area(g[:,1:5])>=180.)]
  b=B[start:start+ns[i]];b[:n]=z[:,:4];rg[start:start+n]=True
  if len(good):b[n:]=jitter(good[:,1:5],z[0,22:24],np.random.default_rng(i+742),JITTER)
  ov=iou(g[:,None,1:5],b)
  for r,u in zip(g,ov):ignore[start:start+len(b),int(r[0])]|=u>.3
  for j,r in enumerate(good):
   c=int(r[0]);u=iou(r[1:5],b);gt=n+j*JITTER
   q=np.where(u[:n]>.64)[0];jix=np.arange(gt+1,gt+JITTER);jix=jix[u[jix]>=.62]
   top=(2 if c==14 else 4 if c==6 else 7)
   # one exact, plus spatial jitter and near-matching selective search regions
   pos=np.r_[gt,jix[:max(1,top-len(q))],q[np.argsort(-u[q])[:min(top-1,3)]]][:top+1]
   positive[c].extend(pos+start);support[start+gt]=True
  jj=rng.choice(n,min(n,6),replace=False)
  support[start+jj]=True
  start+=len(b)
 return ns,img,B,rg,support,ignore,list(map(lambda p:np.unique(p).astype('i'),positive))

def batchread(y,ix):
 if len(ix)==0:return np.empty((0,y.shape[1]),'B')
 out=np.empty((len(ix),y.shape[1]),np.uint8)
 def block(i):out[i:i+384]=y[ix[i:i+384]]
 jobs(block,range(0,len(ix),384));return out

def predict(Y,models,fold=None):
 m=getattr(models[0],"width",models[0].m)
 out=np.empty((len(Y),m),'f')
 def chunk(i):
  h=min(i+1024,len(Y));x=unpack(Y[i:h])
  if fold is None:models[0](x,out[i:h]);return
  f=fold[i:h];j=0
  for k in np.r_[np.where(f[1:]!=f[:-1])[0]+1,len(f)]:
   models[f[j]](x[j:k],out[i+j:i+k]);j=k
 jobs(chunk,range(0,len(Y),1024));return out

class Train:
 def __init__(self,train,gs):
  self.ns,self.img,self.b,self.rg,self.supp,self.ign,self.pos=index(train,gs)
  self.y=cache('tr');self.size=len(self.img);assert len(self.y)==self.size
  self.fold=folds(len(train),KF)[self.img]
  self.mu=None;self.scale=1./FS;self.train=train
  self.active=np.zeros(self.size,bool)
  self.active[np.concatenate(self.pos)]=True;self.active|=self.supp
  log('bank ready',self.size,self.active.sum(),[len(z) for z in self.pos])
 def sets(self,hard=None):
  # initial training sample; later include near-margin background
  use=self.active.copy();idx=[]
  for c in range(20):
   neg=np.flatnonzero(self.supp&(~self.ign[:,c]));rng=np.random.default_rng(444+c)
   if hard is None:
    neg=rng.choice(neg,min(len(neg),8500 if c!=14 else 13500),replace=False)
   else:
    neg=rng.choice(neg,min(len(neg),5000 if c!=14 else 7200),replace=False)
    pool=[neg]
    for j in range(KF+1):
     pool.append(hard[j][c][self.fold[hard[j][c]]!=j])
    neg=np.unique(np.concatenate(pool));use[neg]=True
   idx.append((self.pos[c],neg))
  return use,idx
 def trainw(self,hard=None):
  use,idx=self.sets(hard);ix=np.where(use)[0];imap=np.cumsum(use)-1
  log('get samples',len(ix))
  if len(ix)>142000:
   # compact active set extracted in index order
   Y=np.memmap('subset.tmp',mode='w+',dtype=np.uint8,shape=(len(ix),FD//2))
   for j in range(0,len(ix),12288):Y[j:j+12288]=batchread(self.y,ix[j:j+12288])
  else:Y=batchread(self.y,ix)
  log('read',Y.shape)
  if self.mu is None:
   k=imap[np.where(self.supp)[0][:4300]];x=unpack(Y[k]);self.mu=x.mean(0,dtype='f')
   l=np.linalg.norm(x[:1536].astype('f')-self.mu,axis=1);log('norm',np.round(np.percentile(l/FS,[2,10,50,90,98]),2),'mean shift',np.linalg.norm(self.mu-128)/FS)
   del x
  w=np.zeros((KF+1,20,FD+1),'f')
  seed=hard is None
  def train_one(c):
   a,n=idx[c];rows=np.r_[a,n]
   h=imap[rows];u=np.argsort(h);ix=np.argsort(u).astype('i')
   x=np.empty((len(h),FD),np.uint8)
   for k in range(0,len(h),768):x[k:k+768]=unpack(Y[h[u[k:k+768]]])
   C=np.empty(len(rows),'f');C[:len(a)]=2.7;C[len(a):]=.87
   fl=self.fold[rows]
   sv=0
   for j in ([KF] if seed and QUICK else [KF]+list(range(KF))):
    take=(fl!=j);p=take[:len(a)].sum()
    if not seed:
     take[len(a):]&=(self.supp[n]|np.isin(n,hard[j][c]))
    if p==0:w[j,c,-1]=-1.;continue
    v,al=lin.fit(x,ix[take],C[take],p,self.mu,self.scale,epochs=((8 if seed else 10) if QUICK else (9 if seed else 13)),bias=.09,ridge=.13,seed=231+c,retalpha=True)
    w[j,c]=v
    if j==KF:sv=(al>.0001).sum()
   log('  %2d %5d+%5d sv%5d w%5.1f b%.2f'%(c,len(a),len(n),sv,np.linalg.norm(w[KF,c]),w[KF,c,-1]))
  jobs(train_one,[14,6]+[c for c in range(20) if c not in (14,6)],3 if not seed and len(self.train)>3800 else 4)
  del Y;gc.collect()
  if os.path.exists('subset.tmp'):os.unlink('subset.tmp')
  return w
 def mine(self,s):
  # best two well separated violating candidates in each image
  hard=[];cut=np.r_[0,self.ns.cumsum()];m=int(max(self.ns));n=len(self.ns)
  grid=cut[:-1,None]+np.arange(m)[None,:];mask=(grid>=cut[1:,None]);grid[mask]=0
  for c in range(20):
   a=s[:,c].copy();a[self.ign[:,c]|(~self.rg)]=-5.
   q=a[grid];q[mask]=-5
   i=grid[np.arange(n),q.argmax(1)]
   overlap=iou(self.b,self.b[i[self.img]]);u=(~mask)&(overlap[grid]<.51)
   r=np.where(u,q,-5);j=grid[np.arange(n),r.argmax(1)]
   ix=np.r_[i,j[(r.max(1)>-4)]];ix=ix[a[ix]>-4]
   # also add the most confusing windows globally
   limit=min(1700,len(a)//16);ix=np.union1d(ix,np.argpartition(a,-limit)[-limit:]);hard.append(ix[a[ix]>-4])
  return hard
 def run(self):
  w=self.trainw();log('mining')
  if QUICK:w=w[-1:]
  model=lin.Mat(w.reshape(-1,FD+1),self.mu,self.scale);s=predict(self.y,[model]);log('mined',s.mean(),s.std())
  hard=[self.mine(s[:,i*20:i*20+20]) for i in range(len(w))]
  if QUICK:hard=hard*(KF+1) # share hard negative pool across the folds
  log('hard',sum(map(len,hard[0])));del s
  w=self.trainw(hard);log('final',w.shape)
  np.savez('model.npz',w[-1],self.mu,self.scale)
  np.save('w.npy',w)
  log('OOF scoring')
  s=predict(self.y,[lin.Parts(v,self.mu,self.scale) for v in w[:-1]],self.fold);log('OOF done',s.mean(),s.std());np.save('trpred.npy',s);return s

if __name__=="__main__":
 train,test,gs=pathdata()
 Train(train,gs).run()
