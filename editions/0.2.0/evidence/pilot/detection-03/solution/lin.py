from common import *
lib=ct.CDLL('./rank.so')
def fit(x,ix,cost,npos,mu,scale,levels=9,bins=4,bias=.12,ridge=.15,perm=None,retalpha=False):
 assert 2<=bins<=8 and levels>=1
 n=len(cost);d=x.shape[1]
 ix=None if ix is None else np.ascontiguousarray(ix,np.int32)
 y=np.where(np.arange(n)<npos,1.,-1.).astype('f');cost=np.ascontiguousarray(cost,'f')
 assert x.dtype==np.uint8 and d==mu.size and mu.dtype==np.float32 and n>0
 w=np.empty(d+1,'f');a=np.empty(n,'f')
 call(lib.fit,d,x,ix,n,y,cost,perm,mu,float(scale),w,a,int(levels),float(bias),float(ridge),int(bins))
 if retalpha:return w,a
 return w
class Mat:
 def __init__(self,W,mu,scale):
  self.m=m=len(W);self.d=d=W.shape[1]-1
  self.p=np.empty(((m+31)//32*32,d),np.int8);self.c=np.empty((m,2),np.float32)
  assert d%4==0 and mu.dtype==np.float32 and d==mu.size
  call(lib.pack,d,m,mu,float(scale),np.ascontiguousarray(W,'f'),self.p,self.c)
 def __call__(self,x,out=None):
  if out is None:out=np.empty((len(x),self.m),np.float32)
  assert self.d==x.shape[1] and x.dtype==np.uint8
  call(lib.mat,self.d,self.m,self.p,self.c,len(x),x,out)
  return out
 def par(self,x):
  o=np.empty((len(x),self.m),'f')
  jobs(lambda i:self(x[i:i+4096],o[i:i+4096]),range(0,len(x),4096))
  return o

class Parts(Mat):
 def __init__(self,W,mu,scale):
  super().__init__(W,mu,scale)
  self.dims=np.array([16*3072,4*3072,3072,3072,3840,768],dtype='i')
  assert self.dims.sum()==self.d
  self.width=self.m*(1+len(self.dims))
  self.shift=np.zeros((len(self.dims),self.m),'f')
  w=self.p.reshape(-1,self.d//4,32,4).transpose(0,2,1,3).reshape(-1,self.d)
  k=0
  for i,h in enumerate(self.dims):
   self.shift[i]=(w[:self.m,k:k+h]@mu[k:k+h])*self.c[:,0];k+=h
 def __call__(self,x,out=None):
  if out is None:out=np.empty((len(x),self.width),'f')
  assert self.d==x.shape[1] and x.dtype==np.uint8 and out.shape==(len(x),self.width)
  call(lib.matparts,self.d,self.m,self.p,self.c,len(x),x,out,len(self.dims),self.dims,self.shift)
  return out
