from layout import *
import fvec
pk=ct.CDLL('./pack.so')
def pack(x):
 assert x.shape[1]%128==0
 y=np.empty((len(x),x.shape[1]//2),np.uint8);call(pk.pack4,x,y,x.shape[1],len(x));return y
def unpack(y):
 x=np.empty((len(y),y.shape[1]*2),np.uint8);call(pk.unpack4,y,x,x.shape[1],len(x));return x

def choose(p,num):
 b=read(p);h=read(p,'hs').astype('f');s=h[:,:20]*.64+h[:,20:]*.36
 rank=np.log(b[:,9]+.3)+.2*np.log(.15+area(b[:,:4])**.5/80.)
 out=np.empty(num,'i');n=call(pk.selectboxes,len(b),np.ascontiguousarray(b[:,:4]),s,rank,out,num)
 j=out[:n]
 return b[j],h[j]
