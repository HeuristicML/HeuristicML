"""Other detections as context, accounting for class co-occurrence."""
from common import *

def compatibility(gs):
 # Shrink towards independence, especially for two rare categories
 y=np.zeros((len(gs),20),'f')
 for i,g in enumerate(gs):y[i,g[:,0].astype(int)]=1
 e=y.sum(0);pmi=np.log((y.T@y+4)/(np.outer(e,e)/len(y)+4))
 np.fill_diagonal(pmi,0)
 return np.clip(pmi,-1.45,1.6)

def relations(x,d,J):
 # x: region evidence [image, class, candidate, feature]
 n,C,k,F=x.shape
 z=.42*x[:,:,0,14]+.48*x[:,:,0,16]+.95*x[:,:,0,5]+.10*x[:,:,0,15]
 zp=np.clip((z-2.0)*.54,0.,1.)
 nb=zp@J.T;pp=zp@np.maximum(J.T,0);nn=zp@np.minimum(J.T,0)
 for c in range(C):
  H=x[:,c,:,:]
  L=J[c]
  a=z.copy();a[:,c]=-100
  best=a.max(1,keepdims=True);other=L[a.argmax(1)][:,None]
  opp=(a-.8*L).max(1,keepdims=True)
  H[:,:,118]=nb[:,c,None];H[:,:,119]=pp[:,c,None];H[:,:,120]=nn[:,c,None]
  H[:,:,121]=best;H[:,:,122]=other;H[:,:,123]=opp;H[:,:,124]=z[:,c,None]-opp
  H[:,:,125]=H[:,:,9]-opp;H[:,:,126]=H[:,:,9]+.38*nb[:,c,None]-.26*opp
  H[:,:,127]=(H[:,:,0]+.65*H[:,:,5]+.17*H[:,:,2]-.27*opp)
  # Interactions with the highest ranked location of each other category
  overlap=iou(d[:,c,:,None,:4],d[:,None,:,0,:4]);overlap[:,:,c]=0
  same=np.max((a-.6*L)[:,None,:]+2.*overlap,axis=2)
  H[:,:,128]=same;H[:,:,129]=H[:,:,9]-same
  H[:,:,130]=np.max(zp[:,None,:]*overlap,axis=2)
  H[:,:,131]=np.sum((zp*L)[:,None,:]*overlap,axis=2)
  H[:,:,132]=np.maximum(0,same-opp)
  H[:,:,133]=z[:,c,None];H[:,:,134]=H[:,:,2]+.42*H[:,:,0]-.18*opp
  H[:,:,135]=H[:,:,6]-.45*same+.36*H[:,:,5]
