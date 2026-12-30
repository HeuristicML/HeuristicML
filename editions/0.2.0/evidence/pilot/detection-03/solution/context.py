from layout import *
from threadpoolctl import threadpool_limits
import fvec
from scipy.linalg import cho_factor,cho_solve

def globalfeat(path):
 A=np.load(path+'-g.npy')
 off=0
 for (k,d),wt in zip(fvec.DIMS[2:],[.795,.205]):
  for i,n in enumerate([1,4,3]):
   t=A[:,off:off+k*d*n]
   # spatial pyramid
   for u in np.array_split(t,max(1,len(A)//200)):
    u*=np.sqrt(wt*[.31,.43,.26][i]/((u*u).sum(1,keepdims=True)+1e-10))
   off+=k*d*n
 return A

def globalgram():
 A=globalfeat('tr');B=globalfeat('te');log('global',A.shape)
 with threadpool_limits(limits=4,user_api='blas'):
  K=A@A.T;U=B@A.T
 log('gram',K.mean(),K.std(),np.diag(K).mean(),U.mean(),U.std());return np.vstack([K,U])

# Signed dual variables beta of a soft-margin kernel classifier:
#   K beta + b 1 = y   at all free examples, sum beta = 0
#   0 <= y * beta <= C.  A face is specified by two *sets* of examples
#   at the bounds. Re-solve the full equality KKT system from scratch on
#   each face, including the intercept (Schur complement). Change sets in
#   bulk by primal/dual infeasibility, stopping at the KKT signs.
def eqsolve(G,Y,total=0.):
 T=np.column_stack([Y,np.ones(len(G),'f')])
 V=cho_solve(cho_factor(G,lower=True,overwrite_a=True,check_finite=False),T,check_finite=False)
 b=(V[:,:-1].sum(0,dtype='d')-total)/V[:,-1].sum(dtype='d')
 return V[:,:-1]-V[:,[-1]]*b.astype('f'),b

def context(K,Y,fold):
 n=len(Y);m=len(K);C=4.
 out=np.zeros((m,20),'f')
 for f in [-1]+list(np.unique(fold)):
  tr=np.where(fold!=f)[0];te=np.where(fold==f)[0] if f>=0 else np.arange(n,m)
  g=K[np.ix_(tr,tr)];g.flat[::len(g)+1]+=.0001
  q=K[np.ix_(te,tr)]
  labels=2*Y[tr]-1
  start,bias=eqsolve(g.copy(order='F'),labels)
  steps=np.zeros(20,'i');viol=steps.copy()
  def clf(c):
   y=labels[:,c]
   if len(np.unique(y))<2:return np.zeros(len(te))
   u=start[:,c];b=bias[c]
   lower=y*u<0;upper=y*u>C
   for j in range(20):
    free=~(lower|upper);r=np.flatnonzero(free);s=np.flatnonzero(upper)
    if not len(r):break
    u=np.zeros_like(y);u[s]=C*y[s]
    v=y[r].copy()
    if len(s):v-=g[np.ix_(r,s)]@u[s]
    z,t=eqsolve(g[np.ix_(r,r)].T,v,-u[s].sum())
    u[r]=z[:,0];b=t[0]
    # Release bound constraints with invalid multipliers; impose new
    # bounds on infeasible free examples. No coordinate minimizations.
    margin=y*(g@u+b)
    a=y*u
    lo=(free&(a<-.0002))|(lower&(margin>=.9998))
    hi=(free&(a>C+.0002))|(upper&(margin<=1.0002))
    steps[c]=j+1;viol[c]=np.sum((lo!=lower)|(hi!=upper))
    if not viol[c]:break
    lower=lo;upper=hi
   return q@u+b
  out[te]=np.array(jobs(clf,range(20))).T
  log('global predicted',f,'mean factorizations',steps.mean(),'remaining',viol.sum())
 return out

def targets(gs):
 y=np.zeros((len(gs),20),'f')
 for i,g in enumerate(gs):y[i,g[:,0].astype(int)]=1
 return y

if __name__=='__main__':
 tr,va,gs=pathdata();K=globalgram();y=targets(gs)
 s=context(K,y,folds(len(tr),int(os.getenv('KF','3'))));np.save('context.npy',s)
