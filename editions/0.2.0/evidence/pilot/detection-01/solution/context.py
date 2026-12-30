from layout import *
from threadpoolctl import threadpool_limits
import fvec
from sklearn.svm import SVC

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

def context(K,Y,fold):
 n=len(Y);m=len(K)
 out=np.zeros((m,20),'f')
 for f in [-1]+list(np.unique(fold)):
  tr=np.where(fold!=f)[0];te=np.where(fold==f)[0] if f>=0 else np.arange(n,m)
  g=np.ascontiguousarray(K[np.ix_(tr,tr)],'d')
  def clf(c):
   if len(np.unique(Y[tr,c]))<2:return np.zeros(len(te))
   model=SVC(kernel='precomputed',C=4.,tol=.002,cache_size=100,shrinking=True)
   model.fit(g,Y[tr,c]);ix=model.support_;w=model.dual_coef_.ravel()
   return K[np.ix_(te,tr[ix])]@w+float(model.intercept_[0])
  out[te]=np.array(jobs(clf,range(20))).T
  log('global predicted',f)
 return out

def targets(gs):
 y=np.zeros((len(gs),20),'f')
 for i,g in enumerate(gs):y[i,g[:,0].astype(int)]=1
 return y

if __name__=='__main__':
 tr,va,gs=pathdata();K=globalgram();y=targets(gs)
 s=context(K,y,folds(len(tr),int(os.getenv('KF','3'))));np.save('context.npy',s)
