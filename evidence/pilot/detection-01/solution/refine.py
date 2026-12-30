from layout import *
from sklearn.ensemble import ExtraTreesRegressor
lib=ct.CDLL('./regress.so')
def layout(x,d,take,train=False):
 j=np.flatnonzero(take).astype('i');rf=np.empty((len(j),112),'f')
 def process(i):
  call(lib.locfeat,len(j[i:i+10000]),x,d,d.shape[2],x.shape[3],112,int(train),j[i:i+10000],rf[i:i+10000])
 jobs(process,range(0,len(j),10000));return rf

def trainreg(x,d,gs):
 take=(d[:,:,:,4]>=.31)&(d[:,:,:,5]==0);rf=layout(x,d,take,True)
 q,c,j=np.where(take);b=d[q,c,j,:4];z=[]
 for i,g in enumerate(gs):
  ids=np.where(q==i)[0]
  if not len(ids):continue
  v=iou(b[ids,None],g[None,:,1:5])*(g[None,:,0]==c[ids,None]);z.append(g[v.argmax(1),1:5])
 z=np.concatenate(z);u=(z-b)/(b[:,2:]-b[:,:2])[:,[0,1,0,1]]
 # limit influence of very badly localized candidates
 target=u.clip(-.55,.55);wt=d[:,:,:,4][take]**.95
 log('training box regressor',rf.shape)
 tree=ExtraTreesRegressor(n_estimators=120,random_state=71,max_features=.23,min_samples_leaf=14,n_jobs=4,bootstrap=True,max_samples=.56)
 tree.fit(rf,target,sample_weight=wt)
 j=np.argsort(-tree.feature_importances_)[:18];log('box reg',list(zip(j,tree.feature_importances_[j].round(3))))
 return tree

def correct(x,d,s,model):
 take=(d[:,:,:,7]>=0)&(s>.018)
 z=layout(x,d,take);delta=model.predict(z);out=d.copy();bb=d[take][:,:4];out[:,:,:,:4][take]=delta*(bb[:,2:]-bb[:,:2])[:,[0,1,0,1]]+bb
 log('refined',len(bb));return out
