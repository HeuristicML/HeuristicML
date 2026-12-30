from layout import *
from sklearn.ensemble import ExtraTreesRegressor
pl=ct.CDLL('./pool.so')
KF=int(os.getenv('KF','3'))
NF=136
import relations

def stats(gs):
 w=np.load('w.npy');s=np.load('trpred.npy');ns=np.load('tr-n.npy');k=folds(len(gs),KF)
 dat=[[] for _ in range(KF)];geo=[[] for _ in range(20)];p=0
 for i,g in enumerate(gs):
  b=read(TR[i],'rg');h=b[:,24:];a=s[p:p+len(b),:20];p+=ns[i]
  dat[k[i]].append(np.stack([a,h[:,:20]*.64+h[:,20:]*.36,h[:,:20],h[:,20:]],axis=-1))
  W,H=b[0,22:24]
  for z in g:
   c,x,y,X,Y,d=z[:6]
   if d or x>=X or y>=Y:continue
   geo[int(c)].append([np.log((X-x)/(Y-y)),.5*np.log((X-x)*(Y-y)/(W*H)),(X+x)*.5/W,(Y+y)*.5/H])
 cal=np.empty((KF+1,20,16),'f')
 for c,L in enumerate(geo):
  a=np.array(L);r,sz,cx,cy=a.mean(0);u,v,sx,sy=a.std(0)
  cal[:,c,8:]=[r,max(.27,u),sz,max(.37,v),max(.14,sx),cy,max(.135,sy),len(L)/len(gs)]
 for j in range(KF):
  a=np.vstack(dat[j]);cal[j,:,:8:2]=a.mean(0);cal[j,:,1:8:2]=a.std(0)
 cal[KF,:,:8]=cal[:KF,:,:8].mean(0);ratio=(np.linalg.norm(w[-1],axis=1)/np.linalg.norm(w[:-1],axis=2).mean(0))**.61
 cal[KF,:,0]=w[-1,:,-1]+ratio*(cal[KF,:,0]-w[:-1,:,-1].mean(0));cal[KF,:,1]*=ratio
 cal[KF,:,3:8:2]*=1.11
 # moments of centered decision function contributions
 part=np.zeros((KF+1,2,120),'f')
 w0=np.r_[0,np.cumsum(ns)]
 for j in range(KF):
  ix=np.where(k==j)[0];t=np.vstack([s[w0[i]:w0[i]+64,20:] for i in ix]);part[j]=[t.mean(0),np.maximum(.002,t.std(0))]
 part[KF]=part[:KF].mean(0)*np.tile(ratio,6)
 return cal,part

def features(stage,paths,gs,top,gscore,stat):
 train=stage=='tr';n=len(paths)
 dat=np.empty((n,20,top,NF),'f');info=np.empty((n,20,top,8),'f');
 s=np.load(stage+'pred.npy') if train else None
 fold=folds(n,KF) if train else np.full(n,KF,'i');idx=np.r_[0,np.cumsum(np.load(stage+'-n.npy'))]
 def run(i):
  b=read(paths[i],'rg');g=gs[i] if train else None
  a=s[idx[i]:idx[i]+len(b)] if s is not None else b[:,64:];fv=np.ascontiguousarray(a[:,:20]);b=np.ascontiguousarray(b[:,:64]);assert fv.shape==(len(b),20)
  call(pl.scorefeat,len(b),b,fv,gscore[i],stat[0][fold[i]],g,len(g) if train else 0,top,NF,dat[i],info[i],int(i if train else -1))
  call(pl.parts,len(b),np.ascontiguousarray(a[:,20:]),stat[1][fold[i]],top,NF,dat[i],info[i])
 jobs(run,range(n));log('features',stage,dat.shape)
 return dat,info

def trainforest(x,d):
 u=d[:,:,:,4];y=np.clip((u-.39)/.21,0.,1.)
 wt=np.broadcast_to(np.array([a for a in range(20)])[None,:,None],y.shape)
 good=(d[:,:,:,7]>=0)&((d[:,:,:,5]==0)|(u<.35))
 balance=(np.bincount(wt[good],weights=y[good])+1.)**(-.42)
 num=154 if left()>245 else (105 if left()>165 else (64 if left()>100 else 36))
 model=ExtraTreesRegressor(n_estimators=num,n_jobs=4,random_state=135,bootstrap=True,max_samples=.32 if num>64 else .21,max_features=.18,min_samples_leaf=8)
 model.fit(x[good],y[good],sample_weight=balance[wt[good]])
 j=np.argsort(-model.feature_importances_)[:20];log('forest',list(zip(j,np.round(model.feature_importances_[j],3))))
 return model

def vote(info,s,v=.85,t=1.35,u=.43,p=2.,count=5):
 n,c,k=s.shape;out=np.empty((n,c,count,5),'f')
 call(pl.nmsvote,n*c,k,info,np.ascontiguousarray(s,'f'),float(v),float(t),float(u),float(p),out,count)
 return out

def write(pred,te):
 os.makedirs('/output',exist_ok=True)
 for c,name in enumerate(classes):
  with open('/output/comp3_det_test_'+name+'.txt','w') as f:
   for p,b in zip(te,pred[:,c]):
    key=os.path.basename(p)[:-4]
    for x,y,X,Y,s in b:
     if s>-1e4 and X>=x+1 and Y>=y+1:
      f.write(f'{key} {s:.7f} {x+1:.3f} {y+1:.3f} {X:.3f} {Y:.3f}\n')

def run():
 global TR,TE
 from refine import trainreg,correct
 TR,TE,gs=pathdata();cal=stats(gs);gl=np.load('context.npy');log('stat')
 J=relations.compatibility(gs)
 x,d=features('tr',TR,gs,24,gl[:len(TR)],cal)
 relations.relations(x,d,J)
 reg=trainreg(x,d,gs)
 sel=np.array([0,1,2,3,5,7,10,15,21]);model=trainforest(x[:,:,sel,:],d[:,:,sel,:]);del x,d
 x,d=features('te',TE,None,24,gl[len(TR):],cal)
 relations.relations(x,d,J)
 s=model.predict(x.reshape(-1,NF)).reshape(d.shape[:-1]).astype('f');log('predicted')
 d2=correct(x,d,s,reg);dv=d+.48*(d2-d)
 # Soft suppression of near-duplicate boxes and quality-weighted voting
 z=np.log((s+.009)/(1.05-s))+.055*x[:,:,:,65]+.04*x[:,:,:,2]
 pred=vote(dv,z,v=.95,t=1.18,u=.58,p=8.4,count=7)
 for i,p in enumerate(TE):
  W,H=read(p,'rg')[0,22:24]
  np.clip(pred[i,:,:,:4],0,[W,H,W,H],out=pred[i,:,:,:4])
 write(pred,TE);log('complete')
if __name__=='__main__':run()
