from context import *
from sklearn.ensemble import ExtraTreesRegressor

def preg(d):
    a=np.vstack(d.targets);r=np.log((a[:,2]-a[:,0])/(a[:,3]-a[:,1]))
    return np.array([[r[a[:,4]==j].mean(),r[a[:,4]==j].std()+.01,np.sum(a[:,4]==j)] for j in range(20)],f32)

def collect(d,pred,prob,ij,off,train,sz=288):
    prior=preg(d)
    def f(i):
        j=i if train else i+d.n
        box=d.boxes[j];h,w=box[0,3],box[0,2];v=pred[i];left,right=off[i:i+2];prop=prob[left:right]
        if not len(v):return None
        if train:
            g=d.targets[i];iou1=iou(v[:,None],g[None,:])*(v[:,None,5]==g[None,:,4]);best=iou1.max(1,initial=0)
            if not (best>.27).any():return None
            idx=iou1.argmax(1)
            ok=(best>.27)&(g[idx,5]==0)&(v[:,4]>-3.65)
            if not ok.any():return None
            v=v[ok];gt=g[idx[ok],:4];best=best[ok]
        img=load(d.files[j]);r=sz/max(w,h);W=round(w*r);H=round(h*r)
        a=cv2.cvtColor(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB)
        a=cv2.GaussianBlur(a,(5,5),.7)
        def scale(q):
            t=q.copy();t[:,:4]*=[W/w,H/h,W/w,H/h];return t
        b=scale(box);s=scale(v);hog=scale(d.hogs[j]);x=np.zeros((4*len(s),136),f32)
        lib.sidereg(W,H,p(a),len(s),p(s),p(b),len(prop),p(ij[left:right]),p(prop),len(hog),p(hog),p(prior),p(x),x.shape[1]);
        if train:
            y=(gt-v[:,:4])/np.tile(v[:,2:4]-v[:,:2],(1,2));y[:,:2]*=-1
            return x,y.ravel().clip(-.36,.36),np.repeat(best,4)
        return x
    vals=[z for z in parallel(f,range(len(pred))) if z is not None]
    if train:return tuple(np.concatenate(x) for x in zip(*vals))
    return np.vstack(vals)

def fitreg(tr,x,depth=15,m=12,k=140,low=.3,mf=.28):
    y=tr[1];ok=tr[2]>=low
    model=ExtraTreesRegressor(n_estimators=k,max_depth=depth,min_samples_leaf=m,max_features=mf,n_jobs=4,random_state=3461)
    model.fit(tr[0][ok],y[ok]);log('refinement fit',len(y),y.mean(),y.std());return model.predict(x).reshape(-1,4)

def adjust(d,pred,offset,scale):
    i=0;out=[]
    for p,b in zip(pred,d.boxes[d.n:]):
        v=p.copy();e=offset[i:i+len(v)]*scale;e[:,:2]*=-1;i+=len(v)
        v[:,:4]+=np.tile(v[:,2:4]-v[:,:2],(1,2))*e
        v[:,:4]=v[:,:4].clip(0,b[0,[2,3,2,3]])
        out.append(v)
    return out
