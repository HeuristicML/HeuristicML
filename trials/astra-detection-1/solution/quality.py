from data import *
import prop
from sklearn.ensemble import ExtraTreesRegressor

def calc(paths,regions):
    bounds=np.cumsum([0]+list(map(len,regions)));d=11+18+8+(7+11*3)*2
    out=np.empty((bounds[-1],d),'f')
    def one(i):
        im=imread(paths[i]);h,w=im.shape[:2];s=288/max(h,w);H=round(h*s);W=round(w*s)
        L=cv.cvtColor(cv.resize(im,(W,H),interpolation=cv.INTER_AREA),cv.COLOR_BGR2LAB)
        a=cv.GaussianBlur(L,(5,5),.67);b=cv.GaussianBlur(L,(9,9),1.72)
        q=regions[i];z=np.rint(q[:,:4]*np.float32([W/w,H/h]*2)).astype('i')
        call(prop.lib.quality,W,H,a,b,len(z),z,out[bounds[i]:bounds[i+1]],d)
    with fut.ThreadPoolExecutor(4) as pool:list(pool.map(one,range(len(paths))))
    return out

def fit(x,ov,n_estimators=75):
    y=np.clip((ov-.42)*4,0,1)*(ov+.22)
    trees=ExtraTreesRegressor(n_estimators=n_estimators,max_features=18,max_depth=21,min_samples_leaf=14,n_jobs=4,random_state=61309,bootstrap=True,max_samples=min(len(y),240000))
    trees.fit(x,y);return trees

def box_prior(train,test,gt,cand,rois):
    rng=np.random.RandomState(9182)
    def choose(p):
        if len(p)<160:return p
        return p[np.r_[:100,rng.choice(np.arange(100,len(p)),60,replace=False)]]
    sub=[choose(p) for p in cand]
    x=calc(train,sub)
    ov=np.concatenate([iou(p,g).max(1,initial=0) for p,g in zip(sub,gt)])
    model=fit(x,ov);del x
    return model.predict(calc(test,rois)).astype('f')[:,None]
