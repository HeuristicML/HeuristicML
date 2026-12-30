"""Propose boxes and fit a category-blind objectness ranking model.

The tree learner here and in quality.py uses squared-error impurity at
nodes, randomized thresholds, bootstrap samples, and an unweighted
average over trees. Targets are soft functions of best IoU with a GT box.
"""
from data import *
from sklearn.ensemble import ExtraTreesRegressor

lib = ct.CDLL('./libprop.so')
NF=64

def proposals(path,sz=336,variants=3,dense=1400):
    im=imread(path); h,w=im.shape[:2]
    sc=sz/max(h,w); H,W=round(h*sc),round(w*sc)
    im=cv.resize(im,(W,H),interpolation=cv.INTER_AREA)
    lab=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2LAB),(5,5),.85)
    rgb=cv.GaussianBlur(im,(5,5),.9)
    hsv=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2HSV),(5,5),.9)
    p=np.empty((6000,NF),'f')
    n=call(lib.propose,W,H,lab,rgb,hsv,p,len(p),NF,variants,dense)
    return p[:n].copy(),np.float32([w/W,h/H,w/W,h/H])

def fit_obj(paths,gts,ntrain=800):
    def gen(i):
        p,t=proposals(paths[i]);z=iou(p[:,:4]*t,gts[i]).max(axis=1,initial=0)
        y=np.clip((z-.42)*4,0,1)*(z+.2)
        return p[:,4:].copy(),y
    n=min(ntrain,len(paths));rng=np.random.RandomState(82431)
    with fut.ThreadPoolExecutor(4) as pool:
        xy=list(pool.map(gen,rng.choice(len(paths),n,replace=False)))
    X,Y=map(np.concatenate,zip(*xy));del xy
    watch('objectness training',X.shape,np.mean(Y))
    trees=ExtraTreesRegressor(n_estimators=24,max_features=10,max_depth=19,min_samples_leaf=20,n_jobs=4,random_state=42764,bootstrap=True,max_samples=min(len(Y),200000))
    trees.fit(X,Y);trees.n_jobs=1
    watch('objectness fit')
    return trees

def predict(trees,p,t,k=400):
    z=trees.predict(p[:,4:]).astype('f')
    # diversity
    s=np.log(.002+z)-.28*np.log(.015+p[:,10])
    idx=np.empty(k,'i');n=call(lib.pick,len(p),p,NF,s,k,idx);idx=idx[:n]
    out=np.column_stack(((p[idx,:4]*t).round(),z[idx])).astype('f')
    return out

def batch(trees,paths,k=400,verbose=False):
    def one(path):
        p,t=proposals(path);return predict(trees,p,t,k)
    with fut.ThreadPoolExecutor(4) as pool:
        result=list(pool.map(one,paths))
    return result

