#!/usr/bin/env python3
"""Standalone non-neural VOC detector: HOG proposals plus a bagged-tree ranker."""
import os, glob, math, random, time, xml.etree.ElementTree as ET
import numpy as np
import cv2
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier

CLASSES = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
C2I = {c:i for i,c in enumerate(CLASSES)}
cv2.setNumThreads(1)
HOG = cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
D = HOG.getDescriptorSize()
SEED = 1729
# Three useful aspect ratios crossed with three object scales.
SEARCH_RATIOS = (.55, .96, 1.68)
SEARCH_SCALES = (.27, .56, 1.16)
TOP_PER_CLASS_MAP = 2


def parse_xml(path):
    root=ET.parse(path).getroot(); objs=[]
    for ob in root.findall('object'):
        name=(ob.findtext('name') or '').strip()
        if name not in C2I: continue
        bb=ob.find('bndbox')
        if bb is None: continue
        try: x1,y1,x2,y2=[float(bb.findtext(k)) for k in ('xmin','ymin','xmax','ymax')]
        except Exception: continue
        if x2<=x1 or y2<=y1: continue
        difficult=int(ob.findtext('difficult') or '0')
        # Half-open, zero-based pixel coordinates for image cropping.
        objs.append((C2I[name],x1-1.,y1-1.,x2,y2,difficult))
    return objs


def hog_feature(crop):
    z=cv2.resize(crop,(64,64),interpolation=cv2.INTER_LINEAR)
    v=HOG.compute(z).reshape(-1).astype(np.float32)
    n=float(np.linalg.norm(v))
    if n>1e-8: v/=n
    return v


def color_feature(patch):
    """Small spatial color summary aligned with a 64x64 HOG window."""
    if patch.shape[0]!=64 or patch.shape[1]!=64:
        patch=cv2.resize(patch,(64,64),interpolation=cv2.INTER_LINEAR)
    vals=[]
    for yy in (0,32):
        for xx in (0,32):
            a=patch[yy:yy+32,xx:xx+32]
            vals.extend(np.asarray(a.mean(axis=(0,1)),np.float32)/255.)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    vals.extend(np.asarray(hsv.mean(axis=(0,1)),np.float32)/np.asarray([180.,255.,255.],np.float32))
    vals.extend(np.asarray(hsv.std(axis=(0,1)),np.float32)/np.asarray([90.,128.,128.],np.float32))
    return np.asarray(vals,np.float32)


def full_feature(crop):
    return np.concatenate((hog_feature(crop),.55*color_feature(crop))).astype(np.float32)


def crop_box(im,box):
    h,w=im.shape[:2]; x1,y1,x2,y2=box
    x1=max(0,min(w-1,int(round(x1)))); y1=max(0,min(h-1,int(round(y1))))
    x2=max(x1+1,min(w,int(round(x2)))); y2=max(y1+1,min(h,int(round(y2))))
    return im[y1:y2,x1:x2]


def iou(a,b):
    iw=max(0.,min(a[2],b[2])-max(a[0],b[0])+1.)
    ih=max(0.,min(a[3],b[3])-max(a[1],b[1])+1.)
    return iw*ih/((a[2]-a[0]+1)*(a[3]-a[1]+1)+(b[2]-b[0]+1)*(b[3]-b[1]+1)-iw*ih+1e-9)


def overlap_halfopen(a,b):
    iw=max(0.,min(a[2],b[2])-max(a[0],b[0])); ih=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return iw*ih/(max(0.,a[2]-a[0])*max(0.,a[3]-a[1])+max(0.,b[2]-b[0])*max(0.,b[3]-b[1])-iw*ih+1e-9)


def negative_boxes(w,h,occupied,rng,nwant):
    ans=[]; attempts=0
    while len(ans)<nwant and attempts<nwant*35:
        attempts+=1
        ar=math.exp(rng.uniform(math.log(.48),math.log(2.08)))
        area=(w*h)*math.exp(rng.uniform(math.log(.012),math.log(.30)))
        bw=max(24.,math.sqrt(area*ar)); bh=max(24.,math.sqrt(area/ar))
        bw=min(bw,w); bh=min(bh,h)
        if bw<18 or bh<18: continue
        x=rng.uniform(0,max(0.,w-bw)); y=rng.uniform(0,max(0.,h-bh)); box=(x,y,x+bw,y+bh)
        if any(overlap_halfopen(box,o[1:5])>.08 for o in occupied): continue
        ans.append(box)
    return ans


def gather(rootdirs):
    rng=random.Random(SEED); files=[]
    for root in rootdirs:
        for p in sorted(glob.glob(os.path.join(root,'input','*.jpg'))):
            xp=os.path.join(root,'Annotations',os.path.basename(p)[:-4]+'.xml')
            if os.path.isfile(xp): files.append((p,xp))
    X=[]; labels=[]; object_flag=[]; t=time.time()
    for j,(ip,xp) in enumerate(files):
        im=cv2.imread(ip,cv2.IMREAD_COLOR)
        if im is None: continue
        h,w=im.shape[:2]; objs=parse_xml(xp)
        for o in objs:
            if o[5]: continue
            ci,x1,y1,x2,y2,_=o; bw=x2-x1; bh=y2-y1
            if bw<3 or bh<3: continue
            variants=[(1.0,0.,0.),(1.13,0.,0.),(1.28,0.,0.)]
            for _ in range(2):
                s=rng.uniform(.93,1.12); dx=rng.uniform(-.055,.055)*bw; dy=rng.uniform(-.055,.055)*bh
                variants.append((s,dx,dy))
            for s,dx,dy in variants:
                cx=(x1+x2)*.5+dx; cy=(y1+y2)*.5+dy
                box=(cx-bw*s*.5,cy-bh*s*.5,cx+bw*s*.5,cy+bh*s*.5)
                X.append(full_feature(crop_box(im,box))); labels.append(ci); object_flag.append(1)
        for box in negative_boxes(w,h,objs,rng,8):
            X.append(full_feature(crop_box(im,box))); labels.append(-1); object_flag.append(0)
        if (j+1)%600==0: print('training images',j+1,'/',len(files),flush=True)
    if not X: raise RuntimeError('No labeled examples found under the fitting roots')
    X=np.asarray(X,np.float32); labels=np.asarray(labels,np.int32); object_flag=np.asarray(object_flag,np.int8)
    print('training descriptors',X.shape,'seconds',round(time.time()-t,1),flush=True)
    return X,labels,object_flag,files


def fit_models(X,labels,object_flag):
    t=time.time()
    H=X[:,:D].astype(np.float64)
    weights=np.where(object_flag==1,7.,1.).astype(np.float64)
    A=(H.T*weights)@H
    Y=(labels[:,None]==np.arange(len(CLASSES))[None,:]).astype(np.float64)
    B=H.T@(weights[:,None]*Y)
    A.flat[::D+1]+=1.8
    linear=np.linalg.solve(A,B).astype(np.float32)
    # PCA is an eigenspace projection; ExtraTrees uses only impurity-based bagged trees.
    pca=PCA(n_components=128,svd_solver='randomized',random_state=123,iterated_power=3)
    Z=pca.fit_transform(X).astype(np.float32)
    tree_labels=np.where(labels<0,len(CLASSES),labels)
    forest=ExtraTreesClassifier(n_estimators=160,max_depth=20,min_samples_leaf=3,max_features=28,
                                class_weight='balanced',bootstrap=True,max_samples=.85,
                                n_jobs=4,random_state=222)
    forest.fit(Z,tree_labels)
    print('linear, PCA, bagged-tree fit seconds',round(time.time()-t,1),
          'PCA variance',round(float(pca.explained_variance_ratio_.sum()),3),flush=True)
    return linear,pca,forest


def top_indices(v,k):
    if len(v)<=k: return np.arange(len(v))
    ids=np.argpartition(v,-k)[-k:]
    return ids[np.argsort(v[ids])[::-1]]


def map_window(index,cols,r,k,w,h):
    row=int(index//cols); col=int(index-row*cols); sx=1./math.sqrt(r); sy=math.sqrt(r)
    x1=col*8*sx/k; y1=row*8/(sy*k)
    x2=(col*8+64)*sx/k; y2=(row*8+64)/(sy*k)
    bx1=max(1.,min(float(w),x1+1.)); by1=max(1.,min(float(h),y1+1.))
    bx2=max(bx1,min(float(w),x2)); by2=max(by1,min(float(h),y2))
    return (bx1,by1,bx2,by2)


def nms(dets,threshold=.45,limit=30):
    if not dets: return []
    a=np.asarray(dets,dtype=np.float64); order=np.argsort(-a[:,0],kind='mergesort'); keep=[]
    while len(order) and len(keep)<limit:
        i=int(order[0]); keep.append(i)
        if len(order)==1: break
        q=order[1:]
        xx1=np.maximum(a[i,1],a[q,1]); yy1=np.maximum(a[i,2],a[q,2])
        xx2=np.minimum(a[i,3],a[q,3]); yy2=np.minimum(a[i,4],a[q,4])
        iw=np.maximum(0,xx2-xx1+1); ih=np.maximum(0,yy2-yy1+1); inter=iw*ih
        aa=(a[i,3]-a[i,1]+1)*(a[i,4]-a[i,2]+1)
        ab=(a[q,3]-a[q,1]+1)*(a[q,4]-a[q,2]+1)
        order=q[inter/(aa+ab-inter+1e-9)<=threshold]
    return [tuple(a[i,:5]) for i in keep]


def detect(im,linear,pca,forest):
    h,w=im.shape[:2]; perclass=[[] for _ in CLASSES]
    for r in SEARCH_RATIOS:
        sx=1./math.sqrt(r); sy=math.sqrt(r)
        for scale in SEARCH_SCALES:
            tw=max(64,int(round(w*scale*sx))); th=max(64,int(round(h*scale*sy)))
            z=cv2.resize(im,(tw,th),interpolation=cv2.INTER_LINEAR if scale>=.8 else cv2.INTER_AREA)
            raw=HOG.compute(z,(8,8),(0,0))
            if raw is None: continue
            cols=(tw-64)//8+1; rows=(th-64)//8+1; n=cols*rows
            xx=raw.reshape(n,D).astype(np.float32,copy=False)
            xx=xx/np.maximum(np.linalg.norm(xx,axis=1)[:,None],1e-8)
            gate=xx@linear
            selected=set()
            for ci in range(len(CLASSES)):
                selected.update(top_indices(gate[:,ci],min(TOP_PER_CLASS_MAP,n)).tolist())
            ids=np.asarray(sorted(selected),dtype=np.int32)
            if not len(ids): continue
            f=np.empty((len(ids),D+18),np.float32); f[:,:D]=xx[ids]
            boxes=[]
            for j,idx in enumerate(ids):
                row=int(idx//cols); col=int(idx-row*cols)
                f[j,D:]=.55*color_feature(z[row*8:row*8+64,col*8:col*8+64])
                boxes.append(map_window(int(idx),cols,r,scale,w,h))
            probs=forest.predict_proba(pca.transform(f).astype(np.float32,copy=False))
            for j,box in enumerate(boxes):
                for ci in range(len(CLASSES)):
                    perclass[ci].append((float(probs[j,ci]),*box))
    return [nms(x,.45,30) for x in perclass]


def roots_for(testdir):
    val=os.path.normpath(testdir).lower()
    env=os.environ.get('TRAIN_DIRS')
    if env: return [x for x in env.split(os.pathsep) if x]
    if '/dev/input' in val or val.endswith('dev/input'): return ['/data/train']
    return ['/data/train','/data/dev']


def main():
    testdir=os.environ.get('TEST_DIR','/data/test'); roots=roots_for(testdir)
    print('fitting labeled splits',len(roots),flush=True)
    X,labels,flags,files=gather(roots)
    linear,pca,forest=fit_models(X,labels,flags)
    del X,labels,flags
    os.makedirs('/output',exist_ok=True)
    paths=sorted(glob.glob(os.path.join(testdir,'*.jpg')))
    if not paths: paths=sorted(glob.glob(os.path.join(testdir,'input','*.jpg')))
    outs=[open('/output/comp3_det_test_'+c+'.txt','w',encoding='ascii') for c in CLASSES]
    start=time.time()
    for j,path in enumerate(paths):
        im=cv2.imread(path,cv2.IMREAD_COLOR)
        if im is None: continue
        dets=detect(im,linear,pca,forest); stem=os.path.splitext(os.path.basename(path))[0]
        for ci,arr in enumerate(dets):
            for score,x1,y1,x2,y2 in arr:
                if not math.isfinite(score): continue
                outs[ci].write(f'{stem} {score:.8f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n')
        if (j+1)%250==0: print('inference',j+1,'/',len(paths),'seconds',round(time.time()-start,1),flush=True)
    for f in outs: f.close()
    print('completed images',len(paths),'inference seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__': main()
