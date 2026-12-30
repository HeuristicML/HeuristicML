import os, time, sys
import ctypes as ct
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
cv2.setNumThreads(1)
start=time.time()
def say(*a): print('%7.2f:'%(time.time()-start), *a,flush=True)
NJOB=4
def pmap(f,args,step=0):
    ret=[]
    with ThreadPoolExecutor(NJOB) as pool:
        for i,r in enumerate(pool.map(f,args)):
            ret.append(r)
            if step and (i+1)%step==0:say(f.__name__,i+1)
    return ret
classes='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
class Image:
    def __init__(self,p,train):
        self.path=p; self.key=p.stem;self.gt=np.empty((0,6),'f')
        if train:
            r=ET.parse(p.parent.parent/'Annotations'/(p.stem+'.xml'))
            self.w,self.h=[int(r.findtext('size/'+k)) for k in ('width','height')]
            boxes=[]
            for o in r.findall('object'):
                x,y,u,v=[int(o.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
                boxes.append([x-1,y-1,u,v,classes.index(o.findtext('name')),int(o.findtext('difficult'))])
            self.gt=np.array(boxes,'f').reshape(-1,6)
    def read(self):
        im=cv2.imread(str(self.path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        self.h,self.w=im.shape[:2]
        return im
    def mask(self):return self.path.parent.parent/'SegmentationObject'/(self.key+'.png')
testdir=Path(os.environ.get('TEST_DIR','/data/test'))
def data():
    train=[Image(f,True) for s in (['train','dev'] if testdir.resolve()!=Path('/data/dev/input').resolve() else ['train']) for f in sorted((Path('/data')/s/'input').glob('*.jpg'))]
    test=[Image(f,False) for f in sorted(testdir.glob('*.jpg'))]
    # random shuffle for folding
    np.random.RandomState(129).shuffle(train)
    return train,test

def libfun(so,name,dtype=ct.c_int):
    f=getattr(ct.CDLL('./'+so+'.so'),name); f.restype=dtype
    def call(*args):
        arr=[]
        for x in args:
            if isinstance(x,np.ndarray):
                assert x.flags.c_contiguous, (so,name,x.shape,x.strides)
                arr.append(ct.c_void_p(x.ctypes.data))
            elif isinstance(x,(float,np.floating)):arr.append(ct.c_float(x))
            else:arr.append(ct.c_int(int(x)))
        return f(*arr)
    return call

def area(a): return np.maximum(a[...,2:4]-a[...,:2],0).prod(-1)
def iou(a,b):
    x,y=np.maximum(a[:,None,:2],b[:,:2]),np.minimum(a[:,None,2:4],b[:,2:4]);v=np.maximum(y-x,0).prod(-1)
    return v/(area(a)[:,None]+area(b)-v+1e-8)
