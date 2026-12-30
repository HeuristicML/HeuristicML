import os, sys, cv2 as cv, numpy as np, ctypes as ct, glob, xml.etree.ElementTree as ET, scipy.linalg, time
import concurrent.futures as fut
cv.setNumThreads(1)
classes = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()

def data():
    test_dir = os.environ.get('TEST_DIR') or '/data/test'
    val = os.path.realpath(test_dir) == '/data/dev/input'
    ann = sorted(glob.glob('/data/train/Annotations/*.xml'))
    if not val:
        ann += sorted(glob.glob('/data/dev/Annotations/*.xml'))
    train = [a.replace('/Annotations/','/input/')[:-3]+'jpg' for a in ann]
    test = sorted(glob.glob(os.path.join(test_dir,'*.jpg')))
    return train, test, [readxml(a) for a in ann]

def readxml(a):
    # zero based half-open coordinates
    boxes=[]
    for obj in ET.parse(a).iter('object'):
        label = classes.index(obj.findtext('name'))
        l,t,r,b=[int(obj.findtext('bndbox/'+n)) for n in 'xmin ymin xmax ymax'.split()]
        boxes.append([l-1,t-1,r,b,label,int(obj.findtext('difficult'))])
    return np.int32(boxes).reshape(-1,6)

def call(fn,*args):
    return fn(*(ct.c_void_p(x.ctypes.data) if isinstance(x,np.ndarray) else (None if x is None else ct.c_float(x) if isinstance(x,float) else int(x)) for x in args))

def iou(a,b):
    def area(b): return np.maximum(0,b[...,0])*np.maximum(0,b[...,1])
    a = a[:,:4].astype('f')[:,None]; b = b[:,:4].astype('f')[None,:]
    inter=area(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2]))
    return inter/np.maximum(1,area(a[...,2:]-a[...,:2])+area(b[...,2:]-b[...,:2])-inter)

class Watch:
    def __init__(self): self.start=time.perf_counter(); self.prev=self.start
    def __call__(self,msg='',*a):
        now=time.perf_counter();print('%.2f (+%.2f)'%(now-self.start,now-self.prev),msg,*a,flush=True); self.prev=now
watch=Watch()

def imread(path):return cv.imread(path,cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
