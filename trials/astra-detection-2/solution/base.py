import os,time,ctypes as ct,sys,math
from pathlib import Path
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
cv2.setNumThreads(1)
threadpool_limits(1)
f32=np.float32
i32=np.int32
lib=ct.CDLL('./lib.so')
F=ct.c_float

def p(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)

start=t0=time.monotonic()
def log(*args):
    global t0
    t=time.monotonic();print('%6.1f (%5.1f)'%(t-start,t-t0),*args,flush=True);t0=t

def parallel(func, items, n=4):
    with ThreadPoolExecutor(n) as pool:
        yield from pool.map(func,items)

classes='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()

def dataset(kind):
    folder=Path('/data')/kind/'input' if kind in ('train','dev') else Path(os.getenv('TEST_DIR') or '/data/test')
    return sorted(folder.glob('*.jpg'))

def read_ann(fn,diff=False):
    xml=ET.parse(fn.parent.parent/'Annotations'/(fn.stem+'.xml'))
    W,H=int(xml.findtext('size/width')),int(xml.findtext('size/height'))
    objs=[]
    for obj in xml.findall('object'):
        x,y,u,v=[int(obj.findtext('bndbox/'+k)) for k in 'xmin ymin xmax ymax'.split()]
        hard=int(obj.findtext('difficult'))
        if diff or not hard:objs.append([x-1,y-1,u,v,classes.index(obj.findtext('name')),hard])
    return W,H,np.array(objs,f32).reshape(-1,6)

def load(fn):
    return cv2.imread(str(fn), cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)

def areas(b):
    z=b[...,2:4]-b[...,0:2];return z[...,0]*z[...,1]

def iou(a,b):
    ax=areas(a); bx=areas(b)
    area=np.maximum(np.minimum(a[...,2:4],b[...,2:4])-np.maximum(a[...,0:2],b[...,0:2]),0)
    inter=area[...,0]*area[...,1]
    return inter/(ax+bx-inter)

def write_detections(pred,prefix='/output'):
    files=[open(Path(prefix)/('comp3_det_test_'+cl+'.txt'),'w') for cl in classes]
    for fn,group in pred:
        for x,y,u,v,s,c in group:
            if x+1>u or y+1>v or not math.isfinite(x+y+u+v+s):continue
            print('%s %.8g %.2f %.2f %.2f %.2f'%(fn.stem,s,x+1,y+1,u,v),file=files[int(c)])
    for f in files:f.close()
