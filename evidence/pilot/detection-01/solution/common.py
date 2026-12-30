import numpy as np,os,glob,cv2,time,ctypes as ct,xml.etree.ElementTree as ET,sys
import concurrent.futures as cf
cv2.setNumThreads(1)
classes='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
start=time.monotonic()
def log(*a): print(round(time.monotonic()-start,2),*a,flush=True)
def label(path):
 t=ET.parse(path)
 return np.array([[classes.index(o.findtext('name'))]+[int(o.findtext('bndbox/'+c))-int(i<2) for i,c in enumerate(('xmin','ymin','xmax','ymax'))]+[int(o.findtext('difficult')),int(o.findtext('truncated')),['Left','Right','Frontal','Rear','Unspecified'].index(o.findtext('pose')) if o.findtext('pose') in ('Left','Right','Frontal','Rear') else 4] for o in t.findall('object')],dtype='f').reshape(-1,8)
def ids(path):return sorted(glob.glob(path+'/*.jpg'))
def labels(paths):return [label(os.path.join(os.path.dirname(os.path.dirname(p)),'Annotations',os.path.basename(p)[:-3]+'xml')) for p in paths]
def paths():
 test=os.getenv('TEST_DIR','/data/test')
 train=ids('/data/train/input')
 if os.path.realpath(test)!=os.path.realpath('/data/dev/input'):train+=ids('/data/dev/input')
 np.random.default_rng(211).shuffle(train)
 valid=ids(test)
 return train,valid

def ptr(x):
 if isinstance(x,np.ndarray):
  assert x.flags.c_contiguous,(x.shape,x.strides)
  return ct.c_void_p(x.ctypes.data)
 if isinstance(x,float):return ct.c_float(x)
 return x
def call(f,*args):return f(*(ptr(x) for x in args))
def area(b):return (b[...,2]-b[...,0])*(b[...,3]-b[...,1])
def iou(a,b):
 it=np.maximum(0,np.minimum(a[...,2:4],b[...,2:4])-np.maximum(a[...,:2],b[...,:2])).prod(axis=-1)
 return it/(area(a)+area(b)-it+1.e-6)
def jobs(func,args,n=4):
 with cf.ThreadPoolExecutor(n) as ex: return list(ex.map(func,args))

# Conservative wall-clock guard. Most of the time is spent extracting
# the high-dimensional descriptors, which can also run on reduced images.
def left():return float(os.getenv('STOP_TIME','1e20'))-time.time()
