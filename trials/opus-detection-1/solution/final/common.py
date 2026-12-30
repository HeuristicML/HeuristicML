import os, sys, time, ctypes as C, numpy as np, cv2, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
CLS="aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
CI={c:i for i,c in enumerate(CLS)}
def f32(a): return a.ctypes.data_as(C.POINTER(C.c_float))
def ids(d): return sorted(f[:-4] for f in os.listdir(d) if f.endswith('.jpg'))
def load_ann(d,i):
    o=[]
    for x in ET.parse(f'{d}/{i}.xml').findall('object'):
        b=x.find('bndbox'); dif=x.findtext('difficult')
        o.append([CI[x.findtext('name')],int(dif) if dif else 0]+[float(b.findtext(k))-1 for k in('xmin','ymin','xmax','ymax')])
    return np.array(o,np.float32).reshape(-1,6)
def iou(a,b):
    a=np.asarray(a,np.float32).reshape(-1,4); b=np.asarray(b,np.float32).reshape(-1,4)
    w=np.minimum(a[:,None,2],b[None,:,2])-np.maximum(a[:,None,0],b[None,:,0])+1
    h=np.minimum(a[:,None,3],b[None,:,3])-np.maximum(a[:,None,1],b[None,:,1])+1
    i=np.maximum(w,0)*np.maximum(h,0)
    A=(a[:,2]-a[:,0]+1)*(a[:,3]-a[:,1]+1); B=(b[:,2]-b[:,0]+1)*(b[:,3]-b[:,1]+1)
    return i/(A[:,None]+B[None]-i)
