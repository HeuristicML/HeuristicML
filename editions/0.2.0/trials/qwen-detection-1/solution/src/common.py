import os, glob, xml.etree.ElementTree as ET
import numpy as np
CLASSES = ['aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow',
           'diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor']
CIDX = {c:i for i,c in enumerate(CLASSES)}

def list_images(dirs):
    out = []
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, 'input', '*.jpg')))
    return out

def load_ann(path):
    t = ET.parse(path).getroot()
    sz = t.find('size')
    W = int(sz.find('width').text); H = int(sz.find('height').text)
    boxes = []; cls = []; diff = []
    for o in t.findall('object'):
        n = o.find('name').text
        if n not in CIDX: continue
        b = o.find('bndbox')
        x1,y1,x2,y2 = [float(b.find(k).text) for k in ('xmin','ymin','xmax','ymax')]
        boxes.append([x1-1,y1-1,x2-1,y2-1])  # 0-based inclusive
        cls.append(CIDX[n]); diff.append(int(o.find('difficult').text))
    if boxes:
        boxes = np.array(boxes, np.float32)
    else:
        boxes = np.zeros((0,4), np.float32)
    return W, H, boxes, np.array(cls, np.int8), np.array(diff, np.int8)

def ann_path(img_path):
    return img_path.replace('/input/', '/Annotations/')[:-4] + '.xml'

def iou_matrix(A, B):
    if len(A)==0 or len(B)==0: return np.zeros((len(A), len(B)), np.float32)
    x1 = np.maximum(A[:,None,0], B[None,:,0]); y1 = np.maximum(A[:,None,1], B[None,:,1])
    x2 = np.minimum(A[:,None,2], B[None,:,2]); y2 = np.minimum(A[:,None,3], B[None,:,3])
    inter = np.maximum(0, x2-x1+1) * np.maximum(0, y2-y1+1)
    aA = (A[:,2]-A[:,0]+1)*(A[:,3]-A[:,1]+1); aB = (B[:,2]-B[:,0]+1)*(B[:,3]-B[:,1]+1)
    return inter / (aA[:,None] + aB[None,:] - inter)
