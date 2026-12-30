"""Color histograms including maximum local prevalence. Region maxima
and power transforms help register colors covering little area in a photo.
Includes weighting by color contrast without manually named colors.
"""
import numpy as np
import cv2
from vision import read,resize,kernels,ThreadPoolExecutor

def histogram(path):
    im=resize(read(path),.4)
    h,w=im.shape[:2]
    y,x=np.mgrid[:h,:w].astype('f')
    y=(y.ravel()+.5)/h; x=(x.ravel()+.5)/w
    g=(3*y).astype('i')
    c=(((y-.5)*.8)**2+(x-.5)**2>.08).astype('i')
    q=(6*y).astype('i')*3+(np.abs(x-.5)*6).astype('i')
    H=[]; V=[]
    for col,nb in ((cv2.COLOR_BGR2HSV,(24,5,5)),(cv2.COLOR_BGR2LAB,(8,10,10))):
        a=cv2.cvtColor(im,col).reshape(-1,3).astype('f')
        if col==cv2.COLOR_BGR2HSV:
            a[:,0]/=180
            a[:,1:]/=256
        else:
            a[:,0]/=256; a[:,1:]=np.clip((a[:,1:]-128)/106+.5,0,.99999)
        b=(a*np.array(nb,'f')).astype('i')
        if col==cv2.COLOR_BGR2HSV:
            # hue of very unsaturated colors is numerically unstable
            b[b[:,1]==0,0]=0
        idx=(b[:,0]*nb[1]+b[:,1])*nb[2]+b[:,2]
        k=int(np.prod(nb))
        for group in (0,g,c):
            m=1 if np.isscalar(group) else (3 if group is g else 2)
            v=np.bincount(idx+k*group,minlength=m*k).astype('f')
            H.append(v**.32)
        # Max prevalence locally
        count=np.bincount(idx+k*q,minlength=18*k).reshape(18,k)
        V.append(np.max(count,axis=0).astype('f')**.28)
    return np.concatenate(H),np.concatenate(V)

def color_kernels(paths):
    with ThreadPoolExecutor(4) as pool:
        r=list(pool.map(histogram,paths))
    return kernels([np.stack(f) for f in zip(*r)])

def vivid(path):
    im=cv2.resize(read(path),(180,180),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).reshape(-1,3).astype('f')
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f')
    y,x=np.mgrid[:180,:180].astype('f')
    y=y.ravel()/180;x=x.ravel()/180
    # emphasis on central surfaces for locating small distinctive color regions
    cent=np.exp(-3.6*((x-.5)**2+.8*(y-.5)**2))
    values=lab.reshape(-1,3)
    l=values[:,0];u=values[:,1]-128;v=values[:,2]-128
    # color distinctness relative to local neighborhood and globally
    w=np.array([.4,1.,1.],'f')
    avg=cv2.blur(lab,(43,43)).reshape(-1,3);sm=cv2.blur(lab,(7,7)).reshape(-1,3)
    local=np.sqrt(np.sum(((sm-avg)*w)**2,axis=1))
    tex=np.sqrt(np.sum(((values-sm)*w)**2,axis=1))
    unusual=np.sqrt(np.sum(((values-lab.mean((0,1)))*w)**2,axis=1))
    contrast=((local+8)*(unusual+12))**.6
    wt=cent*contrast/contrast.mean()*(30/(30+tex))
    # Different granularities in three color spaces
    V=hsv[:,2]; H=hsv[:,0]/180; sat=hsv[:,1]
    size1=20;size2=6
    def hue_code():
        ci=np.minimum(size2-1,((sat/256)**.87*size2).astype('i'))
        li=(V/256*size2).astype('i')
        hi=(H*size1+.5).astype('i')%size1
        hi[ci==0]=0
        hi[li==0]=0
        return size1*size2*li+size1*ci+hi,size1*size2**2
    def lab_code():
        # polar
        hi=((np.arctan2(v,u)/(2*np.pi)+1)*22).astype('i')%22
        chroma=np.hypot(u,v)
        ci=np.minimum(5,(chroma**.73*.31).astype('i'))
        hi[ci==0]=0
        return (l/256*8).astype('i')*6*22+22*ci+hi,8*6*22
    def rgb_code():
        a=(im.reshape(-1,3).astype('f')*.03515625).astype('i')
        return a[:,0]+9*a[:,1]+81*a[:,2],9**3
    out=[[],[]]
    for idx,k in (hue_code(),lab_code(),rgb_code()):
        for bins in (5,13):
            cells=(y*bins).astype('i')*bins+(x*bins).astype('i')
            count=np.bincount(idx+cells*k,minlength=k*bins*bins).reshape(bins*bins,k)
            peak=count.max(0).astype('f')
            out[0].append(peak**.33)
        weight=np.bincount(idx,wt,minlength=k).astype('f')
        out[1].append(weight**.39)
    return [np.concatenate(z) for z in out]

def vivid_kernels(paths):
    with ThreadPoolExecutor(4) as pool:r=list(pool.map(vivid,paths))
    return kernels([np.stack(f) for f in zip(*r)])
