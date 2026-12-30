"""Importance-sampled training rows and regular-grid validation rows."""
import numpy as np, cv2
import features as F
from motion import motion
TH=np.array([16,74,133,160,181,219])
LUT=np.searchsorted(TH,np.arange(256),side='right').astype(np.uint8)
KP=np.array([0.0035,0.006,0.012,0.035,0.08,0.16,0.35])     # keep probability per interest class
def interest(I0):
    d=cv2.dilate(I0,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))); return LUT[d]
def sample_window(win25,leads,rng,scale=1.0):
    W=F.Win(win25[:13],F.flows(win25[:13])); S=interest(win25[12]); out=[]
    for L in leads:
        y=LUT[win25[12+L]]; by,bx=W.src(L)
        g=np.maximum(S[by,bx],y); p=np.minimum(KP*scale,1.0)[g]; yi,xi=np.nonzero(rng.random_sample(p.shape)<p)
        out.append((W.rows(L,yi,xi),y[yi,xi],(1/p[yi,xi]).astype(np.float32)))
    return out
def grid_window(win25,leads,step,off):
    W=F.Win(win25[:13],F.flows(win25[:13])); yy,xx=np.mgrid[off:384:step,off:384:step]; yi=yy.ravel(); xi=xx.ravel()
    return [(W.rows(L,yi,xi),LUT[win25[12+L]][yi,xi]) for L in leads]
