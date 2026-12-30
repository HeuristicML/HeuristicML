"""Input protocol and basic linear algebra. The Data object stores one
concatenated list per modality, with labeled items first. y maps only the
labeled prefix of the text list into the labeled prefix of the images.
"""
import os,json
import numpy as np
import scipy.linalg as la



def msg(*args):print(*args,flush=True)

class Data:
    def __init__(self,tdir=None):
        if tdir is None:tdir=os.environ.get('TEST_DIR','/data/test')
        dirs=['/data/train/input']
        if not os.path.samefile(tdir,'/data/dev/input'):dirs+=['/data/dev/input']
        self.paths=[]; self.text=[]; self.y=[]
        for root in dirs+[tdir]:
            captions=json.load(open(root+'/captions.json'))
            start=len(self.paths)
            self.text+=captions
            self.paths+=[f'{root}/images/{i:04d}.png' for i in range(len(captions)//5)]
            if root!=tdir:
                owners=json.load(open(os.path.dirname(root)+'/owners.json'))
                self.y+=[v+start for v in owners]
        self.n=len(self.y)//5
        self.y=np.array(self.y)
        self.test=len(self.paths)-self.n


def unit(x):
    return x/np.sqrt(np.maximum(1.e-20,np.einsum('ij,ij->i',x,x)))[:,None]

def cosine(a,b):return unit(a)@unit(b).T

def gram(K,center=True,normalized=True):
    if center:
        m=K.mean(0)
        K=K-m[None,:]-m[:,None]+m.mean()
    if normalized:
        a=np.maximum(np.diag(K),.00001)**(-.5)
        K=(K*a[:,None])*a
    return K

class Predictor:
    def __init__(self,K,n,ridge=.3):
        self.n=n
        self.kt=K[n:,:n]
        self.K=K[:n,:n]
        self.ridge=ridge
        x=np.array(self.K,copy=True,order='F')
        x.flat[::n+1]+=ridge
        self.factor=la.cho_factor(x,overwrite_a=True,check_finite=False)
    def solve(self,T):
        return la.cho_solve(self.factor,T,check_finite=False)
    def regress(self,T):
        self.T=T
        self.coef=self.solve(T)
        self.X=self.kt@self.coef
        return self.X
