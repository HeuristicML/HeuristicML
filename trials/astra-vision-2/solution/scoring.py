from common import *
from scipy.special import logsumexp

def lme(s,ax,stab=False):
    if stab:return logsumexp(s,axis=ax,keepdims=True)-np.float32(np.log(s.shape[ax]))
    return np.log(np.exp(s.clip(-50.,50.)).mean(axis=ax,keepdims=True))

def fix(s,temp,xi=1.,xt=1.,twice=False):
    z=stand(s)*temp
    a=z-lme(z,0)*xt
    a-=xi*lme(a,1)
    if twice:a-=lme(a,0)*xt
    return a
