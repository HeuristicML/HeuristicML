"""Ensemble of kernels comparing the images. Only the Gram matrices
survive this step; handle the feature families one at a time."""
import time
from model import gram,msg
from dense import FV,Gradient,Coltex,Local,Opponent
from col import color_kernels,vivid_kernels

# group 0: primarily intensity & shape, 1: primarily color, 2: opponent gradients
def components():
    yield 0,.18,[.26,.36,.27,.11],FV(Gradient(cell=4),k=256,d=64,n_fit=384000,smooth=1.15)
    yield 1,.195,[.28,.36,.26,.1],FV(Coltex(),k=192,d=36,n_fit=320000,smooth=1.05)
    yield 1,.185,[.28,.37,.23,.12],FV(Local('joint',cell=5),k=192,d=72,smooth=1.15)
    yield 1,.06,[.86,.14],vivid_kernels
    yield 0,.125,[.28,.36,.24,.12],FV(Local('texture',cell=5),k=160,d=48,smooth=1.15)
    yield 1,.045,[.2,.8],color_kernels
    yield 2,1.,[.31,.35,.22,.12],FV(Opponent(),k=192,d=80,n_fit=275000,smooth=1.15)
    yield 0,.16,[.42,.46,.12],FV(Local('double',scales=range(-5,0),cell=3,blur=.85),k=320,d=64,n_fit=400000,pools=('all','y','meta'),power=.48)
    yield 0,.05,[.31,.37,.2,.12],FV(Local('relations',cell=5,blur=.52),k=192,d=64,n_fit=280000)


def mix(kernels,weights):
    result=0
    for K,w in zip(kernels,weights):
        result+=w*gram(K)
    return result


def compute(paths):
    start=time.monotonic()
    views=[0,0,0];weights=[0.,0.,0.]
    for i,(group,w,regions,extractor) in enumerate(components()):
        # Room for the subsequent language fitting even if the machine is slow
        if i>=4 and time.monotonic()-start>1730:break
        fn=extractor.kernels if isinstance(extractor,FV) else extractor
        views[group]+=w*mix(fn(paths),regions)
        weights[group]+=w
        msg('Image feature family',i+1,'finished. Elapsed',round(time.monotonic()-start,1))
    for g,w in enumerate(weights):
        if w:views[g]/=w
    shape,color,opp=views
    K=.515*shape+.485*color
    if weights[2]:K=.836*K+.164*opp
    return K,shape,color
