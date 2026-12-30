"""Flickr image-to-caption and caption-to-image retrieval, built from scratch."""
from data import load
from vision import kernels, model
from color import colkernels
from engine import (log, visual, matched, Corpus, kernel, tagger, score_scale,
                    noise_cca, cosine, design, offset)
from neighbors import graph
from finalrank import bidirectional
import numpy as np
import os, time, gc

start=time.monotonic()
def elapsed():return time.monotonic()-start

# columns: text feature type, minimum document count, weight, inverse
# frequency exponent. Fit several slightly different text covariance models.
text_models=[
    ([('st',3,1.,.37),('pair',19,.74,.32)],2.6,1.45),
    ([('st',4,1.,.36),('pair',25,.62,.27),('raw',33,.48,.30),('char',55,.32,.28)],2.7,1.45),
    ([('st',4,1.,.365),('pair',9,.76,.31)],2.5,1.5)]

def extract(images):
    colkernels(images)
    names=[]
    for key in ['mx','op','co','ds','pt']:
        # The last few feature families are optional on slow machines.
        if key!='mx' and elapsed()>2280:break
        if not kernels(images,model(key),deadline=start+2750):break
        names.append(key)
        gc.collect()
    return names

def save(s):
    assert s.shape==(1000,5000) and np.all(np.isfinite(s))
    np.save('/output/scores.npy',np.asarray(s,dtype='f',order='C'))

def crossmodal(names,raw,y):
    log('fitting retrieval model',names)
    c=Corpus(raw,y)
    sets=visual(names)
    K=matched(sets,c)
    S=kernel(K,c.n,1.2)
    del K
    scores=[]
    for cols,reg,noise in text_models:
        if scores and elapsed()>3120:break
        B=design(c,cols)
        a=noise_cca(c,B,S,reg,noise)
        scores.append(score_scale(cosine(*a,px=1.,py=.48)))
        log('alignment',B.shape)
    s=sum(scores)/len(scores)
    if elapsed()<3100:
        other,_=tagger(c,sets,S,n_trees=68)
        s=.78*s+.22*other
    return s.clip(-18.,18.)

def retrieve(names,raw,y):
    s=crossmodal(names,raw,y)
    log('base scores')
    save(offset(s,1.8,2.72,.96,.975,4))
    gc.collect()
    if elapsed()<3230:
        g=graph(raw,y,folds=3 if elapsed()<3040 else 2,log=log)
        scores=bidirectional(s,g)
        save(scores)
    log('finished')

if __name__=='__main__':
    np.random.seed(1945)
    images,raw,y=load()
    names=extract(images)
    retrieve(names,raw,y)
