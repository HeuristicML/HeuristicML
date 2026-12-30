"""Standalone fitting and bidirectional retrieval.

The gallery is an unlabeled set, not 5000 independent queries. To learn
how to exploit this structure, make practice galleries of the same size
from labeled images. Use their labels as supervision for two problems:

  - are these two captions of the same photograph?  (lex, cross)
  - how strong is the evidence for a particular image-caption match,
    given other candidates and other captions?  (match, support, density)

The main visual and text representation is separate from both. The
image kernels are unsupervised and shared across folds (kernel). The
CCA and language statistics are relearned per fold (language, lex).
The actual gallery never contributes any labels.
"""
import gc
import time
import numpy as np
from kernel import compute
from model import Data,msg
from language import Language
from corpus import Subset
from cross import affinity_folds
from support import Extended
from match import et,place
from density import discriminate
from partitions import Context,samples
from auxiliary import auxiliary
from merge import diversify
from ordering import ordered


def extract(K,data,i,P,views):
    sub=Subset(data,i)
    M=sub.kernel(K)
    language=Language(sub)
    A,B=language.fit(M)
    matches=Extended(A,B,P)
    X=matches.extract(language,M)
    del language
    ctx=Context(matches,samples(P))
    feat=[X,ctx.features(matches)]
    if views:feat.append(auxiliary(matches,ctx,sub,M,views))
    features=np.hstack(feat)
    if i is None:return matches,ctx,features
    return features,sub.truth()[matches.j]==matches.i


def rerank(m,ctx,prob,lda):
    # Desired utility scales for each direction, prior to rank fusion
    # Q: forest log probability. U: density estimate. ctx.g/r use more/less
    # pooling of caption information. The offsets bring them to comparable
    # scales. C (columns) gives more weight to likely matches, R (rows) to
    # the ability to single out a good representative of a group of texts.
    Q=place(m.s1,(m.i,m.j),prob)
    U=Q.copy();U[m.i,m.j]=lda+1.25
    c=.83*U+.17*(.85*Q+.15*(1.23*ctx.g-2.9))
    r=.60*U+.40*(.44*Q+.56*(1.23*(.52*m.s2+.48*ctx.r)-2.9))
    p=.32*m.P+.68*(.53*ctx.plausible+.47*ctx.partition)
    d=diversify(r,p,lam=1.92,ex=.70,upto=11)
    return ordered(d,c,gamma=.50)


def predict(K,data,views,start):
    train=[]
    def elapsed():return time.monotonic()-start
    fast=elapsed()>1810
    if fast:views=None
    # Cross-fit: the labeled pool doubles as a source of smaller retrieval tasks
    # for training the score combiners. No true matches in the gallery are used.
    folds=list(range(4 if fast else data.n//1000))
    matches=None
    for i,P in affinity_folds(data,ntree=36 if fast else 56,folds=folds):
        if i is None:matches,ctx,X=extract(K,data,None,P,views)
        else:train.append(extract(K,data,i,P,views))
        gc.collect()
        msg('Computed matches',i,'elapsed',round(elapsed(),1))
        if matches is not None and elapsed()>3070:break
    lda=discriminate(train,X)
    msg('Density model elapsed',round(elapsed(),1))
    if elapsed()<3230:
        # Keep a complementary forest based on the first 147 attributes
        tree=et([(x[:,:147],y) for x,y in train],n=36 if fast else 56)
        prob=tree.predict_proba(X[:,:147])[:,1]
    else:
        prob=np.exp(np.clip(lda+1.25,-16.,0.))
    msg('Posterior',prob.shape,'elapsed',round(elapsed(),1))
    return rerank(matches,ctx,prob,lda)


def main():
    t=time.monotonic()
    data=Data()
    msg('Training and gallery sizes',data.n,data.test)
    K,*views=compute(data.paths)
    msg('Visual kernel ready',K.shape,'elapsed',round(time.monotonic()-t,1))
    S=predict(K,data,views,t)
    np.save('/output/scores.npy',np.asarray(S,dtype='f'))
    msg('Total seconds',time.monotonic()-t)

if __name__=='__main__':main()
