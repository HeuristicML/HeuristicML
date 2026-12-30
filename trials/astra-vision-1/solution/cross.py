import time,numpy as np
from corpus import Subset
from lex import make_pairs,pair_scores,classifier
from model import msg

def pairs(data,fold):
    sub=Subset(data,fold)
    return make_pairs(sub)

def affinity_folds(data,fn=pairs,ntree=56,folds=None):
    t=time.time()
    if folds is None:folds=list(range(data.n//1000))
    feats={}
    for i in folds:
        a,b,X=fn(data,i)
        truth=Subset(data,i).truth()
        feats[i]=(a,b,X,truth[a]==truth[b])
        msg('phrase pairs',i,X.shape,round(time.time()-t,2))
    train=list(folds)
    n0=len(train)//2
    # Complementary label subsets for cross-fitting the pair estimator.
    # For the actual gallery use both forests, with equal weights.
    qa,qb,qx=fn(data,None)
    probs=0
    for group in (train[:n0],train[n0:]):
        test=[i for i in train if i not in group]
        clf=classifier([feats[i][2:] for i in group],ntree)
        msg('pair fit',group,round(time.time()-t,2))
        probs+=.5*pair_scores(clf,qa,qb,qx)
        if group==train[n0:]:yield None,probs
        for i in test:
            a,b,X,_=feats[i]
            yield i,pair_scores(clf,a,b,X)
        del clf
