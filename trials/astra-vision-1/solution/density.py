"""Density-ratio match estimation on held-out training galleries.

Let t(x) be a base caption-to-image log probability and X a vector of
match diagnostics (including t). The target distribution is that of X
for the actual matches. Contrast it against a reference distribution:
all shortlisted pairs weighted by exp(t). Up to an additive constant,

    log P(match | X) = t(X) + log target(X) - log reference(X).

Approximate this ratio using a common-covariance Gaussian model in
expanded coordinates. Fit by class moments, shrinkage & a direct solve.
"""
import numpy as np
import scipy.linalg as la


def coordinates(x,extended):
    # Include interactions of score and confidence / ambiguity measures.
    # 24: pooled score, 46: single vs pooled, 52: best text link, 47: image strength
    if extended:return np.hstack((x,np.abs(x),*(x*x[:,i:i+1] for i in [24,46,52,47])))
    return np.hstack((x,np.abs(x),*(x[:,:87]*x[:,i:i+1] for i in [24,46,52])))


def moments(X,weights,extended):
    mu=0;second=0
    for i in range(0,len(X),12000):
        block=coordinates(X[i:i+12000],extended)
        w=weights[i:i+len(block)]
        mu+=block.T@w
        block*=np.sqrt(w)[:,None]
        second+=block.T@block
    return mu,second-np.outer(mu,mu)


def discriminate(train,test,shrink=.012):
    X=np.vstack([t[0] for t in train]); y=np.concatenate([t[1] for t in train])
    # Column 25: pooled score with column log-normalizer
    w=np.exp(X[:,25]);w/=w.sum()
    m=X.mean(0);s=np.maximum(X.std(0),1.e-5)
    X-=m;X/=s;np.clip(X,-4,4,out=X)
    z=np.clip((test-m)/s,-4,4)
    target=np.ones(y.sum(),dtype='f')/y.sum()
    prediction=test[:,25].copy()
    for mode,coef in ((False,.4),(True,.6)):
        u,C=moments(X[y],target,mode)
        v,D=moments(X,w,mode)
        G=.5*C+.5*D
        G.flat[::len(G)+1]+=shrink
        beta=la.solve(G.astype('d'),u-v,assume_a='pos')
        prediction+=coef*(coordinates(z,mode)@beta)
    return prediction
