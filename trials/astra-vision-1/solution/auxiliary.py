"""Additional evidence: how well do the two modalities match if we
change regularization strength, or use mostly color or shape cues?"""
import numpy as np
from scipy import sparse
from language import Language
from model import cosine
from joint import calibrate
from match import lnorm


def auxiliary(m,ctx,sub,M,views):
    shape,color=views
    lang=Language(sub,spec=(('stem',1.,14,.93),('two',.5,118,.95)))
    w=sparse.csr_matrix(.53*m.P+.47*ctx.plausible).power(1.3)
    result=[]
    i,j=m.i,m.j
    for K,hyp in [(shape,{}),(color,{}),
                  (None,dict(ridge=.31,r=.68,alpha=.10,p=7.6)),
                  (None,dict(ridge=3.,r=3.,alpha=.65,p=1.68))]:
        a,b=lang.fit(sub.kernel(K) if K is not None else M,**hyp)
        s=cosine(a,b);g=cosine(a,b+.76*(w@b))
        A=calibrate(s);G=calibrate(g)
        result.extend([q[i,j] for q in [s,g,A,G,lnorm(G,0,1.2),lnorm(G,1,1.25),lnorm(A,0,1.2),lnorm(A,1,1.25)]])
        result.extend([np.linalg.norm(a,axis=1)[i],np.linalg.norm(b,axis=1)[j],s.std(0)[j],g.std(1)[i]])
    return np.column_stack(result)
