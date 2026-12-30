"""Alternative views of co-caption and term evidence."""
from stack import *

def char_features(f):
    # direct least squares on ngrams with lexical shrinkage
    for name,ngram,l,expo,stem in [('ch','c3',45,.8,False),('raw',1,19,.9,False),('ph',2,30,.8,True)]:
        x=word_vectors(min_df=l,exp=expo,ngram=ngram,stem=stem,do_norm=False)
        q=DualCCA(f,x,4.)
        R=f.load('aw')@q.y
        yield name,unit(R)@unit(q.t).T
        B=q.y.T@q.y
        yield name+'s',unit(R@B)@unit(q.t).T


def generate_aug():
    for f in splits():
        i,j=f.load('ij');P=f.load('prior')
        Q=P**1.8;Q/=Q.sum(0,keepdims=True).clip(1.e-6)
        feat=[]
        for name,g in char_features(f):
            s=stand(g)
            feat.extend([s[i,j],stand(s,0)[i,j],fix1(s,2.1)[i,j],fix1(s+s@Q,2.45)[i,j]])
        log('extra features',f.index,len(feat))
        f.save('augchar',np.column_stack(feat))
