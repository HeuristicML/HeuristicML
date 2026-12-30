"""Evidence fusion and gallery-aware reranking."""
from word import *



def term_scores(f,ll,df=5,para=(.45,.55)):
    a,b=para
    use,x,t=word_data(f,df)
    freq=x.sum(0).A1
    idf=-np.log((freq+1)/(x.shape[0]+2))
    # discount redundancy in each caption
    M=cossim((x.T@x).toarray())
    X=t.copy()
    for n in range(t.shape[0]):
        lo,hi=t.indptr[n:n+2];w=t.indices[lo:hi];H=M[np.ix_(w,w)]
        X.data[lo:hi]=H.sum(1).clip(.5)**(-b)
    X=X.multiply(idf**a)
    u=ll-ll.mean(0)
    return (X@u.T).T
