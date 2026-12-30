import re, numpy as np
from nltk.stem import PorterStemmer
_stem=PorterStemmer()
_tok=re.compile(r'[a-z]+')
def tokenize(s):
    return [_stem.stem(w) for w in _tok.findall(s.lower())]
def build_vocab(captions, min_df=2):
    from collections import Counter
    df=Counter()
    for c in captions:
        df.update(set(tokenize(c)))
    vocab={w:i for i,(w,c) in enumerate([(w,c) for w,c in sorted(df.items()) if c>=min_df])}
    return vocab
def tfidf_matrix(captions, vocab, idf=None):
    from scipy.sparse import csr_matrix
    V=len(vocab)
    rows=[];cols=[];vals=[]
    for i,c in enumerate(captions):
        toks=tokenize(c)
        if not toks: continue
        from collections import Counter
        cnt=Counter(toks)
        for w,n in cnt.items():
            j=vocab.get(w)
            if j is None: continue
            rows.append(i);cols.append(j);vals.append(1.0+np.log(n))
    M=csr_matrix((vals,(rows,cols)),shape=(len(captions),V),dtype=np.float32)
    if idf is None:
        df=np.asarray((M>0).sum(0)).ravel()
        idf=np.log((1+len(captions))/(1+df)).astype(np.float32)+1.0
    M=M.multiply(idf[None,:]).tocsr()
    # L2 normalize rows
    from sklearn.preprocessing import normalize
    M=normalize(M)
    return M, idf
def image_text(M, owners, nimg):
    from scipy.sparse import csr_matrix
    cnt=np.bincount(owners,minlength=nimg).astype(np.float32)
    # sum rows per image
    indptr=np.arange(nimg+1)
    # use matrix multiply with assignment
    A=csr_matrix((np.ones(len(owners),np.float32),(owners,np.arange(len(owners)))),shape=(nimg,len(owners)))
    S=A@M
    S=S.multiply((1.0/cnt)[:,None])
    from sklearn.preprocessing import normalize
    return normalize(S)
