"""Caption-to-caption transfer via regularized canonical correlations."""
from caption import *

def co_embedding(f):
    x,t=f.select(word_vectors(exp=.7,min_df=9))
    y=f.pool@x
    C=(x.T@x).toarray();Y=(y.T@y).toarray()*25
    m=x.mean(axis=0).A1
    G=(Y-C)*.25-np.outer(m,m)*x.shape[0]
    C=C-np.outer(m,m)*x.shape[0]
    L=la.cholesky(add_diag(C,19.),lower=True)
    Z=la.solve_triangular(L,G,lower=True)
    D=la.solve_triangular(L,Z.T,lower=True)
    w,H=la.eigh(D,driver='evd');w=w.astype('f')
    E=la.solve_triangular(L,(t.toarray()-m).T,lower=True).T@H
    return unit(E*w.clip(0.)**1.61)

def predictions(f):
    # Conditional predictions for individual terms of an alternative caption
    X=features(min_df=8)[0].copy();X.data.fill(1.)
    x,t=f.select(X)
    c=x.sum(0).A1
    y=f.pool@x
    s=(x.T@x).toarray()
    A=(25*(y.T@y)).toarray()-s
    R=la.solve(add_diag(s,44.),A*.25,assume_a='pos')
    z=t@R
    prior=c[None,:]/x.shape[0]
    # smoothed log-lift of words under the conditional model
    z=np.log(1+(z-.35*prior).clip(0)/(prior+.0008))
    return (t@z.T)

def extra(f):
    i,j=f.load('capij');v=[]
    def add(a,b=None):
        if b is None:v.append(a)
        else:v.extend([.5*(a+b),np.abs(a-b)])
    def vec(t):add(t[i],t[j])
    def feats(H):
        add(H[i,j]);np.fill_diagonal(H,-1.e3)
        r=H.max(1);vec(r);add(r[i]-H[i,j],r[j]-H[i,j])
        b=unit(np.exp((H-r[:,None])*.7),axis=1)
        add((b@b.T)[i,j])
    def norm(a):return a/np.maximum(a.diagonal()[:,None],1.e-5)
    h=co_embedding(f);g=h@h.T
    add(g[i,j]);add(soft_agree(g,16.)[i,j])
    T=lexical(f,.68)
    feats(soft_agree(.48*T+.52*g,21.))
    z=predictions(f)
    add(z[i,j],z[j,i]);vec(z.diagonal())
    hz=norm(z);add(hz[i,j],hz[j,i]);H=soft_agree(.5*(hz+hz.T),14.);feats(H)
    return np.column_stack(v).astype('f')

def generate_more():
    for f in splits():
        g=extra(f);log('semantic features',f.index,g.shape);f.save('sem',g)
