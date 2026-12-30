"""Multiple grouping hypotheses: local optima of the pairwise objective, refined and ranked by bagged trees."""
from group3 import *
import os
MIXW=(1.,.15,.1)
def optima(Jt,w,H=4,ns=30,seed=0,maxov=0.85):
    """distinct local optima of o'Jo (o in {-1,1}^n) from spectral and random starts, best first"""
    n=len(Jt); rng=np.random.RandomState(seed)
    if n==1: return [np.ones(1)]
    ev,V=np.linalg.eigh(Jt); ini=[np.sign(V[:,-k]+1e-12) for k in range(1,min(4,n)+1)]+[rng.choice([-1.,1.],n) for _ in range(ns)]; res={}
    for o in ini:
        o=o.copy(); h=Jt@o
        for it in range(20*n):
            g=-2*o*h; i=int(np.argmax(g))
            if g[i]<=1e-9: break
            o[i]=-o[i]; h+=2*o[i]*Jt[:,i]
        o=o*o[0]; res[tuple(o)]=o@Jt@o
    out=[]
    for o,v in sorted(res.items(),key=lambda q:-q[1]):
        o=np.array(o)
        if all(abs((w*o*s).sum())/w.sum()<maxov for s in out): out.append(o)
        if len(out)>=H: break
    return out
def segw(d): return d['eng'].sum(1)**0.5+1e-9
def hyp_feats(d,z,J,o,p,o0,rank,sm):
    w=segw(d); c=np.abs(2*p-1); k=np.where(z['k']==0,1.,-1.)*o[z['s']]; A,B=k>0,k<0; L=[z['L'][m].sum(0) for m in (A,B)]; b=[z['b'][m].sum(0) for m in (A,B)]; lm=float(sum(sm.lml(l,q)[0] for l,q in zip(L,b))-sm.lml(L[0]+L[1],b[0]+b[1])[0]); u=z['dur']*(z['R'].mean(1)+.05)
    st=lambda m,v:(np.average(v[m],weights=u[m]),np.sqrt(np.cov(v[m],aweights=u[m]))) if m.sum()>1 else (0.,1.)
    (m1,s1),(m2,s2)=st(A,z['pm']),st(B,z['pm']); e=[z['eng'][m].sum() for m in (A,B)]; n=len(o); q=[o@j@o/max(1e-9,np.abs(j).sum()) for j in J]
    return np.array([rank,(w*c).sum()/w.sum(),(w*np.log(np.maximum(p,1-p))).sum()/w.sum(),*q,(J[0]@o*o<0).mean(),lm,abs(m1-m2),s1+s2,(abs(m1-m2))/(s1+s2+.05),min(e)/(sum(e)+1e-9),n,(w*o*o0).sum()/w.sum(),np.percentile(c,20),(w*(c<0.6)).sum()/w.sum()],np.float32)
def chain(rfs,d,z,J,o,pl,sm):
    for f,it in rfs:
        for _ in range(it): p=predB3(f,d,z,J,o,pl,sm); o=np.where(p>0.5,1.,-1.)
    return p,o
def combine(ps,sc,w,tau):
    """average hypotheses posteriors after sign alignment with softmax weights"""
    b=int(np.argmax(sc)); a=np.exp((sc-sc[b])/tau); a/=a.sum(); r=2*ps[b]-1; out=0
    for p,x in zip(ps,a): q=2*p-1; out=out+x*(q if (w*q*r).sum()>=0 else -q)
    return np.clip((out+1)/2,1e-3,1-1e-3)
