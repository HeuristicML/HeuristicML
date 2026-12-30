from segs import *
def streams(d):
    s,k=np.where(d['act']); E=d['E'][s,k]; R=d['R'][s,k]; dur=(d['en']-d['st'])[s]
    lev=np.log(np.exp(E).sum(1)); lev=lev-lev.max()
    f=lambda E:E-(E*R).sum(1,keepdims=True)/(R.sum(1,keepdims=True)+1e-9)
    return dict(s=s,k=k,E=f(E),Es=f(d['Es'][s,k]),Ee=f(d['Ee'][s,k]),R=R,dur=dur,lev=lev,pm=d['pm'][s,k],ps=d['ps'][s,k],pe=d['pe'][s,k],c=d['C'][s,k],st=d['st'][s],en=d['en'][s],na=d['act'].sum(1)[s],eng=d['eng'][s,k])
class Plda:
    def fit(m,X,g,w,dim=20,prior=1e-2):
        # two-covariance model by weighted moments
        n=g.max()+1; sw=np.bincount(g,w,minlength=n); mu=np.stack([np.bincount(g,w*X[:,j],minlength=n) for j in range(X.shape[1])],1)/np.maximum(sw,1e-9)[:,None]
        m.mu=np.average(mu,axis=0); W=((w[:,None]*(X-mu[g])).T@(X-mu[g]))/w.sum(); r=(np.bincount(g,w**2,minlength=n)/np.maximum(sw,1e-9)**2).mean()
        B=np.cov(mu.T)-W*r/(1-r+1e-9); B=(B+B.T)/2
        from scipy.linalg import eigh
        W+=prior*np.trace(W)/len(W)*np.eye(len(W)); ev,V=eigh(B,W); o=np.argsort(-ev)[:dim]; m.V=V[:,o]; m.psi=np.maximum(ev[o],1e-4); return m
    def proj(m,X): return (X-m.mu)@m.V
    def llr(m,a,b,wa=1.,wb=1.):
        # a,b: projected, within variance 1*wa, between psi
        p=m.psi; Ta=p+wa; Tb=p+wb; det=Ta*Tb-p*p; q=(Tb*a*a-2*p*a*b+Ta*b*b)/det
        return -0.5*(np.log(det)-np.log(Ta)-np.log(Tb)+q-a*a/Ta-b*b/Tb).sum(-1)
GR=[slice(0,5),slice(5,10),slice(10,15),slice(15,20)]
def pair_feats(z,pl,i,j):
    """i earlier than j; index arrays into streams"""
    g=lambda k:z[k]; out=[]
    gap=np.minimum(z['st'][j]-z['en'][i],150); out+=[gap,(z['c'][i]==z['c'][j]).astype(float),np.abs(z['pm'][i]-z['pm'][j]),z['pm'][i],z['pm'][j],np.where(gap<8,z['ps'][j]-z['pe'][i],-3.),np.minimum(z['dur'][i],z['dur'][j]),np.maximum(z['dur'][i],z['dur'][j]),z['lev'][i],z['lev'][j],np.abs(z['lev'][i]-z['lev'][j]),z['na'][i]*2+z['na'][j]]
    w=z['R'][i]*z['R'][j]+1e-3; D=(z['E'][i]-z['E'][j])**2*w
    for q in GR: out.append(np.sqrt(D[:,q].sum(1)/w[:,q].sum(1)))
    out.append(np.sqrt(D.sum(1)/w.sum(1)))
    D=(z['Ee'][i]-z['Es'][j])**2*w; out.append(np.where(gap<8,np.sqrt(D.sum(1)/w.sum(1)),-1))
    out.append(pl.llr(z['pj'][i],z['pj'][j])); out+=[z['R'][i].mean(1),z['R'][j].mean(1)]
    return np.stack(out,1).astype(np.float32)
def solve(J,rng,ns=30):
    n=len(J); best=None
    if n==1: return np.ones(1)
    ev,V=np.linalg.eigh(J); ini=[np.sign(V[:,-1]+1e-12),np.sign(V[:,-2]+1e-12)]+[rng.choice([-1.,1.],n) for _ in range(ns)]
    for o in ini:
        o=o.copy(); h=J@o
        for it in range(20*n):
            g=-2*o*h; i=np.argmax(g)
            if g[i]<=1e-9: break
            o[i]=-o[i]; h+=2*o[i]*J[:,i]
        v=o@J@o
        if best is None or v>best[0]: best=(v,o)
    return best[1]
def Jmat(n,z,i,j,llr):
    J=np.zeros((n,n)); sg=np.where(z['k'][i]==z['k'][j],1.,-1.); np.add.at(J,(z['s'][i],z['s'][j]),sg*llr); return J+J.T
def est_sdr(d,sw):
    e=np.where(sw,d['E2'],d['E1']).sum(); f=np.where(sw,d['E1'],d['E2']).sum()
    v=lambda e:(10*np.log10(d['PA']/e)+10*np.log10(d['PC']/e))/2
    return max(v(e),v(f))-d['mix'][0]
