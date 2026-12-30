"""Associate the local source pairs across time.

Local slot zero is defined by the dominant pitch (or a default when
unvoiced), not by speaker. A sign tells whether to exchange the slots.
We care about relative signs; a simultaneous flip does not matter.
"""
from dsp import *
import scipy.linalg as sla

def poolmat(c):
    # from banded form, used to average over time
    import scipy.sparse as sp
    n,l=c.shape; ii=np.repeat(np.arange(n),l); jj=ii+np.tile(np.arange(l)-l//2,n)
    return sp.csr_matrix((c.ravel(),(ii,jj.clip(0,n-1))),shape=(n,n))

@lru_cache(None)
def mel(nb=48,b=550):
    t=np.log1p(np.arange(NB)*8000./NFFT/b); t=t/t[-1]*(nb+1)
    w=(1-np.abs(t[:,None]-np.arange(1,nb+1))).clip(0)
    return f32(w)

DF=8000/NFFT
CEN=np.exp(2j*np.pi*(WIN//2)*np.arange(NB)/NFFT).astype('F')
def take(X,ix):
    return np.take_along_axis(X[:,None,:],ix,axis=-1)

def slotstats(X,h,m):
    n=len(X)
    # [T,2,F]
    mask=np.stack([.5+.685*m,.5-.685*m],axis=1).clip(0,1)
    V=(mask*np.abs(X)[:,None,:])**2
    lev=V.sum(-1)+1.e-8;db=np.log(lev)
    f=h[:,:,0];q=h[:,:,1]
    # Weight of trustworthy speaker-specific observations
    ps=.22+.40*q+.38*(f>0).astype('f')
    wt=ps*lev/(lev+.45)
    L=lev[:,:,None]; N=V/L
    mb=N@mel(40)
    logs=np.log(mb+.00017)
    mfb=np.log(N@mel(22,300)+.0006)
    highres=np.log(N[:,:,1:257].reshape(n,2,64,4).sum(-1)+.00012)
    # phase at harmonics relative to center; geometric means weighting
    harm=f[:,:,None]*(np.arange(12,dtype='f')+1)
    ii=(harm/DF+.5).astype(np.int32).clip(0,NB-1)
    z=take(X*CEN,ii)*np.take_along_axis(mask,ii,axis=-1)
    u=np.abs(z); y=u*u/L
    # Natural signal levels vary with harmonic number
    knee=.0012
    v=z/(np.sqrt(u*u+knee*L)+1e-8)*(f>0)[:,:,None]
    phase=[]
    def ph(a):
        phase.extend((a.real,a.imag))
    for i in range(1,4):
        ph(v[:,:,i-1:i]*v[:,:,i-1:9-i]*np.conj(v[:,:,2*i-1:9]))
    ph(v[:,:,1:-1]**2*np.conj(v[:,:,:-2]*v[:,:,2:]))
    ph=np.concatenate(phase,axis=2)
    amp=np.log(.001+y)
    # variance of harmonic locking
    width=np.minimum(3.,f/DF*.33)
    da=(np.minimum(ii+3,NB-1));dm=np.maximum(ii-3,0)
    noise=take(np.abs(X)**2,da)+take(np.abs(X)**2,dm)
    noise=np.log((.0003*L+noise)/(.0003*L+u*u))
    logf=np.log2(np.maximum(1,f)/160)*(f>0)
    p=np.stack([logf,logf**2,(f>0).astype('f'),q,h[:,:,2],h[:,:,3]],axis=-1)
    return wt,dict(pitch=p,level=np.stack([db,db.clip(-2),q],axis=-1),mel=logs,
                   fine=highres,phase=ph,harm=amp,noise=noise,mfc=mfb)

def context(c,wt,d,center=1,ex=1.):
    # average evidence with relative sign given by local correlations
    nf=[a.shape[-1] for a in d.values()]
    b=poolmat(c);v=poolmat(np.abs(c)**ex)
    x=np.concatenate(list(d.values()),axis=-1)
    y=x*wt[...,None]; mu=y.sum(axis=(0,1))/max(1,wt.sum())
    B=y[:,0]-y[:,1]-center*mu*(wt[:,0]-wt[:,1])[:,None]
    a=wt.sum(1); x=b@B; m=v@a
    y=x/(.9+m[:,None])
    return dict(zip(d.keys(),np.split(y,np.cumsum(nf)[:-1],axis=1))),m
def mphase(N,sigma=4,pad=.0001):
    # minimum phase from a smooth envelope
    logenv=.5*np.log(pad+ndi.gaussian_filter1d(N,sigma,axis=-1,mode='mirror',truncate=2.5))
    ce=fft.irfft(logenv,axis=-1)
    ce[...,N.shape[-1]:]=0;ce*=2
    return fft.rfft(ce,axis=-1).imag

def local7(X,h,m):
    n=len(X);i=np.repeat(np.arange(n,dtype='i'),7);j=(i-1-np.tile(np.arange(7,dtype='i'),n)).clip(0)
    z=pairfeat(X,h,m,i,j)
    r=empty(len(i),144)
    k=lib.near_feats(*arr(n,X,m,h,len(i),i,j,r))
    return np.concatenate([z,r[:,:k]],axis=1),i,j


# Exact correlations E[sign_i sign_j] in a local Markov model.
def chain(p,k=32,factors=(.245,.14,.10,.082,.068,.055,.048)):
    l=np.arctanh(np.clip(p,-.996,.996))*factors
    z=np.zeros((len(l),2*k+1),'f')
    lib.chain7(*arr(len(l),k,f32(l),None,z,None));return z

def phonic(X,h,m):
    # Among other recording cues, harmonic phase combinations are useful:
    # if the time reference shifts, the phases of harmonics i and j change
    # by amounts summing to the phase change on harmonic i+j. Also compute
    # this after compensating for an approximate minimum-phase envelope.
    wt,d=slotstats(X,h,m)
    mask=np.stack([.5+.72*m,.5-.72*m],axis=1).clip(0,1)
    V=(mask*np.abs(X)[:,None,:])**2
    n=len(V); L=V.sum(-1,keepdims=True)+1e-8;N=V/L
    f=h[:,:,0];q=h[:,:,1]
    K=12
    harm=f[:,:,None]*(np.arange(K,dtype='f')+1)
    ii=(harm/DF+.5).astype(np.int32).clip(0,NB-1)
    z=take(X*CEN,ii)*np.take_along_axis(mask,ii,axis=-1)
    u=np.abs(z); y=u*u/L
    v=z/np.sqrt(u*u+.00035*L+1.e-13)*(f>0)[:,:,None]
    def real(*cols):
        return np.concatenate([x for a in cols for x in (a.real,a.imag)],axis=2)
    def phasor(v):
        return real(*[v[:,:,i-1:i]*v[:,:,i-1:9-i]*np.conj(v[:,:,2*i-1:9]) for i in range(1,4)],v[:,:,1:-1]**2*np.conj(v[:,:,:-2]*v[:,:,2:]))
    p=mphase(N,sigma=6.0,pad=.00001)
    v2=v*np.exp(np.complex64(-.85j)*np.take_along_axis(p,ii,axis=2))
    d['minph']=phasor(v2)
    phi=v2[:,:,0:1]*v2[:,:,:-1]*np.conj(v2[:,:,1:]);phi0=v[:,:,0:1]*v[:,:,:-1]*np.conj(v[:,:,1:])
    a0=np.log(.0004+y[:,:,:5]);c=(a0-a0.mean(2,keepdims=True))
    d['cv']=real((c*phi0[:,:,:5]), ((a0[:,:,:1]-a0[:,:,1:2])*phi0[:,:,:4]),(c*phi[:,:,:5]))
    vs=V[:,:,:256].reshape(n,2,8,-1);e=vs.sum(-1)+1.e-10
    noise=vs**.33;tdb=np.log(e)
    ee=ndi.uniform_filter1d(tdb,5,axis=0)
    flux=ndi.maximum_filter1d(tdb,5,axis=0)-ndi.minimum_filter1d(tdb,5,axis=0)
    d['dynam']=np.concatenate([tdb,tdb-ee,flux,(vs**2).sum(-1)/(e**2),noise.mean(-1)/(e**.33)],axis=2)
    return wt,d

def observations(c,h,wt,d):
    v,t=context(c,wt,d)
    a=poolmat(np.abs(c));b=poolmat(c)
    def agg(w):
        x=a@(w[:,0]+w[:,1]);y=b@(w[:,0]-w[:,1]);return np.stack([x+y,x-y],axis=1)*.5
    r=wt*(h[:,:,0]>0)
    cnt=agg(r).clip(0);scale=agg(wt).clip(0)
    pit=(agg(r*h[:,:,0])+1)/(cnt+.00625)
    lev=(agg(wt*d['level'][:,:,0]))/(scale+.1)
    var=agg(r*h[:,:,0]**2)/(cnt+.01)-pit**2
    extra=f32(np.concatenate([pit,cnt,lev,scale,var,t[:,None]],axis=1))
    return v,extra

def capture(X,h,m,loc):
    w,d=phonic(X,h,m)
    p=loc(local7(X,h,m)[0]).reshape(-1,7)
    return w,d,p

# Fit linear maps emphasizing speaker information with between/total eigensolves
class Metric:
    def fit(self,rows):
        c={};s={}
        for (v,sig,w) in rows:
            a=w/(w.sum()+1.e-6)
            for k,x in v.items():
                x=x.astype(float); c[k]=c.get(k,0)+x.T@(x*a[:,None])
                y=(sig*a)@x; s[k]=s.get(k,0)+np.outer(y,y)
        self.data={k:(c[k]/len(rows),s[k]/len(rows)) for k in c}
        self.build()
        return self
    def build(self):
        self.proj={};self.eig={}
        for k,(c,s) in self.data.items():
            r=np.diag(np.diag(c))*.075+np.eye(len(c))*1.e-8
            u,v=sla.eigh(s,c+r)
            u=u[::-1];v=v[:,::-1]
            rank=min(18,len(c))
            self.eig[k]=u
            self.proj[k]=f32((v*u.clip(0)**.65/(1.-u.clip(0,.9))**.35)[:,:rank])


def attrkernel(v,metric):
    return {k:v[k]@w for k,w in metric.proj.items()}

def assignment(q,e,anchors):
    # Leading rank-one approximation of the rectangular matrix of predicted
    # sign products. The number of anchors is bounded for long signals.
    b=np.minimum(1,e/5)**.53;u=b[anchors]
    w=q*(b[:,None]*u)
    v,U=np.linalg.eigh(w.T@w)
    f=(q*u)@U[:,-1]
    amp=np.sqrt(((f*b)@(f*b))/(b@b+1.e-7)+1.e-8)
    f=f/amp
    level=amp/np.sqrt(u@u+.05)
    return np.tanh((1.15+1.05*level)*level**.42*f)

def kernfeat(p,i,j):
    x=f32(np.concatenate(p,axis=1));g=empty(len(i),7*len(p))
    width=np.array([q.shape[-1] for q in p],dtype='i')
    lib.kernels(*arr(x.shape[1],x,len(p),width,len(i),np.ascontiguousarray(i,dtype='i'),np.ascontiguousarray(j,dtype='i'),g.shape[1],g))
    return g

def pitchlevel(extra,i,j):
    a=extra[i];b=extra[j];cols=[]
    cols.extend(a.T);cols.extend(b.T)
    for start in (0,4):
        u=a[:,start:start+2];v=b[:,start:start+2];r=a[:,start+2:start+4];s=b[:,start+2:start+4]
        d=np.abs(u[:,:,None]-v[:,None,:]);w=np.sqrt(r[:,:,None]*s[:,None,:])
        for y in (d,w,d*w):
            cols.extend(y.reshape(-1,4).T)
            cols.append(y[:,0,0]+y[:,1,1]-y[:,0,1]-y[:,1,0])
        cols.extend([(u[:,0]-u[:,1])*(v[:,0]-v[:,1]),(r[:,0]-r[:,1])*(s[:,0]-s[:,1])])
    return f32(np.stack(cols,axis=1))


class Group3:
    # Only couple nearby slots to form the local summaries. Use variance
    # ratios in signed contrast space, learned from training mixtures,
    # to emphasize attributes which best retain speaker information.
    k=24
    tau=12
    ex=1.5
    def __init__(self,model):
        self.loc=model
    def link(self,X,h,m,pooling=None):
        tau,ex,weight=pooling if pooling is not None else (self.tau,self.ex,1.)
        wt,d,p=capture(X,h,m,self.loc)
        c=chain(p,k=self.k)
        r=f32(np.exp(-.5*(np.arange(-self.k,self.k+1)/tau)**2))
        c=np.sign(c)*(abs(c)**ex)*r
        return observations(c,h,wt**weight,d)
    def compare(self,v,extra,i,j):
        p=attrkernel(v,self.metric)
        return np.column_stack([kernfeat(list(p.values()),i,j),pitchlevel(extra,i,j)])
    def estimate(self,X,h,m,pooling=None):
        v,t=self.link(X,h,m,pooling);n=len(X)
        anchors=np.unique(np.linspace(min(1,n-1),n-1,max(1,min(44,n//9))).astype(np.int32))
        i=np.repeat(np.arange(n),len(anchors));j=np.tile(anchors,n)
        q=empty(len(i))
        for start in range(0,len(i),45000):
            sl=slice(start,start+45000)
            q[sl]=self.rel(self.compare(v,t,i[sl],j[sl]))
        return assignment(q.reshape(n,-1),np.sum(np.abs(X)**2,axis=-1),anchors)
