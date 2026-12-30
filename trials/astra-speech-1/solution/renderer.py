"""Estimate both components of a complex difference mask.

Use the preliminary separation as context for auxiliary pitch tracks,
within-recording harmonic phase and amplitude summaries, and estimates of
activity and interference at several scales. All are per-recording.
"""
from pipeline import *

def phasedata(x,wave,a=None,b=None):
    a=xa(x) if a is None else a;b=xa(wave) if b is None else b
    full=np.stack(a+b,axis=-1)
    small=np.stack(analysis(x)+analysis(wave),axis=-1)
    return full,small

def target2(S,X,diff,z):
    s=S[:,0]-S[:,1]; d=(s*np.conj(X))
    w=(np.abs(S)**2).sum(axis=1)
    sd=np.sign(np.real((s*np.conj(diff)).sum()))
    sg=sd*np.where(z<0,-1,1).astype('f')
    return d/(.88*np.abs(X)**2+.12*w+1.e-8)*sg[:,None]
def tracks(X,D,h,z):
    f=empty(len(h),2,5);g=empty(len(h),2,5,156)
    k=lib.postfeat(*arr(len(h),X,D,h,z,f,g));return f,g[:,:,:,:k]

def track_target(f,S,diff):
    cf=refpitches(S)
    if np.sum(((S[:,0]-S[:,1])*np.conj(diff)).real)<0:cf=cf[:,::-1]
    u=np.abs(f-cf[:,:,0,None])/(1.65+.016*cf[:,:,0,None]);
    return np.exp(-.5*np.maximum(0,u-.75)**2)*cleanprob(cf)[:,:,None]

def reanalyze(raw):
    x,X,h,m,z=raw
    wave=istft(X*np.clip(m*1.3,-1,1)*z[:,None],len(x))
    a=xa(x);b=xa(wave)
    f,g=tracks(a[0],b[0],h,z)
    prob=model.post(g)
    p=empty(len(z),2,2)
    lib.postdecode(*arr(len(z),f,prob,p))
    phases=phasedata(x,wave,a,b)
    return a,b,h,m,z,p,phases

def rendfeats(data,ix):
    a,b,h,m,z,p,phases=data
    n=len(h)
    re=empty(len(ix),425);im=empty(len(ix),214)
    lib.ref_feats(*arr(n,*a,b[0],h,m,z,len(ix),ix,re))
    lib.hrec(*arr(n,a[0],b[0],a[1],p,z,len(ix),ix,re))
    lib.phase_feats(*arr(n,*phases,h,m,z,len(ix),ix,im))
    lib.copycols(*arr(len(ix),re,im))
    return re,im

def rtrain2(path):
    data=reanalyze(base(path))
    a,b,h,m,z,p,phases=data
    S=np.stack([xa(source(path,k),480,False) for k in (1,2)],axis=1)
    allmag=np.abs(a[0]).ravel();dist=allmag**1.14+.001
    rng=np.random.default_rng(773)
    ix=rng.choice(len(dist),size=len(z)*13,p=dist/dist.sum()).astype('i');ix.sort()
    re,im=rendfeats(data,ix)
    tg=target2(S,a[0],b[0],z).ravel()[ix]
    t_real=ftarget(S,a[0],b[0],z).ravel()[ix]
    return re,im,t_real,tg.imag.clip(-1.34,1.34),allmag[ix]+.04

def featrain(path):
    re,im,*t=rtrain2(path)
    return (Forest.encode(re,thrr),Forest.encode(im,thri),*t)

def trainrenderer(paths):
    # For this wide feature set, bin as we go using empirical cut points
    # from the beginning of this training subset to bound memory.
    global thrr,thri
    log('collecting final features')
    samples=training(rtrain2,paths[:14])
    rng=np.random.default_rng(81344)
    thrr=Forest.cuts(np.concatenate([s[0] for s in samples]),rng)
    thri=Forest.cuts(np.concatenate([s[1] for s in samples]),rng)
    binned=[(Forest.encode(r,thrr),Forest.encode(i,thri),*t) for r,i,*t in samples]
    del samples
    binned.extend(training(featrain,paths[14:]))
    re,im,yr,yi,w=map(np.concatenate,zip(*binned))
    del binned
    log('fit masks',re.shape,im.shape)
    model.real=Forest().grow(re,thrr,yr,w**.35,ntrees=48,mtry=50,take=620000,minleaf=17,maxdepth=21)
    del re
    model.imag=Forest().grow(im,thri,yi,w**.6,ntrees=43,mtry=37,take=590000,minleaf=36,maxdepth=19)
    log('fit completed')

def posttrain(path):
    x,X,h,m,z=base(path)
    d=X*np.clip(m*1.3,-1,1)*z[:,None]
    wave=istft(d,len(x));s=cleanrefs(path)
    f,g=tracks(xa(x,480,False),xa(wave,480,False),h,z)
    y=track_target(f,s,d)
    return g.reshape(y.size,-1).copy(),y.ravel()

base=model.base

def fitfinal():
    log('fit auxiliary tracker')
    model.post=fitforest(posttrain,trainpaths[1160:1250],ntrees=32,mtry=22,take=305000,maxdepth=17,minleaf=23)
    trainrenderer(trainpaths[1250:1460])

def outspec(data,th=.0065):
    a,b,h,m,z,p,phases=data;X=a[0]
    # Very quiet bins use the first-pass estimates
    mag=np.abs(X);ix=np.flatnonzero(mag>th*16*np.sqrt(np.mean(mag*mag))).astype('i')
    out=b[0].copy().ravel();ri=np.zeros_like(out)
    for start in range(0,len(ix),64000):
        ii=ix[start:start+64000]
        re,im=rendfeats(data,ii)
        s=np.where(z[ii//NB]<0,-1,1).astype('f')
        ri[ii]=s*(model.real(re)+1j*model.imag(im))
        out[ii]=0
    return out.reshape(X.shape),ri.reshape(X.shape)

def calibrated(x,data,rest,mask):
    # Debias shrinkage towards the first-pass estimates. These calibration
    # and mixing hyperparameters were selected on labeled dev mixtures.
    a,b,h,m,z,p,_=data
    r=mask.real
    low=(np.arange(NB)<=4).astype('f')[None,:]
    g=1.46+.20*(1.-abs(r))-.14*low
    t=2.+.22*(np.abs(mask.imag)*10).clip(0,3)**2*.4 - .52*np.abs(a[0]).clip(0,1)-.36*p[:,:,1].min(-1)[:,None]
    spec=a[0]*(r*g+1j*(t+.28*(1-abs(r)))*mask.imag)+1.25*rest-.46*b[0]
    return xs(spec,len(x))

def render(raw):
    d=reanalyze(raw)
    return calibrated(raw[0],d,*outspec(d))
