"""Transport and conditional distributions for VIL nowcasting.

C++ routines do cost volumes, trajectory patch comparisons, interpolation, and
histogram random forests. NumPy / OpenCV build image and vector-field features.
The ridge fit of motion uses a separate response (shifts of textured patches)
from the forest fit (all six exceedances plus VIL), both derived on the fly.
"""
import sys, os, time, glob, tempfile
import multiprocessing as mp
import numpy as np

TH=np.array([16,74,133,160,181,219],np.int32)
def files(ds):return sorted(glob.glob('/data/'+ds+'/input/*.npy'))
def target(f):return np.load(f.replace('/input/','/target/'))

# ---- Native interface and image operations ----
import cv2,ctypes,os,numpy as np
from ctypes import c_int,c_float,c_void_p
cv2.setNumThreads(0)
lib=ctypes.CDLL('./lib.so')
def P(*args):return [c_void_p(a.ctypes.data) for a in args]
def flow(video,lags=[1,2,3,4,6],mults=[1,1,1,2,3],weights=[.24,.24,.24,.17,.11],penalties=[.06,.01,.00055],power=1,cut=0,individual=False,speed=11):
    n=len(lags);res=np.empty((1+int(individual)*n,3,48,48,3),np.float32)
    opts=[np.array(a,t) for a,t in zip([lags,mults,weights,penalties],[np.int32,np.int32,np.float32,np.float32])]
    assert video.flags.c_contiguous and video.dtype=='uint8' and video.shape[1:]==(384,384)
    lib.flow(*P(video[-1],res),n,*P(*opts),c_float(power),c_float(cut),int(individual),c_float(speed))
    return res if individual else res[0]
coords=np.mgrid[:384,:384][::-1].transpose(1,2,0).astype(np.float32)
coords=np.ascontiguousarray(coords)
def remap(a,pos):return cv2.remap(a,pos,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def blur(a,s):return cv2.GaussianBlur(a,(0,0),s) if s>0 else a
def upscale(f):return cv2.resize(f,(384,384),interpolation=cv2.INTER_LINEAR)
for _fun in ('sample2','flow','search','fit','pf'):
    getattr(lib,_fun).restype=None

# ---- Multiscale image stacks and sampling at forecast origins ----

def avg(a,r):
    if r<=0:return a
    return cv2.blur(a,(2*r+1,2*r+1),borderType=cv2.BORDER_REPLICATE)
def gauss(x,s):
    if s<=0:return x
    if s<3:return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REPLICATE)
    r=int(s);return avg(avg(avg(x,r),max(1,r-1)),round(s-.5))
def sta(mean,m2):return np.sqrt(np.maximum(0,m2-mean*mean))
def maximum(x,r):return cv2.dilate(x,np.ones((2*r+1,)*2,'u1'))
def vecmag(v):return np.hypot(v[...,0],v[...,1])
def vecdot(a,b):return (a*b).sum(axis=-1)
def flat(x):return x.reshape((-1,2))

def pointers(fields):
    assert all(a.shape==(384,384) and a.flags.c_contiguous and a.dtype==np.float32 for a in fields)
    return np.array([a.ctypes.data for a in fields],np.uintp)
def sample(xy,fields):
    ptr=pointers(fields);out=np.empty((len(fields),len(xy)),'f');assert xy.dtype==np.float32 and xy.flags.c_contiguous
    lib.sample2(len(xy),len(ptr),*P(xy,ptr),c_void_p(0),c_float(0),*P(out),len(xy))
    return out
class Pyramid:
    def __init__(self,fields):
        self.scales=np.log2([.68,1.35,2.7,5.2,10,19,36]);self.names=list(fields)
        self.ims=[[gauss(x,2**s) for x in fields.values()] for s in self.scales]
        self.ptrs=[pointers(x) for x in self.ims]
    def get(self,xy,slices,sdev,nf=None):
        nf=nf or len(self.names);out=np.empty((nf,len(xy)),'f')
        assert xy.dtype==np.float32 and xy.flags.c_contiguous
        for t,i,j in slices:
            z=np.log2(sdev(t));k=np.searchsorted(self.scales,z).clip(1,len(self.scales)-1)
            r=((z-self.scales[k-1])/(self.scales[k]-self.scales[k-1])).clip(0,1)
            lib.sample2(j-i,nf,*P(xy[i:],self.ptrs[k-1],self.ptrs[k]),c_float(r),*P(out[:,i:]),len(xy))
        return dict(zip(self.names,out))
class Features:
    def __init__(self): self.fs={}
    def a(self,k,v,b=1,o=0):
        if b!=1 or o!=0:v=v*b+o
        self.fs[k]=cv2.convertScaleAbs(v.clip(0,255)).reshape(-1) if len(v)>0 else np.empty(0,'u1')
    def add(self,p,d):
        for k,v in d.items():self.a(p+k,v)
    def db(self):return np.array(list(self.fs.values()),'u1').T.copy()

def motion(x):
    a=flow(x,lags=[1,2,3,4],mults=[1,1,1,2],weights=[.32,.34,.23,.11],penalties=[.04,.008,.0005],power=.96,individual=True)
    b=flow(x,lags=[1,2,3,4],mults=[1,1,1,2],weights=[.32,.32,.23,.13],penalties=[.04,.009,.0006],power=2.7,individual=True)
    strength=cv2.resize(x[-1].astype('f'),(48,48),interpolation=cv2.INTER_AREA)
    power=(gauss(strength,1.4)/180).clip(0,1)[:,:,None]
    def mix(f,q=.66):return f[0]*q+f[1]*(1-q)
    g=mix(a[0]);c=mix(b[0]);m=g+(c-g)*power*.57
    # weighted toward short-term displacement
    s=mix(.53*a[1]+.47*a[2],.8);l=mix(.5*(a[3]+a[4]),.34)
    return dict(g=g,c=c,m=m,s=s,l=l,broad=a[0,2]),(a,b)

class Forecaster:
    def __init__(self,history,verbose=False):
        H=history;self.start=time.time();self.verbose=verbose
        log=self.log
        fields,raw=self.setup(H);self.fields=fields
        x=self.x=H[-1].astype('f'); x2=x*x
        log('motion')
        m=upscale(gauss(fields['m'],.88))[...,:2].copy()
        vs=[m]*12
        vs=self.history_motion(vs)
        past=[remap(H[-k-1].astype('f'),coords-v*k) for k,v in enumerate(vs,1)]
        x1=past[0];p2=(past[1]+past[2])*.5;p5=np.mean(past[3:7],axis=0);p10=np.mean(past[7:],axis=0)
        xt=(x+x1+p2)/3
        pmax=np.maximum(x1,np.maximum(past[1],past[2]));pmin=np.minimum(x1,np.minimum(past[1],past[2]))
        d1=x-x1; d2=x-p2; d5=xt-p5
        # soft coverage and means on multiple uncertainty scales
        soft={'x':x}
        for i,(mu,w) in enumerate(zip(TH,[10,14,14,13,12,12])):
            soft[f'h{i}']=((x-(mu-.5-w))*(255./(2*w))).clip(0,255)
        soft.update(square=x2,p1=x1,p2=p2,p5=p5,peak=pmax,md2=abs(d2),md1=abs(d1))
        self.more(H,past,soft)
        self.pyr=Pyramid(soft);log('pyramid')
        main={};self.main=main
        # maps stored as name -> (2d float field, scale, offset) for uint8 quantization
        def add(k,z,b=1,o=0):main[k]=(np.ascontiguousarray(z,dtype='f'),b,o)
        add('x',x);add('x1',x1); add('x2',p2);add('max',pmax);add('min',pmin)
        speed=vecmag(m);m1=m/(speed[...,None]+.6)
        add('vx',m[...,0],10,116);add('vy',m[...,1],10,116);add('speed',speed,17)
        for key,v in fields.items():
            u=upscale(gauss(v,1));add('conf'+key,u[...,2],235,12)
            if key!='m':add('delta'+key,vecmag(u[...,:2]-m),40)
        u=upscale(gauss(fields['m'],2))
        div=cv2.Sobel(u[:,:,0],cv2.CV_32F,1,0)+cv2.Sobel(u[:,:,1],cv2.CV_32F,0,1)
        curl=cv2.Sobel(u[:,:,1],cv2.CV_32F,1,0)-cv2.Sobel(u[:,:,0],cv2.CV_32F,0,1)
        add('div',div,180,127);add('curl',curl,180,127)
        for w in (1,2,4,8,16,32,60):
            e=gauss(x,w);add(f'm{w}',e)
            if w>=2:add(f'std{w}',sta(e,gauss(x2,w)),2.4)
            if w in (2,4,8,16,32):add(f'hi{w}',maximum(x,w))
            if w in (2,5,8,32):
                add(f'mad{w}',gauss(abs(d2),w),2); add(f'ptmax{w}',gauss(pmax,w));add(f'pdiff{w}',gauss(d1,w),2,128)
                add(f'old{w}',gauss(p5,w));add(f'trend{w}',gauss(d5,w),1.6,128)
                add(f'older{w}',gauss(p10,w));add(f'trend2{w}',gauss(xt-p10,w),1.4,128)
            if w in (2,8,16,32):
                dx=cv2.Sobel(e,cv2.CV_32F,1,0)*(.125*w);dy=cv2.Sobel(e,cv2.CV_32F,0,1)*(.125*w)
                add(f'grad{w}',np.hypot(dx,dy),3);add(f'along{w}',m1[...,0]*dx+m1[...,1]*dy,1.8,128);add(f'cross{w}',m1[...,1]*dx-m1[...,0]*dy,1.8,128)
            if w in (8,32):
                for i in range(len(TH)):
                    add(f'density{i}_{w}',gauss(soft[f'h{i}'],w))
        self.static=dict(x=x,mean=H.mean(0,dtype='f'),old=np.mean(H[:6],axis=0,dtype='f'),timevar=H.std(0,dtype='f')*2.5,
                   near=gauss(x,4),wide=gauss(x,20),trend=gauss(x-H[:7].mean(0,dtype='f'),16)+128)
        log('maps')
    def log(self,k):
        if self.verbose:print(k,round(time.time()-self.start,3),flush=True)
    def batch(self,times,y=None,prob=1.,rng=None):
        paths=[];labels=[];slices=[];leads=[];n=0
        for t in times:
            path,ix=self.paths(t,prob if y is not None else None,rng)
            if y is not None: labels.append(y[t-1].ravel()[ix])
            paths.append(path);size=len(path['m']);slices.append((t,n,n+size));leads.append(np.full(size,t,'f'));n+=size
        pos={k:np.concatenate([p[k] for p in paths],axis=0) for k in paths[0]};pm=pos['m'];t=np.concatenate(leads)
        self.log('paths '+str(n));z=Features();z.a('lead',t,16)
        z.a('outside',-np.minimum(pm,383-pm).min(axis=1),1.5,127)
        def at(fields,p,prefix):
            vs=sample(p,list(fields.values()))
            for k,v in zip(fields,vs):z.a(prefix+k,v)
        at(self.static,pos['p'],'fixed_')
        ms=sample(pm,[v[0] for v in self.main.values()])
        for (k,(_,b,o)),v in zip(self.main.items(),ms):z.a(k,v,b,o)
        del ms
        self.log('fixed')
        def dev(t):return .37+.81*t
        def wide(t):return 1.05+1.95*t
        def narrow(t):return .17+.464*t
        for prefix,fn in [('n_',narrow),('m_',dev),('w_',wide)]:
            r=self.pyr.get(pm,slices,fn);u=r['x'];z.a(prefix+'std',sta(u,r.pop('square')),2.4)
            z.add(prefix,r);z.a(prefix+'d2',u-r['p2'],1.8,128);z.a(prefix+'d1',u-r['p1'],1.8,128);z.a(prefix+'d5',u-r['p5'],1.6,128)
            if prefix=='m_':main=r
        self.log('adaptive')
        rs=[main]
        for pf in ['g','c','s','l','e']:
            p=pos[pf]
            r=self.pyr.get(p,slices,dev,7);rs.append(r)
            z.add(pf+'_',r);z.a(pf+'_xd',r['x']-main['x'],2,128)
            if pf in ('c','g'):z.a(pf+'_raw',sample(p,[self.x])[0])
        for k in rs[1]:z.a('ens_'+k,sum(r[k] for r in rs)/len(rs))
        z.a('ens_std',np.std([r['x'] for r in rs],axis=0),4.)
        self.log('multi')
        self.extra(z,pos,t,slices,main)
        if y is not None:z.a('target',np.concatenate(labels))
        r=z.db();self.log('complete '+str(r.shape));return r,list(z.fs)

# ---- Patch matches and weighted linear prediction of velocity ----
TIMES=[1,2,4,7,11]
HPAIRS=[(0,-k) for k in [1,2,3,4,6,9]]+[(-1,-2),(-1,-4),(-2,-6)]
YPAIRS=[(0,t) for t in TIMES]

def search(x,prior,pairs):
    pairs=np.array(pairs,np.int32);assert x.flags.c_contiguous and x.dtype==np.uint8 and prior.flags.c_contiguous and prior.dtype==np.float32
    data=np.empty((len(pairs),2,48,48,3),'f')
    lib.search(*P(x),len(x),*P(prior,pairs),len(pairs),*P(data))
    return data

def make(history,labels=None):
    fields,raw=motion(history)
    prior=gauss(fields['m'],.93)
    data=search(history,prior,HPAIRS)

    resp=search(np.concatenate([history,labels]),prior,YPAIRS) if labels is not None else None
    return fields,raw,data,resp

def cache_event(args):
    f,path,i=args;x=np.ascontiguousarray(np.load(f));y=target(f);t=time.time()
    fields,raw,data,resp=make(x,y)
    a=cv2.resize(x[-1],(48,48),interpolation=cv2.INTER_AREA).astype('f')
    st=np.stack([a,cv2.resize(maximum(x[-1],6),(48,48)).astype('f'),cv2.resize(x[-1].astype('f')**2,(48,48),interpolation=cv2.INTER_AREA)])
    np.savez(path+f'/{i}.npz',a=st,base=np.stack([*fields.values()]),raw=np.stack(raw),data=data,resp=resp)
    return time.time()-t

def cache(path,n,ds='train',lo=0):
    os.makedirs(path,exist_ok=True);ff=files(ds);t=time.time()
    with mp.Pool(4) as pool:
        for j,dt in enumerate(pool.imap(cache_event,[(ff[i],path,i) for i in range(lo,n)]),1):
            if j%16==0:print(path,'cached',j,'time',round(time.time()-t,1),round(dt,2),flush=True)


def sums(z):return np.sum(z,axis=-1)
def direction(v,lim=1.):return v/np.sqrt(1.+sums(v*v)/lim**2)[...,None]
def sm(z,s):return gauss(z,s)
def rotate(z):return np.stack([-z[...,1],z[...,0]],-1)
def diff(z):return cv2.Sobel(z,cv2.CV_32F,1,0)*.125,cv2.Sobel(z,cv2.CV_32F,0,1)*.125

def covariates(base,raw,data,st,mode=1):
    g,c,m,short,long,broad=base
    p=sm(m,.93)[...,:2];a,h,a2=st
    f={}
    # match details on different space/time scales
    for k,v in zip(['g','c','m','s','l','b'],base):
        d=direction(v[...,:2]-p,2.5)
        if k not in ['s','l']:f[k]=d
        f[k+'a']=sm(d,1.45)
    for ch,tg in enumerate(('L','H')):
        # spatial coherence of velocities
        ds=[]
        for j,x in enumerate(data[:,ch]):
            d=direction(x[...,:2]-p,2.3);q=x[...,2:3].clip(0,1)
            dz=d*q
            ds.append(dz)
            if j<4:f[f'{tg}{j}']=dz
            if j<6 or j==7:f[f'{tg}{j}s']=sm(dz,1.48)
            if j<3:f[f'{tg}{j}b']=sm(dz,3.6)
        if mode>0:
            for tag,d in zip('ABC',[(ds[0]+ds[1]+ds[2])/3,(ds[3]+ds[4]+ds[5])/3,(ds[6]+ds[7]+ds[8])/3]):
                f[tg+tag+'r']=rotate(sm(d,2))
                f[tg+tag+'l']=sm(d,4)
            for l in range(3):
                f[tg+f'f{l}']=sm(direction(raw[ch,0,l,...,:2]-p,2),1.1)
    f['pv']=p/4;f['pr']=rotate(p)/4
    if mode>0:
        f['unit']=direction(p,3)*.5;f['unitr']=rotate(f['unit'])
        for sig in (0,2,5):
            tag=str(sig)
            dx,dy=diff(sm(p,sig)); dv=dx*p[...,0:1]+dy*p[...,1:2]
            f['adv'+tag]=direction(dv*.5)
            f['offset'+tag]=direction(sm(p,1.5+sig)-p,1.7)
            grad=np.stack(diff(sm(a,sig)),-1)/30
            f['gr'+tag]=direction(grad,2)
            f['grr'+tag]=rotate(f['gr'+tag])
    return p,np.stack(list(f.values()),-1),list(f)

def regdata(q,mode):
    p,x,names=covariates(q['base'],q['raw'],q['data'],q['a'],mode)
    y=q['resp'];a,h,a2=q['a'];r=y[...,2]
    # response velocity increments relative to consensus. weight informative templates
    low=((h-9)*.018).clip(0,1)*(.5+.5*((a-10)*.03).clip(0,1))
    high=((h-115)/100).clip(.0,1)**1.6
    z=np.stack([low,high])
    w=(np.maximum(r,0)**2*z)
    yy=y[...,:2]-p
    return x,yy,w,p,names

def gram(q,mode):
    x,y,w,p,names=regdata(q,mode)
    d=x.shape[-1];x=x.reshape(-1,d);out=[]
    for yi,wi in zip(y.reshape(-1,x.shape[0]),w.reshape(-1,x.shape[0]//2)):
        xx=np.column_stack([x,yi]);prod=xx.T@(xx*np.repeat(wi,2)[:,None]);out.append(prod)
    return np.stack(out),w.sum((2,3)).reshape(-1),names

def ridge(normal,n,alpha=.005):
    coef=[];gain=[]
    for a,r in zip(normal,n):
        b=a[:-1,:-1];z=a[:-1,-1];w=np.linalg.solve(b+np.eye(len(z))*alpha*r,z);coef.append(w)
        gain.append(1-(a[-1,-1]-z@w)/a[-1,-1])
    return np.float32(coef).reshape(len(TIMES),2,-1),np.array(gain).reshape(-1,2)

def aggregate(path,count,mode):
    mat=0;size=0
    for i in range(count):
        with np.load(path+'/'+str(i)+'.npz') as q:g,n,names=gram(q,mode)
        mat=mat+g.astype(np.float64);size=size+n.astype(np.float64)
    return mat,size,names

def predict_motion(beta,base,raw,data,st,mode=1):
    p,x,names=covariates(base,raw,data,st,mode)
    y=(x.reshape(-1,len(names)) @ beta.reshape(-1,len(names)).T).T
    return np.ascontiguousarray(y.reshape(len(TIMES),2,48,48,2)+p)



# ---- Semi-Lagrangian transport and storm features ----
def interp(t,vals):
    j=np.clip(np.searchsorted(TIMES,t),1,len(TIMES)-1);a=np.clip((t-TIMES[j-1])/(TIMES[j]-TIMES[j-1]),0,1)
    return vals[j-1]*(1-a)+vals[j]*a

def source(v,t,f=.68):
    v=upscale(v);return coords-remap(v,coords-v*(t*f))*t

def splat(vel,t,weight=None,sig=.84,mix=.12,prog=.96):
    # scatter coarse grid vectors to an advected grid
    v=cv2.resize(vel,(96,96));p=np.mgrid[:96,:96][::-1].transpose(1,2,0)+v*(t*prog/4);p=p.clip(-31,126)+32
    x,y=p.transpose(2,0,1);ix=np.int32(x);iy=np.int32(y);dx=x-ix;dy=y-iy
    ix=(ix+iy*160).ravel();d=dx.ravel();e=dy.ravel()
    w=cv2.resize(weight,(96,96)).ravel() if weight is not None else np.ones(len(d),'f'); d0=w*(1-d);d1=w*d
    out=[]
    for z in [np.ones(len(d),'f'),v[...,0].ravel(),v[...,1].ravel()]:
        a=np.zeros(160**2,'d');u=z*d0;r=z*d1
        for o,q in [(0,u*(1-e)),(1,r*(1-e)),(160,u*e),(161,r*e)]:a+=np.bincount(ix+o,weights=q,minlength=len(a))
        out.append(gauss(np.float32(a.reshape(160,160)),sig*2)[32:128,32:128])
    wt=out[0][...,None];u=np.stack(out[1:],-1)
    fallback=remap(v*1,np.ascontiguousarray(np.mgrid[:96,:96][::-1].transpose(1,2,0).astype('f')-v*(t*.14)))
    ve=(u+mix*fallback)/(wt+mix)
    return coords-upscale(ve)*t


def down(x):return cv2.resize(np.float32(x),(48,48),interpolation=cv2.INTER_AREA)
def state(H):
    x=H[-1].astype('f');return np.stack([np.rint(down(x)),cv2.resize(maximum(x,6),(48,48)),down(x*x)])

class Storm(Forecaster):
    def __init__(self,history,verbose=False,cache=None,beta=None,ex=1):
        self.cache=cache;self.beta=beta;self.ex=ex
        super().__init__(history,verbose)
    def setup(self,H):
        if self.cache is None:
            fields,raw=motion(H);data=search(H,gauss(fields['m'],.93),HPAIRS)
            base=np.stack(list(fields.values()));st=state(H)
        else:
            with np.load(self.cache) as q:
                base,raw,st,data=q['base'],q['raw'],q['a'],q['data']
            fields=dict(zip(['g','c','m','s','l','broad'],base))
        self.st=st;self.data=data;self.fields=fields
        self.pv=predict_motion(self.beta,base,np.stack(raw),data,st)
        return fields,raw
    def history_motion(self,vs):
        power=((self.st[0]-70)/100).clip(0,1)[...,None]

        v=[]
        for a,b in self.data[:6]:
            v.append(gauss(a[...,:2]+.62*power*(b[...,:2]-a[...,:2]),.66))
        self.recent=v
        for j,idx in enumerate([0,1,2,3,3.5,4,4.333,4.667,5,5,5,5]):
            a=int(idx);f=idx-a;vs[j]=upscale(v[a]*(1-f)+v[min(a+1,5)]*f)
        return vs
    def paths(self,t,prob=None,rng=None):
        def vel(k,s):return gauss(self.fields[k],s)[...,:2]
        # advection from source to destination by anisotropy between convective and background velocities
        v=interp(t,self.pv);a=self.st[0];wt=.12+(a/100)**4
        q=(a/160).clip(0,1)[:,:,None]
        vm=v[0]+.88*q*(v[1]-v[0]);sig=.71+.073*t
        pm=splat(vm,t,.75+.6*wt,sig,.13)
        if prob is None:ix=slice(None)
        else:
            sev=np.maximum(remap(self.x,pm),remap(self.main['m8'][0],pm))
            idx=np.searchsorted(np.float32([10,55,110,144,175,205]),sev)
            chance=np.float32([.0015,.006,.015,.034,.062,.15,.37])[idx]
            ix=np.flatnonzero(rng.random(sev.shape,dtype='f')<chance*prob)
        pg=splat(v[0],t,None,sig,.18)
        pc=splat(v[1],t,wt,.79+.087*t,.17)
        pbase=source(vel('m',.68+.083*t),t)
        ps=source(vel('s',.86+.081*t),t,.85)
        pl=source(vel('l',1.1+.12*t),t,.5)
        paths={'m':pm,'g':pg,'c':pc,'p':coords,'e':pbase,'s':ps,'l':pl}
        return {k:flat(p)[ix] for k,p in paths.items()},ix
    def more(self,H,past,soft):
        self.details={};self.addp=None
        if not self.ex:return
        x=self.x;x1=past[0];x3=(past[1]+past[2]+past[3])/3
        def add(k,z,b=1,o=0):self.details[k]=np.ascontiguousarray(z*b+o,dtype='f')
        # lagrangian stability, wind confidence
        pv=self.pv
        speed=gauss(self.fields['m'],.93)[...,:2]
        for j in [0,1]:
            v=self.data[:,j]
            for t in (1,2,4,6):
                i=[1,2,3,4,6,9].index(t);c=v[i,:,:,2];add(f'corr{j}_{t}',upscale(gauss(c,1.6)),230,12)
            vv=np.concatenate([v[:4,:,:,:2],v[6:,:,:,:2]])
            z=(vv-speed)**2;z=np.minimum(sums(z),9).mean(0)
            add(f'vary{j}',upscale(gauss(z,2)),64)
            add(f'mvar{j}',upscale(gauss(vecmag(pv[-1,j]-pv[0,j]),1.5)),95)
        # texture over time for strong echoes; extent, local peaks and growth
        for r in (5,13,29):
            z0=maximum(x,r);z1=maximum(x1,r);z3=(maximum(past[1],r)+maximum(past[2],r)+maximum(past[3],r))/3
            add(f'maxhist{r}',(z1+z3)/2);add(f'maxtr{r}',z0-z3,1.7,128)
            lo=cv2.erode(x,np.ones((2*r+1,)*2,'u1'))
            add(f'range{r}',z0-lo)
            add(f'hires{r}',gauss(abs(x-gauss(x,1.25)),r),10)
            add(f'shape{r}',gauss(abs(x-gauss(x,4)),r),5)
            add(f'noise{r}',gauss(abs(x1-x3),r),3)
        for r in (6,20,48):
            m=gauss(x,r);n=gauss(x3,r);c=gauss(x*x3,r)-m*n
            cr=c/(np.sqrt(np.maximum(gauss(x*x,r)-m*m,0)*np.maximum(gauss(x3*x3,r)-n*n,0))+25)
            add(f'coh{r}',cr,170,70)
        # short-time linear prediction
        forecast=(x+.47*(x-x1)+.14*(x-x3)).clip(0,255)
        ds={'linear':forecast,'pastavg':.52*x+.24*x1+.24*x3}
        for i,(mu,w) in enumerate(zip(TH,[11,14,15,14,14,14])):
            def mask(a):return ((a-(mu-.5-w))*(255./(2*w))).clip(0,255)
            ds[f'trendy{i}']=mask(forecast)
            m=soft[f'h{i}'];a=mask(x1);b=(mask(past[1])+mask(past[2])+mask(past[3]))/3
            ds[f'prior{i}']=.42*a+.58*b
            if i>=1:
                r=22;u=gauss(m,r);v=gauss(b,r);z=gauss((m*b)/255,r)
                # hindcast Dice and growth
                add(f'survive{i}',(z*2+1)/(u+v+6),248)
                add(f'growth{i}',(u-v)/(u+v+13),126,128)
        self.addp=Pyramid(ds)
    def extra(self,z,pos,t,slices,main):
        if not self.ex:return
        pm=pos['m'];m=sample(pm,list(self.details.values()))
        for k,v in zip(self.details,m):z.a(k,v)
        del m
        u=self.addp.get(pm,slices,lambda t:.3+.74*t)
        z.add('dyn_',u)
        for i in range(6):z.a('chg'+str(i),main['h'+str(i)]-u['prior'+str(i)],.6,128)

# ---- Local historical forecasting skill and dynamical priors ----

# Projection onto approximately Lagrangian coordinates at a past time. Estimate predictability
# and the response to an earlier extrapolation inside local neighborhoods.
def hindcast(H,st,data,recent):
    a=st[0];wt=(a[...,None]/160).clip(0,1)
    def mask(x,mu,w):return ((x-(mu-.5-w))*(1./(2*w))).clip(0,1)
    def loc(x):return cv2.resize(np.float32(x),(96,96),interpolation=cv2.INTER_AREA)
    def smooth(x):return gauss(x,9)
    # older motion, slightly shrunk to long-term velocity
    z=loc(H[-1]);x=H[-1].astype('f');past=[]
    for kp,ki,did in [(2,1,7),(4,3,8),(6,4,8)]:
        u,g=data[did]
        v=.55*gauss(u[...,:2]+.55*wt*(g[...,:2]-u[...,:2]),1.4)+.45*gauss(recent[ki],1.1)
        past.append(remap(H[-1-kp].astype('f'),coords-upscale(v)*kp))
    results={}
    for i,(mu,width) in enumerate(zip(TH,[10,14,13,13,13,12])):
        main=loc(mask(x,mu,width));q=[loc(mask(old,mu,width)) for old in past]
        earlier=[gauss(a,s) for a,s in zip(q,(.62,.94,1.3))]
        # average conditional moments over lags
        u=smooth(main);v=smooth(sum(earlier)/3);m2=smooth(sum([b*b for b in earlier])/3)
        cy=smooth(main*(sum(earlier)/3));var=(m2-v*v).clip(0,1)
        slope=(cy-u*v+.004)/(var+.008)
        # pooled Dice skill and local growth in current Lagrangian frame
        denom=(u+v+.037)
        skill=(2*cy+.012)/denom;growth=(u-v)/denom
        # volatility of prior motion and intensity
        spread=np.sqrt(np.maximum(0,smooth((q[0]-q[2])**2)))
        results.update({f'hs{i}':skill, f'ht{i}':slope,f'hg{i}':growth,f'hv{i}':v,f'hu{i}':u,f'hz{i}':spread})
    return {k:upscale(v) for k,v in results.items()}

class Dynamics(Storm):
    def more(self,H,past,soft):
        super().more(H,past,soft)
        x=self.x;self.hh=hindcast(H,self.st,self.data,self.recent)
        self.rel={}
        def add(k,x,b=1,o=0):self.rel[k]=np.ascontiguousarray(np.float32(x*b+o))
        # directional motion and morphology
        a=self.fields;p=self.pv
        v=gauss(a['m'],.9)[...,:2];b=gauss(a['broad'],2)[...,:2];w=gauss(v,4)
        vec=[v-w,v-b,p[2,1]-p[2,0],p[0,0]-p[3,0],gauss(self.recent[0]-self.recent[3],1.5)]
        u=direction(v,2.5)*.5
        for i,q in enumerate(vec):
            add(f'ua{i}',upscale(sums(q*u)),55,128);add(f'uc{i}',upscale(sums(q*rotate(u))),55,128)
        for r in [1,4]:
            dx,dy=diff(gauss(v,r))
            add('di'+str(r),upscale(dx[...,0]+dy[...,1]),190*r,128)
            add('shear'+str(r),upscale(np.sqrt((dx[...,0]-dy[...,1])**2+(dx[...,1]+dy[...,0])**2)),210*r)
        gg=down(x);bgrad=direction(np.stack(diff(gauss(gg,2.5)),-1)/12,1)
        for r in [1,2,4]:
            # local edge relative to propagation and broader cloud field
            dv=direction(np.stack(diff(gauss(gg,r)),-1)*(r/12),1)
            for l in [0,2,3]:add(f'patch{r}_{l}',upscale(sums(dv*vec[l])),80,128)
            add(f'edge{r}',upscale(sums(dv*bgrad)),122,128)
        add('tip',upscale(sums(bgrad*vec[1])),55,128)
    def extra(self,z,pos,t,slices,main):
        super().extra(z,pos,t,slices,main)
        pm=pos['m'];v=sample(pm,list(self.rel.values()))
        for k,u in zip(self.rel,v):z.a(k,u)
        del v
        d=dict(zip(self.hh,sample(pm,list(self.hh.values()))))
        def fld(k):return z.fs[k].astype('f')
        for i in range(6):
            h=str(i)
            def loc(nm):return d['h'+nm+h]
            def g(nm):return fld(nm+'_h'+h)/255
            def add(nm,v):z.a('adj'+nm+h,v,255)
            base=main['h'+h]/255
            pe=g('ens');pg=g('g');pc=g('c');pw=g('w');pn=g('n');pr=fld('dyn_trendy'+h)/255
            coeff=(i>=2)*.26
            p=.39*base+(.30-coeff)*pg+(.04+coeff)*pc+.16*pe+.11*pn
            pt=.48*pr+.52*p
            dense=fld('density'+h+'_32')/255
            surv=fld('survive'+h)/248 if i else fld('coh20')/240
            incr=fld('growth'+h)/126-1.016 if i else 0.
            rel=(.44*surv+.28*(fld('coh20')/170-.41)+.28*(fld('confm')/235-.05)-.56).clip(-.5,.5)
            rate=(.095,.09,.125,.165,.19,.26)[i]
            # local dynamical priors, a small set of response curves
            age=t**.91;decay=np.exp(-rate*age)
            a=np.exp(np.minimum(0,(-rate+.31*rel)*age))
            ctx=.56*pw+.30*dense+.14*p
            pred=pt*decay+ctx*(1-decay)
            add('a',p);add('b',pt);add('c',pred+.24*incr*np.sqrt((pred*(1-pred)).clip(0,1)))
            add('d',pt*a+ctx*(1-a));add('e',p*np.exp(-t*(.23*(1-surv)+.018)))
            # local analog estimates at horizon variable persistence
            add('Q',loc('s'));add('D',loc('g')*.5+.5);add('Z',loc('z'));add('R',.16+.6*loc('t'))
            raw=loc('u');old=loc('v');b=loc('t').clip(0,1.3)
            dt=(t/3.7).clip(0,2.35)
            corr=(.2+.8*b).clip(.1,1.08)**dt
            growth=(raw-old)/(raw+old+.06)
            for tag,u in zip('AB',[p,pt]):
                adjusted=u*corr+raw*(1-corr)
                add(tag,adjusted+.15*growth*np.sqrt((adjusted*(1-adjusted)).clip(0,1)))

# ---- Training data construction and tree model ----

def prep(args):
    f,cache,outpath,seed,prob,shift=args
    x=np.ascontiguousarray(np.load(f));y=target(f)
    if shift:
        xy=np.concatenate([x,y]); x=xy[shift:shift+13];y=xy[shift+13:]
    m=Dynamics(x,cache=cache,beta=beta)
    v,names=m.batch(range(1,1+len(y)),y,prob,np.random.default_rng(seed))
    np.save(outpath,v)
    return names,len(v)

def dataset(path,cache,weights,pairs,prob=1.,seed=911):
    # args=(example index, time offset), strictly past inputs, available leads only
    global beta;beta=weights
    files0=files('train');t=time.time();os.makedirs(path,exist_ok=True)
    args=[(files0[i],(cache+f'/{i}.npz') if cache and not shift else None,path+f'/{i+1000*shift}.npy',seed+i*199+shift,prob,shift) for i,shift in pairs]
    sz=0
    with mp.Pool(4) as pool:
        for i,(names,n) in enumerate(pool.imap(prep,args),1):
            if i==1:open(path+'/names','w').write('\n'.join(names))
            sz+=n
            if i%64==0:print('inputs',i,'rows',sz,'elapsed',round(time.time()-t,2),flush=True)
    print('dataset complete',len(pairs),sz,round(time.time()-t,2),flush=True)

def fitwind(cache,n,alpha=.0015):
    mat,size,_=aggregate(cache,n,1);coef,_=ridge(mat,size,alpha);return coef

def morewindows(ids):
    # use shifted forecast start times on active storms
    pairs=[];ff=files('train')
    for i in ids:
        y=target(ff[i])
        for shift in (3,6,9):
            a=y[shift-1]
            if (shift==3 and ((a>=133).sum()>500 or (a>=180).sum()>40)) or (shift==6 and (a>=180).sum()>370) or (shift==9 and (a>=203).sum()>330):pairs.append((i,shift))
    return pairs
def fit(db,nt=32,rows=300000,ntry=16,leaf=80,depth=21,nrandom=0,weights=[1,1,1.2,1.6,2.2,4.,.000045],seed=13,threads=4,always=-1):
    assert db.flags.c_contiguous and db.dtype==np.uint8
    w=np.array(weights,dtype=np.float32);im=np.empty((nt,db.shape[1]-1),np.float64)
    lib.fit(*P(db),len(db),db.shape[1]-1,nt,rows,ntry,leaf,depth,nrandom,*P(w),seed,threads,always,*P(im))
    return im.mean(0)
def predict(features,nt=0):
    assert features.flags.c_contiguous and features.dtype==np.uint8
    res=np.empty((len(features),8),np.float32)
    lib.pf(*P(features),*features.shape,*P(res),nt)
    return res


# ---- Threshold-specific decisions ----

# Conditional decisions for each threshold, indexed by lead (5-minute increments)
def thresholds():
    # small adjustments near J/(1+J) for probability calibration
    return np.float32([[.423,.438,.333,.25,.231,.155],
    [.423,.431,.32,.239,.215,.127],
    [.423,.425,.313,.232,.208,.112],
    [.423,.419,.307,.225,.198,.105],
    [.423,.413,.304,.224,.192,.105],
    [.423,.409,.303,.224,.192,.114]]+
    [[.421,.4,.301,.224,.192,.121]]*3+[[.421,.399,.299,.224,.195,.123]]*3)

# reconstruct a forecast as near as possible to the posterior mean inside the predicted ordinal bin
def recover(pred,cut):
    decision=(pred[...,:6]>cut)
    level=np.maximum.reduce(np.arange(1,7,dtype='u1')*decision,axis=-1)
    return np.uint8(np.rint(np.minimum(np.maximum(pred[...,6],np.r_[0,TH][level]),np.r_[TH,256][level]-1)))


def cues(x,cols,p):
    # forecast context indicators
    def f(tag):return x[:,ix[tag]].astype('f')/255.
    ix={tag:i for i,tag in enumerate(cols)};lead=f('lead')*16
    alpha=(lead/6).clip(.1,1.3)**.66
    z=np.zeros_like(p[:,:6]);aux=z.copy()
    for k in range(6):
        h=str(k)
        if k<4:
            z[:,k]=alpha*(.6*f('w_h'+h)+.4*f('density'+h+'_32')-f('n_h'+h))

        else:
            z[:,k]=.48*f('adjR'+h)+.32*f('survive'+h)+.2*f('adjQ'+h)
            aux[:,k]=.33*f('confc')+.34*f('coh20')+.33*f('hi32')
    return z,aux

def contextualize(v,names,p):
    # Transition bands at low/moderate thresholds are a little too dependent
    # on the sharpest advected mask. At high thresholds apply a modest local
    # adjustment for storm organization and persistence.
    z,a=cues(v,names,p)
    p[:,:4]+=z[:,:4]*np.float32([.107,.101,.063,.063])
    d=.072*(z[:,4:] - np.float32([.53,.415]))+.083*(a[:,4:]-np.float32([.815,.84]))
    p[:,4:6]+=d*np.minimum(1.,p[:,4:6]*np.float32([5.,8.]))
    np.clip(p[:,:6],0.,1.,out=p[:,:6])

def decode(p):
    # Mild temporal and spatial regularization of probabilities, not VIL.
    q=p.copy()
    q[1:-1,:,:,0:6]=.86*p[1:-1,:,:,0:6]+.07*(p[2:,:,:,0:6]+p[:-2,:,:,0:6])
    for i in range(12):
        q[i]=cv2.GaussianBlur(q[i],(0,0),.38+.155*i)
    cuts=thresholds()[:,None,None,:]
    return recover(q,cuts)

def run_one(x,coef):
    m=Dynamics(np.ascontiguousarray(x),beta=coef)
    ys=[]
    for i in range(1,13,2):
        v,names=m.batch(range(i,i+2))
        p=predict(v)
        contextualize(v,names,p)
        ys.append(p.reshape(2,384,384,8))
        del v
    return decode(np.concatenate(ys))

# ---- Entry point ----
def load_rows(path):
    paths=sorted(glob.glob(path+'/*.npy'))
    names=open(path+'/names').read().strip().splitlines()
    n=sum(len(np.load(f,mmap_mode='r')) for f in paths)
    db=np.empty((n,len(names)),np.uint8)
    start=0
    for f in paths:
        v=np.load(f);db[start:start+len(v)]=v;start+=len(v)
    return db

def prepare(path):
    n=len(files('train'))
    winddir=path+'/patches'
    cache(winddir,n)
    coef=fitwind(winddir,n,.0009)
    np.save(path+'/motion.npy',coef)
    dataset(path+'/rows',winddir,coef,[(i,0) for i in range(n)])

def augment(path,workload):
    pairs=morewindows(range(len(files('train'))))
    # Limit optional time augmentation on very large inference batches.
    if workload>96:pairs=[(i,t) for i,t in pairs if t==3]
    if workload<=160:
        dataset(path+'/rows',None,np.load(path+'/motion.npy'),pairs,prob=.74)

def forecast_event(f):
    result=run_one(np.load(f),motion_coef)
    np.save(os.path.join('/output',os.path.basename(f)),result)

def finish(path,inputs):
    global motion_coef
    motion_coef=np.load(path+'/motion.npy')
    # Keep the same prediction procedure across examples, varying only the
    # size of the fitted ensemble to budget the workload.
    nt=136 if len(inputs)<=96 else (108 if len(inputs)<=160 else 64)
    t=time.time();db=load_rows(path+'/rows')
    print('Training forest',db.shape,nt,flush=True)
    fit(db,nt=nt,ntry=33,leaf=76,rows=830000,nrandom=9,always=0,
                    weights=[1.,1.,1.5,2.,3.,7.,.000055],seed=734)
    del db
    print('Forest ready, seconds',round(time.time()-t,1),flush=True)
    os.makedirs('/output',exist_ok=True)
    # Fork to share the read-only native forest, one event at a time per CPU.
    with mp.get_context('fork').Pool(4) as pool:
        for i,_ in enumerate(pool.imap(forecast_event,inputs),1):
            if i%8==0 or i==len(inputs):print('Predicted',i,'of',len(inputs),'seconds',round(time.time()-t,1),flush=True)

def inputs_to_forecast():
    return sorted(glob.glob(os.path.join(os.environ.get('TEST_DIR','/data/test'),'input','*.npy')))

def run():
    inputs=inputs_to_forecast()
    start=time.time()
    with tempfile.TemporaryDirectory(dir='.') as work:
        prepare(work)
        augment(work,len(inputs))
        finish(work,inputs)
    print('Done in',round(time.time()-start,1),'seconds')
if __name__=='__main__':run()
