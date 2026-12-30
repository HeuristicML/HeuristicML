"""Category-shared detection scoring trained using the out-of-fold responses."""
from common import *

from learn import NF,images
import forest
from scipy.ndimage import gaussian_filter

def measures(p,m):
    if not hasattr(m,"w"):
        from PIL import Image as PIL
        with PIL.open(m.path) as im:m.w,m.h=im.size
    x,y,u,v=p[:,:4].T; w=u-x;h=v-y
    return np.stack([np.log(w/h),np.log((w*h)/(m.w*m.h))*.5,abs((x+u)/m.w-1),.5*(y+v)/m.h,(np.minimum(x,m.w-u)<=.011*w+1)*1.+2.*(np.minimum(y,m.h-v)<=.011*h+1)],axis=1).astype('f')

def binshape(g):
    def b(t):return np.clip(t,0,31).astype('i')
    asp=b(g[:,0]*8.5+16);sz=b(g[:,1]*9.+30)
    return (asp,sz,b(g[:,3]*32),b(g[:,2]*38),b(g[:,4]))

class ShapePrior:
    def __init__(self,tr):
        y=images(tr)>.3
        self.freq=np.log(y.mean(0)).astype('f')
        self.nums=np.bincount(np.concatenate([m.gt[:,4] for m in tr]).astype('i'),minlength=20).astype('f')
        g=np.vstack([measures(m.gt,m) for m in tr]);gt=np.vstack([m.gt for m in tr]);cl=gt[:,4].astype('i');w=1-.57*gt[:,5]
        ia,isize,iy,ix,itr=binshape(g)
        def hist(idx,sigma,shape=None):
            h=np.zeros(((32,)*len(sigma) if shape is None else shape)+(20,),'f')
            np.add.at(h,idx+(cl,),w)
            h=gaussian_filter(h,tuple(sigma)+(0,),mode='reflect')
            mean=h.sum(-1,keepdims=True)
            return np.log((h+mean*.13*1./20+.00025)/(mean+.005)/(self.nums/self.nums.sum()))
        self.a=hist((ia,),[1.55]);self.s=hist((isize,),[2.95]);self.both=hist((ia,isize),[1.85,3.35]);self.y=hist((iy,isize),[2.5,3.5]);self.x=hist((ix,isize),[4,4]);self.trunc=hist((itr,isize),[0,4],(4,32))
        # conditioned on touching an edge
        self.border=hist((ia,isize,itr),[1.96,4.,0],(32,32,4))
        # log co-occurrence context
        a=y.astype('f'); pop=y.sum(0)+3;co=a.T@a
        lift=(co+4)/(pop[:,None]*pop[None,:]/len(tr)+4)
        np.fill_diagonal(lift,1)
        self.cop=np.maximum(np.log(lift),0).astype('f')
        self.cop/=np.maximum(.45,self.cop.sum(0,keepdims=True))
        self.seg=(lift.T<.57).astype('f')
        self.means=np.stack([g[cl==j,:2].mean(0) for j in range(20)])
        self.std=np.stack([g[cl==j,:2].std(0) for j in range(20)]).clip(.23)
    def __call__(self,g):
        i,j,k,l,t=binshape(g);a=self.a[i];s=self.s[j];both=self.both[i,j];y=self.y[k,j];x=self.x[l,j];tr=self.trunc[t,j];bd=self.border[i,j,t]
        return [a,s,both,y,x,tr,bd]

class Normal:
    def __init__(self,tr,pp,pred,hx):
        say('score distributions')
        # negative spread for each class and detector component
        n=len(tr);Y=images(tr);neg=(Y==0).astype('f');seq=np.repeat(neg,[len(p) for p in pp[:n]],0)
        def moments(t,u):
            s=np.sum(u,axis=0,dtype='d');m=(t*u).sum(0,dtype='d')/s
            d=np.sqrt(np.maximum((t*t*u).sum(0,dtype='d')/s-m*m,1.e-12))
            return m.astype('f'),d.astype('f')
        self.loc={}
        for j in range(2):
            f=np.vstack([p[j] for p in pred[:n]]) if not j else np.stack([p[j] for p in pred[:n]])
            u=neg if j else seq
            self.loc[j]=[moments(x,u) for x in self.fields(f)]
        f=np.vstack(hx[:n]);self.hg=[moments(x,seq) for x in self.shapes(f)]
        self.obj=(f[:,0,-1].mean(),f[:,0,-1].std())
        say('normalized')
    def fields(self,f):
        return [f[...,:6,:].sum(-2),f[...,0,:]+f[...,3,:],f[...,2,:]+f[...,5,:],f[...,1,:]+f[...,4,:],f[...,:3,:].sum(-2),f[...,3:6,:].sum(-2)]+[f[...,j,:] for j in range(6,f.shape[-2])]
    def shapes(self,f):
        return [f[:,0,:20],f[:,1,:20],f[:,0,:20]-.36*f[:,1,:20]]
    def transform(self,pred,hx,is_train):
        def scale(q,stats,w):return [(v-m)*(w/s) for v,(m,s) in zip(q,stats)]
        L,G=[scale(self.fields(f),self.loc[j],1. if is_train else .926) for j,f in enumerate(pred)]
        H=scale(self.shapes(hx),self.hg,1 if is_train else .944)
        return L,G,H,(hx[:,0,20]-self.obj[0])/self.obj[1]

def target(m,p):
    z=np.zeros((len(p),20),'f')
    v=iou(p,m.gt)
    for j,b in enumerate(m.gt):
        c=int(b[4]);z[:,c]=np.maximum(z[:,c],v[:,j]*(1-.16*b[5]))
    return z

def context_max(x):
    # strongest other-category response
    order=np.argsort(x,axis=-1)
    top=np.take_along_axis(x,order[...,-1:],axis=-1)
    return np.where(x==top,np.take_along_axis(x,order[...,-2:-1],axis=-1),top)

class Calibrator:
    def __init__(self,tr,pp,pred,hx):
        self.priors=[ShapePrior([m for i,m in enumerate(tr) if i%NF!=j]) for j in range(NF+1)]
        self.norm=Normal(tr,pp,pred,hx)
    def features(self,p,m,pred,hx,fold):
        train=fold<NF
        g=measures(p,m)
        pr=self.priors[fold];geo=pr(g)
        L,G,H,ho=self.norm.transform(pred,hx,train)
        l,f,h=L[0],G[0],H[0];n=len(l)
        # p: raw box, edge grouping, objectness, then local statistics
        logp=np.log(p[:,5:6]+.033)
        r=.24*geo[0]+.3*geo[2]+.32*geo[6]+.1*geo[3]+.04*geo[4]
        clean=l+.79*h
        e=clean+.68*r+.84*logp
        raw=e+.62*f
        # prune easy negatives
        threshold=np.partition(e,-min(n,9),axis=0)[-min(n,9)]
        keep=(e>=threshold)|((raw>.35)&(e>e.max(0)-5.5))|(l>3.15)|(h>3.15)
        i,c=np.where(keep)
        # region scores
        region=L[:6]+H+geo+[r,clean,e,raw,l-h,l-f,h-f,np.minimum(l,h),l-e.max(0),l-l.max(0),h-h.max(0),e-e.max(0),e-e.mean(0)]
        for j in range(len(L)-6):
            delta=((g[:,j:j+1]-pr.means[:,j])/pr.std[:,j]).clip(-2.5,2.5)
            aux=L[j+6]+G[j+6]*(.7 if j else .4)
            agree=delta*aux
            region.extend([delta,aux,agree,l+.33*agree-.19*delta**2,aux/(1+abs(l))-delta])
        for q in (l,h,clean):
            m2=context_max(q);region.extend([m2,q-m2])
        # image responses
        z=clean.max(0)
        dis=np.maximum(f+.31*z,0)[:,None]*pr.seg
        global_=G[:6]+[l.max(0),l.mean(0),h.max(0),e.max(0),z,f@pr.cop,z@pr.cop,dis.max(0),context_max(f),f-context_max(f),pr.freq,np.log(pr.nums)]
        # relational scale / concentration features from the response surface
        a=area(p); dv=np.log(a);ar=dv[:,None]-dv
        left=np.maximum(p[:,None,:2],p[:,:2]);right=np.minimum(p[:,None,2:4],p[:,2:4]);
        inter=np.maximum(right-left,0).prod(-1);iou0=inter/(a[:,None]+a-inter)
        inner=inter/a
        sim=iou0**2
        close=sim*(.3+iou0)
        np.fill_diagonal(close,.33)
        sub=inner**2*np.clip(ar-.29,0,1)
        crops=sub.T
        away=np.minimum(.93,1-np.maximum(inner,inner.T))
        fringe=iou0*np.clip(.53-iou0,0,.5)
        x=np.exp(np.minimum(.62*e,10.))
        scores=np.hstack([l,h,x])
        for W in (close,sub,crops,away,fringe):
            avg=(W@scores)/(.01+W.sum(1,keepdims=True))
            u,v,b=avg[:,:20],avg[:,20:40],avg[:,40:]
            arsp=np.log(b+.06)
            region.extend([u,v,arsp,l-u,h-v,e-1.61*arsp])
        # weighted overlap vote support and expected difference to consensus
        vote=np.exp(np.minimum(e*.875,12.))
        mass=sim@vote
        region.extend([mass/(vote.sum(0)+.0001),mass/(vote+.08),(sim@(vote*dv[:,None]))/(mass+1.e-6)-dv[:,None],
            (sim@(vote*g[:,:1]))/(mass+1.e-6)-g[:,:1],e*.875-np.log(mass+.01)])
        # concentration of internal versus external texture cues
        lo=(sub@l)/(.2+sub.sum(1,keepdims=True));lz=(away@l)/(.2+away.sum(1,keepdims=True))
        region.extend([lo-lz,l-l.mean(0),l-L[3],L[2]-L[1]])
        # independent of category
        generic=[ho,p[:,4],p[:,5],np.arange(n,dtype='f')]+list(g.T)+[a,sim.sum(1),l.max(1),h.max(1)]
        # some diverse contour statistics
        generic+=list(p[:,np.array([14,15,17,22,23,26,27,41,42,43,47,51,62,69,73,79,88])+6].T)
        X=np.column_stack([u[i,c] for u in region]+[u[c] for u in global_]+[u[i] for u in generic]).astype('f',copy=False)
        return X,i,c,raw

    def detector(self,tr,ts,pp,pred,hx,nt=184):
        Z=[];y=[];groups=[];cut=[]
        for k,m in enumerate(tr):
            p=pp[k];x,i,c,b=self.features(p,m,pred[k],hx[k],k%NF)
            v=target(m,p)[i,c]
            cut.append((i,c,b));Z.append(x);y.append(v);groups.append(np.full(len(v),k%100,'i'))
        say('calibration training')
        X=np.vstack(Z);Y=np.concatenate(y);G=np.concatenate(groups)
        say(X.shape,'positive boxes',sum(Y>=.5))
        score=.79*np.clip((Y-.39)/.215,0,1)+.21*np.clip((Y-.21)/.52,0,1)
        trees=forest.trainrf(X,score,nt,414,24,19,26,bagsize=230000,fold=G,frac=.60)
        del X
        say('calibration OOB')
        def oob(k):
            i,c,b=cut[k]
            v=forest.predictrf(trees,Z[k],k%100)
            mat=np.zeros_like(b);mat[i,c]=v
            return np.stack([b,mat],axis=1)
        train=pmap(oob,range(len(tr)),1000)
        del Z,cut
        say('calibration inference')
        def one(k):
            x,i,c,b=self.features(pp[k],ts[k-len(tr)],pred[k],hx[k],NF)
            v=forest.predictrf(trees,x)
            mat=np.zeros_like(b);mat[i,c]=v
            return np.stack([b,mat],axis=1)
        return train+pmap(one,range(len(tr),len(tr)+len(ts)),500)

