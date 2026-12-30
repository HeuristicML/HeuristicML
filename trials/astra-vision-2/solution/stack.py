"""Out-of-fold discriminant scoring of image/text pairs in context."""
from combine import *
import scipy.linalg as la
from scipy.special import logsumexp


def qsample(q,num,seed):
    # q columns sum to 1
    rng=np.random.default_rng(seed)
    u=rng.random((q.shape[1],num))
    p=np.cumsum(q.astype('d'),axis=0).T.copy()
    return np.array([np.searchsorted(row,s) for row,s in zip(p,u)]).T.clip(max=len(q)-1)

def ct_pairs(s,n=50):
    h,w=s.shape
    a=np.argpartition(-s,n,axis=0)[:n,:]*w+np.arange(w)[None,:]
    b=np.argpartition(-s,2*n,axis=1)[:,:2*n]+np.arange(h)[:,None]*w
    c=np.union1d(a,b)
    return c//w,c%w


def choice(f,s,nneg=6):
    m=s.shape[1]
    minus=qsample(np.exp(s)*np.float32(1./len(s)),nneg,8291+f.index)
    i=np.concatenate((f.labels,minus.ravel()))
    j=np.tile(np.arange(m),nneg+1)
    return i,j


def support(z,P,a=1.8,factor=1.0):
    M=P**a
    M/=M.sum(0,keepdims=True).clip(1.e-5)
    return stand(z+factor*(z@M))


def fix1(s,temp=2.5):return fix(s,temp,twice=True)

class PairSet:
    def __init__(self,f,neg=7,top=45):
        self.f=f
        self.A=f.load('az')
        self.ll=f.load('adv_ll')
        self.P=f.load('prior')
        self.S=term_scores(f,self.ll)
        self.z=z=stand(self.A*.38+.62*stand(self.S/self.S.std(axis=0).clip(.1)**.2))
        self.h=h=support(z,self.P)
        self.base=s=fix1(h)
        self.logits=fix1(z)
        self.ii,self.jj=ct_pairs(s,top) if f.final else choice(f,s,nneg=neg)
        self.values={}
    def add(self,name,value):
        assert name not in self.values, name
        if value.ndim==2:value=value[self.ii,self.jj]
        self.values[name]=value.astype('f',copy=False)
    def row(self,name,x):self.add(name,x.ravel()[self.ii])
    def col(self,name,x):self.add(name,x.ravel()[self.jj])
    def signal(self,key,s,stat=0):
        self.add(key,s)
        if not stat:return
        v=s[self.ii,self.jj]
        for axis,suff,func,indices in [(0,'t',self.col,self.jj),(1,'i',self.row,self.ii)]:
            b=key+'_'+suff
            m=s.mean(axis);sd=s.std(axis)
            self.add(b+'norm',(v-m[indices])/sd[indices].clip(1.e-4))
            func(b+'sd',sd);func(b+'mu',m)
            if stat<2:continue
            q=lme(s*2.,axis).ravel()*.5
            func(b+'lse',q)
            x=(v-q[indices]);self.add(b+'rel',x);self.add(b+'tilt',x*sd[indices])
            if stat>=3:
                top=16
                ws=-np.partition(-s,top,axis=axis)
                ws=ws[:top,:].T.copy() if axis==0 else ws[:,:top].copy()
                ws.sort(axis=1)
                func(b+'max',ws[:,-1]);func(b+'gap',ws[:,-1]-ws[:,-2])
                func(b+'top10',ws[:,-10])
                ranks=(v[:,None]<ws[indices]).sum(1)
                self.add(b+'top',ranks==0);self.add(b+'rank',np.log(1.+ranks))
                self.add(b+'sub',v-ws[indices,-1]);self.add(b+'sub1',np.maximum(v-ws[indices,-2],0.))
        self.add(key+'_sq',v*v)
    def overall(self):
        self.signal('s',self.base,3)
        self.signal('h',self.h,3)
        self.signal('z',self.z,3)
        self.signal('zfix',self.logits,3)
        self.add('delta',np.abs(self.values['s']-self.values['zfix']))
        for t in [1.55,3.6]:
            self.add('ht'+str(t),fix1(self.h,t))
            self.add('zt'+str(t),fix1(self.z,t))
    def models(self):
        f=self.f
        for k in ['az','bz']:
            v=self.A if k=='az' else f.load(k)
            self.signal(k,v,2)
            self.add(k+'f',fix1(v,2.1))
            ni=f.load(k+'i');nt=f.load(k+'t')
            self.row(k+'ni',ni);self.col(k+'nt',nt)
            self.add(k+'cn',self.values[k]*ni[self.ii]*nt[self.jj])
            for a in ['7','32']:
                p=f.load(k+a)
                self.signal(k+a,p,1)
                self.add(k+'f'+a,fix1(p,2.))
        self.signal('term',stand(self.S),2)
        self.add('termf',fix1(self.S))
        self.add('gap',np.abs(self.values['azf']-self.values['termf']))
    def weight_stats(self):
        f=self.f
        W=f.load('aw')
        self.row('wmax',W.max(1));self.row('wnorm',norm(W))
        self.row('wmin',W.min(1));self.row('wkurt',np.mean(W**4,axis=1))
        for ngram,stem,k,exp in [(1,True,'word',.78),('c3',False,'char',.86),(2,True,'pair',.65)]:
            x=word_vectors(min_df=3,exp=exp,ngram=ngram,stem=stem)
            x,t=f.average(x)
            # training similarity of captions, dense on products only
            u=(W@x)@t.T
            self.signal(k,stand(u),1)
            self.add(k+'f',fix1(u,1.4))
    def lexical(self):
        use,x,t=word_data(self.f)
        m=x.shape[0];freq=x.sum(0).A1
        idf=-np.log((freq+1)/(m+2))
        # per-word estimates inside each candidate
        ind=t.indptr
        c=np.diff(ind)
        self.col('nw',c)
        nmax=24
        mask=c[self.jj,None]>np.arange(nmax)
        words=t.indices[(ind[self.jj,None]+np.arange(nmax)).clip(max=len(t.indices)-1)]
        imp=idf[words]*mask
        self.add('nIDF',imp.sum(1));self.add('maxIDF',imp.max(1))
        ll=self.ll-lme(self.ll,0)
        sd=ll.std(axis=0);v=ll[self.ii[:,None],words]*mask
        self.add('pred',v.sum(1));self.add('pred-pos',v.clip(0).sum(1))
        self.add('pow',np.sum(v*v,axis=1))
        self.add('abs',np.sum(np.abs(v),axis=1))
        self.add('pr-imp',(v*imp).sum(1))
        self.add('pr-imp2',(v*imp*imp).sum(1))
        self.add('pr-imp3',(v*sd[words]).sum(1))
        self.add('powerpr',np.sum(v*np.abs(v),axis=1))
        self.add('pro',np.sum((v>0.)*imp,axis=1))
        self.add('str',np.sum(v>.8,axis=1))
        self.add('contra',np.sum(v<-.55,axis=1))
        best=v.argmax(1);rows=np.arange(len(v))
        self.add('impbest',imp[rows,best]);self.add('sd-best',sd[words[rows,best]])
        v.sort(axis=1)
        for i in [0,1,-1,-2,-3]:self.add('topword%d'%i,v[:,i].copy())
        self.col('capmag',t@sd);self.col('capinfo',t@(sd**2))
        u=(ll@t.T)
        self.add('sum-logl',fix1(u,2.))
        self.add('maxlift',np.log(np.exp(.8*ll)@t.T+1.e-5))
    def affinity(self):
        # profiles over most likely co-captions
        n=24;P=self.P;z=self.z;s=self.logits
        order=np.argpartition(-P,n,axis=1)[:,:n]
        a=np.arange(len(P))[:,None]
        ps=P[a,order]
        self.col('psum',P.sum(0));self.col('pbest',ps.max(1));self.col('pn',norm(ps));self.col('p2',(ps**2).sum(1))
        self.col('ep',(ps*np.log(ps.clip(1e-5))).sum(1))
        ix=order[self.jj];pair_p=ps[self.jj]
        sx=s[self.ii[:,None],ix];vx=z[self.ii[:,None],ix]
        sj=s[self.ii,self.jj];zj=z[self.ii,self.jj]
        m=z.mean(0);sd=z.std(0)
        for expo in [.8,1.6,3.]:
            key='co%.1f'%expo
            p=ps**expo;prob=p/p.sum(1,keepdims=True).clip(1e-6)
            q=prob[self.jj]
            d=np.sum(q*vx,axis=1)
            self.add(key,d);self.add(key+'ll',(q*sx).sum(1))
            self.add(key+'std',np.sqrt((q*(vx-d[:,None])**2).sum(1)))
            self.add(key+'abs',(q*np.abs(vx-zj[:,None])).sum(1))
            self.add(key+'norm',(q*vx/sd[ix].clip(.1)).sum(1))
            self.add(key+'adv',(d-zj)*self.values['pbest']);self.add(key+'adv2',(d-zj)*self.values['psum'])
            self.add(key+'support',np.log(np.sum(q*np.exp(sx*.5),axis=1)+.0001))
        self.add('nbrbest',(np.log(pair_p+.0001)+sx*.45).max(1))
        self.add('nbr2',(np.log(pair_p+.0001)+vx).max(1))
        # Probability under two-caption posterior, averaged over possible partners
        for beta in [.46,.68]:
            h=np.exp(beta*s)
            R=h.T@h/np.float32(len(h))
            v=R[a,order].clip(1.e-5)
            self.col('comp'+str(beta),(ps*np.log(v)).sum(1))
            logratio=beta*(sx+sj[:,None])-np.log(v[self.jj]);exp_ratio=np.exp(logratio)
            for expo in [1.,2.3]:
                p=pair_p**expo;q=p/p.sum(1,keepdims=True).clip(1.e-6)
                key='ratio%.2f_%.1f'%(beta,expo)
                self.add(key,np.log((q*exp_ratio).sum(1)+1.e-6))
                self.add(key+'g',(q*logratio).sum(1))
                self.add(key+'max',(logratio+np.log(q+.0001)).max(1))
        for a,b in [(1.,.65),(1.65,2.5),(2.9,.9)]:
            self.add('adj'+str(a),fix1(support(z,P,a,b)))
    def featurize(self,keys=('overall','models','lexical','affinity','weight_stats')):
        for key in keys:getattr(self,key)()
        return np.column_stack(list(self.values.values())),list(self.values)


def build_sets(only=None,keys=None):
    for f in splits(only):
        d=PairSet(f);x,names=d.featurize(*([keys] if keys else []))
        assert np.isfinite(x).all()
        f.save('pairs',x);f.save('ij',np.array([d.ii,d.jj],np.int32))
        f.save('pairbase',d.base)
        log('pairs',f.index,x.shape)
        del x,d
    return names
