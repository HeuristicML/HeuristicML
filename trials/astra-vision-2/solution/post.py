"""Additional statistical alignment features: compound hypotheses with other captions."""
from stack import *

class Profiles:
    def __init__(self,f):
        self.f=f
        self.P=f.load('prior')
        w=term_scores(f,f.load('adv_ll'))
        z=.38*f.load('az')+.62*stand(w/w.std(0).clip(.1)**.2)
        self.z=stand(z);self.S=fix1(z)
        self.base=f.load('pairbase')
        self.i,self.j=f.load('ij')
        self.h={}
    def add(self,key,v):
        if v.ndim==2:v=v[self.i,self.j]
        self.h[key]=v.astype('f',copy=False)
    def joint(self,P,n,name=''):
        S=self.S;i,j=self.i,self.j
        a=np.arange(len(P))[:,None];top=np.argpartition(-P,n,axis=1)[:,:n]
        p=P[a,top]
        comp=p/(p.sum(1,keepdims=True)+1.e-5)
        # similarity of views
        Z=unit(self.z,axis=0)
        rho=(Z.T@Z)[a,top]
        si=S[i,j,None];sj=S[i[:,None],top[j]]
        sd=S.std(0)
        P1=p[j];r=rho[j];q=comp[j]
        def add(k,v):self.add(name+k,v)
        # alternative probabilities for pairs under a joint visual model
        for t in [.58,.86]:
            h=np.exp(t*S);g=h.T@h/np.float32(len(h))
            v=np.log(g[a,top].clip(1.e-8))
            # If k also matches i, estimate predictive likelihood relative to just j
            d=t*(si+sj)-v[j]-si
            for expo in [.75,1.3]:
                # log-mixture evidence, summed over possible links or using only the strongest few
                label=str(t)+'_'+str(expo)
                e=np.log1p(P1**expo*np.expm1(d.clip(-10,8)))
                total=e.sum(1)
                add('joint'+label,total);add('high'+label,e.max(1))
                add('lo'+label,e.min(1));add('good'+label,e.clip(0).sum(1))
                add('ortho'+label,((1-r)*e).sum(1))
                add('plaus'+label,np.log((q*np.exp(d.clip(-10,9))).sum(1)+.00001))
            # pair-wise conditional affinities
            b=np.log(q.clip(1.e-6))+.85*d
            b-=b.max(1,keepdims=True)
            w=np.exp(b);w/=w.sum(1,keepdims=True)
            k='alt'+str(t)
            add(k,(w*sj).sum(1));add(k+'2',(w*v[j]).sum(1))
            add(k+'3',(w*P1).sum(1));add(k+'4',(w*r).sum(1))
            add(k+'5',w.max(1));add(k+'6',np.sum(w*w,axis=1))
        l=(sd[j,None]/sd[top[j]].clip(.1)).clip(.25,4.)
        res=sj-r*si/l
        d=np.log(P1+.00003)+.57*res
        add('support-max',d.max(1));add('support-sum',logsumexp(d,axis=1))
        add('support-avg',(P1*res).sum(1))
        # Other captions in the same row posterior that would be plausible partners
        for b in [.5,.9]:
            H=np.exp(S*b)
            A=H@(P**b)
            add('evidence'+str(b),np.log(A.clip(1.e-5)))
            B=A/(A.sum(axis=0,keepdims=True)+1.e-6)*len(S)
            add('evid-geomean'+str(b),np.log(B.clip(1.e-5)))
        add('first',np.sum(P1*np.maximum(0.,si-sj),1))
        add('res1',np.sum(P1*(sj-si),1))
        add('res2',np.sum(P1*(sj-si)**2,1))
        add('s0',np.log((np.exp(.78*sj)*P1**1.1).sum(1)+1.e-6))
        add('coef',np.sum((P1**2.2)*(sj-si),axis=1))
        add('col',np.sum((P1**.5)*r,axis=1))
    def extract(self,source='prior'):
        self.joint(self.P if source=='prior' else self.f.load(source),40)
        return np.column_stack(list(self.h.values()))

def generate_post(tag='post',source='prior'):
    for f in splits():
        v=Profiles(f);x=v.extract(source=source);log(f.index,x.shape)
        f.save(tag,x);del v

if __name__=='__main__':generate_post()
