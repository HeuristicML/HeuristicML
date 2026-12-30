from stack import *

class Precision:
    def __init__(self,f):
        self.f=f
        raw=f.load('adv_ll');self.L=raw-raw.mean(0)
        use,self.x,t=word_data(f)
        self.T=t.toarray()
        c=self.x.sum(0).A1/self.x.shape[0]
        self.c=c.astype('f');self.idf=-np.log(c.clip(1.e-5))
        y=(f.pool@self.x).toarray()-c
        self.C=y.T@y/np.float32(len(y))
        self.X=(self.x.T@self.x).toarray()/np.float32(self.x.shape[0])-np.outer(c,c)
        # predictor covariance approximation
        self.D=(c[:,None]*(self.L.T@self.L)/np.float32(len(self.L)))*c
    def score(self,cv=1.,xc=.3,reg=1.,floor=.001,expo=0.,logpow=0.,pred=0.,clip=0.,offset=0.):
        c=self.c
        K=self.C*cv+self.X*xc+self.D*pred+np.diag(reg*(c+floor))
        if clip:
            H=stand(self.L,0);H=np.clip(H,-clip,clip)*self.L.std(0)
        elif logpow==0:H=self.L
        else:H=np.expm1(self.L*logpow)/logpow
        W=c*self.idf**expo
        F=la.solve(K,(H*W).T,assume_a='pos',check_finite=False).T
        if offset:F+=offset*H
        return F@(self.T-c).T

def variants():
    return [dict(),dict(cv=.5,xc=1.,reg=.25,floor=.0005,expo=.48),dict(cv=1.,xc=.06,reg=2.,floor=.0002,expo=.6),dict(cv=.05,xc=.4,reg=.6,expo=.55,pred=2.),dict(cv=.5,xc=.6,reg=.5,floor=.0003,expo=.25,logpow=.24),dict(cv=.0,xc=1.,reg=.4,expo=.8,floor=.0006)]

def generate_prec():
    for f in splits():
        v=Precision(f);P=f.load('prior')**1.7;P/=P.sum(0).clip(1.e-6);i,j=f.load('ij')
        features=[]
        for opt in variants():
            s=stand(v.score(**opt))
            for z in [s,stand(s,0),fix1(s,2.2),fix1(s+1.1*(s@P),2.4)]:features.append(z[i,j])
        f.save('prec',np.column_stack(features));log('precision',f.index)

def within_extra(f):
    v=Precision(f);w=v.score(cv=-.71,xc=1.,reg=.16,floor=.0005,expo=.62)
    f.save('within',stand(w))
    b=f.load('az');i,j=f.load('ij');P=f.load('prior');M=P**1.8;M/=M.sum(0).clip(1.e-5)
    m=v.score(cv=-.6,xc=1.,reg=.23,floor=.00045,expo=.68,logpow=.20)
    x1=v.score(cv=-.3,xc=1.,reg=.4,floor=.00065,expo=.3,pred=0.)
    features=[]
    for a in [w,m,x1]:
        z=stand(a)
        features+= [s[i,j] for s in (z,stand(a,0),fix1(a,2.15),fix1(a+a@M,2.45))]
    z=stand(.31*b+.69*stand(w));s=fix1(z)
    features.extend([s[i,j],fix1(z+z@M)[i,j],fix1(z+2*z@M,3.)[i,j]])
    n=24;ix=np.argpartition(-P,n,axis=1)[:,:n]
    cnt=np.arange(len(P))[:,None];p=P[cnt,ix]
    d=s[i[:,None],ix[j]]
    for expo in [.7,1.5]:
        q=p**expo;q/=q.sum(1,keepdims=True).clip(1.e-5);q=q[j]
        features.extend([(d*q).sum(1),np.log((q*np.exp(d*.58)).sum(1).clip(1.e-7))])
    return np.column_stack(features)

def generate_more():
    for f in splits():
        z=within_extra(f);f.save('white',z);log('white',f.index)
