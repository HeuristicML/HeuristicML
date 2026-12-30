"""Call the contour-group proposal generator; rank windows with an out-of-bag forest."""
from common import *
import edge
prop=libfun('proposal','prop')

def propose(t,m,n=500,saveedge=False):
    bgr=m.read();e=edge.edges(t,bgr)
    if saveedge:cv2.imwrite('emap/'+m.key+'.png',np.clip(np.rint(e*700),0,255).astype('uint8'))
    out=np.zeros((n,97),'f')
    count=prop(m.h,m.w,e,cv2.GaussianBlur(e,(9,9),1.5),n,out.shape[1],out)
    return out[:count].copy()

import forest
order=libfun('proposal','order')
def rank(tr,ts,ps,n=180,nt=64):
    rng=np.random.default_rng(44);X=[];Y=[];F=[]
    nf=80; folds=np.arange(len(tr))%nf
    for m,p,f in zip(tr,ps,folds):
        v=iou(p,m.gt).max(1)
        i=rng.choice(len(p),min(106,len(p)),replace=False)
        X.append(p[i,5:]);Y.append(np.clip((v[i]-.31)/.48,0,1));F.append(np.full(len(i),f))
    say('fit objectness');t=forest.trainrf(np.vstack(X),np.concatenate(Y),fold=np.concatenate(F),frac=.47,bagsize=90000,nt=nt)
    say('predict objectness')
    def pick(z):
        i,p=z
        score=forest.predictrf(t,p[:,5:],folds[i] if i<len(tr) else None)
        ind=np.empty(n,'i');l=order(len(p),p[:,:4].copy(),score+.009,n,ind);k=ind[:l]
        return np.c_[p[k,:5],score[k],p[k,5:]]
    result=pmap(pick,enumerate(ps),1500)
    say('picked');return result
