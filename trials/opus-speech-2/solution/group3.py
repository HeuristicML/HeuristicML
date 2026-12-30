"""Grouping with speaker-factor evidence: pair forest -> combinatorial clustering -> cluster-level refinement forest."""
from spk import *
def prep3(d,pl,sm):
    z=prepz(d,pl); z['L'],z['b']=stream_stats(sm,d,z); z['l0']=sm.lml(z['L'],z['b']); u,ci=np.unique(z['c'],return_inverse=True); n=len(u)
    cL=np.zeros((n,)+z['L'].shape[1:]); cb=np.zeros((n,z['b'].shape[1])); np.add.at(cL,ci,z['L']); np.add.at(cb,ci,z['b']); l=sm.lml(cL,cb); z['ci']=ci
    i,j=np.triu_indices(n,1); M=np.zeros((n,n)); 
    if len(i): M[i,j]=sm.lml2(cL,cb,i,j)-l[i]-l[j]
    z['cM']=M+M.T; return z
def pair_feats3(z,pl,sm,i,j):
    F=pair_feats2(z,pl,i,j); s=sm.lml2(z['L'],z['b'],i,j)-z['l0'][i]-z['l0'][j]; return np.concatenate([F,np.stack([s,z['cM'][z['ci'][i],z['ci'][j]]],1).astype(np.float32)],1)
def pair_llr3(z,pl,sm,rf):
    i,j=allpairs(z)
    if len(i)==0: return i,j,np.zeros(0),np.zeros(0)
    p=np.clip(rf.predict(pair_feats3(z,pl,sm,i,j)),0.01,0.99); return i,j,np.log(p/(1-p)),z['st'][j]-z['en'][i]
def stageB3(d,z,J,o,pl,sm):
    F,S=stageB_feats(d,z,J,o,pl); k=np.where(z['k']==0,1.,-1.); lab=k*o[z['s']]; n=d['n']; q=[]; tot=[]
    for c in (1,-1):
        m=lab==c; L=z['L'][m].sum(0); b=z['b'][m].sum(0); own=m.astype(float); Lx=L[None]-own[:,None,None]*z['L']; bx=b[None]-own[:,None]*z['b']; q.append(sm.lml(Lx+z['L'],bx+z['b'])-sm.lml(Lx,bx)-z['l0']); tot.append(sm.lml(L,b))
    f=np.bincount(z['s'],k*(q[0]-q[1]),minlength=n); base=float(sum(tot)[0]-sm.lml(z['L'].sum(0),z['b'].sum(0))[0])
    return np.concatenate([F,f[:,None].astype(np.float32)],1),np.concatenate([S,np.full((n,1),base,np.float32)],1)
def predB3(rb,d,z,J,o,pl,sm):
    F,S=stageB3(d,z,J,o,pl,sm); a=rb.predict(np.concatenate([F,o[:,None],S],1).astype(np.float32)); b=rb.predict(np.concatenate([-F,-o[:,None],S],1).astype(np.float32)); return np.clip((a+1-b)/2,1e-3,1-1e-3)
