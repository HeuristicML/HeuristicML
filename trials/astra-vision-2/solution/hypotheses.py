from stack import *
from partition import *
from chains import *

def hypothesis(f,method):
    i,j=f.load('ij');P=f.load('prior');z=f.load('az')*.32+.68*f.load('within');s=fix1(z)
    b=f.load('pairbase');v=[]
    def add(x):v.append(x[i,j])
    if method=='bags':
        Q=sampled(P,a=.52,smooth=.00055,odds=.57,skip=1800,reps=115)
    elif method=='chain':
        counts,Q=posterior(.72*s,energy(P,.245),prop=b,reps=125,burn=65,skip=2300,also=True)
        for h in [.1,2.,12.]:add(np.log(counts*1000+h))
        v.extend([counts.max(0)[j],counts.max(1)[i]])
    f.save('overlap_'+method,Q.astype('f2'))
    qt=Q.sum(0).clip(.0001);v.append(Q.max(0)[j]);v.append((Q**2).sum(0)[j]);v.append(qt[j])
    h=Q/qt
    t=P*Q
    g=t/t.sum(0).clip(1.e-5)
    for w in [h,g]:
        raw=z@w;ll=s@w;D=np.sqrt((ll*ll-(s*s@w)).clip(max=0.)*(-1))
        add(raw);add(ll);add(D)
        add(fix1(z+raw*1.55));add(fix1(s+ll*1.2))
        for a in [.4,.84]:add(np.log((np.exp(s*a)@w).clip(1.e-5)))
    add(np.log((np.exp(.73*b)@h).clip(1.e-5)))
    return np.column_stack(v).astype('f')

def run_hyp(method):
    for f in splits():
        a=hypothesis(f,method);log('sampler',method,f.tag,a.shape);f.save(method,a)
