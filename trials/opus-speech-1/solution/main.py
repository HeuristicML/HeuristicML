"""Train a cascade of mask forests on labelled mixtures, then separate every test mixture independently.

Stage 0 starts from speaker profiles predicted by kernel ridge regression. Each later stage re-estimates the
profiles from the previous mask. From stage FH on, a codebook factorial HMM guided by the current mask adds
evidence. Crops are cross-fitted in two folds so that later stages train on masks from trees that never saw them."""
import sys, glob, os, time
T0=time.time()
from cb import *
from scipy.signal import resample
CFG=dict(NC=[10000,10000,9000,5000], ROWS=[9.0e6,9.5e6,9.0e6,6.5e6], NT=[20,22,24,36], FH=3, MD=19, ML=35, SEED=11, NG=5, NCB=2048, EW=1.0, AVG=1, SHARP=1.08)
CB=None; STAGES=[]; LIN=[]; KR=None; SHORT_AT=3100; STOP_AT=3400
START=[145,310,733,1163]; DUR=[165,423,430,744]; TEST_SEC=645   # measured wall times of the default configuration
def plan(k,nc,el,avail_until=3150):
    """crops to use at stage k: fewer when the machine runs slower than measured, 0 to stop training"""
    if k<2 or k>=len(START): return nc
    f=max(1.0,el/START[k]); room=(avail_until-el-f*TEST_SEC)/(f*sum(DUR[k:])); return nc if room>=1 else int(nc*room) if room>0.35 else 0
def crop(ja,jb,seed,aug):
    """labelled training example: a random crop of a mixture, or (aug) a new pair of training sources with mild resampling"""
    r=np.random.default_rng(seed); n=int(np.clip(np.exp(r.normal(np.log(5.0),0.35)),3.0,12.0)*8000)
    a=read_wav(f'{ja[0]}/s1/{ja[1]}'); b=read_wav(f'{jb[0]}/s2/{jb[1]}')
    if not aug:
        x=read_wav(f'{ja[0]}/input/{ja[1]}')
        if len(x)>n: o=r.integers(0,len(x)-n+1); x,a,b=x[o:o+n],a[o:o+n],b[o:o+n]
    else:
        z=[]
        for v in (a,b):
            f=r.uniform(0.9,1.1) if r.random()<0.4 else 1.0; k=int(n*f)
            if len(v)>k: o=r.integers(0,len(v)-k+1); v=v[o:o+k]
            z.append(v if f==1.0 else resample(v,int(len(v)/f)).astype(np.float32))
        k=min(len(z[0]),len(z[1])); a,b=z[0][:k],z[1][:k]; x=a+b
        if min(np.mean(a**2),np.mean(b**2))<1e-7: return crop(ja,ja,seed,False)
    X,g=spec(x); return x,X,a,b,st.fwd(a*g),st.fwd(b*g)
def job_glob(a):
    x,X,_,_,A,B=crop(*a); y=ydb(X); pa,pb=true_profile(A),true_profile(B)
    if pa[NB]<pb[NB]: pa,pb=pb,pa
    return glob_feat(y,np.abs(X)**2).astype(np.float32),np.concatenate([pa,pb])
BI=[0,1,5,6,9]   # agreement, pitch, long-term spectrum, embedding, non-local evidence
LS=np.array([1,2,8,8,8,8,1,1,1,3,2,2,3,3,3]*5)
def lin_feats(FF):
    Z=np.tanh(FF[:,:75].astype(np.float64)/LS); return np.concatenate([Z,Z*FF[:,75:76],np.ones((len(Z),1))],1)
u8=lambda v: np.clip(np.rint(v*255),0,255).astype(np.uint8)
f32=lambda v: np.ascontiguousarray(v.astype(np.float32)*(1/255 if v.dtype==np.uint8 else 1),np.float32)
def prepare(X,y,m,pm,k,sr):
    """state for stage k from the previous mask m (and the one before): ordered masks, profiles, factorial-HMM evidence"""
    m=np.clip(m,0,1); prof,m2=order(X,y,m); pm=m if pm is None else pm
    if np.abs(m2-m).max()>1e-6: pm=1-pm
    s=dict(prof=prof,m=np.ascontiguousarray(m2,np.float32),pm=np.ascontiguousarray(pm,np.float32))
    if k>=CFG['FH']: mf,e1,e2,_,xa,xb=fh_pass(y,s['m'],sr,CB); s.update(mf=mf,e1=e1,e2=e2,FF=frame_feats(X,y,s['m'],mf,e1,e2,xa,xb))
    return s
def rows(y,s,act):
    """feature rows of the selected time-frequency units"""
    if 'm' not in s: return tflib.features(y,s['prof'],act=act)
    F=tflib.features(y,s['prof'],f32(s['m']),f32(s['pm']),act)
    if 'mf' not in s: return F
    a=s['e1'][act].astype(np.float32)*0.5-15; b=s['e2'][act].astype(np.float32)*0.5-15; ya=y[act]; return np.concatenate([F,np.stack([f32(s['mf'][act]),a-b,ya-a,ya-b],1)],1)
def attach(F,tix,FF,lin):
    """add the pooled orientation estimate, the re-oriented mask and frame evidence. tix: frame index of each row"""
    p=np.clip(lin_feats(FF)@lin,0,1).astype(np.float32)[:,None]; fr=np.concatenate([p,FF[:,BI],FF[:,[30+b for b in BI]],FF[:,[45+b for b in BI]],FF[:,75:79]],1)[tix]; mf=F[:,-4:-3]; q=fr[:,:1]
    return np.concatenate([F,q*mf+(1-q)*(1-mf),fr],1).astype(np.float32)
def predict(y,s,k,half=None):
    act=y>ACT; F=rows(y,s,act)
    if 'mf' in s: F=attach(F,np.nonzero(act)[0],s['FF'],LIN[k])
    return STAGES[k].predict(y,F,half)
def job_prep(a):
    """advance a crop by one stage using trees that never saw it, then draw training rows for stage k"""
    job,fold,Qi,s,sr,k,per=a; x,X,_,_,A,B=crop(*job); y=ydb(X); P=np.abs(X[:,:NB])**2; r=np.random.default_rng(job[2]+k)
    if k==0: s=dict(prof=np.ascontiguousarray(Qi.reshape(2,-1),np.float32))
    else:
        m=predict(y,s,k-1,1-fold)
        if k==CFG['FH']: sr=fh_search(y,CB)
        s=prepare(X,y,m,f32(s['m']) if 'm' in s else None,k,sr)
    ta,tb=target(X,A),target(X,B)
    if k==0: t=ta if true_profile(A)[NB]>=true_profile(B)[NB] else tb; cw=1.0
    else: ea,eb=(P*(s['m']-ta)**2).sum(),(P*(s['m']-tb)**2).sum(); t=ta if ea<=eb else tb; cw=(min(ea,eb)/P.sum()+0.03)**-CFG['EW']
    act=(y>ACT).ravel(); W=np.sqrt(P).ravel()*act; per=min(per,int(act.sum())//2); q=np.sort(r.choice(len(W),per,replace=False,p=W/W.sum())); sel=np.zeros(len(W),bool); sel[q]=True
    F=rows(y,s,sel.reshape(-1,NB)); w=W[q].astype(np.float32); S=[F.astype(np.float16),t.ravel()[q].astype(np.float32),w*np.float32(cw/w.mean()*1300./per)]; o=None
    if 'mf' in s: p,w=blend_target(P,s['mf'],t); o=(p,w*np.float32(cw)); S.append((q//NB).astype(np.int32)); s['mf']=u8(s['mf']); s['e1']=np.rint(s['e1']).astype(np.uint8); s['e2']=np.rint(s['e2']).astype(np.uint8)
    if 'm' in s: s['m']=u8(s['m']); s['pm']=u8(s['pm'])
    if k==len(CFG['NC'])-1: s,sr={'FF':s['FF']} if 'FF' in s else None,None   # nothing is advanced past the last stage
    return s,sr,S,o
class Stage2:
    """two half-forests trained on disjoint crop folds"""
    def __init__(self,S,folds,seed,nt,**kw):
        n=sum(len(a[1]) for a in S); self.e=tflib.edges(np.concatenate([a[0][::max(1,n//250000)] for a in S]).astype(np.float32)); self.f=[]
        for h in (0,1):
            G=[a for a,f in zip(S,folds) if f==h]; Xq=np.concatenate([tflib.quantise(np.ascontiguousarray(a[0],np.float32),self.e) for a in G]); Y=np.concatenate([a[1] for a in G]); W=np.concatenate([a[2] for a in G])
            self.f.append(tflib.Forest().fit(Xq,Y,W,nt=nt,mtry=Xq.shape[1]//3,frac=0.6,seed=seed*1000+h*500,**kw)); del Xq
    def predict(self,y,F,half=None):
        act=y.ravel()>ACT; m=np.full(act.shape,.5,np.float32)
        if act.any(): Q=tflib.quantise(np.ascontiguousarray(F),self.e); m[act]=np.mean([f.predict(Q) for f in (self.f if half is None else [self.f[half]])],0)
        return tflib.fill(m.reshape(-1,NB),act.reshape(-1,NB),y)
def fit(items,spk,log=print,g=None):
    global CB,KR
    c=CFG; rng=np.random.default_rng(c['SEED']); n=len(items); el=lambda: round(time.time()-T0)
    if CB is None: k=np.sort(rng.permutation(n)[:c['NCB']]); CB=fit_codebook([items[i] for i in k],[spk[i] for i in k],log=log)
    need=max(c['NC']); jobs=[]; gr=[]; grp=rng.permutation(n)%4; pools={}
    for i in range(n): pools.setdefault((items[i][0],grp[i]),[]).append(i)
    for rep in range(c['NG']):
        for i in rng.permutation(n):   # first pass: original mixtures; later passes: new pairs within the same cross-fitting group
            p=pools[(items[i][0],grp[i])]; q=i if rep==0 else p[rng.integers(len(p))]
            if rep and spk[i][0]==spk[q][1]: q=i
            jobs.append((items[i],items[q],int(1000003*(rep+1)+i),rep>0)); gr.append(grp[i])
    jobs=jobs[:need]; gr=np.array(gr[:need]); folds=gr%2
    with Pool(4) as p: g=p.map(job_glob,jobs,chunksize=16)
    X=np.stack([a[0] for a in g]).astype(np.float64); Y=np.stack([a[1] for a in g]); gam=0.5/((X[:500,None]-X[None,:500])**2).sum(-1).mean()
    Q=np.zeros(Y.shape,np.float32)
    for f in range(4): Q[gr%4==f]=KRR().fit(X[gr%4!=f],Y[gr%4!=f],gam,0.3)(X[gr%4==f])
    KR=KRR().fit(X,Y,gam,0.3); log('profile regressor',X.shape,el(),flush=True)
    state=[None]*len(jobs); srs=[None]*len(jobs); STAGES.clear(); LIN.clear()
    for k,nc in enumerate(c['NC']):
        nc=plan(k,nc,el())
        if not nc: log('time limit: stopping before stage',k); break
        t1=time.time(); nc=min(nc,len(jobs)); per=int(c['ROWS'][k]/c['NC'][k]); state=state[:nc]; srs=srs[:nc]
        with Pool(4) as p: r=p.map(job_prep,[(jobs[i],folds[i],Q[i],state[i],srs[i],k,per) for i in range(nc)],chunksize=4)
        state=[a[0] for a in r]; srs=[a[1] for a in r]; S=[a[2] for a in r]; lin=None
        if k>=c['FH']:
            G=0; h=0; e0=e1=0.
            for a in r: Z=lin_feats(a[0]['FF']); w=a[3][1].astype(np.float64)[:,None]; G=G+(Z*w).T@Z; h=h+(Z*w).T@a[3][0]
            lin=np.linalg.solve(G+np.eye(len(G))*1e-3*G[-1,-1],h); S=[[attach(s[0].astype(np.float32),s[3],a[0]['FF'],lin).astype(np.float16),s[1],s[2]] for s,a in zip(S,r)]
        LIN.append(lin); del r; t2=time.time()
        STAGES.append(Stage2(S,folds[:nc],k+1,c['NT'][k],maxdepth=c['MD'],minleaf=c['ML'])); log('stage',k,'crops',nc,'rows',sum(len(s[1]) for s in S),'features',S[0][0].shape[1],'prep',round(t2-t1),'fit',round(time.time()-t2),'elapsed',el(),flush=True); del S
def separate(x,trace=None,nst=None):
    """mask of one speaker for a single mixture"""
    X,g=spec(x); y=ydb(X); P=np.abs(X[:,:NB])**2; s=dict(prof=KR(glob_feat(y,P).astype(np.float64)[None])[0].reshape(2,-1)); sr=None; tr=[]
    for k in range(len(STAGES) if nst is None else min(nst,len(STAGES))):
        if k:
            if k==CFG['FH']: sr=fh_search(y,CB)
            s=prepare(X,y,m,s.get('m'),k,sr)
        m=predict(y,s,k); tr.append(m)
        if trace is not None: trace.append(m)
    al=[m]
    for v in tr[:-1][::-1][:CFG['AVG']-1]: al.append(v if (P*(v-m)**2).sum()<(P*(1-v-m)**2).sum() else 1-v)
    m=np.clip(.5+CFG['SHARP']*(np.mean(al,0)-.5),0,1)
    if trace is not None: trace.append(m)
    return X,m
OUT=os.environ.get('OUT_DIR','/output')
def job_test(p):
    out=os.path.join(OUT,os.path.splitext(os.path.basename(p))[0]+'.f32'); x=read_wav(p); T=len(x); el=time.time()-T0
    try:
        if el>STOP_AT or np.mean(x**2)<1e-12: raise RuntimeError
        X,m=separate(x,nst=None if el<SHORT_AT else 2); m=pad(m); e=np.stack([st.inv(X*m,T),st.inv(X*(1-m),T)])
        if not np.isfinite(e).all(): raise RuntimeError
    except Exception: e=np.stack([x,x])
    e.astype('<f4').tofile(out); return 1
def training_items(roots,cap=7000):
    items=[]; spk=[]; r=np.random.default_rng(3)
    for root in roots:
        if not os.path.exists(os.path.join(root,'ids.csv')): continue
        rs=list_ids(root)
        if len(rs)>cap: rs=[rs[i] for i in np.sort(r.choice(len(rs),cap,replace=False))]
        items+=[(root,q['filename']) for q in rs]; spk+=[(q['s1'].split('-')[0],q['s2'].split('-')[0]) for q in rs]
    return items,spk
if __name__=='__main__':
    if os.environ.get('SEP_CFG'): CFG.update(eval('dict(%s)'%os.environ['SEP_CFG']))  # development override
    items,spk=training_items(os.environ.get('FIT_DIRS','/data/train:/data/dev').split(':')); print('training mixtures',len(items),flush=True)
    fit(items,spk); files=sorted(glob.glob(os.path.join(os.environ.get('TEST_DIR','/data/test'),'input','*.wav'))); print('test files',len(files),flush=True)
    with Pool(4) as p:
        for k,_ in enumerate(p.imap_unordered(job_test,files,chunksize=4)):
            if k%500==0: print(k,round(time.time()-T0),flush=True)
    print('done',round(time.time()-T0))
