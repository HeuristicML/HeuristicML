from fh import *
def contours(path,Rj=6,split_close=0,minlen=2):
    """List of (stream, t0, t1) continuous voiced runs in each stream."""
    T=len(path); out=[]
    for k in (0,1):
        p=path[:,k]; o=path[:,1-k]; t=0
        while t<T:
            if p[t]==0: t+=1; continue
            s=t
            while t+1<T and p[t+1]>0 and abs(p[t+1]-p[t])<=Rj and not (split_close and o[t]>0 and abs(o[t]-p[t])<split_close and False): t+=1
            if t-s+1>=minlen: out.append((k,s,t+1))
            t+=1
    return sorted(out,key=lambda c:c[1])
def components(cons,T,minov=1):
    """Connected components of overlapping contours -> frame-wise component id (nearest for uncovered frames)."""
    n=len(cons); par=list(range(n))
    def find(i):
        while par[i]!=i: i=par[i]
        return i
    for i in range(n):
        for j in range(i+1,n):
            ov=min(cons[i][2],cons[j][2])-max(cons[i][1],cons[j][1])
            if ov>=minov and cons[i][0]!=cons[j][0]: par[find(j)]=find(i)
    lab=[find(i) for i in range(n)]; u=sorted(set(lab)); lab=[u.index(l) for l in lab]
    fr=-np.ones(T,int)
    for c,l in zip(cons,lab): fr[c[1]:c[2]]=l
    if len(u):
        idx=np.where(fr>=0)[0]; a=np.arange(T); nx=idx[np.argmin(np.abs(a[:,None]-idx[None]),1)]; fr=fr[nx]
    else: fr[:]=0
    return lab,fr,max(1,len(u))
