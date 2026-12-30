import sys, math, random, collections
import numpy as np
def ngrams(toks,n): return collections.Counter(tuple(toks[i:i+n]) for i in range(len(toks)-n+1))
def load(nbestfn, reffn, limit):
    refs=[l.split() for l in open(reffn,encoding='utf-8').read().splitlines()][:limit]
    refcounts=[{n:ngrams(r,n) for n in range(1,5)} for r in refs]
    reflens=[len(r) for r in refs]
    Fs=[];CC=[];DEN=[];LEN=[];offs=[0];ids=[]
    cur=0; rows=[]
    for line in open(nbestfn,encoding='utf-8'):
        p=line.rstrip('\n').split('\t')
        i=int(p[0])
        if i!=cur:
            offs.append(len(rows)); cur=i
        f=[float(x) for x in p[1].split()]; toks=p[2].split()
        cc=[0]*4
        for n in range(1,5):
            g=ngrams(toks,n); rc=refcounts[i][n]
            cc[n-1]=sum(min(c,rc[ng]) for ng,c in g.items())
        L=len(toks)
        rows.append((f,cc,[max(0,L-n+1) for n in range(1,5)],L))
    offs.append(len(rows))
    F=np.array([r[0] for r in rows]); CC=np.array([r[1] for r in rows],dtype=np.float64)
    DEN=np.array([r[2] for r in rows],dtype=np.float64); LEN=np.array([r[3] for r in rows],dtype=np.float64)
    offs=np.array(offs)
    # keep only sentences with candidates
    present=set()
    for line in open(nbestfn,encoding='utf-8'):
        present.add(int(line.split('\t',1)[0]))
    RL=sum(reflens[i] for i in present if i<len(reflens))
    return F,CC,DEN,LEN,offs,RL
def make_eval(F,CC,DEN,LEN,offs,RL):
    slices=[(offs[i],offs[i+1]) for i in range(len(offs)-1) if offs[i+1]>offs[i]]
    def ev(w):
        s=F@w
        tot=np.zeros(4); den=np.zeros(4); hl=0.0
        for a,b in slices:
            j=a+int(np.argmax(s[a:b]))
            tot+=CC[j]; den+=DEN[j]; hl+=LEN[j]
        if min(tot)<=0: return 0.0
        lp=sum(math.log(tot[n]/max(den[n],1)) for n in range(4))/4
        bp=1.0 if hl>RL else math.exp(1-RL/max(hl,1))
        return 100*bp*math.exp(lp)
    return ev
def envelope_lines(lines):
    lines=sorted(lines,key=lambda x:(x[0],x[1]))
    hull=[]
    for m,b in lines:
        if hull and hull[-1][0]==m:
            if hull[-1][1]>=b: continue
            hull.pop()
        while len(hull)>=2:
            m1,b1=hull[-2]; m2,b2=hull[-1]
            x1=(b1-b2)/(m2-m1); x2=(b2-b)/(m-m2)
            if x2<=x1: hull.pop()
            else: break
        hull.append((m,b))
    return [(hull[i][1]-hull[i+1][1])/(hull[i+1][0]-hull[i][0]) for i in range(len(hull)-1)]
def optimize(F,CC,DEN,LEN,offs,RL,w0,iters=6,seed=0,maxpts=120):
    ev=make_eval(F,CC,DEN,LEN,offs,RL)
    w=np.array(w0,dtype=np.float64)
    best=ev(w)
    rng=random.Random(seed)
    slices=[(offs[i],offs[i+1]) for i in range(len(offs)-1) if offs[i+1]>offs[i]]
    for it in range(iters):
        improved=False
        order=list(range(9)); rng.shuffle(order)
        for k in order:
            bps=[]
            base=F@w - w[k]*F[:,k]
            for a,b in slices:
                lines=list(zip(F[a:b,k].tolist(),base[a:b].tolist()))
                bps.extend(envelope_lines(lines))
            bps=sorted(set(bps))
            if not bps: continue
            if len(bps)>maxpts:
                idx=np.linspace(0,len(bps)-1,maxpts).astype(int)
                bps=[bps[i] for i in idx]
            pts=[bps[0]-1.0]+[(bps[i]+bps[i+1])/2 for i in range(len(bps)-1)]+[bps[-1]+1.0]
            bestv=best; bestx=w[k]
            for x in pts:
                w2=w.copy(); w2[k]=x; v=ev(w2)
                if v>bestv: bestv=v;bestx=x
            if bestv>best+1e-5:
                w[k]=bestx; best=bestv; improved=True
        print(' iter',it,'BLEU',round(best,3),flush=True)
        if not improved: break
    return w,best
if __name__=='__main__':
    nb,reffn,limit,outfn=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
    F,CC,DEN,LEN,offs,RL=load(nb,reffn,limit)
    w0=[0.25,0.25,0.25,0.25,0.0,1.0,-0.3,-0.5,0.0]
    ev=make_eval(F,CC,DEN,LEN,offs,RL)
    print('init BLEU',round(ev(np.array(w0)),3),flush=True)
    bestw=None;bestv=-1
    nrest=int(sys.argv[5]) if len(sys.argv)>5 else 3
    for seed in range(nrest):
        if seed==0: w=w0
        else: w=[x*(0.5+random.Random(seed*17+i).random()) for i,x in enumerate(w0)]
        w,v=optimize(F,CC,DEN,LEN,offs,RL,w,seed=seed)
        print('restart',seed,'BLEU',round(v,3),'w',[round(x,4) for x in w],flush=True)
        if v>bestv: bestv=v;bestw=w
    open(outfn,'w').write(' '.join('%.6f'%x for x in bestw)+'\n')
    print('BEST',round(bestv,3))
