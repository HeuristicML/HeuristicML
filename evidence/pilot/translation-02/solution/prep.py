# Corpus-driven decompounding and inflectional backoff.
import re,sys,math
from collections import Counter,defaultdict
from functools import lru_cache
nums=re.compile('^[0-9]+(?:[.,][0-9]+)+$')
pun=str.maketrans('.,',',.')
def read(f):
    return [[w.translate(pun) if nums.match(w) else w for w in l.split()] for l in open(f)]
x=read('/data/train/source.de')
fx=Counter(w for s in x for w in s)
fy=Counter(open('/data/train/reference.en').read().split())
ends=('', 's','e','en','er','n','es','em')
verb=('t','st','et','ten','est','te','test','tet','end','endend','enden','ende','ern','ern','es','er','en','em','e','s','')
fold=str.maketrans({'ä':'a','ö':'o','ü':'u','ß':'ss'})
@lru_cache(None)
def inflect(w):
    if len(w)<5 or fx[w] or fy[w]: return w
    best=(0,w)
    for a in ends:
        if not w.endswith(a) or len(w)-len(a)<4: continue
        root=w[:len(w)-len(a)]
        for b in ends:
            z=root+b
            if not fx[z]: continue
            val=math.log(2+min(200,fx[z]))-0.68*(len(a)+len(b))-(not a)*1.35
            if val>best[0]: best=(val,z)
    return best[1]

def roots(w):
    if not w.isalpha() or len(w)<4:return
    v=w.translate(fold)
    for e in verb:
        if v.endswith(e) and len(v)-len(e)>=4:
            a=v[:len(v)-len(e)]
            yield a,len(e)
            if a.startswith('ge') and len(a)>=6 and e:yield a[2:],len(e)+2
stems=defaultdict(list)
for w in fx:
    for r,l in roots(w): stems[r].append((w,l))
@lru_cache(None)
def backoff(w):
    if fx[w] or fy[w] or len(w)<5 or not w.isalpha():return w
    u=inflect(w)
    if u!=w:return u
    if any(z in w for z in ('ae','oe','ue')):
        v=w.replace('ae','ä').replace('oe','ö').replace('ue','ü')
        if fx[v]:return v
    best=(-.3,w)
    for a,n in roots(w):
        for v,m in stems.get(a,()):
            if a[0]!=v[0] and n>=3:continue
            s=math.log(1+min(150,fx[v]))*.7-.6*(n+m)-(.6 if len(a)<=4 else 0)
            if n+m>=4 and len(a)<=4:continue
            best=max(best,(s,v))
    i=w.find('zu',3)
    if i>0 and fx[w[:i]+w[i+2:]]:return w[:i]+w[i+2:]
    return best[1]

@lru_cache(None)
def convert(w):
    f=fx[w]
    if f>6 or len(w)<4 or fy[w]>=max(1,f*.2) or '&' in w:return [w]
    orig=w if f else backoff(w)
    score=math.log(max(6,f*17))
    cut=[orig]
    if orig!=w:score=math.log(max(40,fx[orig]*12))
    # Choose the maximum geometric mean parse, penalizing
    # short pieces, uncertain boundaries and excessive fragmentation.
    if 7<=len(w)<=54:
        dp={(0,0):(0,[])}
        for i in range(len(w)-2):
            for r in range(5):
                if (i,r) not in dp:continue
                p,ws=dp[i,r]
                for j in range(i+3,len(w)+1):
                    if not i and j==len(w):continue
                    z=w[i:j]; fin=j==len(w)
                    if fin and not f:z=inflect(z)
                    if fx[z]<max(1 if not f else 2,f//2):continue
                    v=min(2200,fx[z]);q=p+math.log(v)
                    hy=i>0 and w[i-1]=='-' or w[j:j+1]=='-'
                    if not hy:
                        if len(z)<=3:q-=3.8
                        if len(z)==4:q-=.9
                        if fx[z]>10000:q-=4
                        if len(z)<4 and fx[z]>1000:q-=1.5
                    else:q+=1.5
                    if z!=w[i:j]:q-=1.1
                    for a,c in [('',0),('-',0),('s',.65),('es',1.6),('en',1.25),('n',1.2),('er',1.6)]:
                        if a and (not w.startswith(a,j) or j+len(a)+3>len(w)):continue
                        k=j+len(a)
                        if (k,r+1) not in dp or q-c>dp[k,r+1][0]:dp[k,r+1]=(q-c,ws+[z])
        for r in range(2,6):
            if (len(w),r) not in dp:continue
            pts,ws=dp[len(w),r]
            val=pts/r-.8*(r-2)
            if val>score:score=val;cut=ws
    if cut==[w] and not f and '-' in w:
        parts=[backoff(z) for z in w.split('-') if z]
        if len(parts)>1 and all(len(z)>=2 for z in parts) and sum(fx[z]>0 for z in parts)>=len(parts)-1:cut=parts
    return cut

def write(x,file):
    n=mod=unk=0
    with open(file,'w') as out:
        for s in x:
            t=[]
            for w in s:
                u=convert(w);mod+=u!=[w];unk+=not fx[w];n+=1;t+=u
            print(*t,file=out)
    print(file,n,mod,unk,file=sys.stderr)
def dekey(w):
    best=(0,w)
    for r,l in roots(w):
        score=math.log(len(stems[r]))-.25*l
        if score>best[0]:best=score,r
    return best[1]
def enkey(w):
    if len(w)<4 or not w.isalpha():return w
    if w.endswith('ies') and len(w)>=5:return w[:-3]+'y'
    for e in ('ing','ed','s'):
        if w.endswith(e) and len(w)-len(e)>=3:
            base=w[:-len(e)]
            if e!='s':
                if fy[base+'e']>fy[base]:return base+'e'
                if base[-1]==base[-2] and fy[base[:-1]]>fy[base]:return base[:-1]
            return base
    return w
def groups(vocab,key,file):
    with open(file,'w') as o:
        ids={};print(0,1,2,file=o)
        for w in vocab:print(ids.setdefault(key(w),len(ids)+3),file=o)
    print(file,len(vocab),len(ids),file=sys.stderr)
write(x,'train.d')
write(read('/data/dev/source.de'),'dev.d')
write(read(sys.argv[1]+'/source.de'),'test.d')
groups(Counter(open('train.d').read().split()),dekey,'de.grp')
groups(fy,enkey,'en.grp')
