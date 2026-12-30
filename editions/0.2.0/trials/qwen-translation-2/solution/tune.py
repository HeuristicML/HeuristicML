import subprocess, json, itertools, sys, time
def ev(w, beam=100, dl=6):
    open('model/weights.txt','w').write(' '.join('%.6f'%x for x in w)+'\n')
    subprocess.run(['./bin/decode','dev_tune.de','/output/tune.en','--threads','4','--beam',str(beam),'--dl',str(dl)],capture_output=True)
    r=subprocess.run(['sacrebleu','dev_tune.en','-i','/output/tune.en','-m','bleu','-lc','-tok','none','-s','none','--force'],capture_output=True,text=True)
    return json.loads(r.stdout)['score']
def vec(a,b,lm,word,phrase,dist,count):
    return [a,a,b,b,count,lm,dist,word,phrase]
grids={
 'a':[0.05,0.15,0.3,0.5],
 'b':[0.1,0.3,0.6,1.0],
 'lm':[0.4,0.8,1.2,1.8],
 'word':[-1.0,0.0,1.0,2.0,3.0,4.0],
 'phrase':[-2.0,-1.0,0.0,1.0],
 'dist':[-1.0,-0.5,-0.2,0.0],
 'count':[0.0,0.15,0.4],
}
cur={'a':0.2,'b':0.3,'lm':1.0,'word':1.0,'phrase':0.0,'dist':-0.3,'count':0.0}
cache={}
def score(p):
    key=tuple(round(p[k],4) for k in ['a','b','lm','word','phrase','dist','count'])
    if key in cache: return cache[key]
    v=ev(vec(**p)); cache[key]=v; return v
best=score(cur); print('start',round(best,3),cur,flush=True)
t0=time.time()
for pas in range(1):
    for k in ['word','lm','phrase','a','b','dist','count']:
        bv=best; bx=cur[k]
        for x in grids[k]:
            if x==cur[k]: continue
            p=dict(cur); p[k]=x; v=score(p)
            if v>bv: bv=v; bx=x
        if bv>best+1e-4:
            cur[k]=bx; best=bv
        print('pass',pas,k,'->',round(best,3),{kk:round(vv,3) for kk,vv in cur.items()},'elapsed',int(time.time()-t0),flush=True)
w=vec(**cur)
open('weights_tuned.txt','w').write(' '.join('%.6f'%x for x in w)+'\n')
print('FINAL',round(best,3),w)
