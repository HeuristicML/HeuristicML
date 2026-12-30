"""Train and apply region proposal, appearance, shape, calibration and localization models."""
from common import *
import resource,gc
import learn, hog, gen, rank, refine

def trim():
    gc.collect()
    ct.CDLL('libc.so.6').malloc_trim(0)
    say('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)

def elapsed():return time.time()-int(os.environ.get('BEGIN_TIME',start))

def first(tr,ts):
    say('training images',len(tr),'target images',len(ts))
    pp=gen.gen(tr,ts,n=184,save=True)
    trim();return pp

def appearance(tr,ts,pp):
    # protect fitting/inference time on slower machines
    if elapsed()>690:
        learn.SCALES=(4.,5.7,8.,11.,16.,23.,31.)
        for i,x in enumerate(pp):pp[i]=x[:150]
    pred=learn.fv_detector(tr,ts,pp)
    trim();return pred

def finish(tr,ts,pp,pred):
    sec=elapsed()
    n=184
    if not hog.fast:n=65
    if sec>2050:n=min(n,148)
    if sec>2220:n=min(n,100)
    if sec>2450:n=min(n,56)
    if n<184:
        pred=[(a[:n],b) for a,b in pred];pp=[p[:n] for p in pp]
    say('time so far',sec,'proposal limit',n)
    if sec<2670:
        hx=hog.det(tr,ts,pp)
        trim()
    else:
        # Reserve time for calibration even if very far behind schedule.
        def approx(a,p):
            s=np.sum(a[:,:6],1);v=np.column_stack([s,p[:,5]])
            return np.stack([v,v],1)
        hx=[approx(v,p) for (v,g),p in zip(pred,pp)]
    cal=rank.Calibrator(tr,pp,pred,hx)
    rated=cal.detector(tr,ts,pp,pred,hx,nt=184 if elapsed()<2950 else 80)
    trim()
    if elapsed()<3250:
        z,r=refine.dataset(tr,ts,pp,rated,pred,hx,cal)
        out=refine.adjust(ts,z,r)
    else:
        out=[refine.nms(p,q)[0] for p,q in zip(pp[len(tr):],rated[len(tr):])]
    refine.write(ts,out)
    trim()

if __name__=='__main__':
    tr,ts=data()
    pp=first(tr,ts)
    pred=appearance(tr,ts,pp)
    finish(tr,ts,pp,pred)
