"""Consensus boxes, per-side offset regressors and final contextual rescoring."""
from common import *
from post import sup
from rank import measures,Calibrator
from learn import NF
import forest

K=4

def nms(p,rated):
    prob=rated[:,1,:]; raw=rated[:,0,:]
    z=np.log((prob+.00058)/(1.075-.94*prob))+.017*np.minimum(raw,15.)
    out=np.zeros((20,K,5),'f');indices=np.empty((20,K),'i')
    sup(len(p),p[:,:4].copy(),z,K,out,.40,.273,.46,3.8,indices)
    bad=out[:,:,0]<-1e7
    out[bad,1:]=p[0,:4]
    return out,indices

def write(ts,dets):
    for j,name in enumerate(classes):
        with open('/output/comp3_det_test_'+name+'.txt','w') as f:
            for m,d in zip(ts,dets):
                for v in d[j]:
                    if v[0]<-1e6 or not np.isfinite(v).all() or min(v[3]-v[1],v[4]-v[2])<1:continue
                    f.write('%s %.7f %.2f %.2f %.2f %.2f\n'%(m.key,v[0],v[1]+1,v[2]+1,v[3],v[4]))
    say('detections written')

# geometry/calibration over the surviving detections

def edges(im,b,sz):
    e=cv2.imread('emap/'+im.key+'.png',cv2.IMREAD_GRAYSCALE).astype('f')/55
    h,w=e.shape
    I=cv2.integral(e)
    def sums(x,y,u,v):
        return I[v,u]+I[y,x]-I[y,u]-I[v,x]
    x,y,u,v=np.rint(b.T).astype('i');x=x.clip(0,w-1);y=y.clip(0,h-1);u=u.clip(1,w);v=v.clip(1,h)
    mean=sums(x,y,u,v)/np.maximum(1,(v-y)*(u-x))
    r=np.array([-.46,-.36,-.291,-.235,-.173,-.12,-.08,-.044,-.014,.014,.044,.08,.12,.173,.235,.291,.36,.46],'f')
    s=np.maximum(sz,48)[:,:,None]*r
    z=np.rint(b[:,:,None]+np.array([-1,-1,1,1],'f')[:,None]*s).astype('i')
    d=z[:,[0,2],:].clip(0,w);g=z[:,[1,3],:].clip(0,h)
    score=np.empty((len(b),4,len(r)),'f');cnt=np.empty_like(score)
    score[:,[0,2],:]=I[v[:,None,None],d]-I[y[:,None,None],d]
    score[:,[1,3],:]=I[g,u[:,None,None]]-I[g,x[:,None,None]]
    cnt[:,[0,2],:]=d*(v-y)[:,None,None];cnt[:,[1,3],:]=g*(u-x)[:,None,None]
    prof=np.abs(np.diff(score,axis=2))/np.maximum(1,abs(np.diff(cnt,axis=2)))
    rel=prof/(mean[:,None,None]+.06)
    inner=prof[:,:,:8].mean(2);outer=prof[:,:,9:].mean(2)
    dif=prof-outer[:,:,None]
    info=[outer,inner,prof[:,:,7:10].mean(2),prof.max(2),prof.argmax(2),outer/(inner+.05),inner-outer,rel.max(2),prof[:,:,7:10].max(2)-outer]
    return prof,rel,dif,*[np.stack(info,axis=-1)]

def dataset(tr,ts,pp,rated,pred,hx,cal):
    # per-class stats from opposite folds
    stats=[]
    for f in range(NF+1):
        gs=[];cs=[]
        for i,m in enumerate(tr):
            if i%NF==f:continue
            gs.append(measures(m.gt,m));cs.append(m.gt[:,4])
        q=np.vstack(gs);cls=np.concatenate(cs)
        stats.append(np.stack([np.r_[q[cls==j,:2].mean(0),q[cls==j,:2].std(0)] for j in range(20)]))
    ms=tr+ts
    def make(k):
        im=ms[k];p=pp[k];rt=rated[k];train=k<len(tr);fold=k%NF if train else NF
        if not hasattr(im,'w'):
            from PIL import Image as PIL
            with PIL.open(im.path) as pic:im.w,im.h=pic.size
        out,indices=nms(p,rt)
        # retain top detector hypotheses for further work
        ix,iy=np.where(out[:,:,0]>-5.45)
        i=indices[ix,iy];c=ix.copy()
        z=out[ix,iy];b=z[:,1:].copy();n=len(b)
        if n==0:return out,None
        sk=z[:,0]
        if train:
            # additional training data for alignment
            ov=iou(p,im.gt);ip,ib=np.where(ov>.32)
            ip=ip[::2];ib=ib[::2]
            c=np.r_[c,im.gt[ib,4].astype('i')];i=np.r_[i,ip];b=np.vstack([b,p[ip,:4]])
        widths=b[:,2:4]-b[:,:2];sz=np.tile(widths,2)
        sign=np.array([-1,-1,1,1],'f');dd=(p[None,:,:4]-b[:,None,:])*(sign/sz)[:,None,:]
        room=np.c_[b[:,0],b[:,1],im.w-b[:,2],im.h-b[:,3]]/sz
        g=measures(b,im);r=g[:,0];area_=g[:,1]
        rat=np.array([1,-1,1,-1],'f')
        L,G,H,ho=cal.norm.transform(pred[k],hx[k],train)
        loc=L[0];h=H[0];f=G[0]
        P=rt[:,1,:]; R=rt[:,0,:]
        prob=P[i,c]; raw=R[i,c]
        prior=cal.priors[fold]; cm=stats[fold][c]
        dims=prior(g)
        geof=[q[np.arange(len(q)),c] for q in dims]
        adj=iou(b,p)
        w=adj*adj;pr=P[:,c].T
        regscore=loc[:,c].T
        ss=(w*pr).sum(1);support=ss/(P.sum(0)[c]+.005)
        good=(adj>.27)*(pr**2)
        lscore=h[:,c].T
        generic=[g[:,0],g[:,1],g[:,2],g[:,3],area_-cm[:,1],cm[:,0],cm[:,1],cm[:,2],cm[:,3],
                 prob,raw,ho[i],loc[i,c],h[i,c],f[c],support,ss,pr.max(1),prob/(.003+pr.max(1)),p[i,5],p[i,4]]
        for j in range(len(L)-6):generic.extend([L[6+j][i,c],G[6+j][c]])
        # location estimates for individual faces of the box
        faces=[sz,room,room[:,[2,3,0,1]],np.repeat(np.array([[0,1,2,1]],'f'),len(b),0),r[:,None]*rat,
               (r-cm[:,0])[:,None]*rat,cm[:,0,None]*rat,dd[np.arange(len(i)),i],(sz[:,[1,0,3,2]]-sz)/sz]
        near=[]
        for j,W in enumerate((good,w*pr,w*w*(p[:,5]+.012),w*np.exp(np.minimum(regscore,7)),w*np.exp(np.minimum(lscore,7)))):
            W=W/(W.sum(1,keepdims=True)+1.e-8)
            def mean(v):return (v*W[:,:,None]).sum(1)
            u=mean(dd);s=mean(abs(dd))
            faces.extend([u,s]); near.extend([s.mean(1),u.sum(1)])
        side=np.concatenate([np.stack(faces,2),*edges(im,b,sz),np.broadcast_to(np.stack(generic,1)[:,None,:],(len(b),4,len(generic)))],axis=2).astype('f')
        # response context rescoring
        votes=[]
        nearreg=adj>.3
        for a in (P,loc,h,R):
            m=a[:,c].T; avg=(m*adj).sum(1)/(adj.sum(1)+.01)
            fx=np.max(np.where(nearreg,m,-1.e5),1)
            vs=np.max(a,0)[c]
            votes.extend([a[i,c],vs,avg,fx,fx-vs])
        votes.extend([np.maximum(0,(good.sum(1)-prob**2))**.5, (pr*adj).sum(1)/(adj.sum(1)+.03),lscore.max(1)-h[i,c]])
        # conditional context from other high scoring detections
        same=np.eye(20,dtype='f')[c];diff=1-same
        comp=np.maximum(P.max(0),0)[None,:]*prior.seg.T[c]
        other=(adj@P)/(adj.sum(1,keepdims=True)+.001)
        comp2=(diff*(adj**3@P)/(adj**3).sum(1,keepdims=True).clip(.1)).max(1)
        comp3=(diff*P[i]).max(1)
        co=prior.cop.T[c]
        votes.extend([comp.max(1),comp.sum(1),comp2,comp3,(other*diff).max(1),P[i].sum(1),P.max(0)@prior.cop[:,c],prior.freq[c],np.log(prior.nums[c]),prob-comp3,prob-comp.max(1),
                      L[1][i,c],L[2][i,c],L[3][i,c],L[4][i,c],L[5][i,c],G[4][c],G[5][c],H[1][i,c],H[2][i,c]])
        calX=np.column_stack([np.stack(generic+votes+near+geof,1)[:n],sk,iy,sk-out[ix,0,0],out[ix,0,0],np.maximum(-8,out[ix,1,0])]).astype('f')
        if train:
            overlap=iou(b,im.gt)*(im.gt[None,:,4]==c[:,None]);best=overlap.argmax(1)
            val=overlap.max(1);gt=im.gt[best]
            d=(gt[:,:4]-b)*sign/sz
            sel=(val>.293)&(val<=1.001)
            quality=np.clip((val-.38)/.245,0,1)*(.995-.14*gt[:,5]);quality=quality[:n]
            # lower duplicate hypotheses
            for j in range(1,K):
                st=np.where((iy==j)&(val[:n]>.45))[0]
                for t in st:
                    if np.any((best[:t]==best[t])&(val[:t]>.5)):quality[t]*=.12
            return side[sel].reshape(sel.sum()*4,-1 if sel.any() else side.shape[-1]),d[sel].ravel(),calX,quality
        return out,(ix*K+iy,side.reshape(4*len(side),-1),calX)
    say('features after voting')
    A=[]
    for k in range(len(tr)):
        v=make(k)
        if len(v)==4:A.append(v)
    sx,sy,x,y=zip(*A);S=np.vstack(sx);t=np.concatenate(sy);X=np.vstack(x);Y=np.concatenate(y)
    del A,sx,sy,x,y
    say('train regressors',S.shape,X.shape,Y.sum())
    box=forest.trainrf(S,t.clip(-.39,.39),nt=96,seed=83,leaf=28,depth=16,trials=27,bagsize=int(len(t)*.74))
    score=forest.trainrf(X,Y,nt=144,seed=735,leaf=41,depth=15,trials=21,bagsize=int(len(Y)*.72))
    say('refine')
    def predict(i):
        z,w=make(i);r=np.zeros((20*K,5),'f')
        if w is not None:
            ind,sx,x=w
            r[ind,1:]=forest.predictrf(box,sx).reshape(-1,4)
            r[ind,0]=forest.predictrf(score,x)
        return z,r.reshape(20,K,5)
    return map(np.stack,zip(*(predict(i) for i in range(len(tr),len(ms)))))

def adjust(ts,z,r,a=.94,b=.63,grow=.0):
    q=z.copy()
    gate=np.clip((z[:,:,:,0]+5.46)/1.8,0,1)
    y=r[:,:,:,0]
    q[:,:,:,0]+=b*gate*(np.log((y+.0007)/(1.07-y))-z[:,:,:,0])
    delta=np.tile(q[:,:,:,3:]-q[:,:,:,1:3],2)*np.array([-1,-1,1,1],'f')*(grow*.5+a*r[:,:,:,1:])
    q[:,:,:,1:]+=delta*gate[:,:,:,None]
    for m,p in zip(ts,q):
        p[:,:,1::2]=p[:,:,1::2].clip(0,m.w)
        p[:,:,2::2]=p[:,:,2::2].clip(0,m.h)
        # mild soft suppression, recompute overlaps after alignment
        for j in range(1,p.shape[1]):
            u=p[:,j,1:];v=p[:,:j,1:]
            inter=np.maximum(0,np.minimum(u[:,None,2:],v[:,:,2:])-np.maximum(u[:,None,:2],v[:,:,:2])).prod(-1)
            ov=inter/(area(u)[:,None]+area(v)-inter)
            p[:,j,0]-=2.*(ov/(1+np.exp((-p[:,:j,0]).clip(-20,20)))).max(1)
    return q

