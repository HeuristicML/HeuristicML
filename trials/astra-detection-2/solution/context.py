from rerank import *

# Features of groups of detections and of the neighboring proposals, used
# for calibration after box voting and suppression

def corrmat(d):
    y=np.zeros((d.n,20),f32)
    for i,a in enumerate(d.targets):y[i]=np.bincount(a[a[:,5]==0,4].astype(int),minlength=20)
    both=(y>0).astype(f32);n=both.sum(0);K=both.T@both;exp=np.outer(n,n)/len(y)
    corr=np.log((K+2+exp*.09)/(2+1.09*exp));np.fill_diagonal(corr,0)
    return corr

def cf(d,pred,ij,offsets,prob,x,train=False):
    corr=corrmat(d)
    def perimage(i):
        j=i if train else i+d.n
        l,r=offsets[i:i+2];v=pred[i];s=np.exp(v[:,4]);c=v[:,5].astype(i32)
        if len(c)==0:return None
        box=d.boxes[j];a=box[ij[l:r,0]];pr=prob[l:r][None,:]
        # overlap with pre-vote boxes
        hit=(ij[l:r,1][None,:]==c[:,None]);ov=iou(v[:,None,:],a[None,:,:]);oh=ov*hit
        m=oh*pr;wt=(m**2).sum(1);gm=wt+1.e-8
        peak=(m*oh).argmax(1);pk=pr.ravel()[peak]
        own=(hit*pr).max(1);other=((~hit)*pr).max(1)
        alt=(ov*(~hit)*pr).max(1)
        dist=oh[np.arange(len(c)),peak]
        a1=areas(v)**.5/np.sqrt(areas(box[0]))
        mw=(m**.7).sum(1)+.001
        cols=[s,pk,s/(pk+.001),own,pr.max()*np.ones(len(s)),other,alt,s/np.maximum(own,.0001),s/(other+.1),s-alt,s*s/(s+alt),
              np.log(s+.001)-other*.5,np.log(s+.001)-alt*.66,dist,a1]
        cols+=[m.max(1),wt,wt/(s*s+.01),m.sum(1),m.sum(1)/mw,(m*oh).sum(1)/(oh.sum(1)+.5),
            (oh>.38).sum(1),(oh>.50).sum(1),np.sum(m*m*oh,1)/gm,np.sum(m*m*pr,1)/gm]
        # spatial contexts from other detections
        ov=iou(v[:,None],v[None]);np.fill_diagonal(ov,0)
        mix=corr[c[:,None],c];pos=np.maximum(0,mix);neg=np.minimum(0,mix)
        same=c[:,None]==c;other=~same;np.fill_diagonal(same,False)
        highest=np.r_[True,np.diff(c)!=0];p=s*highest
        on=same*s;no=other*s
        oth=on.max(1);ot=no.max(1);sw=(on*ov).max(1);dx=(no*ov).max(1)
        ratio=a1[:,None]/np.maximum(a1[None,:],.001);st=np.minimum(ratio,1/ratio)
        cols+=[np.sum(mix*p,axis=1),np.sum(pos*p,axis=1),np.sum(neg*p,axis=1),(neg*no*ov).min(1),(pos*no*ov).max(1),(neg*no).min(1),(pos*no).max(1)]
        cols+=[on.sum(1),(on*st).max(1),oth,ot,sw,dx,s-oth,s-ot,s/(.05+oth),s/(.05+ot),s/(.1+dx),s-dx,(s+.01)/(sw+.01),
               (p[None,:]*other).sum(1),((p**2)[None,:]*other).sum(1),np.log(s+.001)-dx*.5,np.log(s+.001)-ot**2*.3]
        # some features on the central proposals
        z=x[l:r][peak];feature=np.column_stack(cols+[z[:,:17],z[:,24:33]])
        return feature
    z=np.ascontiguousarray(np.vstack([a for a in map(perimage,range(len(pred))) if a is not None]),f32)
    if not train:return z
    y=[];gi=[]
    for i,v in enumerate(pred):
        gt=d.targets[i]
        q=iou(v[:,None],gt[None,:])*(v[:,None,5]==gt[None,:,4]);label=q.max(1,initial=0)
        if len(gt):
            idx=q.argmax(1);label[(label>.45)&(gt[idx,5]>0)]=-1
            high=np.where(label>.5)[0];_,a=np.unique(idx[high],return_index=True)
            label[high[np.setdiff1d(np.arange(len(high)),a)]]=0
        y.extend(label);gi.extend([i]*len(label))
    return z,np.array(y,f32),np.array(gi,i32)

postkw=dict(t=.094,v=.38,delta=.31,sw=.99,alpha=13.,drop=.015,cross=.0)

def rescore(d,training,test,k=160,**kw):
    # out-of-bag calibration (whole image out)
    x,ij,off,po=training
    trainpred=post(d,po,ij,off,**postkw,start=0)
    tr,y,g=cf(d,trainpred,ij,off,po,x,True)
    x,ij,off,p1=test
    pred=post(d,p1,ij,off,**postkw)
    te=cf(d,pred,ij,off,p1,x,False)
    rf=Forest().fit(tr,y,g,k=k,leaf=24,depth=13,mtry=12,bg=.42,bins=80,width=.12,sample=.8,**kw)
    p=rf.predict(te)
    return pred,p
