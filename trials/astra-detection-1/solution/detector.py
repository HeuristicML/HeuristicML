"""Two-pass region detector. All training is done locally on VOC.

First pass: share the work of computing Fisher statistics for overlapping
regions. Cross-fit ridge classifiers for hard-window selection. Train both
joint (cross-class) and category-specific models with the selected windows.

Second pass: compute features after warping individual ROIs to a common
coordinate system. Combine the scale-normalized and original resolutions.
"""
from data import *
import feat,learn,warp,prop,post,quality,extra

def extract(enc,paths,rect,image=False):
    bounds=np.cumsum([0]+list(map(len,rect)))
    X=np.empty((bounds[-1],enc.d),np.int8)
    im=np.empty((len(paths),enc.id),np.int8) if image else None
    def run(i):
        x,z=enc.encode(paths[i],rect[i],image);X[bounds[i]:bounds[i+1]]=x
        if image:im[i]=z
    with fut.ThreadPoolExecutor(4) as pool:
        list(pool.map(run,range(len(paths))))
    return X,im

def predict(enc,paths,rect,models,context=None,split=None):
    bounds=np.cumsum([0]+list(map(len,rect))).astype('i')
    cv=split is not None
    if cv:
        banks=[learn.Bank([p],enc.boxdims) for p in models]
    else:banks=[learn.Bank(models,enc.boxdims)]
    scores=np.empty((1 if cv else len(models),bounds[-1],20),'f')
    ctx=None if context is None else np.empty((len(paths),20),'f')
    def run(i):
        x,z=enc.encode(paths[i],rect[i],context is not None)
        scores[:,bounds[i]:bounds[i+1]]=banks[split[i] if cv else 0].score(x,rect[i])
        if context is not None:ctx[i]=z.astype('f')@context[0]+context[1]
    with fut.ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(run,range(len(paths)))):
            if i%1500==1499:watch('predicted',i+1)
    return scores,ctx,np.concatenate(rect),bounds

def sample_rects(props,gt,number,seed,negs=None):
    rng=np.random.RandomState(seed);out=[];labels=[]
    for i,(p,g) in enumerate(zip(props,gt)):
        valid=np.flatnonzero(iou(p,g).max(axis=1,initial=0)<.30)
        idx=rng.choice(valid,min(number,len(valid)),replace=False)
        b=np.row_stack([g[:,:4],p[idx,:4]])
        if negs is not None:b=np.row_stack([b,negs[i]])
        out.append(b.astype('f'));labels.append(np.row_stack([g[:,4:6],np.full((len(b)-len(g),2),-1)]))
    return out,np.concatenate(labels)

def first(enc,train,gt,cand):
    rect,labels=sample_rects([p[:240] for p in cand],gt,3 if learn.USE_BYTES else 2,381)
    X,images=extract(enc,train,rect,True);watch('initial features')
    ctx=learn.fit_context(images,gt);del images
    folds=3 if learn.USE_BYTES else 2
    split=np.random.RandomState(9035).permutation(np.arange(len(train))%folds)
    cv=np.repeat(split,list(map(len,rect)))
    models=learn.joint(X,labels,np.concatenate(rect),1.33,.55,cv)
    return models[folds:],ctx,models[:folds],split

def mine(enc,train,gt,cand,cv,split):
    v,_,rect,o=predict(enc,train,cand,cv,split=split)
    watch('mining')
    loc=v[0];h=np.repeat(split,np.diff(o))
    for f in range(len(cv)):
        mask=h==f;loc[mask]=post.norm(loc[mask])
    a,r=post.geom(rect,gt);base=loc+.27*a+.08*r+.46*np.log(rect[:,4:5]+.004)
    rng=np.random.RandomState(97745)
    boxes=[];positive=[];aug=[];hard=[];common=[];rand=[];warpneg=[];tot=0
    for i,(p,g) in enumerate(zip(cand,gt)):
        box=p[:,:4];ov=iou(box,g);m=ov.max(1,initial=0)
        # high scoring false positives for each classifier
        b=base[o[i]:o[i+1]]
        for j,c in enumerate(g[:,4]):b[ov[:,j]>=.28,c]=-100
        best=np.argmax(b,axis=0);s=b[best,np.arange(20)]
        w=np.column_stack((best,np.arange(20),s))
        w=w[s>-20]
        # diverse hard background pool shared across classifiers
        ix=[];t=b.max(1);t[m>.28]=-100
        for k in range(3):
            j=t.argmax()
            if t[j]<-50:break
            ix.append(j);t[iou(box,box[j:j+1])[:,0]>.32]=-100
        warpneg.append(box[ix[:2]])
        augidx=[]
        for j,c in enumerate(g[:,4]):
            if g[j,5]:continue
            choices=np.flatnonzero((ov[:,j]>=.56)&(ov[:,j]<=.9))
            if len(choices):augidx.append((rng.choice(choices),c))
        bg=np.flatnonzero(m<.3);rd=rng.choice(bg,min(1,len(bg)),replace=False)
        idx=np.unique(np.concatenate([w[:,0],ix,[a for a,b in augidx],rd]).astype('i'))
        boxes.append(np.row_stack([g[:,:4],box[idx]]).astype('f'))
        positive.extend([[tot+j,c,d] for j,(c,d) in enumerate(g[:,4:6])]);tot+=len(g)
        look=np.zeros(len(p),'i');look[idx]=tot+np.arange(len(idx));tot+=len(idx)
        w[:,0]=look[w[:,0].astype('i')];hard.extend(w)
        common.extend(look[ix]);rand.extend(look[rd]);aug.extend([[look[k],c] for k,c in augidx])
    return boxes,np.int32(positive),np.int32(aug),np.float32(hard),np.int32(common),np.int32(rand),warpneg

def specialized(X,pos,aug,hard,rand):
    rng=np.random.RandomState(7100)
    ws=[];bs=[]
    for c in range(20):
        negative_ids=hard[hard[:,1]==c,0].astype('i')
        r=rng.choice(rand,min(1650,len(rand)),replace=False)
        j=pos[pos[:,1]==c];w=np.where(j[:,2],.68,1.)
        add=aug[aug[:,1]==c,0]
        ix=np.concatenate([j[:,0],negative_ids,r,add]);x=X[ix]
        K=learn.symgram(x,.08)
        y=np.zeros((len(x),1),'f');y[:len(j),0]=w;y[len(x)-len(add):]=1.
        A=learn.direct(K,y,K.diagonal()[:len(y)].copy(),.70);del K
        ws.append(learn.get_weights(x,A));bs.append(.08*A.sum(0))
    watch('hard negatives trained')
    return np.column_stack(ws),np.concatenate(bs)

def second(enc,train,sel):
    boxes,pos,aug,hard,common,rand,_=sel
    X,_=extract(enc,train,boxes);watch('mined features',X.shape)
    if not learn.USE_BYTES:
        # Smaller training set on processors without fast byte arithmetic
        hard=hard[hard[:,2]>np.percentile(hard[:,2],42)]
        single=specialized(X,pos,aug[::2],hard,rand)
        return [single, single]
    single=specialized(X,pos,aug,hard,rand)
    ix=np.r_[pos[:,0],common,rand]
    labs=np.concatenate([pos[:,1:],np.tile([-1,-1],(len(common)+len(rand),1))])
    x=X[ix];del X
    shared=learn.joint(x,labs,None,.88,0)
    return [single]+shared

def train_warped(encoder,paths,sel):
    # Relative to its own classifier, take a little over half of the
    # highest-scoring negative images per class. Use a shared pool of
    # false alarms and random background as additional negatives.
    boxes,pos,_,hard,common,rand,_=sel
    n=int(.62*len(paths))
    def select(c):
        h=hard[hard[:,1]==c]
        return h[np.argsort(-h[:,2])[:n]]
    h=np.concatenate([select(c) for c in range(20)])
    indices=np.concatenate([pos[:,0],h[:,0].astype('i'),common,rand])
    bounds=np.cumsum([0]+list(map(len,boxes)))
    mask=np.zeros(bounds[-1],bool);mask[indices]=True
    rect=[b[mask[i:j]] for i,j,b in zip(bounds,bounds[1:],boxes)]
    mapping=mask.cumsum()-1
    X,_=extract(encoder,paths,rect);watch('warped features',X.shape)
    neg=mapping[np.r_[common,rand]].astype('i')
    np.random.RandomState(226).shuffle(neg)
    h[:,0]=mapping[h[:,0].astype('i')];pos=pos.copy();pos[:,0]=mapping[pos[:,0]]
    return [specialized(X,pos,np.zeros((0,2),'i'),h,neg)]

def combine(scores,w):
    return post.norm(sum(post.norm(x)*z for x,z in zip(scores,w)))

def choose(loc,ct,b,o,gt,K=108):
    s=post.combine(loc,ct,b,o,gt,.16,.37,.1,.42)
    u=s.max(1)-.12*np.log(b[:,4]+.007)
    picks=[]
    for i,j in zip(o,o[1:]):
        k=min(j-i,K)
        q=u[i:j].copy();q[:k//3]+=3
        picks.append(i+np.argpartition(-q,k-1)[:k])
    return picks

def detect(train,test,gt,cand,props,vocab):
    enc=feat.Encoder(vocab,grid=38)
    initial,ctx,cv,split=first(enc,train,gt,cand)
    sel=mine(enc,train,gt,cand,cv,split);watch('selected hard negatives')
    mined=second(enc,train,sel)
    warped=warp.Warp(vocab)
    wmodels=train_warped(warped,train,sel);watch('models done')
    scores,ct,b,o=predict(enc,test,props,initial+mined,ctx);watch('pass 1 scores')
    loc=combine(scores,[.75,1.,.94,1.25])
    # Normally evaluate 118 warped proposals per image.
    k=max(25,min(118,int((3110-(watch.prev-watch.start))/6)))
    if not learn.USE_BYTES:k=min(k,78)
    ix=choose(loc,ct,b,o,gt,k);del loc
    watch('selected regions')
    rois=[b[i] for i in ix]
    passes,_,_,off=predict(warped,test,rois,wmodels)
    watch('pass 2 scores')
    scores=scores[:,np.concatenate(ix)]
    prob=quality.box_prior(train,test,gt,cand,rois)
    watch('quality')
    last=None
    # The core detector can operate with or without the extra texture
    # representation. Only add the latter when the time budget permits.
    if watch.prev-watch.start<2450 and learn.USE_BYTES:
        enc2=extra.Plus(extra.fit(train))
        rect,labels=sample_rects(cand,gt,1,73912,sel[-1])
        X,images=extract(enc2,train,rect,True);watch('texture features')
        cmodel=learn.fit_context(images,gt);del images
        if time.perf_counter()-watch.start < 2840:
            amodels=learn.joint(X,labels,np.concatenate(rect),1.,.58);del X
            if time.perf_counter()-watch.start < 3070:
                plus,context,_,_=predict(enc2,test,rois,amodels,cmodel)
                last=(plus,context)
                watch('texture scores')
    return scores,ct,np.concatenate(rois),passes,off,prob,last

def finish(pred,gt):
    scores,ct,b,passes,off,prob,last=pred
    maps=[*scores,*passes];wt=[.48,1.,1.,1.45,3.22 if last is not None else 2.55]
    ctx=post.norm(ct)
    if last is not None:
        plus,ct2=last;maps.extend(plus);wt.extend([1.33,1.16]);ctx=post.norm(ctx+post.norm(ct2))
    z=combine(maps,wt)
    counts=np.array([np.bincount(g[g[:,5]==0,4],minlength=20) for g in gt])
    multi=((counts>1).mean(0)/(counts>0).mean(0)).astype('f')
    # Calibrate the detector fusion for scale and multiplicity. For small
    # objects rely more on the normalized resolution detector. Use both a
    # prior from the image classifier and contrast with other regions.
    a,_=post.geom(b,gt)
    im=np.repeat(np.arange(len(ct)),np.diff(off))
    size=np.clip(np.log(b[:,2:4]-b[:,:2]).mean(1)[:,None]-4.91,-1.2,1.)
    crowded=(multi-.30)*2.5
    alpha=np.clip(.105*crowded-.095*size,-.22,.26)
    app=z+(post.norm(passes[0])-z)*alpha
    s=app*(1-.018*size)+(.61+.07*crowded)*(np.log(prob+.004)+2)+.08*a
    s+=(.21+.05*(.55-size))*ctx[im]
    mu=np.add.reduceat(z,off[:-1],0)/np.diff(off).astype('f')[:,None]
    s-=.28*post.rival(s,off,gt)+.24*mu[im]
    d=post.nms2(b,off,s,support=.3,decay=.34,pen=6.35,inner=.25,
                smooth=.09,vote=.318,temp=1.69,stv=.36,adapt=.018)
    d[:,:,:,0]-=np.clip((.285-multi)*1.75,-.45,.55)[None,:,None]*np.log1p(np.arange(d.shape[2]))
    return d

def main():
    train,test,gt=data();watch('paths',len(train),len(test))
    trees=prop.fit_obj(train,gt,550)
    cand=prop.batch(trees,train,350);props=prop.batch(trees,test,445);watch('region proposals')
    vocab=feat.fit_vocabulary(train,128 if learn.USE_BYTES else 64,64,200000)
    pred=detect(train,test,gt,cand,props,vocab)
    dets=finish(pred,gt)
    post.write(test,dets);watch('written')

if __name__=='__main__':main()
