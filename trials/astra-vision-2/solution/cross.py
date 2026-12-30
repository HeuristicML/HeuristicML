from advanced import *
import caption

def cross_caps(fields=('capfe','capword'),ntrees=80,frac=.21,nft=15,minleaf=10,tag='prior',groups=2):
    folds=list(splits());target=folds.pop()
    parts=[]
    for k in range(groups):
        take=lambda f:f.index%groups==k
        train=[f for f in folds if not take(f)] if groups>1 else folds
        model,p=caption.cap_fit(train,fields,ntrees=ntrees,frac=frac,nft=nft,minleaf=minleaf,seed=2035+k)
        log('affinity forest ready',k)
        if groups>1:
            for f in folds:
                if take(f):
                    f.save(tag,caption.predict_affinity(f,model,p,fields))
        parts.append(caption.predict_affinity(target,model,p,fields))
        del model
    target.save(tag,np.mean(parts,axis=0))
    log('affinities done')

def cross_words():
    oof_calibrate(groups=2,ntrees=60,leaf=58,nft=11,frac=.53)
