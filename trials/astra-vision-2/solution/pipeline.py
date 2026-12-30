"""Statistical models for gallery-aware image and caption retrieval.

The supervised calibration sets are made by hiding 1000 images at a time in
training. The real queries participate only through *unlabeled* statistics.
The new gallery uses exactly the same scoring algorithms as the held-out
ones. See README.md for more details.
"""
from common import *
import colors, palette, flex, extra
import advanced, caption, cross, tokenpair, capextra
import discriminant, stack, precision, post, hypotheses, augment
import cover, conflict, unique
from folds import splits, gallery, DualCCA, word_vectors
from scoring import fix


def elapsed():return time.perf_counter()-start


def write(s):
    assert s.shape==(1000,5000) and np.isfinite(s).all()
    np.save('/output/scores.npy',s)


def visual():
    colors.run_hist()
    flex.primary()
    extra.extra()
    palette.run_palette()


def early_scores(f):
    A=f.load('az');ll=f.load('adv_ll')
    w=advanced.term_scores(f,ll)
    z=stand(.38*A+.62*stand(w/w.std(0).clip(.1)**.2))
    return stack.fix1(stack.support(z,f.load('prior')))


def calibrators():
    advanced.generate_adv(advanced.images())
    log('cross-fitting words')
    if elapsed()<2000:
        advanced.oof_calibrate(groups=2,ntrees=84,leaf=63,nft=11,frac=.64)
    else:
        cross.cross_words()
    log('cross-fitting co-captions')
    caption.generate()
    tokenpair.generate2()
    if elapsed()<2250:
        capextra.generate_more()
        cross.cross_caps(fields=('capfe','capword','sem'),ntrees=100,nft=17,frac=.22)
    else:
        cross.cross_caps()


def views():
    # Scores of potential pairs, and conditional likelihood statistics.
    names=stack.build_sets()
    precision.generate_prec()
    precision.generate_more()
    keys=['pairs','prec','white']
    # For unusually slow machines, the auxiliary views are optional.
    if elapsed()<3090:
        hypotheses.run_hyp('bags')
        keys+=['bags']
    if elapsed()<3030:
        post.generate_post()
        keys+=['post']
    if elapsed()<3000:
        augment.generate_aug()
        keys+=['augchar']
    if elapsed()<3000:
        hypotheses.run_hyp('chain')
        keys+=['chain']
    return keys,names


def rank(f,s,Q,ids):
    alone=stack.fix1(.32*f.load('az')+.68*f.load('within'))
    row=.81*s+.19*alone
    utility=np.take_along_axis(row,ids,axis=1)
    wanted=cover.cover2(ids,s,Q,fac=1.35,acc=.14,sy=.35,bias=.04,other=utility)
    q=conflict.reconcile(s,wanted)
    return unique.search_order(ids,Q,s,row,q,c=.42,type=2,gamma=1.35)


def run():
    f=gallery()
    visual()
    log('features ready')
    if elapsed()>2310:
        # Time contingency: use the base KCCA retrieval model alone
        K=advanced.images()[0]
        W,B=f.weights(K,2.)
        X=word_vectors(min_df=10,exp=1.1,do_norm=False)
        s=DualCCA(f,X,3.5).solve(W,B).score(1.8)
        write(fix(s,2.,twice=True));return
    calibrators()
    if elapsed()>2910:
        write(early_scores(f));return
    keys,names=views()
    log('fitting likelihood ratio')
    s=discriminant.fit(keys,names)
    write(s)
    log('estimated scores')
    if elapsed()>3330:return
    model=cover.train_model(ntrees=56)
    ids=conflict.rc_top(s,39)
    Q=cover.predict_cover(model,f,ids)
    out=rank(f,s,Q,ids)
    write(out)
    log('finished')

if __name__=='__main__':run()
