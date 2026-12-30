"""Voting ensemble of spatial mixture statistics, sliding HOG and shape kernels.

Start here after building the C++ kernels (bash run.sh does both). The clean
run has no model inputs. Data is indexed as [fitting images, query images].
All rectangles internally use zero-based starts and exclusive ends. Only
base.write_detections converts detections to VOC format.

Design
------
There are two problems to solve: obtaining high quality evidence about object
classes, and recognizing when this evidence supports a *well localized*
detection. A good category score on a patch can mean that the box encloses
an object, cuts through it, or just shows part of a typical scene. Thus the
primary appearance models are trained on labeled crops and entire images;
we also learn to combine and interpret their responses on the much harder
distribution of actual proposals. We use a shared model for the latter task,
so there are many examples to learn localization and calibration from, even
though a specific category might have few instances.

Source map
----------
 - pipeline.Data and fit.py assemble training problems and run classifiers.
   Where the classifier score is itself a training feature, split by image,
   not by box: make predictions using discriminants fitted on other folds.
   Share feature transforms and vocabulary fits across these folds. For
   query images use discriminants fitted on all labeled examples. The folds
   are internal to the fitting split; there is no fitting on query images.
 - hog.py / hog.cpp: LDA templates weighted by aspect, with automatic splits
   into left/right pairs. The pyramid search shares feature computation over
   the template bank. A complementary contour-based search in proposal.cpp
   uses color edges and continuity between edge segments. Merge with HOG
   hypotheses and some large anchors; keep a few hundred boxes per image.
 - fisher.py / fisher.cpp: dense local descriptors, reflection-equivariant
   PCA, Gaussian mixtures trained by EM on paired components. See fast.cpp
   for pooling. The spatial statistics measure first and second standardized
   moments within components. Their signed square roots form high dimensional
   features with a compact flip-invariant encoding. Dual ridge solutions are
   converted to primal scoring matrices for fast per-window classification.
   We keep separate responses for different spatial levels for the combiner.
 - shape.py / hog.cpp: score region shape in normalized window coordinates
   using a polynomial kernel and a product with an aspect kernel. Again the
   classifier can be written in primal form, so the speed of classification
   doesn't depend on the number of training cases.
 - segments.cpp / obj.py, fusion.py / fusion.cpp: estimate objectness and
   combine the different kinds of evidence. For every competitive pair
   (window, class) compute relative scores, geometric priors, support from
   other regions and competing explanations, among other cues. forest.cpp
   fits bagged classification trees using binned features and Gini splits.
   The IoU threshold for a training positive is dithered per tree around 0.5.
 - rerank.py / post2.cpp: coordinate voting and soft duplicate suppression.
   context.py estimates the confidence of the resulting detections, including
   effects of co-occurrence and agreement. refine.py / refine.cpp adjust
   individual box sides using edge profiles, priors, and nearby detections.
   For these last two training problems, predictions on the fitting set are
   made by trees for which the corresponding image was out of bag.

Implementation notes
--------------------
Run large factorizations and Gram products multithreaded; for the many small
operations instead run single-threaded BLAS within an image-parallel loop.
Training can afford to materialize the full feature matrix of labeled crops.
On the other hand, we don't store all the proposal features: process groups
of channels and store just the scores. The elapsed-time checks are safety
margins to skip optional enhancements on unusually slow runs.
"""

from shape import QFeatures
from obj import scoreobj
from refine import collect, fitreg, adjust
from context import *
import resource


def progress(tag):
    log(tag, 'peak MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)


def elapsed():
    return time.monotonic()-start


def appearance(data):
    # On very slow runs, trade off optional channels and tree counts for time.
    g=data.fisher('g2',vocab=gray2,reg=.45,wt=[.26,.61,.13])
    progress('texture complete')
    extra=elapsed()<2160
    values=[g]; opt=dict(M=30,weights=(1.,.59))
    if extra:
        c=data.fisher('col',vocab=colbook,reg=.62,wt=[.32,.53,.15])
        values.append(c)
        progress('color complete')
    if elapsed()<1930:
        # A joint texture/orientation/chroma code, with finer spatial bins.
        j=data.fisher('joint',vocab=joint,reg=.51,wt=[.27,.73],spm=((1,1),(3,3)),bg=1)
        values.append(j)
        opt.update(weights=(.77,.45,.46),gw=(.82,.57,.49))
        progress('joint complete')
    if elapsed()<2430:
        ext=QFeatures(data,values,q=.29,**opt)
        progress('shape complete')
    else:
        ext=MultiFeatures(data,values,**opt)
    if elapsed()<2860:
        ps,sg=scoreobj(data,full=elapsed()<2660)
        data.P=[(b,np.column_stack([o,p,s])) for (b,o),p,s in zip(data.P,ps,sg)]
    if elapsed()>2870: ext.M=18
    progress('region evidence')
    return ext


def detect(d):
    ext=appearance(d)
    x,y,g,idx=ext.trdata()
    progress('feature rows ready')
    # image-subsampled bagging makes out-of-bag scores available for
    # training the box correction and context models.
    fast=elapsed()>2920
    model=Forest().fit(x,y,g,k=96 if fast else 212,leaf=19,mtry=17,
                bg=.084,sample=.635,width=.16,bins=108,depth=17)
    if not fast:
        po=model.predict(x,g)
        trainx=x[:,:33].copy()
    del x
    z,ij,off=ext.tedata()
    del ext
    progress('inference rows ready')
    p1=model.predict(z);del model
    if fast or elapsed()>3250:
        return post(d,p1,ij,off,**postkw)
    # Recalibrate confidences after voting and soft suppression
    train=(trainx,idx,np.r_[0,np.bincount(g).cumsum()],po)
    test=(z,ij,off,p1)
    pred,cal=rescore(d,train,test,k=192)
    progress('context scores ready')
    del z,test
    if elapsed()<3280:
        tpred=post(d,po,idx,train[2],start=0,**postkw)
        tr=collect(d,tpred,po,idx,train[2],True)
        te=collect(d,pred,p1,ij,off,False)
        offsets=fitreg(tr,te,k=128,low=.365)
        pred=adjust(d,pred,offsets,.79)
        progress('adjusted boxes')
    i=0
    for v in pred:
        v[:,4]=.31*v[:,4]+.69*np.log(cal[i:i+len(v)]+.001)
        i+=len(v)
    return pred


def run():
    d=Data()
    d.candidates()
    progress('candidates ready')
    pred=detect(d)
    write_detections(zip(d.test,pred))
    progress('done')

if __name__=='__main__':run()
