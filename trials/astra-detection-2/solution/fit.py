from fisher import *
import scipy.linalg as la

# Handle internal evaluation and full fitting

def files_for_run():
    test=dataset('test')
    tr=dataset('train')
    if Path(os.getenv('TEST_DIR','/data/test')).resolve()!=Path('/data/dev/input'):
        tr+=dataset('dev')
    return tr,test

def regions(train,bg=2):
    ann=[read_ann(fn) for fn in train]
    gt=[]
    shapes=[]
    for w,h,b in ann:
        a=b.copy();a[:,0:4]/=[w,h,w,h];gt.append(a)
        shapes.append(b[:,2:4]-b[:,:2])
    b=np.vstack(gt);sh=np.vstack(shapes)
    rng=np.random.default_rng(934)
    boxes=[];Y=[]
    for w,h,a in ann:
        sz=np.array([w,h]);x=[np.array([0,0,w,h])]
        l=a[:,4].astype(i32)
        y=np.zeros((1+len(l)+bg,len(classes)),f32)
        y[0,l]=1;y[np.arange(len(l))+1,l]=1
        x.extend(a[:,:4])
        for j in range(bg):
            for tries in range(50):
                wh=sh[rng.integers(len(b))];wh=np.minimum(wh,sz)
                pos=rng.random(2)*(sz-wh)
                box=np.r_[pos,pos+wh]
                if np.max(iou(box,a),initial=0.)<.36:break
            x.append(box)
        boxes.append(np.array(x,f32));Y.append(y)
    return boxes,np.vstack(Y)

SPM=((1,1),(2,2),'ring')
WEIGHTS=[.4,.49,.11]

def tr_feats(book,files,boxes,spm=SPM):
    n=sum(a[0]*a[1] if isinstance(a,tuple) else 1 for a in spm)
    offsets=np.cumsum([0]+[len(b) for b in boxes]);X=np.empty((offsets[-1],n*book.dim),f32)
    def f(i):
        img=load(files[i]);X[offsets[i]:offsets[i+1]]=book.extract(img,boxes[i],spm=spm)
    for i,_ in enumerate(parallel(f,range(len(files)))):
        if i%500==499:log('training features',i+1)
    log('X',X.shape)
    return X

def spmweights(book,spm,wt):
    return np.repeat(np.asarray(wt,f32),[book.dim*(a[0]*a[1] if isinstance(a,tuple) else 1) for a in spm])

