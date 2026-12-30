#!/usr/bin/env python3
"""VOC07 classical multi-template HOG detector with closed-form ridge fitting."""
import os, sys, glob, math, time, random
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture

CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
SEED = 137
cv2.setNumThreads(2)


def load_annotations(root):
    root = Path(root)
    records = {}
    for p in sorted((root / 'Annotations').glob('*.xml')):
        tree = ET.parse(p).getroot()
        objs = []
        for obj in tree.findall('object'):
            name = obj.findtext('name')
            bb = obj.find('bndbox')
            if bb is None or name not in CLASSES:
                continue
            # Keep the XML pixel coordinates as 0-based inclusive internally.
            b = np.array([int(bb.findtext('xmin')) - 1,
                          int(bb.findtext('ymin')) - 1,
                          int(bb.findtext('xmax')) - 1,
                          int(bb.findtext('ymax')) - 1], dtype=np.float64)
            objs.append((name, int(obj.findtext('difficult', '0')) == 1, b))
        records[p.stem] = {'objects': objs, 'path': str(root / 'input' / (p.stem + '.jpg')),
                          'width': int(tree.findtext('size/width')), 'height': int(tree.findtext('size/height'))}
    return records


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1.0)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1.0)
    inter = ix * iy
    aa = max(0.0, a[2] - a[0] + 1.0) * max(0.0, a[3] - a[1] + 1.0)
    ab = max(0.0, b[2] - b[0] + 1.0) * max(0.0, b[3] - b[1] + 1.0)
    return inter / max(1e-9, aa + ab - inter)


def center_box(cx, cy, w, h):
    w = max(8, int(round(w))); h = max(8, int(round(h)))
    x1 = int(round(cx - (w - 1) * .5)); y1 = int(round(cy - (h - 1) * .5))
    return np.array([x1, y1, x1 + w - 1, y1 + h - 1], dtype=np.float64)


def hog_for(win):
    w, h = map(int, win)
    return cv2.HOGDescriptor((w, h), (16, 16), (8, 8), (8, 8), 9)


def extract_window(hog, image, box):
    """Return one OpenCV HOG descriptor for an inclusive, possibly clipped box."""
    H, W = image.shape[:2]
    x0, y0, x3, y3 = [int(round(v)) for v in box]
    ww = max(2, x3 - x0 + 1); hh = max(2, y3 - y0 + 1)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x3 + 1), min(H, y3 + 1)
    if xb <= xa or yb <= ya:
        return None
    patch = image[ya:yb, xa:xb]
    top, left = ya-y0, xa-x0
    bottom, right = y0+hh-yb, x0+ww-xb
    if top or bottom or left or right:
        patch = cv2.copyMakeBorder(patch, max(0, top), max(0, bottom), max(0, left), max(0, right), cv2.BORDER_REPLICATE)
    # Rounding at the border can add one pixel; crop/pad to the intended shape.
    if patch.shape[1] != ww or patch.shape[0] != hh:
        patch = cv2.resize(patch, (ww, hh), interpolation=cv2.INTER_LINEAR)
    win = hog.winSize
    if (ww, hh) != win:
        patch = cv2.resize(patch, win, interpolation=cv2.INTER_LINEAR)
    f = hog.compute(patch, winStride=(8, 8), padding=(0, 0))
    if f is None:
        return None
    return f.reshape(-1).astype(np.float32, copy=False)


def best_aspect_box(gt, ratio, win):
    cx = (gt[0] + gt[2]) * .5; cy = (gt[1] + gt[3]) * .5
    gw = gt[2] - gt[0] + 1.0; gh = gt[3] - gt[1] + 1.0
    bw, bh = win
    s0 = math.sqrt(max(1.0, gw * gh) / (bw * bh))
    best, score = None, -1.0
    for mul in np.exp(np.linspace(math.log(.62), math.log(1.62), 31)):
        s = s0 * mul
        cand = center_box(cx, cy, bw * s, bh * s)
        z = box_iou(cand, gt)
        if z > score:
            best, score = cand, z
    return best, score


def templates_for(class_boxes):
    vals = np.array([math.log(max(.05, (b[2]-b[0]+1)/(b[3]-b[1]+1))) for b in class_boxes], dtype=np.float64)
    if len(vals) == 0:
        return [1.0]
    q15, q50, q85 = np.quantile(vals, [.15, .50, .85])
    # A single shape is enough for compact aspect distributions; otherwise cover
    # the two broad modes with separate fixed-aspect HOG windows.
    targets = [q50] if q85-q15 < math.log(2.55) else [np.quantile(vals, .27), np.quantile(vals, .73)]
    ans = []
    for lv in targets:
        r = float(math.exp(lv))
        # Similar window area across shapes keeps feature dimensionality bounded.
        area = 64.0 * 96.0
        w = int(round(math.sqrt(area * r) / 8.0) * 8)
        h = int(round(math.sqrt(area / r) / 8.0) * 8)
        w = int(np.clip(w, 40, 152)); h = int(np.clip(h, 40, 152))
        # Ensure exact HOG block geometry.
        w = max(40, (w // 8) * 8); h = max(40, (h // 8) * 8)
        eff = w / h
        if not ans or all(abs(math.log(eff / a[0])) > .08 for a in ans):
            ans.append((eff, (w, h)))
    return ans


class ImageStore:
    def __init__(self, records):
        self.records = records
        self.cache = {}
    def get(self, key):
        im = self.cache.get(key)
        if im is None:
            im = cv2.imread(self.records[key]['path'], cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError('Unable to load a supplied image')
            self.cache[key] = im
        return im


def get_class_boxes(records, cls, difficult=True):
    out = []
    for key, rec in records.items():
        for name, diff, b in rec['objects']:
            if name == cls and (difficult or not diff):
                out.append((key, b, diff))
    return out


def add_training_crop(X, hog, store, key, box):
    f = extract_window(hog, store.get(key), box)
    if f is not None and np.all(np.isfinite(f)):
        X.append(f)
        return True
    return False


def random_negatives(records, cls, win, hog, store, n, rng, size_examples):
    keys = list(records.keys())
    boxes_by_key = {}
    for key, rec in records.items():
        boxes_by_key[key] = [b for nm, df, b in rec['objects'] if nm == cls]
    sizes = np.asarray(size_examples, dtype=np.float64)
    if len(sizes) == 0:
        sizes = np.tile(np.asarray(win, dtype=float), (1, 1))
    out = []
    tries = 0; maxtries = n * 45
    while len(out) < n and tries < maxtries:
        tries += 1
        key = keys[int(rng.integers(len(keys)))]
        rec = records[key]
        im = store.get(key); H, W = im.shape[:2]
        ww, hh = sizes[int(rng.integers(len(sizes)))].copy()
        # Randomly vary object size slightly and stay within the image.
        z = math.exp(float(rng.normal(0.0, .18)))
        ww, hh = ww*z, hh*z
        if ww > W or hh > H:
            z = min(W/max(ww, 1), H/max(hh, 1), 1.0)
            ww *= z; hh *= z
        ww = max(12, int(round(ww))); hh = max(12, int(round(hh)))
        cx = float(rng.uniform((ww-1)*.5, max((ww-1)*.5, W-1-(ww-1)*.5)))
        cy = float(rng.uniform((hh-1)*.5, max((hh-1)*.5, H-1-(hh-1)*.5)))
        b = center_box(cx, cy, ww, hh)
        if any(box_iou(b, gt) >= .16 for gt in boxes_by_key[key]):
            continue
        f = extract_window(hog, im, b)
        if f is not None:
            out.append(f)
    return out


def annotated_object_negatives(records, cls, win, ratio, hog, store, n, rng):
    """Use annotated non-target objects as difficult, object-like background crops."""
    pool=[]
    target_by_key={}
    for key,rec in records.items():
        target_by_key[key]=[b for nm,df,b in rec['objects'] if nm==cls]
        for nm,df,b in rec['objects']:
            if nm!=cls: pool.append((key,b))
    if len(pool)>n:
        ii=rng.choice(len(pool),n,replace=False)
        pool=[pool[int(j)] for j in ii]
    out=[]
    for key,gt in pool:
        cand,ov=best_aspect_box(gt,ratio,win)
        if ov < .24: continue
        if any(box_iou(cand,b)>=.16 for b in target_by_key[key]): continue
        f=extract_window(hog,store.get(key),cand)
        if f is not None: out.append(f)
    return out

def fit_linear(hog, pos, neg, reg=0.08):
    P = np.asarray(pos, dtype=np.float32); N = np.asarray(neg, dtype=np.float32)
    if len(P) == 0 or len(N) == 0:
        raise RuntimeError('Insufficient HOG training examples')
    d = P.shape[1]
    # Balanced, closed-form weighted ridge least squares (not iterative fitting).
    P64 = P.astype(np.float64, copy=False); N64 = N.astype(np.float64, copy=False)
    mup = P64.mean(axis=0); mun = N64.mean(axis=0)
    center = .5 * (mup + mun)
    Pc = P64 - center; Nc = N64 - center
    A = (Pc.T @ Pc) / (2.0 * len(Pc)) + (Nc.T @ Nc) / (2.0 * len(Nc))
    rhs = (mup - mun) * .5
    A.flat[::d+1] += reg
    coef = np.linalg.solve(A, rhs)
    # The balanced, unregularized intercept is solved analytically.
    bias = -float(center @ coef)
    sp = P @ coef.astype(np.float32) + bias
    sn = N @ coef.astype(np.float32) + bias
    mu = float(np.mean(sn)); sd = float(np.std(sn) + 1e-4)
    det = np.concatenate([coef.astype(np.float64) / sd, np.array([(bias - mu) / sd], dtype=np.float64)])
    # OpenCV accepts float32 weights, with the final element being the bias.
    hog.setSVMDetector(det.astype(np.float32))
    return {'coef': coef.astype(np.float32), 'bias': bias, 'mu': mu, 'sd': sd,
            'npos': len(P), 'nneg': len(N)}


def fit_location_scale_prior(records, cls, seed):
    X=[]
    for rec in records.values():
        W=float(rec['width']); H=float(rec['height'])
        for name,diff,b in rec['objects']:
            if name!=cls: continue
            X.append([math.log(max(1.,b[2]-b[0]+1)/W),
                      math.log(max(1.,b[3]-b[1]+1)/H),
                      (b[0]+b[2]+2.)/(2.*W), (b[1]+b[3]+2.)/(2.*H)])
    X=np.asarray(X,dtype=np.float64)
    mu=X.mean(axis=0); sd=X.std(axis=0)+.03
    Z=(X-mu)/sd
    k=min(3,max(1,len(Z)//30))
    gm=GaussianMixture(n_components=min(2,k),covariance_type='full',reg_covar=.04,
                       n_init=2,random_state=int(seed),max_iter=100)
    gm.fit(Z)
    lp=gm.score_samples(Z)
    return {'mu':mu,'sd':sd,'gm':gm,'lm':float(lp.mean()),'ls':float(lp.std()+.1)}


def box_prior_score(prior, box, W, H):
    b=box
    z=np.array([math.log(max(1.,b[2]-b[0]+1)/W),
                math.log(max(1.,b[3]-b[1]+1)/H),
                (b[0]+b[2]+2.)/(2.*W),(b[1]+b[3]+2.)/(2.*H)],dtype=np.float64)
    z=(z-prior['mu'])/prior['sd']
    lp=float(prior['gm'].score_samples(z[None,:])[0])
    return 1.25*(lp-prior['lm'])/prior['ls']

def fit_forest(model, neg, seed):
    pos=model['pos']
    X=np.asarray(pos+neg,dtype=np.float32)
    y=np.r_[np.ones(len(pos),dtype=np.uint8),np.zeros(len(neg),dtype=np.uint8)]
    sw=np.r_[np.full(len(pos),.5/max(1,len(pos))),np.full(len(neg),.5/max(1,len(neg)))].astype(np.float32)
    forest=RandomForestClassifier(n_estimators=72,max_depth=15,min_samples_leaf=4,
                                  max_features=.16,bootstrap=True,max_samples=.85,
                                  n_jobs=2,random_state=int(seed))
    forest.fit(X,y,sample_weight=sw)
    return forest

def nms(boxes, scores, threshold=.42, limit=100):
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-s, kind='mergesort')
    keep = []
    while len(order) and len(keep) < limit:
        i = int(order[0]); keep.append(i)
        if len(order) == 1: break
        rest = order[1:]
        xx1 = np.maximum(b[i,0], b[rest,0]); yy1=np.maximum(b[i,1],b[rest,1])
        xx2 = np.minimum(b[i,2], b[rest,2]); yy2=np.minimum(b[i,3],b[rest,3])
        iw=np.maximum(0,xx2-xx1+1); ih=np.maximum(0,yy2-yy1+1)
        inter=iw*ih
        aa=(b[i,2]-b[i,0]+1)*(b[i,3]-b[i,1]+1)
        ab=(b[rest,2]-b[rest,0]+1)*(b[rest,3]-b[rest,1]+1)
        ov=inter/np.maximum(1e-9,aa+ab-inter)
        order=rest[ov <= threshold]
    return keep


def scan_one_model(im, hog, hit=1.0, upsample=1.5, stride=24, pyramid=1.15, top=100):
    H, W = im.shape[:2]
    src = cv2.resize(im, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_LINEAR) if upsample != 1.0 else im
    try:
        rects, values = hog.detectMultiScale(src, hitThreshold=float(hit),
                                              winStride=(stride,stride), padding=(0,0),
                                              scale=float(pyramid), groupThreshold=0)
    except cv2.error:
        return []
    if len(rects) == 0:
        return []
    rects = np.asarray(rects).reshape(-1,4)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(values) != len(rects): values = np.zeros(len(rects), dtype=np.float32)
    order = np.argsort(-values, kind='mergesort')[:top]
    out=[]
    for j in order:
        x,y,w,h = [float(v) for v in rects[j]]
        x0=max(0,int(math.floor(x/upsample))); y0=max(0,int(math.floor(y/upsample)))
        x1=min(W-1,int(math.ceil((x+w)/upsample))-1); y1=min(H-1,int(math.ceil((y+h)/upsample))-1)
        if x1>=x0 and y1>=y0: out.append(([x0,y0,x1,y1],float(values[j])))
    return out


def mine_hard_negatives(cls, model, records, store, keys, rng, limit=700):
    """Mine high-margin same-class background windows, excluding annotated instances."""
    found=[]
    for key in keys:
        im=store.get(key)
        cand=scan_one_model(im, model['hog'], hit=1.0, upsample=1.35,
                            stride=24, pyramid=1.15, top=80)
        if not cand: continue
        boxes=[b for b,_ in cand]; scores=[s for _,s in cand]
        keep=nms(boxes,scores,.32,12)
        gt=[b for nm,df,b in records[key]['objects'] if nm==cls]
        nthis=0
        for j in keep:
            b, sc=cand[j]
            if any(box_iou(b,g)>=.30 for g in gt): continue
            f=extract_window(model['hog'],im,b)
            if f is not None:
                found.append((sc,key,b,f)); nthis+=1
                if nthis>=2: break
    found.sort(key=lambda z:-z[0])
    # Use a fixed cap and prevent duplicate nearby windows within an image.
    selected=[]; seen={}
    for sc,key,b,f in found:
        if len(selected)>=limit: break
        if any(box_iou(b,z)>=.45 for z in seen.get(key,[])): continue
        selected.append(f); seen.setdefault(key,[]).append(b)
    return selected

def detect_image(im, models, min_score=.30, max_per_model=80, upsample=1.35, prior=None):
    allb, alls = [], []
    stride=int(os.environ.get('DETECT_STRIDE','24'))
    pyramid=float(os.environ.get('DETECT_PYRAMID','1.20'))
    useforest=os.environ.get('USE_FOREST','0') != '0'
    for model in models:
        cand=scan_one_model(im,model['hog'],hit=min_score,upsample=upsample,
                            stride=stride,pyramid=pyramid,top=max_per_model)
        if useforest and 'forest' in model and cand:
            feats=[]; good=[]
            for b,raw in cand:
                f=extract_window(model['hog'],im,b)
                if f is not None:
                    feats.append(f); good.append((b,raw))
            if feats:
                pp=model['forest'].predict_proba(np.asarray(feats,dtype=np.float32))[:,1]
                # Probability-calibrated ranking; a small HOG margin term stabilizes ties.
                for (b,raw),p in zip(good,pp):
                    z=float(np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5))))
                    if prior is not None:
                        z += .50*box_prior_score(prior,b,im.shape[1],im.shape[0])
                    allb.append(b); alls.append(z+.05*float(raw))
        else:
            for b,s in cand:
                if prior is not None:
                    s += .50*box_prior_score(prior,b,im.shape[1],im.shape[0])
                allb.append(b); alls.append(s)
    keep=nms(allb,alls,.42,100)
    return [(allb[i],alls[i]) for i in keep]


def main():
    t0 = time.time()
    test_dir = Path(os.environ.get('TEST_DIR', '/data/test')).resolve()
    test_files = sorted(test_dir.glob('*.jpg'))
    if not test_files:
        # also support a directory containing only a nested input folder
        test_files = sorted((test_dir / 'input').glob('*.jpg'))
    limit = int(os.environ.get('MAX_TEST_IMAGES', '0'))
    if limit > 0:
        test_files = test_files[:limit]
    if not test_files:
        raise RuntimeError('No test images found in TEST_DIR')
    use_dev = str(test_dir).startswith('/data/dev/input')
    roots = [Path('/data/train')]
    if not use_dev and Path('/data/dev/Annotations').exists():
        roots.append(Path('/data/dev'))
    records = {}
    for root in roots:
        records.update(load_annotations(root))
    print('fit_splits=%s fit_images=%d test_images=%d' % (','.join(p.name for p in roots), len(records), len(test_files)), flush=True)
    store = ImageStore(records)
    rng = np.random.default_rng(SEED)
    class_models = {}
    for ci, cls in enumerate(CLASSES):
        cboxes = get_class_boxes(records, cls, difficult=False)
        asp = templates_for([b for _,b,_ in cboxes])
        models = []
        prior=fit_location_scale_prior(records,cls,SEED+ci*17)
        for ti, (ratio, win) in enumerate(asp):
            hog = hog_for(win)
            pos = []; sizes=[]
            # One centered maximum-overlap window, plus a few safe translations / scales.
            selected = cboxes
            max_objects = 1350
            if len(selected) > max_objects:
                ii = rng.choice(len(selected), max_objects, replace=False)
                selected = [selected[int(j)] for j in sorted(ii)]
            for key, gt, diff in selected:
                base, ov = best_aspect_box(gt, ratio, win)
                if ov < .48:
                    continue
                sizes.append([base[2]-base[0]+1, base[3]-base[1]+1])
                if add_training_crop(pos, hog, store, key, base):
                    # Jitter examples are restricted to boxes with good annotation overlap.
                    for _ in range(2):
                        made = False
                        for attempt in range(10):
                            bw = base[2]-base[0]+1; bh = base[3]-base[1]+1
                            z = float(rng.uniform(.94, 1.06))
                            dx = float(rng.uniform(-.055,.055)*bw)
                            dy = float(rng.uniform(-.055,.055)*bh)
                            aug = center_box((base[0]+base[2])*.5+dx, (base[1]+base[3])*.5+dy, bw*z, bh*z)
                            if box_iou(aug, gt) >= .60:
                                add_training_crop(pos, hog, store, key, aug); made=True; break
                        if not made:
                            pass
            nneg = int(np.clip(max(700, len(pos)//2), 700, 1500))
            neg = random_negatives(records, cls, win, hog, store, nneg, rng, sizes)
            oneg_n=int(os.environ.get('OBJECT_NEGATIVES','900'))
            oneg=annotated_object_negatives(records,cls,win,ratio,hog,store,oneg_n,rng)
            neg.extend(oneg)
            fitted = fit_linear(hog, pos, neg, reg=float(os.environ.get('RIDGE_REG','.08')))
            models.append({'hog':hog, 'win':win, 'ratio':ratio, 'fit':fitted,
                           'pos':pos, 'neg':neg})
            print('fit %s template=%d win=%dx%d pos=%d neg=%d' % (cls,ti,win[0],win[1],len(pos),len(neg)),flush=True)
        if os.environ.get('HARD_MINE','1') != '0':
            mine_n=int(os.environ.get('HARD_MINE_IMAGES','140'))
            minekeys=list(records.keys())
            if len(minekeys)>mine_n:
                ids=rng.choice(len(minekeys),mine_n,replace=False)
                minekeys=[minekeys[int(j)] for j in ids]
            for ti,model in enumerate(models):
                hard=mine_hard_negatives(cls,model,records,store,minekeys,rng,limit=550)
                allneg=model['neg']+hard
                if hard:
                    model['fit']=fit_linear(model['hog'],model['pos'],allneg,reg=float(os.environ.get('RIDGE_REG','.08')))
                model['allneg']=allneg
                if os.environ.get('USE_FOREST','0') != '0':
                    model['forest']=fit_forest(model,allneg,SEED+ci*11+ti)
                # Keep only the fitted classifier after forest construction.
                model.pop('pos',None); model.pop('neg',None); model.pop('allneg',None)
                print('mine %s template=%d hard=%d' % (cls,ti,len(hard)),flush=True)
        class_models[cls] = {'models':models, 'prior':prior}
    print('training_seconds=%.1f cached_images=%d' % (time.time()-t0, len(store.cache)), flush=True)
    out = Path('/output'); out.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        (out / ('comp3_det_test_%s.txt' % cls)).write_text('', encoding='ascii')
    handles = {c:(out / ('comp3_det_test_%s.txt' % c)).open('w', encoding='ascii') for c in CLASSES}
    # Write one class at a time is not required for AP; scores stay global and sortable.
    rows = {c: [] for c in CLASSES}
    for k, path in enumerate(test_files):
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None: continue
        ih, iw = im.shape[:2]
        for cls in CLASSES:
            entry=class_models[cls]
            det = detect_image(im, entry['models'], min_score=float(os.environ.get('DETECT_HIT','.30')), max_per_model=int(os.environ.get('DETECT_TOP','80')), upsample=float(os.environ.get('DETECT_UPSAMPLE','1.15')), prior=entry['prior'])
            for b, s in det:
                rows[cls].append((float(s), path.stem, b))
        if (k+1) % 250 == 0:
            print('inference_images=%d elapsed=%.1f' % (k+1,time.time()-t0), flush=True)
    for cls in CLASSES:
        rows[cls].sort(key=lambda z: -z[0])
        f = handles[cls]
        for score, key, b in rows[cls]:
            # Internal coordinates are 0-based inclusive; VOC text uses 1-based inclusive.
            f.write('%s %.6f %d %d %d %d\n' % (key, score, int(b[0])+1, int(b[1])+1, int(b[2])+1, int(b[3])+1))
        f.close()
        print('detections %s %d' % (cls, len(rows[cls])),flush=True)
    print('total_seconds=%.1f' % (time.time()-t0), flush=True)

if __name__ == '__main__':
    main()
