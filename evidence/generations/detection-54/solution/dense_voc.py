import os, glob, math, random, pickle, time, argparse, xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from multiprocessing import Pool, cpu_count

CLASSES = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
CLASS_TO_IDX = {c:i+1 for i,c in enumerate(CLASSES)}
IDX_TO_CLASS = {i+1:c for i,c in enumerate(CLASSES)}

HOG_SIZE = 48
HOG_DESC = cv2.HOGDescriptor((HOG_SIZE,HOG_SIZE),(16,16),(8,8),(8,8),9)
SEED = 0
random.seed(SEED)
np.random.seed(SEED)

# Globals for worker prediction
_WORKER_MODEL = None
_WORKER_ANCHORS = None
_WORKER_STRIDE = None
_WORKER_TEST_DIR = None
_WORKER_REFINE = None


def parse_split(base_dir):
    ann_dir = os.path.join(base_dir, 'Annotations')
    img_dir = os.path.join(base_dir, 'input') if os.path.isdir(os.path.join(base_dir,'input')) else base_dir
    records = []
    if os.path.isdir(ann_dir):
        xmls = sorted(glob.glob(os.path.join(ann_dir, '*.xml')))
        for fp in xmls:
            root = ET.parse(fp).getroot()
            img_id = os.path.splitext(os.path.basename(fp))[0]
            size = root.find('size')
            W = int(size.find('width').text)
            H = int(size.find('height').text)
            objs = []
            for obj in root.findall('object'):
                cls = obj.find('name').text
                diff = int(obj.find('difficult').text)
                bb = obj.find('bndbox')
                x1 = int(bb.find('xmin').text)-1
                y1 = int(bb.find('ymin').text)-1
                x2 = int(bb.find('xmax').text)-1
                y2 = int(bb.find('ymax').text)-1
                objs.append((cls,diff,x1,y1,x2,y2))
            records.append({'id':img_id,'W':W,'H':H,'objs':objs,'img_path':os.path.join(img_dir, img_id+'.jpg')})
    else:
        # unlabeled images
        for fp in sorted(glob.glob(os.path.join(base_dir, '*.jpg'))):
            img_id = os.path.splitext(os.path.basename(fp))[0]
            img = cv2.imread(fp)
            H,W = img.shape[:2]
            records.append({'id':img_id,'W':W,'H':H,'objs':[],'img_path':fp})
    return records


def iou_matrix(boxes1, boxes2):
    # boxes [N,4], [M,4]
    if len(boxes1)==0 or len(boxes2)==0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    b1 = boxes1.astype(np.float32)
    b2 = boxes2.astype(np.float32)
    xx1 = np.maximum(b1[:,None,0], b2[None,:,0])
    yy1 = np.maximum(b1[:,None,1], b2[None,:,1])
    xx2 = np.minimum(b1[:,None,2], b2[None,:,2])
    yy2 = np.minimum(b1[:,None,3], b2[None,:,3])
    inter = np.maximum(0, xx2-xx1+1) * np.maximum(0, yy2-yy1+1)
    a1 = (b1[:,2]-b1[:,0]+1)*(b1[:,3]-b1[:,1]+1)
    a2 = (b2[:,2]-b2[:,0]+1)*(b2[:,3]-b2[:,1]+1)
    union = a1[:,None] + a2[None,:] - inter
    return np.where(union>0, inter/union, 0.0)


def compute_anchor_shapes(records, k=8):
    X = []
    for rec in records:
        W,H = rec['W'], rec['H']
        for cls,diff,x1,y1,x2,y2 in rec['objs']:
            if diff: 
                continue
            w = x2-x1+1
            h = y2-y1+1
            X.append([math.log(w / W), math.log(h / H)])
    X = np.asarray(X, dtype=np.float32)
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    km.fit(X)
    anchors = np.exp(km.cluster_centers_)
    anchors = sorted([tuple(map(float,a)) for a in anchors], key=lambda t: t[0]*t[1])
    return anchors


def generate_windows(W, H, anchors, stride_frac=0.25, min_size=16):
    windows = []
    seen = set()
    for rw, rh in anchors:
        ww = max(min_size, int(round(W * rw)))
        hh = max(min_size, int(round(H * rh)))
        if ww > W or hh > H:
            continue
        sx = max(4, int(round(ww * stride_frac)))
        sy = max(4, int(round(hh * stride_frac)))
        xs = list(range(0, max(1, W-ww+1), sx))
        ys = list(range(0, max(1, H-hh+1), sy))
        if not xs or xs[-1] != W-ww:
            xs.append(W-ww)
        if not ys or ys[-1] != H-hh:
            ys.append(H-hh)
        for x in xs:
            for y in ys:
                key = (x,y,ww,hh)
                if key in seen:
                    continue
                seen.add(key)
                windows.append((x,y,x+ww-1,y+hh-1))
    return np.asarray(windows, dtype=np.int32)


def feature_for_box(img, box, W, H):
    x1,y1,x2,y2 = map(int, box)
    crop = img[y1:y2+1, x1:x2+1]
    if crop.size == 0:
        crop = np.zeros((HOG_SIZE,HOG_SIZE,3), dtype=np.uint8)
    else:
        crop = cv2.resize(crop, (HOG_SIZE,HOG_SIZE), interpolation=cv2.INTER_LINEAR)
    hog = HOG_DESC.compute(crop).reshape(-1)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1],None,[8,8],[0,180,0,256]).reshape(-1)
    hist /= (hist.sum() + 1e-6)
    w = x2-x1+1
    h = y2-y1+1
    geom = np.array([
        math.log((w+1e-3)/(h+1e-3)),
        math.log((w*h)/(W*H) + 1e-6),
        ((x1+x2+1)/2.0)/W,
        ((y1+y2+1)/2.0)/H,
        crop.mean()/255.0,
        hsv[...,1].mean()/255.0,
    ], dtype=np.float32)
    return np.concatenate([hog.astype(np.float32), hist.astype(np.float32), geom], axis=0)


def extract_features_batch(img, boxes, W, H):
    feats = np.empty((len(boxes), HOG_DESC.getDescriptorSize() + 64 + 6), dtype=np.float32)
    for i, box in enumerate(boxes):
        feats[i] = feature_for_box(img, box, W, H)
    return feats


def sample_training_examples(records, anchors, stride_frac=0.25, pos_per_gt=2, bg_per_image=20, limit_images=None):
    X = []
    y = []
    meta = []
    use_records = records if limit_images is None else records[:limit_images]
    start = time.time()
    for idx, rec in enumerate(use_records):
        img = cv2.imread(rec['img_path'])
        W,H = rec['W'], rec['H']
        gts = [(cls,x1,y1,x2,y2) for cls,diff,x1,y1,x2,y2 in rec['objs'] if diff==0]
        gt_boxes = np.asarray([g[1:] for g in gts], dtype=np.int32) if gts else np.zeros((0,4), dtype=np.int32)
        gt_labels = [CLASS_TO_IDX[g[0]] for g in gts]

        # exact gt + flip augmented with horizontal mirror of crop content only
        for (cls,x1,y1,x2,y2), lab in zip(gts, gt_labels):
            feat = feature_for_box(img, (x1,y1,x2,y2), W, H)
            X.append(feat); y.append(lab); meta.append((rec['id'],lab,'gt'))
            # mirrored crop as extra positive example, with same geometry except content mirrored
            crop = img[y1:y2+1, x1:x2+1]
            if crop.size:
                crop = cv2.resize(crop, (HOG_SIZE,HOG_SIZE), interpolation=cv2.INTER_LINEAR)
                crop = cv2.flip(crop, 1)
                hog = HOG_DESC.compute(crop).reshape(-1)
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv],[0,1],None,[8,8],[0,180,0,256]).reshape(-1)
                hist /= (hist.sum()+1e-6)
                w = x2-x1+1; h = y2-y1+1
                geom = np.array([
                    math.log((w+1e-3)/(h+1e-3)),
                    math.log((w*h)/(W*H) + 1e-6),
                    ((x1+x2+1)/2.0)/W,
                    ((y1+y2+1)/2.0)/H,
                    crop.mean()/255.0,
                    hsv[...,1].mean()/255.0,
                ], dtype=np.float32)
                X.append(np.concatenate([hog.astype(np.float32), hist.astype(np.float32), geom], axis=0))
                y.append(lab); meta.append((rec['id'],lab,'flip'))

        if len(gts)==0:
            windows = generate_windows(W,H,anchors,stride_frac)
            if len(windows)==0:
                continue
            choose = np.random.choice(len(windows), size=min(bg_per_image, len(windows)), replace=False)
            feats = extract_features_batch(img, windows[choose], W, H)
            X.extend(feats); y.extend([0]*len(feats)); meta.extend([(rec['id'],0,'bg')]*len(feats))
            continue

        windows = generate_windows(W,H,anchors,stride_frac)
        if len(windows)==0:
            continue
        overlaps = iou_matrix(windows, gt_boxes)  # [nwin, ngt]
        max_iou = overlaps.max(axis=1)
        max_j = overlaps.argmax(axis=1)

        # positives from anchor windows near gt
        pos_idx = set()
        for j in range(len(gts)):
            inds = np.where(overlaps[:,j] >= 0.5)[0]
            if len(inds)==0:
                # fallback to best overlap window
                inds = np.array([int(np.argmax(overlaps[:,j]))])
            else:
                inds = inds[np.argsort(-overlaps[inds,j])[:pos_per_gt]]
            for ind in inds:
                pos_idx.add(int(ind))
        pos_idx = sorted(pos_idx)
        if pos_idx:
            feats = extract_features_batch(img, windows[pos_idx], W, H)
            labs = [gt_labels[max_j[i]] for i in pos_idx]
            X.extend(feats); y.extend(labs); meta.extend([(rec['id'],labs[k],'anchor_pos') for k in range(len(labs))])

        # random background windows from anchor set
        bg_inds = np.where(max_iou < 0.2)[0]
        if len(bg_inds):
            choose = np.random.choice(bg_inds, size=min(bg_per_image, len(bg_inds)), replace=False)
            feats = extract_features_batch(img, windows[choose], W, H)
            X.extend(feats); y.extend([0]*len(feats)); meta.extend([(rec['id'],0,'bg')]*len(feats))

        if (idx+1) % 200 == 0:
            print(f'train sample images {idx+1}/{len(use_records)} X={len(X)} time={time.time()-start:.1f}s', flush=True)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32), meta


def train_model(train_records, anchor_k=8, stride_frac=0.25, trees=160, pos_per_gt=2, bg_per_image=20, limit_images=None):
    anchors = compute_anchor_shapes(train_records, k=anchor_k)
    print('anchors', anchors, flush=True)
    X, y, meta = sample_training_examples(train_records, anchors, stride_frac=stride_frac,
                                          pos_per_gt=pos_per_gt, bg_per_image=bg_per_image,
                                          limit_images=limit_images)
    print('train features', X.shape, 'label counts', {int(k):int(v) for k,v in zip(*np.unique(y, return_counts=True))}, flush=True)
    clf = ExtraTreesClassifier(
        n_estimators=trees,
        max_features='sqrt',
        min_samples_leaf=2,
        n_jobs=4,
        random_state=SEED,
        class_weight='balanced_subsample',
    )
    clf.fit(X,y)
    return {'anchors': anchors, 'stride_frac': stride_frac, 'clf': clf}


def nms(dets, thr=0.4):
    # dets list of (score, x1, y1, x2, y2)
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: -d[0])
    boxes = np.asarray([d[1:] for d in dets], dtype=np.float32)
    scores = np.asarray([d[0] for d in dets], dtype=np.float32)
    x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2-xx1+1) * np.maximum(0, yy2-yy1+1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(ovr < thr)[0]
        order = order[inds + 1]
    return [dets[i] for i in keep]


def refine_candidates(img, W, H, boxes, target_classes, clf, topk_scores, passes=1):
    # boxes ndarray [N,4], target_classes ndarray [N] class indices, topk_scores initial class scores
    out_boxes = boxes.copy()
    out_scores = topk_scores.copy()
    for _ in range(passes):
        for i in range(len(out_boxes)):
            x1,y1,x2,y2 = out_boxes[i]
            w = x2-x1+1; h = y2-y1+1
            c = int(target_classes[i])
            best_box = out_boxes[i].copy()
            best_score = out_scores[i]
            for sx in [0.9,1.0,1.1]:
                for sy in [0.9,1.0,1.1]:
                    nw = max(16, int(round(w*sx)))
                    nh = max(16, int(round(h*sy)))
                    for dx in [-0.1,0.0,0.1]:
                        for dy in [-0.1,0.0,0.1]:
                            cx = (x1+x2+1)/2.0 + dx*w
                            cy = (y1+y2+1)/2.0 + dy*h
                            nx1 = int(round(cx - nw/2.0)); ny1 = int(round(cy - nh/2.0))
                            nx1 = max(0, min(W-nw, nx1))
                            ny1 = max(0, min(H-nh, ny1))
                            nx2 = nx1 + nw - 1; ny2 = ny1 + nh - 1
                            feat = feature_for_box(img, (nx1,ny1,nx2,ny2), W, H)[None,:]
                            prob = clf.predict_proba(feat)[0]
                            score = math.log(prob[c] + 1e-9) - math.log(prob[0] + 1e-9)
                            if score > best_score:
                                best_score = score
                                best_box = np.array([nx1,ny1,nx2,ny2], dtype=np.int32)
            out_boxes[i] = best_box
            out_scores[i] = best_score
    return out_boxes, out_scores


def predict_image(rec, model, refine_top=0, nms_thr=0.4, top_per_class=15, pre_nms_per_class=60):
    img = cv2.imread(rec['img_path'])
    W,H = rec['W'], rec['H']
    windows = generate_windows(W,H,model['anchors'], model['stride_frac'])
    if len(windows)==0:
        return {c:[] for c in CLASSES}
    feats = extract_features_batch(img, windows, W, H)
    probs = model['clf'].predict_proba(feats)
    bg = probs[:,0]
    out = {}
    # rank independently per class so rare classes are not suppressed by frequent-class top-1 decisions
    for cls_idx, cls in enumerate(CLASSES, start=1):
        pc = probs[:, cls_idx]
        scores = np.log(pc + 1e-9) - np.log(bg + 1e-9)
        if len(scores) > pre_nms_per_class:
            cand = np.argpartition(-scores, pre_nms_per_class-1)[:pre_nms_per_class]
            cand = cand[np.argsort(-scores[cand])]
        else:
            cand = np.argsort(-scores)
        dets = []
        for ind in cand:
            box = windows[ind]
            dets.append((float(scores[ind]), int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        kept = nms(dets, thr=nms_thr)
        out[cls] = kept[:top_per_class]
    return out


def _init_worker(model_bytes, anchors, stride_frac, test_dir, refine_top):
    global _WORKER_MODEL, _WORKER_ANCHORS, _WORKER_STRIDE, _WORKER_TEST_DIR, _WORKER_REFINE
    _WORKER_MODEL = pickle.loads(model_bytes)
    _WORKER_ANCHORS = anchors
    _WORKER_STRIDE = stride_frac
    _WORKER_TEST_DIR = test_dir
    _WORKER_REFINE = refine_top


def _predict_worker(task):
    img_path, img_id = task
    img = cv2.imread(img_path)
    H,W = img.shape[:2]
    rec = {'id':img_id, 'W':W, 'H':H, 'img_path':img_path}
    model = {'clf': _WORKER_MODEL, 'anchors': _WORKER_ANCHORS, 'stride_frac': _WORKER_STRIDE}
    out = predict_image(rec, model, refine_top=_WORKER_REFINE)
    return img_id, out


def predict_dataset(model, test_dir, out_dir, jobs=4, refine_top=20, start=0, end=None, append=False):
    os.makedirs(out_dir, exist_ok=True)
    tasks = []
    if os.path.isdir(os.path.join(test_dir, 'input')):
        img_dir = os.path.join(test_dir, 'input')
    else:
        img_dir = test_dir
    all_files = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    if end is None: end = len(all_files)
    for fp in all_files[start:end]:
        img_id = os.path.splitext(os.path.basename(fp))[0]
        tasks.append((fp, img_id))
    class_lines = {cls: [] for cls in CLASSES}
    if jobs <= 1:
        for fp, img_id in tasks:
            img = cv2.imread(fp)
            H,W = img.shape[:2]
            rec = {'id':img_id,'W':W,'H':H,'img_path':fp}
            out = predict_image(rec, model, refine_top=refine_top)
            for cls in CLASSES:
                for score,x1,y1,x2,y2 in out[cls]:
                    class_lines[cls].append(f"{img_id} {score:.6f} {x1+1:.1f} {y1+1:.1f} {x2+1:.1f} {y2+1:.1f}\n")
    else:
        model['clf'].set_params(n_jobs=1)
        model_bytes = pickle.dumps(model['clf'], protocol=pickle.HIGHEST_PROTOCOL)
        with Pool(processes=jobs, initializer=_init_worker, initargs=(model_bytes, model['anchors'], model['stride_frac'], test_dir, refine_top)) as pool:
            for img_id, out in pool.imap_unordered(_predict_worker, tasks, chunksize=4):
                for cls in CLASSES:
                    for score,x1,y1,x2,y2 in out[cls]:
                        class_lines[cls].append(f"{img_id} {score:.6f} {x1+1:.1f} {y1+1:.1f} {x2+1:.1f} {y2+1:.1f}\n")
    for cls in CLASSES:
        mode = 'a' if append else 'w'
        with open(os.path.join(out_dir, f'comp3_det_test_{cls}.txt'), mode, encoding='utf-8') as f:
            f.writelines(class_lines[cls])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', default='/data/train')
    ap.add_argument('--train_dirs', default=None)
    ap.add_argument('--test_dir', default='/data/test')
    ap.add_argument('--out_dir', default='/output')
    ap.add_argument('--model_path', default='/work/model.pkl')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--anchor_k', type=int, default=8)
    ap.add_argument('--stride_frac', type=float, default=0.25)
    ap.add_argument('--trees', type=int, default=160)
    ap.add_argument('--pos_per_gt', type=int, default=2)
    ap.add_argument('--bg_per_image', type=int, default=20)
    ap.add_argument('--limit_train_images', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--refine_top', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=None)
    ap.add_argument('--append', action='store_true')
    args = ap.parse_args()

    if args.fit:
        if args.train_dirs:
            train_records = []
            for d in args.train_dirs.split(','):
                if d:
                    train_records.extend(parse_split(d))
        else:
            train_records = parse_split(args.train_dir)
        model = train_model(train_records, anchor_k=args.anchor_k, stride_frac=args.stride_frac,
                            trees=args.trees, pos_per_gt=args.pos_per_gt, bg_per_image=args.bg_per_image,
                            limit_images=args.limit_train_images)
        with open(args.model_path, 'wb') as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    if args.predict:
        with open(args.model_path, 'rb') as f:
            model = pickle.load(f)
        predict_dataset(model, args.test_dir, args.out_dir, jobs=args.jobs, refine_top=args.refine_top, start=args.start, end=args.end, append=args.append)

if __name__ == '__main__':
    main()
