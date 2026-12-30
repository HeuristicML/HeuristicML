"""Train the detector from scratch on the given labeled splits and detect on the test images."""
import os, sys, time, argparse, glob
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import cv2
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CLASSES, load_split
import det
from det import G


def log(*a):
    print("[%7.1fs]" % (time.time() - G["t0"]), *a, flush=True)


def run_pool(fn, jobs, workers, deadline=None, chunksize=2):
    ctx = mp.get_context("fork")
    out = []
    with ctx.Pool(workers) as pool:
        for r in pool.imap_unordered(fn, jobs, chunksize=chunksize):
            out.append(r)
            if deadline is not None and time.time() > deadline and len(out) > 8:
                pool.terminate()
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["/data/train", "/data/dev"])
    ap.add_argument("--test", default=os.environ.get("TEST_DIR", "/data/test"))
    ap.add_argument("--out", default="/output")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--time-budget", type=float, default=3300.0)
    args = ap.parse_args()
    G["t0"] = t0 = time.time()
    budget = args.time_budget
    rs = np.random.RandomState(args.seed)
    LAM = float(os.environ.get("LAM", 1e-3))

    items = []
    for d in args.train:
        items += load_split(d)
    rs.shuffle(items)
    if args.quick:
        items = items[:1200]
    n_train = len(items)
    log("training images:", n_train, "test dir:", args.test)

    comps = det.get_components(items)
    model = det.make_model(comps)
    G["items"] = items
    G["comps"] = comps
    G["model"] = model
    G["color"] = True
    G["pad_h"] = max(c["h"] for cls in CLASSES for c in model[cls]) // 2
    G["pad_w"] = max(c["w"] for cls in CLASSES for c in model[cls]) // 2
    log("components:", {cls: [model[cls][i]["h"] for i in range(len(model[cls]))] for cls in CLASSES})

    # ---- pass 0: positives and random negatives taken from image pyramids ----
    n_neg_img = 500 if not args.quick else 300
    G["neg_subset"] = set(range(min(n_train, n_neg_img)))
    G["n_rand_per"] = 2
    res = run_pool(det._pass0_worker, [(i, args.seed * 7919 + i) for i in range(n_train)], args.workers, deadline=t0 + budget * 0.3)
    pos1 = {}; pos2 = {}; neg1 = {}; neg2 = {}
    for r in res:
        for (ci, k, ispos, f1, f2) in r:
            if ispos:
                pos1.setdefault((ci, k), []).append(f1); pos2.setdefault((ci, k), []).append(f2)
            else:
                neg1.setdefault((ci, k), []).append(f1); neg2.setdefault((ci, k), []).append(f2)
    pos1 = {k: np.asarray(v, np.float32) for k, v in pos1.items()}
    pos2 = {k: np.asarray(v, np.float32) for k, v in pos2.items()}
    neg1 = {k: np.asarray(v, np.float32) for k, v in neg1.items()}
    neg2 = {k: np.asarray(v, np.float32) for k, v in neg2.items()}
    log("pass0 images", len(res), "positives:", {CLASSES[ci]: [len(pos1.get((ci, k), [])) for k in range(len(model[cls]))] for ci, cls in enumerate(CLASSES)})

    def train_all():
        t = time.time()
        for ci, cls in enumerate(CLASSES):
            for k, comp in enumerate(model[cls]):
                key = (ci, k)
                if key in pos1 and key in neg1 and len(pos1[key]) >= 5 and len(neg1[key]) >= 5:
                    wv, b = det.solve_ridge(pos1[key], neg1[key], lam_rel=LAM)
                    comp["tmpl"] = wv.reshape(comp["h"], comp["w"], det.NCH).astype(np.float32)
                    comp["bias"] = b
                else:
                    comp["bias"] = -10.0
                if key in pos2 and key in neg2 and len(pos2[key]) >= 5 and len(neg2[key]) >= 5:
                    wv, b = det.solve_ridge(pos2[key], neg2[key], lam_rel=LAM)
                    comp["fw"] = wv.astype(np.float32)
                    comp["fbias"] = b
                else:
                    comp["fbias"] = -10.0
        log("solve time %.1f" % (time.time() - t))

    train_all()

    # ---- hard negative mining ----
    order = np.arange(n_train)
    rs.shuffle(order)
    nround = int(os.environ.get("ROUNDS", 3 if args.quick else 3))
    per = n_train // nround
    rounds = [order[i * per:(i + 1) * per] for i in range(nround)]
    G["mine_per_image"] = 4
    G["mine_thr"] = -1.2
    for ri, idxs in enumerate(rounds):
        deadline = t0 + budget * (0.4 + 0.1 * ri)
        res = run_pool(det._mine_worker, [(int(i), 0) for i in idxs], args.workers, deadline=deadline)
        cnt = 0
        new1 = {}; new2 = {}
        for r in res:
            for (ci, k, v, f1, f2) in r:
                new1.setdefault((ci, k), []).append(f1); new2.setdefault((ci, k), []).append(f2)
                cnt += 1
        for key, lst in new1.items():
            arr = np.asarray(lst, np.float32)
            neg1[key] = arr if key not in neg1 else np.concatenate([neg1[key], arr])
        for key, lst in new2.items():
            arr = np.asarray(lst, np.float32)
            neg2[key] = arr if key not in neg2 else np.concatenate([neg2[key], arr])
        train_all()
        log("mining round", ri, "images", len(res), "new negatives", cnt)
        for (ci, k) in [(14, 0), (14, 1), (14, 2), (1, 0)]:
            key = (ci, k); comp = model[CLASSES[ci]][k]
            if key not in pos2 or key not in neg2: continue
            sp = pos2[key] @ comp["fw"] + comp["fbias"]; sn = neg2[key] @ comp["fw"] + comp["fbias"]
            log("   fine", CLASSES[ci], k, "np", len(sp), "nn", len(sn), "pos %.2f+-%.2f neg %.2f+-%.2f maxneg %.2f p99 %.2f" % (sp.mean(), sp.std(), sn.mean(), sn.std(), sn.max(), np.percentile(sn, 99)))

    # ---- detection on the test images ----
    test_files = sorted(glob.glob(os.path.join(args.test, "*.jpg")))
    if args.quick:
        test_files = test_files[::max(1, len(test_files) // 800)]
    G["items"] = [dict(id=Path(p).stem, path=p) for p in test_files]
    G["nms_thr"] = 0.4
    G["max_det"] = 15
    G["score_thr"] = -2.0
    log("detecting", len(test_files), "images")
    res = run_pool(det._detect_worker, [(i, p) for i, p in enumerate(test_files)], args.workers, chunksize=4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {cls: open(out / ("comp3_det_test_%s.txt" % cls), "w") for cls in CLASSES}
    for (iid, (W, H), d) in res:
        for cls in CLASSES:
            lines = []
            for (v, box) in d[cls]:
                x1 = int(np.clip(np.floor(box[0]) + 1, 1, W)); y1 = int(np.clip(np.floor(box[1]) + 1, 1, H))
                x2 = int(np.clip(np.ceil(box[2]), x1, W)); y2 = int(np.clip(np.ceil(box[3]), y1, H))
                lines.append("%s %.5f %d %d %d %d\n" % (iid, v, x1, y1, x2, y2))
            if lines:
                files[cls].writelines(lines)
    for f in files.values():
        f.close()
    log("done")


if __name__ == "__main__":
    main()
