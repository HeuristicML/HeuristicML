import os
import sys
import time
import pickle
import argparse
import tempfile
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    THRESHOLDS, H, W, T_OUT,
    list_paired_files, list_input_files,
    group_events_and_reconstruct, make_stratified_event_folds,
    decode_probs_joint_mse_numba,
)
from flow import compute_flow_bundle_v2
from features_v2 import (
    prepare_window, extract_rows_for_indices, sample_window_v2,
    _compute_oob, _sprog_map, remap_rep
)

_W = {}


def _load_flow(cache_path):
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}
    return None


def _build_active_mask_v2(prep, t, k, th, stride):
    if stride == 1:
        mx = prep["mxs_m"][t]
        my = prep["mys_m"][t]
    else:
        mx = prep["mxs_m"][t][::stride, ::stride]
        my = prep["mys_m"][t][::stride, ::stride]
    b16_k = remap_rep(prep["b_16"][k], mx, my)
    max25 = remap_rep(prep["max25"], mx, my)
    oob = _compute_oob(mx, my)
    if k == 0:
        return (b16_k > 0.0004) | (max25 >= 6.0) | (oob > 0.0)
    elif k == 1:
        b8_0 = remap_rep(prep["b_8"][0], mx, my)
        return (b16_k > 0.0004) | (b8_0 > 0.03) | (max25 >= 40.0) | (oob > 0.0)
    else:
        b12_km = remap_rep(prep["b_12"][k - 1], mx, my)
        return (b16_k > 0.0001) | (b12_km > 0.002) | (max25 >= th - 55.0) | (oob > 0.0)


def predict_window_v2(x, fb, models_g, models_ll, isos, bg_rates, alpha, beta, strides=(2, 2, 2, 1, 1, 1), w_g=0.5):
    prep = prepare_window(x, fb)
    probs = np.empty((T_OUT, 6, H, W), dtype=np.float32)
    exp_y = np.empty((T_OUT, H, W), dtype=np.float32)
    w_ll = 1.0 - w_g
    for t in range(T_OUT):
        # S-PROG damped intensity for MSE-optimal fill inside CSI-locked intervals!
        sprog = _sprog_map(prep, t)
        exp_y[t] = remap_rep(sprog, prep["mxs_m"][t], prep["mys_m"][t])
        for k, th in enumerate(THRESHOLDS):
            st = strides[k]
            m2 = _build_active_mask_v2(prep, t, k, th, st)
            if st == 1:
                idx = np.flatnonzero(m2.ravel())
                pk_full = np.full(H * W, bg_rates[k], dtype=np.float32)
                if len(idx) > 0:
                    Xk = extract_rows_for_indices(prep, t, k, idx)
                    pg = models_g[k].predict_proba(Xk)[:, 1].astype(np.float32)
                    pl = models_ll[k].predict_proba(Xk)[:, 1].astype(np.float32)
                    pk = w_g * pg + w_ll * pl
                    if isos is not None and isos[k] is not None:
                        pk = isos[k].predict(pk).astype(np.float32)
                    pk_full[idx] = pk
                probs[t, k] = pk_full.reshape(H, W)
            else:
                hs, ws = H // st, W // st
                ys_c, xs_c = np.nonzero(m2)
                idx = (ys_c * st) * W + (xs_c * st)
                pk_s = np.full(hs * ws, bg_rates[k], dtype=np.float32)
                if len(idx) > 0:
                    Xk = extract_rows_for_indices(prep, t, k, idx)
                    pg = models_g[k].predict_proba(Xk)[:, 1].astype(np.float32)
                    pl = models_ll[k].predict_proba(Xk)[:, 1].astype(np.float32)
                    pk = w_g * pg + w_ll * pl
                    if isos is not None and isos[k] is not None:
                        pk = isos[k].predict(pk).astype(np.float32)
                    pk_s[ys_c * ws + xs_c] = pk
                probs[t, k] = cv2.resize(pk_s.reshape(hs, ws), (W, H), interpolation=cv2.INTER_LINEAR)

    # Mild monotonicity enforcement: p[k] <= p[k-1]
    for k in range(1, 6):
        probs[:, k] = np.minimum(probs[:, k], probs[:, k - 1])

    out = np.empty((T_OUT, H, W), dtype=np.uint8)
    decode_probs_joint_mse_numba(probs, exp_y, alpha, beta, out)
    return out


def _sample_worker(args):
    idx, ip, tp, cache_path, hot_p, bg_p = args
    x = np.load(ip)
    y = np.load(tp)
    fb = _load_flow(cache_path)
    if fb is None:
        fb = compute_flow_bundle_v2(x)
    rng = np.random.default_rng(12345 + idx * 1013)
    return idx, sample_window_v2(x, y, fb, rng, hot_per_lead=hot_p, bg_per_lead=bg_p)


def _init_pred_worker(bundle_path, out_dir, strides):
    cv2.setNumThreads(1)
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    for clf in bundle["models_g"]:
        clf.n_jobs = 1
    for clf in bundle["models_ll"]:
        clf.n_jobs = 1
    _W["bundle"] = bundle
    _W["out_dir"] = out_dir
    _W["strides"] = strides


def _pred_worker(ip):
    b = _W["bundle"]
    x = np.load(ip)
    fb = compute_flow_bundle_v2(x)
    out = predict_window_v2(
        x, fb, b["models_g"], b["models_ll"], b["isos"],
        b["bg_rates"], b["alpha"], b["beta"], strides=_W["strides"], w_g=0.5
    )
    np.save(os.path.join(_W["out_dir"], os.path.basename(ip)), out)
    return 1


def fit_rf(X, y, w, criterion, seed, n_est=48, max_depth=22, min_leaf=20, max_samples=0.50):
    clf = RandomForestClassifier(
        criterion=criterion,
        n_estimators=n_est,
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        max_features="sqrt",
        max_samples=max_samples,
        n_jobs=4,
        random_state=seed,
    )
    clf.fit(X, y, sample_weight=w)
    return clf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="/data/train")
    ap.add_argument("--test-dir", default=os.environ.get("TEST_DIR", "/data/test"))
    ap.add_argument("--out-dir", default="/output")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--n-est", type=int, default=48)
    ap.add_argument("--strides", default="2,2,2,1,1,1")
    args = ap.parse_args()

    strides = tuple(int(s) for s in args.strides.split(","))
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    in_tr, tg_tr = list_paired_files(args.train_dir)
    n_tr = len(in_tr)
    ev_ids, ev_info = group_events_and_reconstruct(in_tr, tg_tr)
    ev_folds = make_stratified_event_folds(ev_info, 6)
    win_folds = np.array([ev_folds[eid] for eid in ev_ids], dtype=np.int32)
    print(f"[v2] Train: {n_tr} windows, {len(ev_info)} events, strides={strides} ({time.time()-t0:.1f}s)", flush=True)

    tr_cache = os.path.join(args.cache_dir, "train") if args.cache_dir else None
    hot_p = (72, 72, 84, 84, 84, 96)
    bg_p = (18, 18, 14, 14, 12, 10)

    t1 = time.time()
    tasks = [
        (i, in_tr[i], tg_tr[i], os.path.join(tr_cache, f"{i:04d}.npz") if tr_cache else None, hot_p, bg_p)
        for i in range(n_tr)
    ]
    all_X = [[] for _ in range(6)]
    all_y = [[] for _ in range(6)]
    all_w = [[] for _ in range(6)]
    all_f = [[] for _ in range(6)]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        for idx, (Xs, ys, ws) in ex.map(_sample_worker, tasks):
            f = win_folds[idx]
            for k in range(6):
                all_X[k].append(Xs[k])
                all_y[k].append(ys[k])
                all_w[k].append(ws[k])
                all_f[k].append(np.full(len(ys[k]), f, dtype=np.int8))
    X_tr = [np.concatenate(a, 0) for a in all_X]
    y_tr = [np.concatenate(a, 0) for a in all_y]
    w_tr = [np.concatenate(a, 0) for a in all_w]
    f_tr = [np.concatenate(a, 0) for a in all_f]
    del all_X, all_y, all_w, all_f
    print(f"[v2] Flow+sample done in {time.time()-t1:.1f}s; rows={[len(a) for a in y_tr]}", flush=True)

    # 3-fold event-grouped OOF (fast log_loss RF) for exact isotonic calibration + joint CSI-M fixed point
    t2 = time.time()
    oof_p = [np.empty(len(y_tr[k]), dtype=np.float32) for k in range(6)]
    for fold in range(3):
        for k in range(6):
            trm = (f_tr[k] // 2) != fold
            vam = (f_tr[k] // 2) == fold
            clf = fit_rf(X_tr[k][trm], y_tr[k][trm], w_tr[k][trm], "log_loss",
                         200 + fold * 13 + k, n_est=24, max_depth=20, min_leaf=25, max_samples=0.45)
            oof_p[k][vam] = clf.predict_proba(X_tr[k][vam])[:, 1].astype(np.float32)

    isos = []
    bg_rates = np.zeros(6, dtype=np.float32)
    c_est = np.zeros(6, dtype=np.float64)
    D_est = np.zeros(6, dtype=np.float64)
    for k in range(6):
        p_raw = oof_p[k]
        yk = y_tr[k].astype(np.float64)
        wk = w_tr[k].astype(np.float64)
        rng = np.random.default_rng(321 + k)
        sub = rng.choice(len(yk), size=min(200000, len(yk)), replace=False)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_raw[sub], yk[sub], sample_weight=wk[sub])
        p_cal = iso.predict(p_raw).astype(np.float32)
        isos.append(iso)
        # Background floor rate where bk_16 == 0, max25 == 0, oob == 0
        bgm = (X_tr[k][:, 19] == 0.0) & (X_tr[k][:, 47] == 0.0) & (X_tr[k][:, 70] == 0.0)
        bg_rates[k] = float(np.sum(wk[bgm] * yk[bgm]) / max(float(np.sum(wk[bgm])), 1.0)) if bgm.any() else 0.0
        yb = y_tr[k] == 1
        c_k = 0.45 if k < 2 else (0.28 if k < 4 else 0.16)
        for _ in range(15):
            pb = p_cal >= (c_k / (1.0 + c_k))
            c_k = float(wk[pb & yb].sum()) / (float(wk[pb | yb].sum()) + 1e-4)
        c_est[k] = max(c_k, 1e-4)
        D_est[k] = max(float(wk[(p_cal >= c_k / (1.0 + c_k)) | yb].sum()), 1.0)
    alpha = (1.0 + c_est) * D_est[0] / D_est
    beta = c_est * D_est[0] / D_est
    print(f"[v2] OOF cal done in {time.time()-t2:.1f}s | c={np.round(c_est,4)} (mean={c_est.mean():.5f}) | D_r={np.round(D_est/D_est[0],5)}", flush=True)

    # Fit final Gini RF + Log-Loss RF models on ALL train data
    t3 = time.time()
    models_g = []
    models_ll = []
    for k in range(6):
        cg = fit_rf(X_tr[k], y_tr[k], w_tr[k], "gini", 5000 + k,
                    n_est=args.n_est, max_depth=22, min_leaf=20, max_samples=0.50)
        cg.n_jobs = 1
        models_g.append(cg)
        cl = fit_rf(X_tr[k], y_tr[k], w_tr[k], "log_loss", 6000 + k,
                    n_est=args.n_est, max_depth=22, min_leaf=20, max_samples=0.50)
        cl.n_jobs = 1
        models_ll.append(cl)
    print(f"[v2] Final 12 RF models (n_est={args.n_est} x2) fit in {time.time()-t3:.1f}s", flush=True)

    # Spawn clean independent workers for test prediction
    t4 = time.time()
    test_in = list_input_files(args.test_dir)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tf:
        bundle_path = tf.name
        pickle.dump({
            "models_g": models_g, "models_ll": models_ll, "isos": isos,
            "bg_rates": bg_rates, "alpha": alpha, "beta": beta
        }, tf)
    try:
        with ProcessPoolExecutor(
            max_workers=4,
            mp_context=mp.get_context("spawn"),
            initializer=_init_pred_worker,
            initargs=(bundle_path, args.out_dir, strides),
        ) as ex:
            cnt = sum(ex.map(_pred_worker, test_in))
    finally:
        if os.path.exists(bundle_path):
            os.remove(bundle_path)
    print(f"[v2] Wrote {cnt} predictions to {args.out_dir} in {time.time()-t4:.1f}s | total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
