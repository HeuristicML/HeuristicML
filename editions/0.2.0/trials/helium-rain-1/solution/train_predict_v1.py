import os, sys, time, multiprocessing as mp
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'
os.environ['NUMBA_THREADING_LAYER'] = 'workqueue'
import numpy as np
import cv2
sys.path.insert(0, '/work')
import utils, flow_v2, features

STRIDE = 8
D = features.N_TOTAL + 1


def extract_sub_grid(st, lead_idx, ys, xs):
    """Exact feature extraction ONLY at grid coordinates (ys, xs). ~40x faster for training!"""
    L = lead_idx + 1
    hh, ww = len(ys), len(xs)
    pmx = st['px_main'][lead_idx][np.ix_(ys, xs)]
    pmy = st['py_main'][lead_idx][np.ix_(ys, xs)]
    pcx = st['px_core'][lead_idx][np.ix_(ys, xs)]
    pcy = st['py_core'][lead_idx][np.ix_(ys, xs)]
    psx = st['px_steer'][lead_idx][np.ix_(ys, xs)]
    psy = st['py_steer'][lead_idx][np.ix_(ys, xs)]
    pl2x = st['px_l2'][lead_idx][np.ix_(ys, xs)]
    pl2y = st['py_l2'][lead_idx][np.ix_(ys, xs)]
    pl4x = st['px_l4'][lead_idx][np.ix_(ys, xs)]
    pl4y = st['py_l4'][lead_idx][np.ix_(ys, xs)]
    xx = features._XX[np.ix_(ys, xs)]
    yy = features._YY[np.ix_(ys, xs)]
    pgx = xx - st['gx'] * L
    pgy = yy - st['gy'] * L

    oob_x = np.maximum(0.0, np.maximum(-pmx, pmx - 383.0))
    oob_y = np.maximum(0.0, np.maximum(-pmy, pmy - 383.0))
    oob_d = np.hypot(oob_x, oob_y)
    oob_f = (oob_d > 0.0).astype(np.float32)
    oob_dn = np.minimum(oob_d / 80.0, 2.0).astype(np.float32)
    rc = features._R_CENTER[np.ix_(ys, xs)]
    rc2 = features._R_CENTER2[np.ix_(ys, xs)]
    ed = features._EDGE_DIST[np.ix_(ys, xs)]
    wr = cv2.remap(features._R_CENTER, pmx, pmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    I0n = st['I0n']
    rm = lambda arr, mx, my: cv2.remap(arr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r = lambda arr: cv2.remap(arr, pmx, pmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    i_m = rm(I0n, pmx, pmy)
    i_mz = cv2.remap(I0n, pmx, pmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    i_c = rm(I0n, pcx, pcy)
    i_s = rm(I0n, psx, psy)
    i_l2 = rm(I0n, pl2x, pl2y)
    i_l4 = rm(I0n, pl4x, pl4y)
    i_g = rm(I0n, pgx, pgy)
    i_em = (i_m + i_c + i_s + i_l2 + i_l4 + i_g) * (1.0 / 6.0)
    i_es = np.sqrt(np.maximum(
        ((i_m - i_em) ** 2 + (i_c - i_em) ** 2 + (i_s - i_em) ** 2 +
         (i_l2 - i_em) ** 2 + (i_l4 - i_em) ** 2 + (i_g - i_em) ** 2) * (1.0 / 6.0), 0.0))

    ux = st['f_main'][..., 0][np.ix_(ys, xs)]
    uy = st['f_main'][..., 1][np.ix_(ys, xs)]
    spd = np.hypot(ux, uy) + 1e-4
    dxa, dya = 0.15 * L * ux, 0.15 * L * uy
    ca = np.minimum(0.10 * L * spd + 0.35 * L, 20.0)
    dxc, dyc = -ca * (uy / spd), ca * (ux / spd)
    iap = rm(I0n, pmx + dxa, pmy + dya)
    iam = rm(I0n, pmx - dxa, pmy - dya)
    icp = rm(I0n, pmx + dxc, pmy + dyc)
    icm = rm(I0n, pmx - dxc, pmy - dyc)

    sh = np.stack([
        i_m, i_mz, i_c, i_s, i_l2, i_l4, i_g, i_em, i_es,
        iap, iam, icp, icm, 0.25 * (iap + iam + icp + icm),
        r(st['I0_s1']), r(st['I0_s2']), r(st['I0_s4']), r(st['I0_s8']), r(st['I0_s16']), r(st['I0_s32']),
        r(st['I0_max3']), r(st['I0_max7']), r(st['I0_max15']), r(st['I0_min3']),
        r(st['I0_std4']), r(st['I0_std12']), r(st['I0_grad']),
        r(st['dI_2_s2']), r(st['dI_2_s6']), r(st['dI_4_s4']), r(st['dI_4_s12']), r(st['dI_6_s8']), r(st['dI_8_s12']),
        r(st['dMax_2']), r(st['dMax_4']), r(st['ddI_2']),
        r(st['Im2_s2']), r(st['Im4_s3']), r(st['I_hist_max_s2']),
        r(st['spd_s']), r(st['fdiff_s']), r(st['faccel_s']), r(st['div_s']), r(st['curl_s']), r(st['r2_s']), r(st['r4_s']),
        oob_f, oob_dn, rc, rc2, ed, wr,
    ], axis=0).astype(np.float32)

    bb1 = [r(st['B_blurs'][k, 1]) for k in range(6)]
    bb3 = [r(st['B_blurs'][k, 3]) for k in range(6)]
    tl = []
    for k in range(6):
        b0 = st['B0'][k]
        bm = rm(b0, pmx, pmy)
        bc = rm(b0, pcx, pcy)
        bs = rm(b0, psx, psy)
        bl2 = rm(b0, pl2x, pl2y)
        bl4 = rm(b0, pl4x, pl4y)
        bg = rm(b0, pgx, pgy)
        ban = 0.25 * (rm(b0, pmx + dxa, pmy + dya) + rm(b0, pmx - dxa, pmy - dya) +
                      rm(b0, pmx + dxc, pmy + dyc) + rm(b0, pmx - dxc, pmy - dyc))
        tl.append(np.stack([
            bm, bc, bs, bl2, bl4, bg, (bm + bc + bs + bl2 + bl4 + bg) * (1.0 / 6.0), ban,
            r(st['B_blurs'][k, 0]), bb1[k], r(st['B_blurs'][k, 2]), bb3[k], r(st['B_blurs'][k, 4]),
            r(st['dB_2'][k]), r(st['dB_4'][k]), r(st['B_age'][k]),
            rm(st['B_blurs'][k, 1], pcx, pcy), rm(st['B_blurs'][k, 2], psx, psy),
            bb1[k - 1] if k > 0 else np.ones((hh, ww), np.float32),
            bb3[k - 1] if k > 0 else np.ones((hh, ww), np.float32),
            bb1[k + 1] if k < 5 else np.zeros((hh, ww), np.float32),
            bb3[k + 1] if k < 5 else np.zeros((hh, ww), np.float32),
        ], axis=0).astype(np.float32))
    return sh, tl


def worker_train(args):
    idxs, in_files, tg_files = args
    cv2.setNumThreads(1)
    xtx = np.zeros((12, 6, D, D), dtype=np.float64)
    xty = np.zeros((12, 6, D), dtype=np.float64)
    for idx in idxs:
        x = utils.repair_zero_frames(np.load(in_files[idx]))
        y = np.load(tg_files[idx])
        bundle = flow_v2.estimate_flow_bundle(x)
        st = features.prepare_t0_state(x, bundle=bundle)
        gf = st['global_feats']
        oy = (idx * 3) % STRIDE
        ox = (idx * 5) % STRIDE
        ys = np.arange(oy, 384, STRIDE)
        xs = np.arange(ox, 384, STRIDE)
        n_s = len(ys) * len(xs)
        g_mat = np.broadcast_to(gf[None, :], (n_s, len(gf)))
        ones = np.ones((n_s, 1), dtype=np.float32)
        for l in range(12):
            sh, tl = extract_sub_grid(st, l, ys, xs)
            sh_s = sh.reshape(features.N_SHARED, n_s).T
            yl = y[l][np.ix_(ys, xs)].ravel()
            for k, thr in enumerate(utils.THRS_INT):
                tk_s = tl[k].reshape(features.N_THR_SPEC, n_s).T
                X = np.concatenate([sh_s, tk_s, g_mat, ones], axis=1).astype(np.float64)
                yb = (yl >= thr).astype(np.float64)
                xtx[l, k] += X.T @ X
                xty[l, k] += X.T @ yb
    return xtx, xty


def worker_infer(args):
    ip, out_p, W_full, c_k, d_k = args
    cv2.setNumThreads(1)
    x = utils.repair_zero_frames(np.load(ip))
    bundle = flow_v2.estimate_flow_bundle(x)
    st = features.prepare_t0_state(x, bundle=bundle)
    gf = st['global_feats']
    probs = np.empty((12, 384, 384, 6), dtype=np.float32)
    for l in range(12):
        sh, tl, _ = features.extract_all_thr_lead_features(st, l)
        sh_f = sh.reshape(features.N_SHARED, -1)
        for k in range(6):
            w = W_full[l, k]
            p = (w[:52] @ sh_f) + (w[52:74] @ tl[k].reshape(22, -1)) + (w[-1] + float(np.dot(w[74:98], gf)))
            probs[l, ..., k] = np.clip(p.reshape(384, 384), 0.0, 1.0)
    pred = utils.decode_probs_bayes_csim(probs, c_k, d_k)
    np.save(out_p, pred.astype(np.uint8))
    return 1


def main():
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    in_f, tg_f = utils.list_pairs('/data/train')
    all_idxs = list(range(len(in_f)))
    # Precompile numba cleanly before spawn
    _ = flow_v2.estimate_flow_bundle(utils.repair_zero_frames(np.load(in_f[0])))
    ctx = mp.get_context('spawn')

    chunks = [(all_idxs[s:s + 36], in_f, tg_f) for s in range(0, len(all_idxs), 36)]
    xtx = np.zeros((12, 6, D, D), dtype=np.float64)
    xty = np.zeros((12, 6, D), dtype=np.float64)
    print(f"[v1] Fitting Ridge on {len(all_idxs)} train windows...", flush=True)
    with ctx.Pool(4) as pool:
        for tx, ty in pool.imap_unordered(worker_train, chunks):
            xtx += tx
            xty += ty

    reg = np.eye(D, dtype=np.float64) * 100.0
    reg[-1, -1] = 1e-6
    W_full = np.zeros((12, 6, D), dtype=np.float32)
    for l in range(12):
        for k in range(6):
            W_full[l, k] = np.linalg.solve(xtx[l, k] + reg, xty[l, k]).astype(np.float32)
    print(f"[v1] Fit complete in {time.time()-t0:.1f}s", flush=True)

    # Default Bayes CSI-M decoding params (derived from analytical plug-in CSI estimates)
    c_k = np.array([0.78, 0.70, 0.40, 0.26, 0.23, 0.13], dtype=np.float64)
    d_k = np.array([0.28, 0.14, 0.042, 0.017, 0.008, 0.0018], dtype=np.float64)

    test_in = utils.list_inputs(test_dir)
    tasks = [(ip, os.path.join(out_dir, os.path.basename(ip)), W_full, c_k, d_k) for ip in test_in]
    print(f"[v1] Predicting {len(tasks)} inputs from {test_dir}...", flush=True)
    t1 = time.time()
    with ctx.Pool(4) as pool:
        for cnt, _ in enumerate(pool.imap_unordered(worker_infer, tasks, chunksize=2), 1):
            if cnt % 32 == 0 or cnt == len(tasks):
                print(f"  {cnt}/{len(tasks)} done ({time.time()-t1:.1f}s)", flush=True)
    print(f"[v1] Done total {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
