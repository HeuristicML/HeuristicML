import os
import sys
import gc
import csv
import time
import glob
import warnings
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import multipitch as MP
import multipitch_v2 as MP2
import spk_cluster_v3 as SC3
import exp_shif_et as SH
import exp_v2_end2end as E2
import exp_v3_pass2 as P2

SR = 8000
N_FFT = 512
HOP = 128
N_BINS = 257
BIN_HZ = SR / N_FFT
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])
THR_REL = 0.012

_BUNDLE = None

def _warmup_numba():
    xd = np.random.default_rng(0).normal(0, 0.04, 16000)
    mz, fiz = MP.frame_stft_zp(xd)
    sa, sb, sc_ = MP2.compute_salience_utt(mz, fiz, MP2.F0_GRID, MP2.ZP_BIN_HZ)
    cs_ = MP.find_top_sal_peaks(sa[0], MP2.F0_GRID, 6, 0.9)
    if len(cs_) > 0:
        _ = MP2.extract_cand_feats_ctx(mz, fiz, sa, sb, sc_, 0, cs_, 1.0, MP2.ZP_BIN_HZ, MP2.F0_GRID, MP2.LOG_F0_MIN, MP2.LOG_F0_STEP)
        _ = MP.subtract_harmonics_ls(xd[:512], WIN_ANA, cs_[0])
    _ = MP2.build_residual_signal(np.pad(xd, (256, 768)), WIN_ANA, np.full(len(mz), 150.0), np.ones(len(mz)), len(mz))
    _ = MP.extract_clean_f0_utterance(xd)
    dum = SH.prep_utt(xd)
    n_f = len(dum[2])
    _ = E2.build_tracked_bin_features(
        dum[3], dum[2], dum[4], dum[5], dum[6], dum[7], dum[8],
        np.zeros((n_f, 2)), np.zeros((n_f, 2)),
        np.zeros((n_f, 24), np.float32), np.zeros((n_f, 24), np.float32),
        np.zeros(24, np.float32), np.zeros(24, np.float32),
        dum[11], dum[12], np.array([1]), np.array([5]), BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0
    )
    _ = P2.build_pass2_features(
        dum[3], dum[2], dum[4], dum[5], np.full((n_f, N_BINS), 0.5, np.float32),
        np.zeros((n_f, 2)), np.zeros((n_f, 2)),
        np.zeros(n_f), np.zeros(n_f), np.zeros(n_f), np.zeros(n_f),
        dum[11], np.zeros(24, np.float32), np.zeros(24, np.float32),
        np.zeros(n_f, np.float32), np.zeros(n_f, np.float32), 0.0,
        np.array([1]), np.array([5]), BIN_HZ
    )

def load_all_items(split_dirs):
    items = []
    for sd in split_dirs:
        ids_path = os.path.join(sd, 'ids.csv')
        if not os.path.exists(ids_path):
            continue
        with open(ids_path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                items.append((sd, row))
    return items

def _read_crop(sd, fn, max_samples=56000, rng=None):
    m, _ = sf.read(f'{sd}/input/{fn}', dtype='float64')
    s1, _ = sf.read(f'{sd}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{sd}/s2/{fn}', dtype='float64')
    if max_samples is not None and len(m) > max_samples:
        st = int(rng.integers(0, len(m) - max_samples + 1)) if rng is not None else 0
        m = m[st:st + max_samples]
        s1 = s1[st:st + max_samples]
        s2 = s2[st:st + max_samples]
    return m, s1, s2

# Workers for Stage 3 (Pass-1 SH-IF-ET training extraction)
_W_P1 = None
def _init_p1_w(mp_m, cm_m):
    global _W_P1
    mp_m['et1'].n_jobs = 1; mp_m['et2'].n_jobs = 1
    cm_m['et_aff'].n_jobs = 1
    _W_P1 = (mp_m, cm_m)

def _p1_train_w(args):
    sd, fn, seed = args
    rng = np.random.default_rng(seed)
    mp_m, cm_m = _W_P1
    m, s1, s2 = _read_crop(sd, fn, max_samples=56000, rng=rng)
    Z, sc, mag, log_mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24 = SH.prep_utt(m)
    segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(m, mp_m, p1_thr=0.20, p2_thr=0.20)
    _, f_ord, p_ord = SC3.assign_segments_v3(Z, segs, f_mat, seg_id, cm_m)
    n_fr = mag.shape[0]
    if len(f_ord) < n_fr:
        f_ord = np.pad(f_ord, ((0, n_fr - len(f_ord)), (0, 0)))
        p_ord = np.pad(p_ord, ((0, n_fr - len(p_ord)), (0, 0)))
    else:
        f_ord = f_ord[:n_fr]; p_ord = p_ord[:n_fr]
    e1_fr, e2_fr, sp1, sp2 = E2.compute_speaker_profiles_from_tracks(Z, f_ord, p_ord, ctx24)
    f1_t, _ = MP.extract_clean_f0_utterance(s1 * sc)
    f2_t, _ = MP.extract_clean_f0_utterance(s2 * sc)
    nf_m = min(len(f1_t), n_fr)
    ha = 0; hb = 0
    for t in range(nf_m):
        for slot in range(2):
            fp = f_ord[t, slot]
            if fp <= 0: continue
            m1 = (f1_t[t] > 0 and abs(fp / f1_t[t] - 1.0) < 0.05)
            m2 = (f2_t[t] > 0 and abs(fp / f2_t[t] - 1.0) < 0.05)
            if (slot == 0 and m1) or (slot == 1 and m2): ha += 1
            if (slot == 0 and m2) or (slot == 1 and m1): hb += 1
    s_a, s_b = (s2, s1) if hb > ha else (s1, s2)
    _, _, Za = stft(s_a * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    _, _, Zb = stft(s_b * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    Pa = np.abs(Za).T ** 2; Pb = np.abs(Zb).T ** 2
    prob = (mag + 1e-6).ravel(); prob /= prob.sum()
    fi_flat = rng.choice(prob.size, size=340, replace=False, p=prob)
    ti, fi = fi_flat // N_BINS, fi_flat % N_BINS
    ft12 = E2.build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                         f_ord, p_ord, e1_fr, e2_fr, sp1, sp2,
                                         ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    ft21 = E2.build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                         f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), e2_fr, e1_fr, sp2, sp1,
                                         ctx24, gm24, ti[:170], fi[:170], BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    yw = (Pa[ti, fi] / (Pa[ti, fi] + Pb[ti, fi] + 1e-12)).astype(np.float32)
    wt = mag[ti, fi].astype(np.float32)
    return np.vstack([ft12, ft21]), np.concatenate([yw, 1.0 - yw[:170]]), np.concatenate([wt, wt[:170]])

# Workers for Stage 4 (Pass-2 contextual SH-IF-ET training extraction)
_W_P2 = None
def _init_p2_w(mp_m, cm_m, shif1_m):
    global _W_P2
    mp_m['et1'].n_jobs = 1; mp_m['et2'].n_jobs = 1
    cm_m['et_aff'].n_jobs = 1; shif1_m.n_jobs = 1
    _W_P2 = (mp_m, cm_m, shif1_m)

def _p2_train_w(args):
    sd, fn, seed = args
    rng = np.random.default_rng(seed)
    mp_m, cm_m, shif1_m = _W_P2
    m, s1, s2 = _read_crop(sd, fn, max_samples=56000, rng=rng)
    Z, sc, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M1, y1, y2, _, _ = P2._run_pass1(m, mp_m, cm_m, shif1_m, thr_rel=THR_REL)
    f1_r, v1_r, f2_r, v2_r, sp1, sp2, fe1, fe2, utt_snr = P2._pass2_prep(Z, mag, ctx24, M1, y1, y2)
    c_keep = np.sum(s1 * y1) / (np.linalg.norm(s1)*np.linalg.norm(y1)+1e-12) + np.sum(s2 * y2) / (np.linalg.norm(s2)*np.linalg.norm(y2)+1e-12)
    c_swap = np.sum(s1 * y2) / (np.linalg.norm(s1)*np.linalg.norm(y2)+1e-12) + np.sum(s2 * y1) / (np.linalg.norm(s2)*np.linalg.norm(y1)+1e-12)
    s_a, s_b = (s2, s1) if c_swap > c_keep else (s1, s2)
    _, _, Za = stft(s_a * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    _, _, Zb = stft(s_b * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    Pa = np.abs(Za).T ** 2; Pb = np.abs(Zb).T ** 2
    prob = (mag + 1e-6).ravel(); prob /= prob.sum()
    fi_flat = rng.choice(prob.size, size=420, replace=False, p=prob)
    ti, fi = fi_flat // N_BINS, fi_flat % N_BINS
    ft12 = P2.build_pass2_features(log_mag, mag, f_inst, df_dt, M1.astype(np.float32),
                                   f_ord, p_ord, f1_r, v1_r, f2_r, v2_r,
                                   ctx24, sp1, sp2, fe1, fe2, utt_snr, ti, fi, BIN_HZ)
    ft21 = P2.build_pass2_features(log_mag, mag, f_inst, df_dt, (1.0 - M1).astype(np.float32),
                                   f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), f2_r, v2_r, f1_r, v1_r,
                                   ctx24, sp2, sp1, fe2, fe1, -utt_snr, ti[:210], fi[:210], BIN_HZ)
    yw = (Pa[ti, fi] / (Pa[ti, fi] + Pb[ti, fi] + 1e-12)).astype(np.float32)
    wt = mag[ti, fi].astype(np.float32)
    return np.vstack([ft12, ft21]), np.concatenate([yw, 1.0 - yw[:210]]), np.concatenate([wt, wt[:210]])

def _init_infer(bundle):
    global _BUNDLE
    b = dict(bundle)
    b['mp']['et1'].n_jobs = 1
    b['mp']['et2'].n_jobs = 1
    b['cm']['et_aff'].n_jobs = 1
    b['shif1'].n_jobs = 1
    b['shif2'].n_jobs = 1
    _BUNDLE = b

def _iter_refine(Z, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M_prev, ti, fi, T, p2_m, gam_sep):
    n_fr = mag.shape[0]
    mc = np.clip(M_prev, 1e-5, 1.0 - 1e-5)
    mg = (mc ** gam_sep) / (mc ** gam_sep + (1.0 - mc) ** gam_sep) if gam_sep != 1.0 else mc
    _, y1 = istft(mg.T * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT - HOP, nfft=N_FFT, boundary=True)
    _, y2 = istft((1.0 - mg.T) * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT - HOP, nfft=N_FFT, boundary=True)
    y1 = y1[:T] if len(y1) >= T else np.pad(y1, (0, T - len(y1)))
    y2 = y2[:T] if len(y2) >= T else np.pad(y2, (0, T - len(y2)))
    f1_r, v1_r, f2_r, v2_r, sp1, sp2, fe1, fe2, snr = P2._pass2_prep(Z, mag, ctx24, M_prev, y1, y2)
    ft12 = P2.build_pass2_features(log_mag, mag, f_inst, df_dt, M_prev.astype(np.float32),
                                   f_ord, p_ord, f1_r, v1_r, f2_r, v2_r,
                                   ctx24, sp1, sp2, fe1, fe2, snr, ti, fi, BIN_HZ)
    ft21 = P2.build_pass2_features(log_mag, mag, f_inst, df_dt, (1.0 - M_prev).astype(np.float32),
                                   f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), f2_r, v2_r, f1_r, v1_r,
                                   ctx24, sp2, sp1, fe2, fe1, -snr, ti, fi, BIN_HZ)
    M_next = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
    M_next[ti, fi] = np.clip(0.5 * (p2_m.predict(ft12) + (1.0 - p2_m.predict(ft21))), 0.0, 1.0)
    return M_next

def separate_one_v3(mix, bundle, final_gamma=0.90):
    x = np.asarray(mix, dtype=np.float64)
    T = len(x)
    if T < N_FFT:
        h = (0.5 * x).astype(np.float32)
        return h, h
    Z, sc, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M1, y1, y2, ti, fi = P2._run_pass1(
        x, bundle['mp'], bundle['cm'], bundle['shif1'], thr_rel=THR_REL
    )
    if len(ti) == 0:
        h = (0.5 * x).astype(np.float32)
        return h, h
    # Pass 2 (M1 -> M2)
    M2 = _iter_refine(Z, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M1, ti, fi, T, bundle['shif2'], gam_sep=1.35)
    # Pass 3 (M2 -> M3)
    M3 = _iter_refine(Z, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M2, ti, fi, T, bundle['shif2'], gam_sep=1.15)
    if final_gamma != 1.0:
        mc = np.clip(M3, 1e-5, 1.0 - 1e-5)
        mg = mc ** final_gamma
        Mf = mg / (mg + (1.0 - mc) ** final_gamma)
    else:
        Mf = M3
    _, y1f = istft(Mf.T * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT - HOP, nfft=N_FFT, boundary=True)
    _, y2f = istft((1.0 - Mf.T) * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT - HOP, nfft=N_FFT, boundary=True)
    y1f = y1f[:T] if len(y1f) >= T else np.pad(y1f, (0, T - len(y1f)))
    y2f = y2f[:T] if len(y2f) >= T else np.pad(y2f, (0, T - len(y2f)))
    return (y1f / sc).astype(np.float32), (y2f / sc).astype(np.float32)

def fit_pipeline_v3(items, mp_n=900, aff_n=500, shif1_n=700, shif2_n=360, max_spks=420, seed=0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_tot = len(items)
    perm = rng.permutation(n_tot)
    need = mp_n + aff_n + shif1_n + shif2_n
    if n_tot >= need:
        mp_items = [items[i] for i in perm[:mp_n]]
        aff_items = [items[i] for i in perm[mp_n : mp_n + aff_n]]
        s1_items = [items[i] for i in perm[mp_n + aff_n : mp_n + aff_n + shif1_n]]
        s2_items = [items[i] for i in perm[mp_n + aff_n + shif1_n : need]]
    else:
        # Pilot / train-only (2048 mixtures): clean 4-way disjoint split!
        a = int(0.36 * n_tot)
        b = a + int(0.22 * n_tot)
        c = b + int(0.26 * n_tot)
        mp_items = [items[i] for i in perm[:a]]
        aff_items = [items[i] for i in perm[a:b]]
        s1_items = [items[i] for i in perm[b:c]]
        s2_items = [items[i] for i in perm[c:]]
    print(f"v3 splits (total={n_tot}): mp={len(mp_items)}, aff={len(aff_items)}, shif1={len(s1_items)}, shif2={len(s2_items)}")

    _warmup_numba()
    mp_model = MP2.fit_multipitch_models([(sd, r[0]) for sd, r in mp_items], max_utts=len(mp_items), seed=seed)
    gc.collect()
    cm_model = SC3.fit_cluster_v3(aff_items, mp_model, plda_pool=items, max_spks=max_spks, max_aff_utts=len(aff_items), seed=seed)
    gc.collect()

    t1 = time.time()
    tasks1 = [(sd, r[0], seed + k) for k, (sd, r) in enumerate(s1_items)]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_p1_w, initargs=(mp_model, cm_model)) as ex:
        res1 = list(ex.map(_p1_train_w, tasks1, chunksize=8))
    X1 = np.vstack([x[0] for x in res1]); y1 = np.concatenate([x[1] for x in res1]); w1 = np.concatenate([x[2] for x in res1])
    w1 /= (w1.mean() + 1e-12)
    del res1; gc.collect()
    print(f"Extracted Pass-1 SH-IF-ET X1={X1.shape} in {time.time()-t1:.1f}s")
    t2 = time.time()
    shif1 = ExtraTreesRegressor(
        n_estimators=64, max_depth=24, min_samples_leaf=5,
        max_features=0.35, n_jobs=4, random_state=seed
    ).fit(X1, y1, sample_weight=w1)
    del X1, y1, w1; gc.collect()
    print(f"Fitted shif1 in {time.time()-t2:.1f}s")

    t3 = time.time()
    tasks2 = [(sd, r[0], seed + 5000 + k) for k, (sd, r) in enumerate(s2_items)]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_p2_w, initargs=(mp_model, cm_model, shif1)) as ex:
        res2 = list(ex.map(_p2_train_w, tasks2, chunksize=6))
    X2 = np.vstack([x[0] for x in res2]); y2 = np.concatenate([x[1] for x in res2]); w2 = np.concatenate([x[2] for x in res2])
    w2 /= (w2.mean() + 1e-12)
    del res2; gc.collect()
    print(f"Extracted Pass-2 SH-IF-ET X2={X2.shape} in {time.time()-t3:.1f}s")
    t4 = time.time()
    shif2 = ExtraTreesRegressor(
        n_estimators=64, max_depth=22, min_samples_leaf=6,
        max_features=0.38, n_jobs=4, random_state=seed + 1
    ).fit(X2, y2, sample_weight=w2)
    del X2, y2, w2; gc.collect()
    print(f"Fitted shif2 in {time.time()-t4:.1f}s (TOTAL FIT={time.time()-t0:.1f}s)")
    return {'mp': mp_model, 'cm': cm_model, 'shif1': shif1, 'shif2': shif2}

def _infer_file(args):
    in_path, out_path = args
    x, sr = sf.read(in_path, dtype='float64')
    y1, y2 = separate_one_v3(x, _BUNDLE, final_gamma=0.90)
    np.stack([y1, y2], axis=0).astype('<f4').tofile(out_path)
    return 1

def main_run():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = os.environ.get('OUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    split_dirs = ['/data/train']
    if os.path.isdir('/data/dev') and os.path.exists('/data/dev/ids.csv'):
        split_dirs.append('/data/dev')
    items = load_all_items(split_dirs)
    bundle = fit_pipeline_v3(items, mp_n=900, aff_n=500, shif1_n=700, shif2_n=360, max_spks=420, seed=0)

    in_files = sorted(glob.glob(os.path.join(test_dir, 'input', '*.wav')))
    tasks = [(p, os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + '.f32')) for p in in_files]
    print(f"Inferring {len(tasks)} mixtures -> {out_dir}")
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=4, initializer=_init_infer, initargs=(bundle,)) as ex:
        list(ex.map(_infer_file, tasks, chunksize=8))
    print(f"Done inference in {time.time()-t1:.1f}s, total={time.time()-t0:.1f}s")

if __name__ == '__main__':
    if '--eval' in sys.argv:
        sys.path.insert(0, '/work')
        import eval_utils
        # Strictly fit ONLY on /data/train (251 speakers) and evaluate on held-out dev_eval_300!
        tr_items = load_all_items(['/data/train'])
        bundle = fit_pipeline_v3(tr_items, mp_n=900, aff_n=500, shif1_n=700, shif2_n=360, max_spks=420, seed=0)
        rows = eval_utils.load_split_rows('/data/dev')
        spk_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', rows, '/work/_dev_spk_f0.json')
        idx = eval_utils.get_dev_subset_indices(3000, 300, seed=42)
        def _ev(mix):
            return separate_one_v3(mix, _BUNDLE, final_gamma=0.90)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=4, initializer=_init_infer, initargs=(bundle,)) as ex:
            res = list(ex.map(eval_utils._eval_worker, [(_ev, '/data/dev', rows[i], spk_f0) for i in idx], chunksize=4))
        wall = time.time() - t0
        scores = np.array([x[0] for x in res])
        forac = np.array([x[1] for x in res])
        ptypes = np.array([x[2] for x in res])
        print(f"[v3_full_pipeline_dev300] n=300 SI-SDRi={scores.mean():+.3f} dB (med={np.median(scores):+.3f}, p10={np.percentile(scores,10):+.2f}, p90={np.percentile(scores,90):+.2f}) | f_orac={forac.mean():.3f} (gap={forac.mean()-scores.mean():.3f})")
        print("  by type: " + " | ".join(f"{p}({(ptypes==p).sum()}): {scores[ptypes==p].mean():+.3f}/{forac[ptypes==p].mean():.3f}" for p in ['MF','FF','MM'] if np.any(ptypes==p)))
        print(f"  wall={wall:.1f}s, proj_3000_4core={wall*10:.1f}s")
    else:
        main_run()
