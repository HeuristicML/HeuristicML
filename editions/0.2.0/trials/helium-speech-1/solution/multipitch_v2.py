import os, sys, time, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

SR = 8000
N_FFT = 512
HOP = 128
N_ZP = 1024
N_BINS = N_FFT // 2 + 1
ZP_BINS = N_ZP // 2 + 1
BIN_HZ = SR / N_FFT
ZP_BIN_HZ = SR / N_ZP
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])
WIN_ZP = np.hanning(N_FFT + 1)[:-1]

F0_MIN = 65.0
F0_MAX = 360.0
N_F0 = 144
LOG_F0_MIN = np.log2(F0_MIN)
LOG_F0_STEP = (np.log2(F0_MAX) - LOG_F0_MIN) / (N_F0 - 1)
F0_GRID = 2.0 ** (LOG_F0_MIN + np.arange(N_F0) * LOG_F0_STEP)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multipitch as MP

# Vectorized/Numba fast batch salience over all frames of an utterance
@numba.njit(cache=True)
def compute_salience_utt(mag_zp, fi_zp, f0_grid, zp_bin_hz):
    T = mag_zp.shape[0]
    nf = f0_grid.shape[0]
    s_if = np.zeros((T, nf), dtype=np.float64)
    s_mg = np.zeros((T, nf), dtype=np.float64)
    s_lg = np.zeros((T, nf), dtype=np.float64)
    for t in range(T):
        a, b, c = MP.compute_salience_if_frame(mag_zp[t], fi_zp[t], f0_grid, zp_bin_hz, 20)
        s_if[t] = a
        s_mg[t] = b
        s_lg[t] = c
    return s_if, s_mg, s_lg

# Build Pass-1 residual waveform via harmonic subtraction + OLA -> exact residual STFT & IF!
@numba.njit(cache=True)
def build_residual_signal(x_pad, win, f0_arr, prob_arr, n_fr, hop=128, n_fft=512, sr=8000, p_thr=0.25):
    res_len = n_fr * hop + n_fft
    res = np.zeros(res_len, dtype=np.float64)
    wsum = np.zeros(res_len, dtype=np.float64)
    win2 = win * win
    for t in range(n_fr):
        st = t * hop
        fr = x_pad[st : st + n_fft]
        if f0_arr[t] > 0.0 and prob_arr[t] >= p_thr:
            rfr, hfr, _ = MP.subtract_harmonics_ls(fr, win, f0_arr[t], sr, 22, 3800.0, 1e-3)
            # Blend subtraction softly if uncertain? Hard LS when p>=p_thr works cleanly!
            for i in range(n_fft):
                res[st + i] += rfr[i] * win2[i]
                wsum[st + i] += win2[i]
        else:
            for i in range(n_fft):
                res[st + i] += fr[i] * win2[i]
                wsum[st + i] += win2[i]
    for i in range(res_len):
        if wsum[i] > 1e-8:
            res[i] /= wsum[i]
    return res

# Extract Pass-1 frame candidate features WITH temporal context (sal_if at t-1, t+1)!
# Returns (cands, feats) where feats has 34 + 4 = 38 dims
@numba.njit(cache=True)
def extract_cand_feats_ctx(mag_zp, fi_zp, sal_if, sal_mg, sal_lg, t, cands, total_e,
                           zp_bin_hz, f0_grid, log_f0_min, log_f0_step):
    base = MP._cand_pitch_features(mag_zp[t], fi_zp[t], sal_if[t], sal_mg[t], sal_lg[t],
                                   cands, total_e, zp_bin_hz, f0_grid, log_f0_min, log_f0_step)
    T, nf = sal_if.shape
    nc = cands.shape[0]
    out = np.zeros((nc, 38), dtype=np.float32)
    tm1 = max(0, t - 1)
    tp1 = min(T - 1, t + 1)
    tm2 = max(0, t - 2)
    tp2 = min(T - 1, t + 2)
    for c in range(nc):
        for j in range(34):
            out[c, j] = base[c, j]
        f0 = cands[c]
        ii = int(np.round((np.log2(f0) - log_f0_min) / log_f0_step))
        if ii < 0: ii = 0
        elif ii >= nf: ii = nf - 1
        # Local max around ii +- 2 bins in neighbor frames (allows smooth pitch glide!)
        il = max(0, ii - 2); ir = min(nf - 1, ii + 2)
        m1 = -1e9; p1 = -1e9; m2 = -1e9; p2 = -1e9
        for k in range(il, ir + 1):
            if sal_if[tm1, k] > m1: m1 = sal_if[tm1, k]
            if sal_if[tp1, k] > p1: p1 = sal_if[tp1, k]
            if sal_if[tm2, k] > m2: m2 = sal_if[tm2, k]
            if sal_if[tp2, k] > p2: p2 = sal_if[tp2, k]
        out[c, 34] = m1
        out[c, 35] = p1
        out[c, 36] = m2
        out[c, 37] = p2
    return out

# Smooth 2-track greedy+Viterbi linking into continuous voiced tracks (f_a, p_a, f_b, p_b)
# Takes per-frame list of (freq, prob) candidates from Pass1 + Pass2 combined (deduplicated!).
def link_candidates_to_segments(frame_cands, n_fr, max_jump_st=1.8, min_prob=0.22, min_len=3, split_cross_st=1.4):
    """
    Build smooth continuous voiced pitch segments (tracks) using greedy temporal chaining
    with look-ahead tolerance of 1 missed frame!
    Returns list of segments: each is dict with frames=[(t, f0, prob), ...]
    AND frame-wise arrays f1, p1, f2, p2 (up to 2 tracks per frame, unordered at this stage).
    """
    active = []   # list of dicts: {'frames': [(t,f,p)], 'last_t': t, 'last_f': f, 'slope': 0.0}
    finished = []
    max_d_log = max_jump_st / 12.0

    for t in range(n_fr):
        cands = [(f, p) for (f, p) in frame_cands[t] if p >= min_prob and f > 0]
        # Sort by prob descending, deduplicate within 0.9 st
        cands.sort(key=lambda x: -x[1])
        dedup = []
        for f, p in cands:
            if all(abs(np.log2(f / fd)) >= 0.9 / 12.0 for fd, _ in dedup):
                dedup.append((f, p))
            if len(dedup) >= 2:
                break

        # Retire stale tracks (missed >= 2 frames)
        still = []
        for tr in active:
            if t - tr['last_t'] > 2:
                finished.append(tr)
            else:
                still.append(tr)
        active = still

        # Check pitch crossings between two active tracks! If close (< split_cross_st), split BOTH
        # so downstream speaker-ID clustering can swap them cleanly if their timbres crossed!
        if len(active) >= 2:
            # Find pairs close in last_f
            close_ids = set()
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    if abs(t - active[i]['last_t']) <= 2 and abs(t - active[j]['last_t']) <= 2:
                        st_d = abs(12.0 * np.log2(active[i]['last_f'] / active[j]['last_f']))
                        if st_d < split_cross_st:
                            close_ids.add(i); close_ids.add(j)
            if close_ids:
                new_act = []
                for idx_a, tr in enumerate(active):
                    if idx_a in close_ids and len(tr['frames']) >= 2:
                        finished.append(tr)
                    else:
                        new_act.append(tr)
                active = new_act

        # Optimal 1-to-1 matching between active tracks and dedup candidates
        used_c = set()
        used_t = set()
        pairs = []
        for ti, tr in enumerate(active):
            dt = t - tr['last_t']
            pred_lf = np.log2(tr['last_f']) + tr['slope'] * min(dt, 1.5)
            tol = max_d_log * (1.0 + 0.35 * (dt - 1))
            for ci, (fc, pc) in enumerate(dedup):
                dl = abs(np.log2(fc) - pred_lf)
                if dl <= tol:
                    pairs.append((dl - 0.03 * pc, ti, ci))
        pairs.sort()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti); used_c.add(ci)
            tr = active[ti]
            fc, pc = dedup[ci]
            dt = t - tr['last_t']
            new_slope = (np.log2(fc) - np.log2(tr['last_f'])) / max(dt, 1)
            tr['slope'] = 0.5 * tr['slope'] + 0.5 * np.clip(new_slope, -0.06, 0.06)
            tr['frames'].append((t, fc, pc))
            tr['last_t'] = t
            tr['last_f'] = fc

        # Start new tracks for unmatched candidates
        for ci, (fc, pc) in enumerate(dedup):
            if ci not in used_c:
                active.append({'frames': [(t, fc, pc)], 'last_t': t, 'last_f': fc, 'slope': 0.0})

    finished.extend(active)
    # Keep segments with length >= min_len OR high single-frame confidence (>= 0.60)
    kept = []
    for tr in finished:
        fr = tr['frames']
        if len(fr) >= min_len or max(x[2] for x in fr) >= 0.60:
            # Interpolate 1-frame gaps inside segment for smoothness!
            filled = []
            for k in range(len(fr)):
                filled.append(fr[k])
                if k + 1 < len(fr) and fr[k + 1][0] == fr[k][0] + 2:
                    t_mid = fr[k][0] + 1
                    f_mid = np.sqrt(fr[k][1] * fr[k + 1][1])
                    p_mid = 0.4 * (fr[k][2] + fr[k + 1][2])
                    filled.append((t_mid, f_mid, p_mid))
            kept.append(filled)

    # Sort segments chronologically
    kept.sort(key=lambda seg: seg[0][0])
    # Pack into per-frame arrays (max 2 per frame)
    f_mat = np.zeros((n_fr, 2), dtype=np.float64)
    p_mat = np.zeros((n_fr, 2), dtype=np.float64)
    seg_id = np.full((n_fr, 2), -1, dtype=np.int32)
    cnt = np.zeros(n_fr, dtype=np.int32)
    for sid, seg in enumerate(kept):
        for (t, fc, pc) in seg:
            if 0 <= t < n_fr and cnt[t] < 2:
                f_mat[t, cnt[t]] = fc
                p_mat[t, cnt[t]] = pc
                seg_id[t, cnt[t]] = sid
                cnt[t] += 1
    return kept, f_mat, p_mat, seg_id

def _extract_mix_pass_data(mn, f1_t=None, f2_t=None, rng=None, sample_k=25, et1=None):
    pad = N_FFT // 2
    mag_zp, fi_zp = MP.frame_stft_zp(mn)
    n_fr = mag_zp.shape[0]
    mp = np.pad(mn, (pad, pad + N_FFT + HOP))
    tes = np.array([np.mean((mp[t*HOP:t*HOP+N_FFT] * WIN_ANA)**2) for t in range(n_fr)])

    if et1 is None:
        idx = rng.choice(n_fr, min(sample_k, n_fr), replace=False) if sample_k < n_fr else np.arange(n_fr)
        needed = set()
        for t in idx:
            for d in (-2, -1, 0, 1, 2):
                tt = int(t) + d
                if 0 <= tt < n_fr:
                    needed.add(tt)
        sal_if = np.zeros((n_fr, N_F0), dtype=np.float64)
        sal_mg = np.zeros((n_fr, N_F0), dtype=np.float64)
        sal_lg = np.zeros((n_fr, N_F0), dtype=np.float64)
        for tt in needed:
            if tes[tt] >= 1e-8:
                a, b, c = MP.compute_salience_if_frame(mag_zp[tt], fi_zp[tt], F0_GRID, ZP_BIN_HZ, 20)
                sal_if[tt] = a; sal_mg[tt] = b; sal_lg[tt] = c
        X1_l, y1_l = [], []
        for t in idx:
            if tes[t] < 1e-8: continue
            cs = MP.find_top_sal_peaks(sal_if[t], F0_GRID, 7, 0.9)
            if len(cs) == 0: continue
            ft = extract_cand_feats_ctx(mag_zp, fi_zp, sal_if, sal_mg, sal_lg, t, cs, tes[t], ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
            ys = np.array([1.0 if ((f1_t[t]>0 and abs(c/f1_t[t]-1)<0.048) or (f2_t[t]>0 and abs(c/f2_t[t]-1)<0.048)) else 0.0 for c in cs], dtype=np.float32)
            X1_l.append(ft); y1_l.append(ys)
        return X1_l, y1_l
    else:
        sal_if, sal_mg, sal_lg = compute_salience_utt(mag_zp, fi_zp, F0_GRID, ZP_BIN_HZ)
        cands_all, ft1_all, off1 = [], [], [0]
        for t in range(n_fr):
            if tes[t] < 1e-8:
                cands_all.append(np.zeros(0)); off1.append(off1[-1]); continue
            cs = MP.find_top_sal_peaks(sal_if[t], F0_GRID, 7, 0.9)
            cands_all.append(cs)
            if len(cs) > 0:
                ft1_all.append(extract_cand_feats_ctx(mag_zp, fi_zp, sal_if, sal_mg, sal_lg, t, cs, tes[t], ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP))
                off1.append(off1[-1] + len(cs))
            else:
                off1.append(off1[-1])
        p1_all = et1.predict(np.vstack(ft1_all)) if ft1_all else np.zeros(0)
        dom_f = np.zeros(n_fr, dtype=np.float64)
        dom_p = np.zeros(n_fr, dtype=np.float64)
        frame_cands = [[] for _ in range(n_fr)]
        for t in range(n_fr):
            a, b = off1[t], off1[t + 1]
            if a == b: continue
            probs = p1_all[a:b]
            cs = cands_all[t]
            order = np.argsort(probs)[::-1]
            for oi in order[:3]:
                if probs[oi] >= 0.14:
                    rf = MP.refine_f0_if(cs[oi], mag_zp[t], fi_zp[t])
                    frame_cands[t].append((rf, float(probs[oi])))
            best = order[0]
            if probs[best] >= 0.22:
                dom_f[t] = MP.refine_f0_if(cs[best], mag_zp[t], fi_zp[t])
                dom_p[t] = float(probs[best])
        res_sig = build_residual_signal(mp, WIN_ANA, dom_f, dom_p, n_fr, HOP, N_FFT, SR, 0.25)
        res_unpad = res_sig[pad : pad + len(mn)]
        if len(res_unpad) < len(mn):
            res_unpad = np.pad(res_unpad, (0, len(mn) - len(res_unpad)))
        rmag_zp, rfi_zp = MP.frame_stft_zp(res_unpad)
        n_r = min(n_fr, rmag_zp.shape[0])
        rsal_if, rsal_mg, rsal_lg = compute_salience_utt(rmag_zp[:n_r], rfi_zp[:n_r], F0_GRID, ZP_BIN_HZ)
        rtes = np.array([np.mean((res_sig[t*HOP:t*HOP+N_FFT] * WIN_ANA)**2) for t in range(n_r)])
        return frame_cands, dom_f, dom_p, (rmag_zp[:n_r], rfi_zp[:n_r], rsal_if, rsal_mg, rsal_lg, rtes, tes[:n_r], n_r)

def _fit_worker_mp(args):
    split_dir, fn, seed, do_p2 = args
    rng = np.random.default_rng(seed)
    m, _ = sf.read(f'{split_dir}/input/{fn}', dtype='float64')
    s1, _ = sf.read(f'{split_dir}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{split_dir}/s2/{fn}', dtype='float64')
    sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m*m) + 1e-12)
    mn = m * sc; s1n = s1 * sc; s2n = s2 * sc
    f1_t, _ = MP.extract_clean_f0_utterance(s1n)
    f2_t, _ = MP.extract_clean_f0_utterance(s2n)
    X1_l, y1_l = _extract_mix_pass_data(mn, f1_t, f2_t, rng, sample_k=30, et1=None)
    X2_l, y2_l = [], []
    if do_p2:
        pad = N_FFT // 2
        n_fr = len(f1_t)
        mp = np.pad(mn, (pad, pad + N_FFT + HOP))
        s1p = np.pad(s1n, (pad, pad + N_FFT + HOP))
        s2p = np.pad(s2n, (pad, pad + N_FFT + HOP))
        dom_f = np.zeros(n_fr); dom_p = np.zeros(n_fr); rem_f = np.zeros(n_fr)
        for t in range(n_fr):
            e1 = np.mean(s1p[t*HOP:t*HOP+N_FFT]**2) if f1_t[t] > 0 else 0.0
            e2 = np.mean(s2p[t*HOP:t*HOP+N_FFT]**2) if f2_t[t] > 0 else 0.0
            if e1 >= e2 and f1_t[t] > 0:
                dom_f[t] = f1_t[t]; dom_p[t] = 1.0; rem_f[t] = f2_t[t]
            elif e2 > e1 and f2_t[t] > 0:
                dom_f[t] = f2_t[t]; dom_p[t] = 1.0; rem_f[t] = f1_t[t]
        res_sig = build_residual_signal(mp, WIN_ANA, dom_f, dom_p, n_fr, HOP, N_FFT, SR, 0.5)
        res_unpad = res_sig[pad : pad + len(mn)]
        if len(res_unpad) < len(mn): res_unpad = np.pad(res_unpad, (0, len(mn) - len(res_unpad)))
        rmag_zp, rfi_zp = MP.frame_stft_zp(res_unpad)
        n_r = min(n_fr, rmag_zp.shape[0])
        cand_t = np.where(dom_f[:n_r] > 0)[0]
        if len(cand_t) > 0:
            sel_t = rng.choice(cand_t, min(35, len(cand_t)), replace=False)
            needed = set()
            for t in sel_t:
                for d in (-2, -1, 0, 1, 2):
                    tt = int(t) + d
                    if 0 <= tt < n_r: needed.add(tt)
            rsal_if = np.zeros((n_r, N_F0), dtype=np.float64)
            rsal_mg = np.zeros((n_r, N_F0), dtype=np.float64)
            rsal_lg = np.zeros((n_r, N_F0), dtype=np.float64)
            for tt in needed:
                a, b, c = MP.compute_salience_if_frame(rmag_zp[tt], rfi_zp[tt], F0_GRID, ZP_BIN_HZ, 20)
                if dom_f[tt] > 0:
                    lfd = np.log2(dom_f[tt])
                    for ii in range(N_F0):
                        if abs(np.log2(F0_GRID[ii]) - lfd) < (1.0 / 12.0):
                            a[ii] = -1e9
                rsal_if[tt] = a; rsal_mg[tt] = b; rsal_lg[tt] = c
            tes = np.array([np.mean((mp[t*HOP:t*HOP+N_FFT] * WIN_ANA)**2) for t in range(n_r)])
            rtes = np.array([np.mean((res_sig[t*HOP:t*HOP+N_FFT] * WIN_ANA)**2) for t in range(n_r)])
            for t in sel_t:
                if rtes[t] < 1e-9: continue
                rcs = MP.find_top_sal_peaks(rsal_if[t], F0_GRID, 6, 0.9)
                if len(rcs) == 0: continue
                rft = extract_cand_feats_ctx(rmag_zp[:n_r], rfi_zp[:n_r], rsal_if, rsal_mg, rsal_lg, t, rcs, rtes[t], ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
                extra = np.column_stack([
                    np.full(len(rcs), rtes[t] / (tes[t] + 1e-12), dtype=np.float32),
                    np.abs(12.0 * np.log2(rcs / dom_f[t])).astype(np.float32),
                ])
                rys = np.array([1.0 if (rem_f[t] > 0 and abs(rc / rem_f[t] - 1.0) < 0.048) else 0.0 for rc in rcs], dtype=np.float32)
                X2_l.append(np.hstack([rft, extra])); y2_l.append(rys)
    return X1_l, y1_l, X2_l, y2_l

def fit_multipitch_models(train_items, max_utts=800, seed=0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    order = np.arange(len(train_items))
    if len(order) > max_utts:
        order = np.sort(rng.choice(len(train_items), max_utts, replace=False))
    xd = rng.normal(0, 0.04, 16000)
    mz, fiz = MP.frame_stft_zp(xd)
    sa, sb, sc_ = compute_salience_utt(mz, fiz, F0_GRID, ZP_BIN_HZ)
    cs_ = MP.find_top_sal_peaks(sa[0], F0_GRID, 6, 0.9)
    if len(cs_) > 0:
        _ = extract_cand_feats_ctx(mz, fiz, sa, sb, sc_, 0, cs_, 1.0, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
    _ = build_residual_signal(np.pad(xd, (256, 768)), WIN_ANA, np.full(len(mz), 150.0), np.ones(len(mz)), len(mz))
    _ = MP.extract_clean_f0_utterance(xd)

    tasks = [(train_items[idx][0], train_items[idx][1], seed + int(ri), ri < min(600, len(order))) for ri, idx in enumerate(order)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_fit_worker_mp, tasks, chunksize=8))
    X1_l, y1_l, X2_l, y2_l = [], [], [], []
    for a, b, c, d in res:
        X1_l.extend(a); y1_l.extend(b); X2_l.extend(c); y2_l.extend(d)
    X1 = np.vstack(X1_l); y1 = np.concatenate(y1_l)
    X2 = np.vstack(X2_l); y2 = np.concatenate(y2_l)
    print(f"Extracted MP data in {time.time()-t0:.1f}s: X1={X1.shape} (pos={y1.mean():.3f}), X2={X2.shape} (pos={y2.mean():.3f})")
    t1 = time.time()
    et1 = ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=4, max_features=0.45, n_jobs=4, random_state=seed).fit(X1, y1)
    et2 = ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=4, max_features=0.45, n_jobs=4, random_state=seed + 1).fit(X2, y2)
    print(f"Fitted et1 & et2 in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)")
    return {'et1': et1, 'et2': et2}

def infer_multipitch_one(mix, models, p1_thr=0.20, p2_thr=0.22):
    sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(mix * mix) + 1e-12)
    mn = mix * sc
    frame_cands, dom_f, dom_p, (rmag_zp, rfi_zp, rsal_if, rsal_mg, rsal_lg, rtes, tes, n_r) = _extract_mix_pass_data(mn, et1=models['et1'])
    n_fr = len(dom_f)
    for t in range(n_r):
        if dom_f[t] > 0:
            lfd = np.log2(dom_f[t])
            for ii in range(N_F0):
                if abs(np.log2(F0_GRID[ii]) - lfd) < (1.0 / 12.0):
                    rsal_if[t, ii] = -1e9
    rcands_all, ft2_all, off2 = [], [], [0]
    for t in range(n_r):
        if dom_f[t] <= 0 or rtes[t] < 1e-9:
            rcands_all.append(np.zeros(0)); off2.append(off2[-1]); continue
        rcs = MP.find_top_sal_peaks(rsal_if[t], F0_GRID, 6, 0.9)
        rcands_all.append(rcs)
        if len(rcs) > 0:
            rft = extract_cand_feats_ctx(rmag_zp, rfi_zp, rsal_if, rsal_mg, rsal_lg, t, rcs, rtes[t], ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
            extra = np.column_stack([
                np.full(len(rcs), rtes[t] / (tes[t] + 1e-12), dtype=np.float32),
                np.abs(12.0 * np.log2(rcs / dom_f[t])).astype(np.float32),
            ])
            ft2_all.append(np.hstack([rft, extra]))
            off2.append(off2[-1] + len(rcs))
        else:
            off2.append(off2[-1])
    p2_all = models['et2'].predict(np.vstack(ft2_all)) if ft2_all else np.zeros(0)
    for t in range(n_r):
        a, b = off2[t], off2[t + 1]
        if a < b:
            probs = p2_all[a:b]; rcs = rcands_all[t]
            best = int(np.argmax(probs))
            if probs[best] >= p2_thr:
                rf = MP.refine_f0_if(rcs[best], rmag_zp[t], rfi_zp[t])
                frame_cands[t].append((rf, float(min(1.0, probs[best] + 0.05))))
    segs, f_mat, p_mat, seg_id = link_candidates_to_segments(frame_cands, n_fr, min_prob=p1_thr)
    return segs, f_mat, p_mat, seg_id

if __name__ == '__main__':
    import pickle
    sys.path.insert(0, '/work')
    import eval_utils
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)
    models = fit_multipitch_models([('/data/train', r[0]) for r in tr_rows], max_utts=1000, seed=0)
    with open('/work/_mp_v2_pilot.pkl', 'wb') as f:
        pickle.dump(models, f)

    t0 = time.time()
    n_true = 0; n_hit5 = 0; n_oct = 0; n_pred = 0; n_pred_tp = 0
    n_true_both = 0; n_hit_both = 0; n_segs = []
    seg_pure_fr = 0; seg_tot_fr = 0
    for i in idx100:
        r = dev_rows[i]; fn = r[0]
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        f1_t, _ = MP.extract_clean_f0_utterance(s1)
        f2_t, _ = MP.extract_clean_f0_utterance(s2)
        segs, f_mat, p_mat, seg_id = infer_multipitch_one(m, models, p1_thr=0.20, p2_thr=0.20)
        n_segs.append(len(segs))
        for seg in segs:
            c1 = 0; c2 = 0
            for (t, fc, pc) in seg:
                d1 = abs(fc / f1_t[t] - 1.0) if (t < len(f1_t) and f1_t[t] > 0) else 9.0
                d2 = abs(fc / f2_t[t] - 1.0) if (t < len(f2_t) and f2_t[t] > 0) else 9.0
                if d1 < 0.05 and d1 <= d2: c1 += 1
                elif d2 < 0.05 and d2 < d1: c2 += 1
            if c1 + c2 > 0:
                seg_pure_fr += max(c1, c2)
                seg_tot_fr += (c1 + c2)
        n_fr = min(len(f1_t), len(f_mat))
        for t in range(n_fr):
            trues = [x for x in (f1_t[t], f2_t[t]) if x > 0]
            preds = [x for x in (f_mat[t, 0], f_mat[t, 1]) if x > 0]
            for ft_ in trues:
                n_true += 1
                err_min = 999.0; oct_e = False
                for fp in preds:
                    rr = fp / ft_
                    err_min = min(err_min, abs(rr - 1.0))
                    if abs(rr - 0.5) < 0.08 or abs(rr - 2.0) < 0.12: oct_e = True
                if err_min < 0.05: n_hit5 += 1
                elif oct_e: n_oct += 1
            for fp in preds:
                n_pred += 1
                if any(abs(fp / ft_ - 1.0) < 0.05 for ft_ in trues):
                    n_pred_tp += 1
            if len(trues) == 2:
                n_true_both += 1
                if len(preds) == 2:
                    d1 = abs(preds[0]/trues[0]-1)<0.05 and abs(preds[1]/trues[1]-1)<0.05
                    d2 = abs(preds[1]/trues[0]-1)<0.05 and abs(preds[0]/trues[1]-1)<0.05
                    if d1 or d2: n_hit_both += 1
    dt = time.time() - t0
    print(f"dev100 multipitch_v2: {dt:.1f}s ({dt*10:.0f}ms/utt single-core)")
    print(f"  Recall(<5%)={n_hit5/n_true:.3f} | OctaveErr={n_oct/n_true:.3f} | Precision={n_pred_tp/max(n_pred,1):.3f}")
    print(f"  Both-voiced exact-pair hit={n_hit_both/max(n_true_both,1):.3f}")
    print(f"  Segments/utt mean={np.mean(n_segs):.1f} | Segment purity={seg_pure_fr/max(seg_tot_fr,1):.4f}")
