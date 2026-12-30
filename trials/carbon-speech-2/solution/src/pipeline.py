import argparse
import csv
import glob
import multiprocessing as mp
import os
import time
import numpy as np
import soundfile as sf
from scipy.fftpack import dct

from c_backend import get_lib
from dsp_features import (
    C_SINGLE,
    F0_GRID,
    H_MASK,
    MEL_FB,
    PITCH_BAND_W,
    compute_inst_freq,
    extract_tracklet_features,
    extract_tracklet_submels,
    extract_tracklets,
    fast_istft,
    fast_stft,
    fast_stft80,
)
from models import (
    BandedRidgeMaskModel,
    CorpusSpeakerBank,
    FisherPLDASpeakerModel,
    FrameDominanceModel,
    PairwiseAffinityModel,
    PhonemeUBM,
    build_pairwise_features,
    build_stage2_80ms_features,
)
from separator import (
    _MEL32_TO_SEEVOC36,
    analyze_mixture_cues,
    extract_stage1_to_viterbi,
    separate_waveform,
)


def _si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s = s - s.mean()
    y = y - y.mean()
    proj = s * (np.sum(s * y) / (np.sum(s * s) + 1e-8))
    return 10.0 * np.log10(np.sum(proj * proj) / (np.sum((y - proj) ** 2) + 1e-8) + 1e-8)


def _load_split_records(split_dir):
    csv_path = os.path.join(split_dir, "ids.csv")
    in_dir = os.path.join(split_dir, "input")
    if not os.path.isdir(in_dir):
        return []
    spk_map = {}
    if os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    bn = row[0] if row[0].endswith(".wav") else row[0] + ".wav"
                    spk_map[bn] = (row[1].split("-")[0], row[2].split("-")[0])

    wav_files = sorted(glob.glob(os.path.join(in_dir, "*.wav")))
    records = []
    for idx, fp in enumerate(wav_files):
        bn = os.path.basename(fp)
        s1_p = os.path.join(split_dir, "s1", bn)
        s2_p = os.path.join(split_dir, "s2", bn)
        if not (os.path.isfile(s1_p) and os.path.isfile(s2_p)):
            continue
        if bn in spk_map:
            sp1, sp2 = spk_map[bn]
        else:
            sp1, sp2 = f"unk1_{idx}", f"unk2_{idx}"
        records.append((split_dir, bn, sp1, sp2))
    return records


def _select_speaker_stratified(records, max_count, seed=42):
    if len(records) <= max_count:
        return list(records)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(records))
    spk_counts = {}
    selected = []
    remaining = []
    for idx in perm:
        rec = records[idx]
        c1 = spk_counts.get(rec[2], 0)
        c2 = spk_counts.get(rec[3], 0)
        if min(c1, c2) < 3 and len(selected) < max_count:
            selected.append(rec)
            spk_counts[rec[2]] = c1 + 1
            spk_counts[rec[3]] = c2 + 1
        else:
            remaining.append(rec)
    if len(selected) < max_count and remaining:
        need = max_count - len(selected)
        selected.extend(remaining[:need])
    return selected


def _ubm_worker(rec):
    split_dir, bn, _, _ = rec
    s1, _ = sf.read(os.path.join(split_dir, "s1", bn), dtype="float64")
    s2, _ = sf.read(os.path.join(split_dir, "s2", bn), dtype="float64")
    out = []
    for sig in (s1, s2):
        P = np.abs(fast_stft(sig)) ** 2
        fe = np.sum(P, axis=1)
        act = fe > 3e-3 * (np.max(fe) + 1e-12)
        if np.any(act):
            mel_lp = np.log((P[act][::2] @ MEL_FB.T) + 1e-10)
            env_36 = mel_lp @ _MEL32_TO_SEEVOC36.T
            cep = dct(env_36, type=2, norm="ortho", axis=1)[:, 1:23]
            out.append(cep)
    return np.vstack(out) if out else np.zeros((0, 22), dtype=np.float64)


_G_UBM = None
_G_BUNDLE = None
_G_OUT_DIR = None


def _init_ubm_pool(ubm):
    global _G_UBM
    _G_UBM = ubm
    get_lib()


def _tracklet_fit_worker(rec):
    split_dir, bn, sp1, sp2 = rec
    x, _ = sf.read(os.path.join(split_dir, "input", bn), dtype="float64")
    s1, _ = sf.read(os.path.join(split_dir, "s1", bn), dtype="float64")
    s2, _ = sf.read(os.path.join(split_dir, "s2", bn), dtype="float64")

    X_mix = fast_stft(x)
    Px = np.abs(X_mix) ** 2
    ifreq_mix = compute_inst_freq(X_mix)
    P1 = np.abs(fast_stft(s1)) ** 2
    P2 = np.abs(fast_stft(s2)) ** 2

    clean_info = []
    for spk_id, Ps in ((sp1, P1), (sp2, P2)):
        fe = np.sum(Ps, axis=1)
        emax = np.max(fe) + 1e-12
        act = fe > 2e-3 * emax
        mel_norm = np.zeros((0, MEL_FB.shape[0]), dtype=np.float64)
        lf0s = np.zeros(0, dtype=np.float64)
        if np.any(act):
            P_act = Ps[act]
            pm = P_act[::3] @ MEL_FB.T
            mel_norm = pm / (np.sum(pm, axis=1, keepdims=True) + 1e-12)
            L = np.log(P_act[::2] + 1e-10)
            env = np.mean(L, axis=1, keepdims=True)
            W = np.maximum(0.0, L - env) * PITCH_BAND_W[None, :]
            sal = W @ C_SINGLE.T
            v_mask = np.max(sal, axis=1) > 0.45
            if np.any(v_mask):
                lf0s = np.log(F0_GRID[np.argmax(sal[v_mask], axis=1)])
        clean_info.append((spk_id, mel_norm, lf0s))

    trks = extract_tracklets(Px, inst_freq=ifreq_mix)
    if not trks:
        return None, clean_info

    feats, energies, mel_templates, meta = extract_tracklet_features(
        Px, trks, inst_freq=ifreq_mix, phoneme_ubm=_G_UBM
    )
    sub_mels = extract_tracklet_submels(Px, trks, inst_freq=ifreq_mix)
    spk_list = []
    side_list = []
    for ti, tr in enumerate(trks):
        ts = np.asarray(tr["frames"], dtype=np.int32)
        qs = np.asarray(tr["qs"], dtype=np.int32)
        M = H_MASK[qs]
        e1 = float(np.sum(P1[ts] * M))
        e2 = float(np.sum(P2[ts] * M))
        snr = 10.0 * np.log10((e1 + 1e-12) / (e2 + 1e-12))
        if snr > 3.5:
            spk_list.append(sp1)
            side_list.append(1)
        elif snr < -3.5:
            spk_list.append(sp2)
            side_list.append(-1)
        else:
            spk_list.append("")
            side_list.append(0)

    return (
        feats,
        energies,
        mel_templates,
        sub_mels,
        meta,
        spk_list,
        np.asarray(side_list, dtype=np.int32),
    ), clean_info


def _init_bundle_pool(bundle, out_dir=None):
    global _G_BUNDLE, _G_OUT_DIR
    _G_BUNDLE = bundle
    _G_OUT_DIR = out_dir
    get_lib()


def _dom_fit_worker(rec):
    split_dir, bn, _, _ = rec
    x, _ = sf.read(os.path.join(split_dir, "input", bn), dtype="float64")
    s1, _ = sf.read(os.path.join(split_dir, "s1", bn), dtype="float64")
    s2, _ = sf.read(os.path.join(split_dir, "s2", bn), dtype="float64")

    st = extract_stage1_to_viterbi(x, _G_BUNDLE)
    if st["F_dom"] is None:
        return None

    P1 = np.abs(fast_stft(s1)) ** 2
    P2 = np.abs(fast_stft(s2)) ** 2
    e1 = np.sum(P1, axis=1)
    e2 = np.sum(P2, axis=1)
    true_p1 = e1 / (e1 + e2 + 1e-12)

    heur_pA = st["frame_pA_heur"]
    w_f = st["fe"] / (np.sum(st["fe"]) + 1e-12)
    err1 = np.sum(w_f * np.abs(heur_pA - true_p1))
    err2 = np.sum(w_f * np.abs((1.0 - heur_pA) - true_p1))
    target_pA = true_p1 if err1 <= err2 else (1.0 - true_p1)

    act = st["fe"] > 5e-4 * (np.max(st["fe"]) + 1e-12)
    if not np.any(act):
        return None
    return st["F_dom"][act][::2], target_pA[act][::2], w_f[act][::2]


def _mask_fit_worker(chunk_records):
    local_mask = BandedRidgeMaskModel(n_subbands=32, n_bins=513, n_feats=26, reg=1.2)
    for split_dir, bn, _, _ in chunk_records:
        x, _ = sf.read(os.path.join(split_dir, "input", bn), dtype="float64")
        s1, _ = sf.read(os.path.join(split_dir, "s1", bn), dtype="float64")
        s2, _ = sf.read(os.path.join(split_dir, "s2", bn), dtype="float64")
        orig_len = len(x)

        X, Px, Phi, phys_a, _, _ = analyze_mixture_cues(x, _G_BUNDLE)
        ya_0 = fast_istft(phys_a * X, orig_len)
        yb_0 = x - ya_0
        sc_12 = _si_sdr(s1, ya_0) + _si_sdr(s2, yb_0)
        sc_21 = _si_sdr(s2, ya_0) + _si_sdr(s1, yb_0)
        S_ref_a = fast_stft(s1 if sc_12 >= sc_21 else s2)

        psm_a = np.real(S_ref_a * np.conj(X)) / (Px + 1e-12)
        psm_a = np.clip(psm_a, -0.06, 1.06)
        local_mask.accumulate(Phi, Px, psm_a)
    return local_mask.G, local_mask.rhs


def _stage2_fit_worker(chunk_records):
    local_s2 = BandedRidgeMaskModel(n_subbands=32, n_bins=513, n_feats=14, reg=1.5)
    mask_model = _G_BUNDLE["mask_model"]
    for split_dir, bn, _, _ in chunk_records:
        x, _ = sf.read(os.path.join(split_dir, "input", bn), dtype="float64")
        if len(x) < 800:
            continue
        s1, _ = sf.read(os.path.join(split_dir, "s1", bn), dtype="float64")
        s2, _ = sf.read(os.path.join(split_dir, "s2", bn), dtype="float64")
        orig_len = len(x)

        X, _, Phi, _, f0_a, f0_b = analyze_mixture_cues(x, _G_BUNDLE)
        m1 = mask_model.predict_mask(Phi)
        ya_1 = fast_istft(m1 * X, orig_len)
        yb_1 = x - ya_1
        sc_12 = _si_sdr(s1, ya_1) + _si_sdr(s2, yb_1)
        sc_21 = _si_sdr(s2, ya_1) + _si_sdr(s1, yb_1)
        s_ref = s1 if sc_12 >= sc_21 else s2

        X80 = fast_stft80(x)
        Px80 = np.abs(X80) ** 2
        Ya80 = fast_stft80(ya_1)
        Yb80 = fast_stft80(yb_1)
        Sr80 = fast_stft80(s_ref)
        Phi2 = build_stage2_80ms_features(X80, Ya80, Yb80, f0_a, f0_b)
        psm80 = np.clip(np.real(Sr80 * np.conj(X80)) / (Px80 + 1e-12), -0.05, 1.05)
        local_s2.accumulate(Phi2, Px80, psm80)
    return local_s2.G, local_s2.rhs


def _infer_worker(wav_path):
    bn = os.path.basename(wav_path)
    stem = bn[:-4] if bn.lower().endswith(".wav") else bn
    out_path = os.path.join(_G_OUT_DIR, f"{stem}.f32")
    x, _ = sf.read(wav_path, dtype="float64")
    if x.ndim > 1:
        x = x[:, 0]
    y1, y2 = separate_waveform(x, _G_BUNDLE)
    np.stack([y1, y2], axis=0).astype("<f4").tofile(out_path)
    return len(x)


def fit_all_models(train_dirs, n_workers=4):
    t0 = time.time()
    get_lib()

    all_records = []
    for d in train_dirs:
        all_records.extend(_load_split_records(d))
    if not all_records:
        raise RuntimeError("No labeled training records found!")

    # 1) Fit 24-state SEEVOC PhonemeUBM
    ubm_recs = _select_speaker_stratified(all_records, 260, seed=101)
    with mp.Pool(processes=n_workers, initializer=get_lib) as pool:
        ubm_mats = pool.map(_ubm_worker, ubm_recs, chunksize=12)
    phoneme_ubm = PhonemeUBM(n_states=24, seed=42).fit(np.vstack(ubm_mats))
    del ubm_mats

    # 2) Extract C-SEEVOC mixture tracklets + clean speaker bank records on up to 1,450 stratified mixtures
    fit_recs = _select_speaker_stratified(all_records, 1450, seed=202)
    with mp.Pool(processes=n_workers, initializer=_init_ubm_pool, initargs=(phoneme_ubm,)) as pool:
        fit_results = pool.map(_tracklet_fit_worker, fit_recs, chunksize=16)

    X_trk_all = []
    y_spk_all = []
    utt_items = []
    spk_clean_db = {}

    for trk_pack, clean_info in fit_results:
        for spk_id, mel_norm, lf0s in clean_info:
            if spk_id not in spk_clean_db:
                spk_clean_db[spk_id] = {
                    "z_full_list": [],
                    "z_vt_list": [],
                    "lf0_list": [],
                    "mel_frames": [],
                }
            rec_db = spk_clean_db[spk_id]
            if len(rec_db["mel_frames"]) < 1500 and len(mel_norm) > 0:
                rec_db["mel_frames"].extend(mel_norm)
            if len(rec_db["lf0_list"]) < 800 and len(lf0s) > 0:
                rec_db["lf0_list"].extend(lf0s)

        if trk_pack is None:
            continue
        feats, energies, mel_templates, sub_mels, meta, spk_list, side_arr = trk_pack
        utt_items.append((feats, energies, mel_templates, sub_mels, meta, spk_list, side_arr))
        for ti, spk_id in enumerate(spk_list):
            if spk_id:
                X_trk_all.append(feats[ti])
                y_spk_all.append(spk_id)

    del fit_results

    X_trk_all = np.asarray(X_trk_all, dtype=np.float64)
    plda_model = FisherPLDASpeakerModel(reg=0.07).fit(X_trk_all, y_spk_all)
    del X_trk_all, y_spk_all

    # Populate speaker embeddings in spk_clean_db and fit CorpusSpeakerBank FIRST so Anchor Codebooks are available!
    utt_transformed = []
    for feats, energies, mel_templates, sub_mels, meta, spk_list, side_arr in utt_items:
        zf, zvt, _ = plda_model.transform(feats)
        for ti, spk_id in enumerate(spk_list):
            if spk_id and spk_id in spk_clean_db:
                spk_clean_db[spk_id]["z_full_list"].append(zf[ti])
                spk_clean_db[spk_id]["z_vt_list"].append(zvt[ti])
        utt_transformed.append((zf, zvt, energies, mel_templates, sub_mels, meta, side_arr))
    del utt_items

    spk_bank = CorpusSpeakerBank(k_per_spk=10, max_anchors=256, seed=42).fit(spk_clean_db)
    del spk_clean_db

    # 3) Fit PairwiseAffinityModel (with Sturim-Reynolds Anchor-Speaker Codebook features!)
    pair_X_list, pair_y_list, pair_w_list = [], [], []
    for zf, zvt, energies, mel_templates, sub_mels, meta, side_arr in utt_transformed:
        if len(zf) < 2:
            continue
        anc_prof = spk_bank.compute_anchor_profiles(sub_mels)
        pairs, pX = build_pairwise_features(
            zf, zvt, energies, mel_templates, meta, anc_profiles=anc_prof
        )
        w_n = energies ** 0.5
        w_n /= (np.mean(w_n) + 1e-12)
        for pid, (i, j) in enumerate(pairs):
            if side_arr[i] != 0 and side_arr[j] != 0:
                pair_X_list.append(pX[pid])
                pair_y_list.append(1.0 if side_arr[i] == side_arr[j] else -1.0)
                pair_w_list.append(float(np.sqrt(w_n[i] * w_n[j])))
    del utt_transformed

    pair_model = PairwiseAffinityModel(seed=42).fit(
        np.asarray(pair_X_list, dtype=np.float64),
        np.asarray(pair_y_list, dtype=np.float64),
        sample_weight=np.asarray(pair_w_list, dtype=np.float64),
    )
    del pair_X_list, pair_y_list, pair_w_list

    bundle = {
        "phoneme_ubm": phoneme_ubm,
        "plda_model": plda_model,
        "pair_model": pair_model,
        "spk_bank": spk_bank,
        "dom_model": None,
        "mask_model": None,
        "stage2_model": None,
    }

    # 4) Fit Supervised Equivariant FrameDominanceModel
    dom_recs = _select_speaker_stratified(all_records, 380, seed=252)
    with mp.Pool(processes=n_workers, initializer=_init_bundle_pool, initargs=(bundle, None)) as pool:
        dom_out = pool.map(_dom_fit_worker, dom_recs, chunksize=12)

    dom_X = [r[0] for r in dom_out if r is not None]
    dom_y = [r[1] for r in dom_out if r is not None]
    dom_w = [r[2] for r in dom_out if r is not None]
    del dom_out
    dom_model = FrameDominanceModel(n_anti=14, seed=42).fit(
        np.vstack(dom_X), np.concatenate(dom_y), sample_weight=np.concatenate(dom_w)
    )
    del dom_X, dom_y, dom_w
    bundle["dom_model"] = dom_model

    # 5) Fit Stage-1 64ms 32-Subband Piecewise-Spline Ridge PSM Mask Estimator
    mask_recs = _select_speaker_stratified(all_records, 520, seed=303)
    chunks = [mask_recs[i::n_workers] for i in range(n_workers)]
    with mp.Pool(processes=n_workers, initializer=_init_bundle_pool, initargs=(bundle, None)) as pool:
        part_stats = pool.map(_mask_fit_worker, chunks)

    mask_model = BandedRidgeMaskModel(n_subbands=32, n_bins=513, n_feats=26, reg=1.2)
    for G_p, rhs_p in part_stats:
        mask_model.G += G_p
        mask_model.rhs += rhs_p
    mask_model.finalize()
    bundle["mask_model"] = mask_model

    # 6) Fit Stage-2 80ms (12.5 Hz) STFT Consistency & Harmonic Sharpening Ridge Post-Filter
    s2_recs = _select_speaker_stratified(all_records, 400, seed=404)
    chunks2 = [s2_recs[i::n_workers] for i in range(n_workers)]
    with mp.Pool(processes=n_workers, initializer=_init_bundle_pool, initargs=(bundle, None)) as pool:
        part_s2 = pool.map(_stage2_fit_worker, chunks2)

    stage2_model = BandedRidgeMaskModel(n_subbands=32, n_bins=513, n_feats=14, reg=1.5)
    for G_p, rhs_p in part_s2:
        stage2_model.G += G_p
        stage2_model.rhs += rhs_p
    stage2_model.finalize()
    bundle["stage2_model"] = stage2_model

    print(
        f"[fit] Fitted SEEVOC-UBM + FisherPLDA + AnchorPairwise + SpeakerBank({len(spk_bank.codebooks)} spks) "
        f"+ FrameDom + Stage1(64ms) + Stage2(80ms) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=str, default="/data/test")
    parser.add_argument("--out-dir", type=str, default="/output")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test_real = os.path.realpath(args.test_dir)
    dev_real = os.path.realpath("/data/dev")

    train_dirs = ["/data/train"]
    if os.path.isdir("/data/dev") and test_real != dev_real:
        if os.path.isdir("/data/dev/s1") and os.path.isdir("/data/dev/s2"):
            train_dirs.append("/data/dev")

    print(f"[pipeline] Training splits: {train_dirs}, Test dir: {args.test_dir}", flush=True)
    bundle = fit_all_models(train_dirs, n_workers=args.workers)

    t_inf = time.time()
    in_wavs = sorted(glob.glob(os.path.join(args.test_dir, "input", "*.wav")))
    print(f"[pipeline] Separating {len(in_wavs)} mixtures independently with {args.workers} workers...", flush=True)

    with mp.Pool(
        processes=args.workers,
        initializer=_init_bundle_pool,
        initargs=(bundle, args.out_dir),
    ) as pool:
        lengths = pool.map(_infer_worker, in_wavs, chunksize=16)

    dt = time.time() - t_inf
    tot_sec = sum(lengths) / 8000.0 if lengths else 0.0
    print(
        f"[pipeline] Done! Wrote {len(lengths)} .f32 files ({tot_sec:.1f}s audio) in {dt:.1f}s "
        f"({tot_sec / max(dt, 1e-3):.1f}x real-time).",
        flush=True,
    )


if __name__ == "__main__":
    main()
