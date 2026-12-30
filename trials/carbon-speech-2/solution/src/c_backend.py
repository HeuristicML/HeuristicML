import ctypes
import os
import subprocess
import numpy as np

_LIB = None

def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    src_dir = os.path.dirname(os.path.abspath(__file__))
    work_dir = os.path.dirname(src_dir)
    so_path = os.environ.get("FAST_DSP_SO", os.path.join(work_dir, "_libfast_dsp.so"))
    c_path = os.path.join(src_dir, "fast_dsp.c")
    if not os.path.exists(so_path) or os.path.getmtime(c_path) > os.path.getmtime(so_path):
        tmp_so = f"{so_path}.{os.getpid()}"
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_path, "-o", tmp_so, "-lm"],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(so_path)

    lib.viterbi_pitch_1d.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.viterbi_pitch_1d.restype = None

    lib.factorial_envelope_posterior.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.factorial_envelope_posterior.restype = None

    lib.compute_harmonic_tf_cues_v2.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_harmonic_tf_cues_v2.restype = None

    lib.eval_trees_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_trees_c.restype = None

    _LIB = lib
    return _LIB


def viterbi_pitch_1d(obs_ll, max_jump=7, step_pen_lin=0.12, step_pen_quad=0.035,
                     uv_to_v=-0.65, v_to_uv=-0.65, uv_stay=0.0):
    lib = get_lib()
    obs = np.ascontiguousarray(obs_ll, dtype=np.float64)
    T, S = obs.shape
    Q = S - 1
    out = np.zeros(T, dtype=np.int32)
    lib.viterbi_pitch_1d(
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, Q, int(max_jump),
        float(step_pen_lin), float(step_pen_quad),
        float(uv_to_v), float(v_to_uv), float(uv_stay),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out


def factorial_envelope_posterior(obs_log_norm, frame_pA, Ea, Eb, inv_var=1.3, prior_strength=3.5):
    lib = get_lib()
    obs = np.ascontiguousarray(obs_log_norm, dtype=np.float64)
    pA = np.ascontiguousarray(frame_pA, dtype=np.float64)
    ea = np.ascontiguousarray(Ea, dtype=np.float64)
    eb = np.ascontiguousarray(Eb, dtype=np.float64)
    T, B = obs.shape
    Ka = ea.shape[0]
    Kb = eb.shape[0]
    out = np.zeros((T, B), dtype=np.float64)
    lib.factorial_envelope_posterior(
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ea.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        eb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, B, Ka, Kb,
        float(inv_var), float(prior_strength),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def compute_harmonic_tf_cues_v2(Px, f0_a, f0_b, inst_freq, env_mask_a, frame_pA, df=7.8125, sigma_hz=9.2):
    lib = get_lib()
    px = np.ascontiguousarray(Px, dtype=np.float64)
    fa = np.ascontiguousarray(f0_a, dtype=np.float64)
    fb = np.ascontiguousarray(f0_b, dtype=np.float64)
    ifreq = np.ascontiguousarray(inst_freq, dtype=np.float64)
    em = np.ascontiguousarray(env_mask_a, dtype=np.float64)
    pA = np.ascontiguousarray(frame_pA, dtype=np.float64)
    T, F = px.shape
    ha = np.zeros((T, F), dtype=np.float64)
    hb = np.zeros((T, F), dtype=np.float64)
    ifp = np.zeros((T, F), dtype=np.float64)
    pw = np.zeros((T, F), dtype=np.float64)
    phys = np.zeros((T, F), dtype=np.float64)
    lib.compute_harmonic_tf_cues_v2(
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ifreq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        em.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        T, F, float(df), float(sigma_hz),
        ha.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ifp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        phys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return ha, hb, ifp, pw, phys


def export_sklearn_forest(forest):
    trees = forest.estimators_
    n_trees = len(trees)
    max_nodes = max(est.tree_.node_count for est in trees)
    cl = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    cr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    feat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    thr = np.zeros((n_trees, max_nodes), dtype=np.float64)
    val = np.zeros((n_trees, max_nodes), dtype=np.float64)
    for ti, est in enumerate(trees):
        tr = est.tree_
        nc = tr.node_count
        cl[ti, :nc] = tr.children_left
        cr[ti, :nc] = tr.children_right
        feat[ti, :nc] = np.maximum(0, tr.feature)
        thr[ti, :nc] = tr.threshold
        val[ti, :nc] = tr.value.reshape(nc)
    return {
        "n_trees": n_trees,
        "max_nodes": max_nodes,
        "cl": np.ascontiguousarray(cl),
        "cr": np.ascontiguousarray(cr),
        "feat": np.ascontiguousarray(feat),
        "thr": np.ascontiguousarray(thr),
        "val": np.ascontiguousarray(val),
    }


def eval_exported_forest(X, packed):
    lib = get_lib()
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    N, D = Xc.shape
    out = np.zeros(N, dtype=np.float64)
    lib.eval_trees_c(
        Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N, D,
        int(packed["n_trees"]),
        int(packed["max_nodes"]),
        packed["cl"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        packed["cr"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        packed["feat"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        packed["thr"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        packed["val"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def _bind_seevoc(lib):
    if hasattr(lib, "_seevoc_bound"):
        return
    lib.seevoc_tracklet_frames_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.seevoc_tracklet_frames_c.restype = None
    lib._seevoc_bound = True


def seevoc_tracklet_frames_c(Px, inst_freq, df, ts, f0_init, oth_f0, env_freqs):
    lib = get_lib()
    _bind_seevoc(lib)
    px = np.ascontiguousarray(Px, dtype=np.float64)
    ifreq = np.ascontiguousarray(inst_freq, dtype=np.float64)
    ts_c = np.ascontiguousarray(ts, dtype=np.int32)
    f0_c = np.ascontiguousarray(f0_init, dtype=np.float64)
    of0_c = np.ascontiguousarray(oth_f0, dtype=np.float64)
    ef_c = np.ascontiguousarray(env_freqs, dtype=np.float64)
    L = len(ts_c)
    F = px.shape[1]
    n_env = len(ef_c)

    out_env = np.zeros((L, n_env), dtype=np.float64)
    out_fe = np.zeros(L, dtype=np.float64)
    out_f0 = np.zeros(L, dtype=np.float64)
    out_gh = np.zeros((L, 6), dtype=np.float64)

    lib.seevoc_tracklet_frames_c(
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ifreq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F,
        float(df),
        ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        f0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        of0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        L,
        ef_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_env,
        out_env.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_fe.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_f0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_gh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_env, out_fe, out_f0, out_gh
