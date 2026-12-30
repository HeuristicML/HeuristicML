import ctypes, glob, hashlib, os, collections
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
THR = np.array([16, 74, 133, 160, 181, 219])
N = 384 * 384
P8 = ctypes.POINTER(ctypes.c_uint8); PF = ctypes.POINTER(ctypes.c_float); PI = ctypes.POINTER(ctypes.c_int32)
PD = ctypes.POINTER(ctypes.c_double)

def ptr(a, t):
    return a.ctypes.data_as(t)

def load_lib(path):
    L = ctypes.CDLL(path)
    L.sample_window.restype = ctypes.c_int64
    L.sample_window.argtypes = [P8, P8, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, ctypes.c_int64, P8, PF, ctypes.c_void_p, P8, PF, PI, P8, P8, ctypes.c_int, PF]
    L.motion_set.argtypes = [P8, PF, PF]
    L.lin_new.restype = ctypes.c_void_p; L.lin_new.argtypes = [PF, ctypes.c_int]; L.lin_free.argtypes = [ctypes.c_void_p]
    L.forest_train.restype = ctypes.c_void_p
    L.forest_train.argtypes = [P8, ctypes.c_int64, ctypes.c_int, P8, PF, PI, ctypes.c_int, ctypes.c_int, PF, ctypes.c_uint64, ctypes.c_int]
    L.forest_free.argtypes = [ctypes.c_void_p]
    L.forest_imp.argtypes = [ctypes.c_void_p, PD]
    L.forest_nodes.argtypes = [ctypes.c_void_p]; L.forest_nodes.restype = ctypes.c_double
    L.forest_predict.argtypes = [ctypes.c_void_p, P8, ctypes.c_int64, PF, ctypes.c_int]
    L.trajectories.argtypes = [PF, PF]
    L.advect.argtypes = [P8, PF, ctypes.c_int, PF]
    L.fname.restype = ctypes.c_char_p
    return L

def load_sequences(root):
    """Load windows and merge windows of the same event by matching identical frames."""
    fs = sorted(glob.glob(root + '/input/*.npy'))
    def ld(f):
        return np.concatenate([np.load(f), np.load(f.replace('/input/', '/target/'))])
    with ThreadPoolExecutor(4) as ex:
        W = list(ex.map(ld, fs))
    loc = collections.defaultdict(list)
    for i, c in enumerate(W):
        for j in range(25):
            if (c[j] > 0).sum() > 200:
                loc[hashlib.md5(c[j].tobytes()).digest()].append((i, j))
    pair = collections.Counter()
    for l in loc.values():
        for a in range(len(l)):
            for b in range(a + 1, len(l)):
                if l[a][0] != l[b][0]:
                    pair[(l[a][0], l[b][0], l[a][1] - l[b][1])] += 1
    adj = collections.defaultdict(list)
    for (a, b, o), v in pair.items():
        if v >= 8:
            adj[a].append((b, o)); adj[b].append((a, -o))
    seen = {}; seqs = []
    for i in range(len(W)):
        if i in seen: continue
        seen[i] = 0; comp = [i]; st = [i]
        while st:
            a = st.pop()
            for b, o in adj[a]:
                if b not in seen:
                    seen[b] = seen[a] + o; comp.append(b); st.append(b)
        m = min(seen[c] for c in comp); T = max(seen[c] for c in comp) - m + 25
        s = np.zeros((T, 384, 384), np.uint8); have = np.zeros(T, bool)
        for c in comp:
            o = seen[c] - m; s[o:o + 25] = W[c]; have[o:o + 25] = True
        if have.all(): seqs.append(s)
        else: seqs.extend(W[c] for c in comp)
    return seqs
