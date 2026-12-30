"""Loading, and linking of training windows that belong to one 49-frame event (by identical frames)."""
import numpy as np, glob, os, collections

def list_pairs(root):
    fs = sorted(glob.glob(os.path.join(root, 'input', '*.npy')))
    return fs

def load_windows(root):
    """returns uint8 array (n,25,384,384) of input+target"""
    fs = list_pairs(root)
    out = np.empty((len(fs), 25, 384, 384), np.uint8)
    for i, f in enumerate(fs):
        out[i, :13] = np.load(f)
        out[i, 13:] = np.load(f.replace('/input/', '/target/'))
    return out, fs

def link_events(W):
    """W (n,25,H,W).  Finds chains a->b with W[a,12:25]==W[b,0:13]; returns list of ordered index lists."""
    n = len(W)
    key = {}
    for i in range(n):
        key.setdefault(W[i, :13].tobytes(), []).append(i)
    nxt = {}
    prev = set()
    for i in range(n):
        for j in key.get(W[i, 12:25].tobytes(), []):
            if j != i and i not in nxt and j not in prev:
                nxt[i] = j; prev.add(j)
    chains = []
    for i in range(n):
        if i in prev: continue
        c = [i]
        while c[-1] in nxt and nxt[c[-1]] not in c: c.append(nxt[c[-1]])
        chains.append(c)
    return chains

def assemble(W, chains):
    """list of arrays (T,H,W), T=25+12*(len-1)"""
    ev = []
    for c in chains:
        parts = [W[c[0]]] + [W[j][13:] for j in c[1:]]
        ev.append(np.concatenate(parts, 0))
    return ev
