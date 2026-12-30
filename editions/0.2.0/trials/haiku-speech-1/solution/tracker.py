import numpy as np, pickle
from scipy.ndimage import uniform_filter1d
from pitch import F0G, DF, K, G, viterbi2
logf = np.log(F0G)
HMAX = 1000.0
H = int(HMAX/F0G[0]) + 1
hh = np.arange(1, H+1)
POS_H = (hh[None,:]*F0G[:,None])/DF          # (G,H)
VALID_H = (hh[None,:]*F0G[:,None] <= HMAX)     # (G,H)
POS_V = ((hh[None,:]+0.5)*F0G[:,None])/DF
def interp_T(A, pos):
    # A: (T,K); pos: (...,) float -> (T, ...)
    pos = np.clip(pos, 0, K-1.001)
    i0 = np.floor(pos).astype(int); w = pos-i0
    return A[:, i0]*(1-w) + A[:, i0+1]*w
def harm_feats(Y):
    mag = np.abs(Y)+1e-4
    L = np.log(mag)
    env = uniform_filter1d(L, size=17, axis=1)
    Lw = L - env
    T = L.shape[0]
    LwH = interp_T(Lw, POS_H)              # (T,G,H)
    LwV = interp_T(Lw, POS_V)              # (T,G,H)
    LwH = LwH
    vm = VALID_H[None].astype(float)
    nv = np.maximum(VALID_H.sum(1),1)[None]
    def msk_mean(V, cols):
        m = (VALID_H & cols[None,:])[None].astype(float)
        return (V*m).sum(2)/np.maximum(m.sum(2),1)
    allc = np.ones(H,bool)
    f = []
    f.append(msk_mean(LwH, np.arange(H)<3))
    f.append(msk_mean(LwH, allc))
    f.append(msk_mean(LwV, allc))
    f.append(f[1]-f[2])
    f.append(msk_mean(LwV, np.arange(H)<3))
    f.append(msk_mean(LwH, np.arange(H)<6)-msk_mean(LwV, np.arange(H)<6))
    for j in range(6):
        f.append(LwH[:,:,j] if j<H else np.zeros((T,G)))
    for j in range(4):
        f.append(LwV[:,:,j])
    # sub/super harmonic comb evidence
    pos_half = ((hh[None,:]*F0G[:,None])/2.0)/DF
    f.append(msk_mean(interp_T(Lw, pos_half), allc))
    pos_dbl = ((2*hh[None,:]*F0G[:,None]))/DF
    v2 = (2*hh[None,:]*F0G[:,None] <= HMAX)
    m2 = v2[None].astype(float)
    V2 = interp_T(Lw, pos_dbl)
    f.append((V2*m2).sum(2)/np.maximum(m2.sum(2),1))
    f.append(np.broadcast_to(logf[None,:], (T,G)))
    f.append(np.broadcast_to(VALID_H.sum(1)[None,:].astype(float), (T,G)))
    fe = np.log(np.sum(mag[:, :33]**2, 1)+1e-6)[:,None]
    f.append(np.broadcast_to(fe, (T,G)))
    c = f[3]
    f.append(c - c.max(1, keepdims=True))
    f.append(c - np.median(c, 1, keepdims=True))
    F = np.stack([x.astype(np.float32) for x in f], axis=2)
    return F, LwH.astype(np.float32), fe[:,0]
def pair_table():
    # coverage: for candidates g,g2, which harmonics h of g coincide with a harmonic of g2 (within 1 bin)
    cov = np.zeros((G, G, H), bool)
    for g in range(G):
        for g2 in range(G):
            if g == g2: cov[g,g2,:] = True; continue
            for h in range(H):
                if not VALID_H[g,h]: continue
                fr = (h+1)*F0G[g]
                n = np.arange(1, H+1)
                near = np.abs(n*F0G[g2] - fr) < 1.5*DF
                cov[g,g2,h] = near.any() and (n*F0G[g2] <= HMAX).any()
    return cov
COV = None
def get_cov():
    global COV
    if COV is None: COV = pair_table()
    return COV
def pair_features(p, LwH, fe, pairs_i, pairs_j):
    """p: (T,G) salience probs; LwH: (T,G,H); pairs_i,pairs_j: (T,P) candidate indices. returns (T,P,nf)"""
    T, P = pairs_i.shape
    cov = get_cov()
    t_idx = np.arange(T)[:,None]
    pi = p[t_idx, pairs_i]; pj = p[t_idx, pairs_j]
    li = logf[pairs_i]; lj = logf[pairs_j]
    cij = cov[pairs_i, pairs_j]       # (T,P,H)
    cji = cov[pairs_j, pairs_i]
    vi = VALID_H[pairs_i] & ~cij; vj = VALID_H[pairs_j] & ~cji
    Li = LwH[t_idx, pairs_i]; Lj = LwH[t_idx, pairs_j]   # (T,P,H)
    ui = (Li*vi).sum(2)/np.maximum(vi.sum(2),1)
    uj = (Lj*vj).sum(2)/np.maximum(vj.sum(2),1)
    cov_i = (cij & VALID_H[pairs_i]).sum(2)/np.maximum(VALID_H[pairs_i].sum(2),1)
    cov_j = (cji & VALID_H[pairs_j]).sum(2)/np.maximum(VALID_H[pairs_j].sum(2),1)
    un = np.maximum(Li, Lj)*(VALID_H[pairs_i]|VALID_H[pairs_j])
    um = un.sum(2)/np.maximum((VALID_H[pairs_i]|VALID_H[pairs_j]).sum(2),1)
    feats = [np.maximum(pi,pj), np.minimum(pi,pj), np.log(pi+1e-3)+np.log(pj+1e-3),
             np.minimum(li,lj), np.maximum(li,lj), np.abs(li-lj),
             cov_i, cov_j, np.minimum(ui,uj), np.maximum(ui,uj), um,
             fe[:,None].repeat(P,1)]
    return np.stack([x.astype(np.float32) for x in feats], axis=2)
