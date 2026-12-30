"""A local linear probability model (and conditional mean VIL model).

There are two locality coordinates: time and an advection severity estimate.
Use kernel-weighted normal equations for ridge regression at points on a 2D
grid, with a very wide set of correlated covariates, including hinge terms
and interactions. Approximate the kernel weights by binning the samples, and
share cross products between all fits. Interpolate between fits in prediction.
"""
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, c_void_p as ptr, c_int as ci
import numpy as np
import scipy.linalg as la
from radar import thr

# Keep in sync with the term counts in fastlocal.cpp
NEAR = 'mean3 n6 n15 n35 last mean0 mean2 alt m3 m0 at_m old10 old11'
CHANGES = 'grow10 grow20 grow21 h0_3d h0_10d h1_10d h1_26d h2_26d h2_10d Gdv Gwide K12_rate2 K28_rate2 K28_rate1'
MASKED = 'v_g3amp v_g3along v_g3cross v_g6amp v_g6along v_g6cross R26_growth R7_growth v_speed h1_10abs h1_26abs h0_10abs K28_dyn Rvar0'
INTERACT = 'var1 top1 old10 grow10 grow21 h1_26d h0_10d n15 sd15 sd35 v_speed v_g3along v_g3cross Rmotion0 Uw0 T10_life K12_rate2'
SQUARES = 'n6 n15 n35 n70 old11 old12 K12_rate2 sd6 sd15 sd35 h1_26abs v_conf1 v_g3along v_g3cross var1 var2 v_speed T10_life'


def drop(k):
    # use a subset of the full features to limit complexity
    return k in ('low2', 'low6', 'low15', 'low35', 'h1_26m', 'R55_growth', 'old12', 'G4', 'Gunc')


class Local:
    def __init__(self, names, dq=6):
        self.dq = dq
        self.nq = 256//dq+1
        self.orders = {k:i for i, k in enumerate(names)}
        self.ids = np.array([i for i,k in enumerate(names) if not drop(k)])
        self.coef = None

    def coord(self, X):
        def k(key):
            return X[:,self.orders[key]].astype('f')
        return (.40*k('G1')+.35*k('G3')+.25*k('G4'))

    def design(self, X):
        g = np.array(X.T, dtype='f', order='C')
        g -= 127
        g *= 1./60
        g[0] = (g[0]+2.0)*14
        a = [g[self.ids]]
        def get(k):
            return g[self.orders[k]]
        def rows(keys):
            return [get(k) for k in keys.split()]
        h = get('boundary')
        mask = (1-h*6).clip(0., 1.)
        q = (self.coord(X)-127)/60
        hi, vi = get('var1'), get('var2')
        tr = get('Gdv')
        u = get('Uw0')
        near = np.array(rows(NEAR))-q
        dy = np.array(rows(CHANGES))
        # hinge features; saturating response to large changes
        a.append(abs(near))
        a.append(np.array([abs(h),mask,np.minimum(h, 0),abs(u),abs(q),np.maximum(0, hi),np.maximum(0, vi)]))
        a.extend([abs(dy), np.clip(dy, -.5, .5)])
        a.append(np.asarray(rows(MASKED))*mask)
        # interactions: spread, predictability, growth and asymmetry
        speed = get('v_speed')
        conf = get('v_conf1')
        dyn = get('h1_26abs')
        life = get('T10_life')
        sel = [vi+.8,conf-.4,tr,speed+.85,life,dyn+.8,mask]
        M = np.asarray(rows(INTERACT))
        for f in sel:
            a.append(M*f)
        a.append(np.asarray(rows(SQUARES))**2)
        return np.ascontiguousarray(np.concatenate(a, axis=0).T)

    def stats(self, X, y, groups, threads=4):
        q = self.coord(X)
        sid = (X[:,0].astype('i')-1)*self.nq+np.rint(q/self.dq).astype('i').clip(0, self.nq-1)
        order = np.argsort(sid, kind='stable')
        off = np.r_[0,np.cumsum(np.bincount(sid, minlength=self.nq*12))]
        n = self.design(X[:1]).shape[1]+8
        stats = np.zeros((12*self.nq, n, n), np.float32)
        interv = np.zeros_like(stats)

        def block(i):
            for j in range(off[i], off[i+1], 16000):
                ix = order[j:min(off[i+1], j+16000)]
                # rows contain features, intercept column, and outcomes
                u = np.ones((len(ix), n), 'f')
                u[:,:-8] = self.design(X[ix])
                u[:, -7:-1] = y[ix, None] >= thr
                u[:, -1] = y[ix]/255.
                stats[i] += u.T @ u
                # Neighboring pixels from one storm have correlated errors.
                # Accumulate between-window moments for a GLS-like correction.
                # Reduce the weight on group means relative to contrasts.
                ids = groups[ix]
                f = np.concatenate([[0],np.nonzero(ids[1:] != ids[:-1])[0]+1])
                l = np.add.reduceat(u, f, axis=0)
                interv[i] += (l/(l[:, -8:-7]+3)).T @ l
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(block, range(12*self.nq)))
        stats -= .27*interv
        return stats

    def fit(self, stats, bw=.94, bt=.39, qt=12, reg=.023, spars=1800, threads=4):
        d = stats.shape[1]-8
        wk = np.array([1., 2., 3., 4.5, 6., 8., 10., 12.], 'f')
        bins = np.arange(0, 255+qt, qt)
        coef = np.zeros((len(wk), len(bins), d+1, 7), 'f')
        # kernel weights for entire grid
        q0 = self.dq*np.arange(self.nq)
        k = np.empty((len(wk), len(bins), 12, self.nq), np.float32)
        for i, t in enumerate(wk):
            a = np.exp(-.5*(np.log(np.arange(1, 13)/t)/bt)**2)
            h = (6+5*np.sqrt(t)+2*(bins >= 114))*bw
            u = np.exp(-.5*((bins[:,None]-q0)/h[:,None])**2)
            k[i] = a[:, None]*u[:, None,:]
        # independent direct fits
        def block(i):
            part = (k[i].reshape(len(bins), -1) @ stats.reshape(len(stats), -1)).reshape(len(bins), d+8, d+8)
            for j, cell in enumerate(part):
                a = cell.astype(np.float64)
                n = a[d, d]
                if n < .2:
                    continue
                m = a[d,:d]
                base = a[d, d+1:]
                cov = a[:d,:d]-np.outer(m, m)/n
                t = a[:d, d+1:]-np.outer(m, base)/n
                penalty = reg*(np.diag(cov)+.035*n+spars)
                try:
                    w = la.solve(cov+np.diag(penalty), t, assume_a='pos')
                except la.LinAlgError:
                    w = la.lstsq(cov+np.diag(penalty), t)[0]
                coef[i, j,:d] = w
                coef[i, j, d] = (base-m @ w)/n
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(block, range(len(wk))))
        self.coef = coef
        self.wk = wk
        self.qt = qt
        return self

    def predict(self, X):
        # Compute out-of-fold training predictions at a mix of lead times
        C = self.coef
        wk = self.wk
        lead = X[:, 0]
        keyv = self.coord(X)/self.qt
        out = np.zeros((len(X), 7), 'f')
        for t in np.unique(lead):
            ix = np.flatnonzero(lead == t)
            q = keyv[ix]
            qi = np.floor(q).astype('i').clip(0, C.shape[1]-2)
            l = max(0, np.searchsorted(wk, t)-1)
            a = (t-wk[l])/(wk[l+1]-wk[l])
            B = (1-a)*C[l]+a*C[l+1]
            dt = self.design(X[ix])
            for j in np.unique(qi):
                r = np.nonzero(qi == j)[0]
                I = ix[r]
                d = dt[r]
                w = q[r, None]-j
                left = d @ B[j,:-1]+B[j, -1]
                right = d @ B[j+1,:-1]+B[j+1, -1]
                out[I] = (1.-w)*left+w*right
        return np.clip(out, 0., 1.)


lib = CDLL('./fastlocal.so')
lib.fastlocal.argtypes = [ptr,ci,ci,ptr,ci,ptr,ptr,ptr,ci,ci,ptr]
lib.fastlocal.restype = None


class Fast:
    # Batched, tabulated C++ version for inference
    def __init__(self, model):
        self.key = model.coord
        self.columns = np.array(model.ids, dtype='i')
        names = ' '.join([NEAR,'boundary Uw0 var1 var2',CHANGES,MASKED,
                        'var2 v_conf1 Gdv v_speed T10_life h1_26abs',INTERACT,SQUARES])
        self.lookup = np.array([model.orders[k] for k in names.split()], 'i')
        # interpolate the coefficients once per level & lead
        C = model.coef
        ts = model.wk
        self.tables = np.zeros((12, 256, C.shape[2], 8), 'f')
        for t in range(1, 13):
            l = max(0, np.searchsorted(ts, t)-1)
            a = (t-ts[l])/(ts[l+1]-ts[l])
            B = (1-a)*C[l]+a*C[l+1]
            q = np.arange(256, dtype='f')/model.qt
            low = q.astype('i').clip(0, len(B)-2)
            w = (q-low.astype('f'))[:, None, None]
            self.tables[t-1,:,:,:7] = (1-w)*B[low]+w*B[low+1]

    def predict(self, X, lead):
        n, d = X.shape
        X = np.ascontiguousarray(X, np.uint8)
        Y = np.empty((n, 7), 'f')
        K = self.tables[lead-1]
        q = self.key(X)
        lib.fastlocal(X.ctypes.data, n, d, self.columns.ctypes.data, len(self.columns), self.lookup.ctypes.data,
                      K.ctypes.data, q.ctypes.data, K.shape[1], 256, Y.ctypes.data)
        return Y
