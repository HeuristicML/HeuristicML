"""Estimate the motion of radar patterns at several forecast horizons.

Learn a linear model with vector predictors and vector output. Each
coefficient can scale and rotate its predictor: we estimate two real
numbers per term and use complex arithmetic to implement this. Predictors
include lagged velocities, spatial derivatives of the signals, measures of
development in a reference frame moving with the weather, and interactions.
The fit uses only sums of cross-products and direct linear solves.
"""
import numpy as np
import cv2 as cv
from matching import (rf, grid, blur, remap, match, down, combine,
                      initvel, aggregate2)

leads = (1, 2, 4, 7, 11)

# short smoothers at 6-km scale


def vecgrad(z):
    return np.stack([cv.Sobel(z, -1, 1, 0, scale=1./8), cv.Sobel(z, -1, 0, 1, scale=1./8)], -1)


def mag(u):
    return cv.magnitude(*cv.split(u))


def cap(u, s=2):
    return u*np.minimum(1., s/(mag(u)+1.e-5))[:,:, None]


def vel_features(X, ff, m=None):
    if m is None:
        m = aggregate2(ff)
    a, b, c, d, e = [m[k] for k in 'abcde']
    base, A, B, C, D, E = ff
    g = grid(64)
    f = rf(X[-1].astype('f'), cv.INTER_AREA, w=64)
    f2 = blur(f, 2.)
    p = rf(X[-3].astype('f'), cv.INTER_AREA, w=64)
    q = rf(X[-7].astype('f'), cv.INTER_AREA, w=64)
    z = .46*b+.54*c
    # velocity signals
    y1 = rf(combine(base, A[:1], [1], sz=4.5, shrink=.1), w=64)
    V = dict(a=a-z, b=b-z, d=d-z, e=e-z, base=base-z, z=z, y1=y1-z)
    V['bg'] = blur(z, 6)-z
    V['lg'] = blur(z, 17)-z
    V['fine'] = z-blur(z, 1.6)
    V['afine'] = a-blur(a, 1.6)
    V['efine'] = e-blur(e, 1.6)
    V['xtra'] = combine(base, C[-2:], sz=5, shrink=.12)-z
    s = mag(z)
    V['dir'] = z/(s+1)[:,:, None]
    for k, r in enumerate((.6, 1.8)):
        V[f'next{k}'] = remap(z, g+r*z)-z
        V[f'prev{k}'] = z-remap(z, g-r*z)
    wx = blur(z, 3.5)
    V['wn'] = remap(wx, g+1.3*z)-wx
    V['wp'] = wx-remap(wx, g-1.3*z)
    vx, vy = cv.split(blur(z, 1.6))
    jx = vecgrad(vx)
    jy = vecgrad(vy)
    V['shear'] = jx*z[:,:, 0:1]+jy*z[:,:, 1:2]
    V['comp'] = z*(jx[:,:, 0]+jy[:,:, 1])[:,:, None]
    # recent changes
    p = remap(p, g-z/3)
    q = remap(q, g-z)
    for k, r in enumerate((.6, 1.8, 4.)):
        V[f'I{k}'] = vecgrad(blur(f, r))*.04
        V[f'P{k}'] = vecgrad(blur(f-p, r))*.1
        V[f'Q{k}'] = vecgrad(blur(f-q, r))*.07
    # location, shear strength, or boundary effects
    V['pos'] = (g-31.5)/30.
    V['align'] = np.stack([z[:,:, 0], -z[:,:, 1]], axis=2)
    V['one'] = np.zeros_like(z)+np.array([1., 0.], 'f')
    # interactions
    keys = list(V)[:11]
    factors = {'vil':((f2-100)*.012).clip(-1, 1), 'speed':s*.25-1., 'activity':mag(d-a).clip(0, 2)-.7,
            'conf':(B[:,:, :,2].mean(0).clip(0, 1)-.7)*3., 'change':(f2-blur(q, 2))*.025}
    for name, l in factors.items():
        for k in keys:
            V[k+':'+name] = V[k]*l[:,:, None]
    return np.stack(list(V.values()), 3), list(V), z


def vel_more(x, ff, e):
    X, names, z = vel_features(x, ff)
    fast, norm, fine, core, alpha, beta = e
    fields = {}
    def add(k, v):
        fields[k] = rf(v, w=64)-z
    for i, cc in enumerate([norm, fast]):
        for l, h in enumerate((1, 3, 8)):
            u = combine(z, cc[:h], sz=9, shrink=.13*h)
            add(f'm{i}{l}', u)
            if i == 0:
                add(f'mc{i}{l}', blur(u, 3.))
        if i == 0:
            for j in [1,2,3,5,7]:
                add(f'p{j}', combine(z, cc[j:j+1], sz=17, shrink=.09))
    for k, cc in enumerate((fine, core, alpha, beta)):
        u = combine(z, cc, sz=(5 if k < 2 else 14), shrink=.12)
        add(f'b{k}', u)
        add(f'bs{k}', blur(u, (2 if k < 2 else 3.)))
        add(f'b1{k}', combine(z, cc[:2], sz=(4.5 if k < 2 else 12), shrink=.12))
    # relative orientation structure
    f = rf(x[-1].astype('f'), cv.INTER_AREA, w=64)
    m = aggregate2(ff)
    for j, r in enumerate((1., 3., 6.)):
        w = blur(f, r)
        h = vecgrad(w)
        u = h/(mag(h)+(.8/r))[:,:, None]
        # tangential component if velocity tends perpendicular
        v = blur(z, 6)-z
        v0 = m['a']-m['e']
        fields[f'img{j}'] = u
        fields[f'anis{j}'] = u*((v*u).sum(2)[:,:,None])
        fields[f'anisa{j}'] = u*((v0*u).sum(2)[:,:,None])
        fields[f'anisv{j}'] = u*((z*u).sum(2)[:,:, None])
    coeff = norm[:,:,:, 2].mean(0)
    for k, u in (('v', (f-100)*.013), ('c', (coeff-.83)*4.), ('az', mag(m['a']-m['e'])-.7)):
        for i in list(fields)[:26]:
            fields[k+i] = fields[i]*u.clip(-1., 1.)[:,:,None]
    keys = names+list(fields)
    r = np.concatenate([X,np.stack(list(fields.values()), 3)], axis=3)
    return r, keys, z

# spatial terms for velocity estimation


def steer(x, ff, z):
    base = ff[0]
    m = aggregate2(ff)
    a, b, c, d, e0 = [m[k] for k in 'abcde']
    g = grid(64)
    v = {}
    F = [rf(f.astype('f'), cv.INTER_AREA, w=64) for f in x[::-1]]
    p = np.stack([remap(F[j], g-initvel(m, j)*(j/6)) for j in range(13)])
    f = p[0]
    old = p[2:5].mean(0)
    deep = p[6:].mean(0)
    # temporal development vectors of individual echoes and around storm cores
    def unit(h, l):
        return h/(mag(h)+l)[:,:, None]
    def mult(q, u):
        return q*u[:,:, None]
    def dot(a, b):
        return np.sum(a*b, axis=2)
    for j, r in enumerate([.55, 1.65, 4.]):
        k = 'g'+str(j)
        f1 = blur(f, r)
        f3 = blur(deep, r)
        gm = vecgrad(f1)
        u = unit(gm, 7./r)
        af = blur(a-z, r)
        ve = blur(a-e0, r)
        v[k+'cont'] = mult(u, dot(ve, u))
        v[k+'rel'] = mult(u, dot(af, u))
        v[k+'turn'] = mult(ve, dot(unit(z, 1.), u))
        h = unit(vecgrad(f3), 7./r)
        v[k+'far'] = h
        v[k+'fac'] = mult(h, dot(h, u))
        v[k+'org'] = mult(unit(ve, .85), dot(u, unit(ve, .85)))
        for i, x1 in enumerate((p[1], old, deep)):
            tag = k+str(i)
            diff = blur(f-x1, r)
            q = diff*(.06 if i == 0 else .035)
            v[tag+'rise'] = mult(u, q.clip(-2, 2))
            v[tag+'change'] = unit(vecgrad(diff), 6./r)
        v[k+'rate'] = mult(u, blur(f-2*old+deep, r)*.022)
        dv = vecgrad(f1-blur(f, 2*r))
        v[k+'center'] = unit(dv, 3./r)
        v[k+'core'] = mult(u, (f1-120.)/75.)
        v[k+'diff'] = mult(af, mag(gm)/25.)
    # advected velocity gradients, and relative and average shear-related signals
    u = unit(z, 1.)
    for j, q in enumerate([a, z, base, e0]):
        k = 'f'+str(j)
        curv = q-blur(q, 2.6)
        v[k+'hf'] = q-blur(q, .94)
        v[k+'lap'] = curv
        v[k+'mod'] = mult(curv, mag(curv)-.45)
        v[k+'up'] = mult(q-z, dot(q-z, u))
        v[k+'adv'] = remap(q, g-.6*base)-q
        v[k+'turn'] = mult(curv, (f-110)*.011)
    # location and texture
    for j, dd in enumerate([blur(z, 7)-z, a-e0, base-z]):
        v[f'proj{j}'] = mult(u, dot(dd, u))
        v[f'vari{j}'] = mult(dd, (mag(dd)-.8).clip(-1., 1.))
    return v


def extended(x, ff, e):
    X, names, z = vel_more(x, ff, e)
    v = steer(x, ff, z)
    return np.concatenate([X,np.stack(list(v.values()), 3)], axis=3), names+list(v), z


def fitvel(x, y, ff, e, power=1.4, rad=4, smag=.21, cc=12., penalty=.01):
    # Called only on labeled data. Response for each training grid
    # site & lead: observed displacement velocity from matching now to
    # the future frame, relative to the baseline velocity z. Weight
    # observations both by the current echo and by match quality.
    X, names, z = extended(x, ff, e)
    m = aggregate2(ff)
    f = rf(x[-1].astype('f'), cv.INTER_AREA, w=64)
    weight = .01+np.clip((blur(f, 1.)/110)**1.5, 0, 1.5)+np.clip(f/160., 0, 1.4)**4
    tgt = []
    ws = []
    for j, t in enumerate(leads):
        v = initvel(m, t)
        r = 1 if t <= 5 else 2
        w = 192//r
        step = 3 if r == 1 else 2
        xi = down(np.stack([y[t-1],x[-1]]), power, -smag*t/r, w=w)
        vi = rf(v, w=w//step)
        a = match(xi[0], xi[1], -vi*t, step=step, rad=rad, r=int(min(9, 3+1.23*t)), pen=penalty*r*r/(1+.5*t)**2, cc=cc)
        a = rf(a, w=64)
        u = a[:,:,:2]/(-t)
        q = a[:,:, 2].clip(.01, 1.)
        tgt.append(u-z)
        ws.append(weight*q**1.7)
    # Form normal-equation statistics; append the dependent variables
    # to X, keeping only one of them at a time in the moment matrix.
    n = len(leads)
    T = np.concatenate([X, np.stack(tgt, 3)], 3)
    c = T[:,:,0]+1j*T[:,:,1]
    c = c.reshape(-1, c.shape[2])
    cs = []
    for j, g in enumerate(ws):
        a = np.concatenate([c[:,:-n],c[:,j-n:j-n+1] if j < n-1 else c[:,-1:]], 1)
        cs.append((a.conj().T @ (a*g.reshape(-1, 1))).astype(np.complex128))
    return np.stack(cs), names


def solve(stats, ridge=.113):
    n = stats.shape[-1]-1
    beta = []
    for a in stats:
        b = a[:n,:n]
        y = a[:n, -1]
        pen = np.eye(n)*(ridge*a[0, 0].real)
        for_rot = pen+np.diag(np.real(np.diag(b))*.02)
        A = np.block([[b.real+pen,-b.imag],[b.imag,b.real+for_rot]])
        ans = np.linalg.solve(A, np.r_[y.real, y.imag])
        re, im = np.split(ans, 2)
        beta.append(np.array(re+1j*im, np.complex64))
    return np.stack(beta, 1)


def pred_vel(X, z, coef):
    h, w, _, d = X.shape
    r = X[:,:,0,:coef.shape[0]]+1j*X[:,:,1,:coef.shape[0]]
    p = r.reshape(h*w, -1) @ coef
    p = np.stack([p.real, p.imag], 1).reshape(h, w, 2, -1)
    return np.ascontiguousarray(p.transpose(3, 0, 1, 2)+z)


def interp_vel(Y, t):
    i = np.searchsorted(leads, t)
    if i == 0:
        return Y[0]
    if i == len(leads):
        return Y[-1]
    a = (t-leads[i-1])/(leads[i]-leads[i-1])
    return (1.-a)*Y[i-1]+a*Y[i]
