"""Construct the tabular statistical forecasting problem.

Event operates on ONE 13-frame input. For fixed-coordinate descriptors
along the motion, precompute maps on the latest observation grid; for each
lead sample these at the estimated origin positions of forecast pixels.
Also calculate lead specific descriptors (in particular, neighborhoods
that expand with lead to reflect the increasing uncertainty).

Raw predictors are scaled to use the range 0..255. Both learning methods
use the same quantized features. During training we only materialize a
subsample of these rows, stratified by *input* intensity estimates. The
output index set to process is also sparse during inference, to avoid
expensive evaluations far away from weather.
"""
import numpy as np
import cv2 as cv
from matching import (rf, grid, blur, remap, combine, initvel, departure,
                      aggregate2, splat)
from propagation import cap, mag, vecgrad, extended, pred_vel, interp_vel

thr = np.array([16, 74, 133, 160, 181, 219], np.uint8)
W = 384


def box(a, d):
    return cv.boxFilter(a, -1, (2*d+1, 2*d+1))


def mx(a, d):
    return cv.dilate(a, np.ones((2*d+1, 2*d+1), np.uint8))


def gb(a, s):
    # for large radii use a three-box Gaussian approximation
    if s <= 3:
        return blur(a, s)
    v = round(s)
    a = box(a, max(1, v-1))
    a = box(a, v)
    return box(a, int(s))


def sigma(a, b):
    return cv.sqrt(np.maximum(b-a*a, 0))


def nearby(pts):
    x, y = cv.split(pts)
    return np.minimum(np.minimum(x, y), 383-np.maximum(x, y))


def fast_remap(img, kpts):
    if kpts.shape[1] != 1:
        return remap(img, kpts)
    n = len(kpts)
    if n == 0:
        return np.empty((0, 1), np.float32)
    p = np.empty(((n+255)//256*256, 1, 2), 'f')
    p[:n] = kpts
    p[n:] = 0
    u = remap(img, p.reshape(-1, 256, 2))
    return u.reshape((-1, 1)+u.shape[2:])[:n]


class Case:
    def __init__(self, x, ff):
        self.x = x
        self.ff = ff
        self.m = m = aggregate2(ff)
        self.grid = grid()
        self.f = f = x[-1].astype('f')
        # align history to present with different time baselines
        def recent(t):
            v = initvel(m, t)
            return remap(x[-1-t].astype('f'), self.grid-t*rf(v))
        self.past = {t:recent(t) for t in (1, 2, 3, 4, 6, 8, 11)}
        self.p0 = self.past[1]
        self.p1 = .4*self.past[2]+.35*self.past[3]+.25*self.past[4]
        self.p2 = .45*self.past[6]+.35*self.past[8]+.2*self.past[11]
        self.constant = self.const()

    def const(self):
        f = self.f
        b = {}
        v, A, B, C, D, E = self.ff
        a, m, c, d, e = [self.m[k] for k in 'abcde']
        z = initvel(self.m, 3)
        # local radar structure
        for r in (2, 6, 15, 35, 70):
            k = str(r)
            u = gb(f, r)
            if r != 2:
                b['n'+k] = u
            b['sd'+k] = sigma(u, gb(f*f, r))*3
            if r < 36:
                if r != 2:
                    b['peak'+k] = mx(f, round(1.5*r))
                b['low'+k] = -mx(-f, round(1.35*r))
        # historical structure and advection errors
        for h, r in enumerate([self.p0,self.p1,self.p2]):
            pr = 'h'+str(h)+'_'
            for l in (3, 10, 26):
                k = pr+str(l)
                mf = gb(f, l)
                mr = gb(r, l)
                if h == 1 and l == 26:
                    b[k+'m'] = mr
                b[k+'d'] = 127+(mf-mr)*(3 if h == 0 else 1.6)
                b[k+'abs'] = gb(abs(f-r), l)*(5 if h == 0 else 3)
                if l == 10:
                    p = mx(r, l*2)
                    b[k+'peak'] = p
                    if h == 0:
                        b[k+'pd'] = 127+(mx(f, l*2)-p)*2
        # flow scores / local coherence
        def add(k, r):
            b['v_'+k] = rf(r)
        add('speed', mag(z)*20)
        for i, s in enumerate((A, B, C, D, E)):
            if i != 3:
                add('conf'+str(i), s[:,:,:,2].mean(0)*255)
        add('dd', mag(d-a)*95)
        add('de', mag(e-a)*70)
        add('ds', mag(z-blur(z, 3.5))*90)
        dv1 = vecgrad(z[:,:,0])
        dv2 = vecgrad(z[:,:,1])
        div = dv1[:,:,0]+dv2[:,:,1]
        add('div', 127+div*140)
        add('strain', 140*(mag(dv1)+mag(dv2)))
        # orient gradients in the local wind direction and the directions of flow differences
        u = z/(1+mag(z))[:,:, None]
        p, q = cv.split(u)
        for l in (3, 6):
            fa = rf(f, cv.INTER_AREA, w=64)
            g = vecgrad(blur(fa, l))*l
            ga, gb_ = cv.split(g)
            k = 'g'+str(l)
            add(k+'amp', mag(g)*5)
            add(k+'along', 127+4*(ga*p+gb_*q))
            add(k+'cross', 127+4*(ga*q-gb_*p))
            add(k+'shear', 127+3*((d-a)*g).sum(2))
            add(k+'bulk', 127+2*((blur(v, 9)-d)*g).sum(2))
        return b

    def rate(self):
        # sampling for learning; in particular sample at higher density around storm cores
        med = self.med
        r = .58*med+.42*self.center
        return (.0013 + .009*((med-2)*.1).clip(0, 1)+.018*((med-35)/75).clip(0, 1)
            +.08*((r-104)/52).clip(0, 1)**2+.125*((r-150)/45).clip(0, 1)**2
            +.39*((r-180)/50).clip(0, 1)**2)

    def sample(self, ids=None):
        f = self.f
        t = self.t
        s = self.s
        def cut(u):
            if ids is None:
                return u
            return u.reshape((-1, 1)+u.shape[2:])[ids]
        rem = fast_remap
        wp = cut(self.src)
        vals = cut(self.center)
        vs = {'t':np.full_like(vals, t), 'boundary':127+1.5*nearby(wp), 'last':vals}
        for name, z in self.constant.items():
            vs[name] = rem(z, wp)
        # static forecast, and alternate advections
        vs['at'] = cut(f)
        vs['at_m'] = cut(gb(f, s*2))
        allsrc = []
        for j, z in enumerate((self.ff[0], self.m['c'], self.m['e'], self.m['a'], initvel(self.m, t))):
            ui = cut(departure(z, t))
            arm = rem(self.sm, ui)
            if j != 2:
                vs['m'+str(j)] = arm
            if j == 4:
                vs['s'+str(j)] = rem(f, ui)
            if j in (0, 4):
                vs['delta'+str(j)] = mag(ui-wp)*(105./t)
            allsrc.append(arm)
        vs['alt'] = .2*sum(allsrc)
        # neighborhood statistics at lead-dependent scales
        for i, l in enumerate((.55, 1., 1.75, 3.3)):
            rad = l*s
            m = gb(f, rad) if l != 1 else self.sm
            fm = rem(m, wp)
            vs['mean%d'%i] = fm
            if i in (1, 2):
                vs['var%d'%i] = rem(sigma(m, gb(f*f, rad))*3, wp)
                vs['top%d'%i] = rem(mx(f, int(1.6*rad)), wp)
                for j, z in enumerate([self.p0,self.p1,self.p2]):
                    k = '%d%d'%(i, j)
                    h = rem(gb(z, rad), wp)
                    if k != '22':
                        vs['old'+k] = h
                    vs['grow'+k] = 127+2.5*(fm-h)
        # advected hard & soft exceedance fractions
        for v, r in zip(thr, [16, 29, 26, 25, 30, 40]):
            u = (f >= v).astype('f')
            centered = (f-v+0.5)/r
            soft = .5+.5*centered.clip(-1, 1)
            vs['z%d'%v] = rem(255*gb(u, s), wp)
            vs['l%d'%v] = rem(255*gb(u, s*2), wp)
            vs['x%d'%v] = rem(255*gb(soft, s), wp)
            vs['y%d'%v] = rem(255*gb(soft, s*2.4), wp)
        return vs


class Advection(Case):
    # Add predictors related to tracking on a range of time scales,
    # persistence, and extrapolations of growth and decay.
    def flow(self, t):
        # Boost fine-scale variations around strong returns. Limit
        # deviations from the measured winds (a guard in low signal).
        v = interp_vel(self.predict, t)
        v = v+min(1., .48+.21*t)*self.amplitude*(v-blur(v, 1.65))
        z = initvel(self.m, t)
        return z+cap(v-z, 2.7)

    def warp(self, t):
        self.t = t
        self.s = s = .85*t**.93
        self.v = self.flow(t)
        self.src = departure(self.v, t)
        self.center = remap(self.f, self.src)
        self.sm = gb(self.f, s)
        self.med = remap(self.sm, self.src)

    def const(self):
        b = super().const()
        f = self.f
        # trajectories of cell properties
        P = self.past
        F = [f, *P.values()]
        PA = np.array(F)
        g = (PA/200.)**5
        for s in (12, 28):
            # area under high returns at the given radius. Include trends of the core itself and of the broader echo
            tag = 'K%d_'%s
            m0 = gb(g[0], s)
            m1 = gb(.67*g[1]+.33*g[2], s)
            m2 = gb(g[3:6].mean(0), s)
            m3 = gb(g[6:].mean(0), s)
            ma = m0+.025
            b[tag+'now'] = 150*cv.sqrt(np.maximum(m0, 0))
            b[tag+'rate1'] = 127+165*(m0-m1)/(ma+m1+.02)
            b[tag+'rate2'] = 127+148*(m0-m2)/(ma+m2+.025)
            b[tag+'rate3'] = 127+126*(m0-m3)/(ma+m3+.025)
            b[tag+'max'] = 125*cv.sqrt(np.maximum(0., np.maximum(m1, np.maximum(m2, m3))))
            b[tag+'min'] = 155*cv.sqrt(np.maximum(0., np.minimum(m1, np.minimum(m2, m3))))
            # resolved pattern development
            mu = np.array([gb(v, s) for v in F])
            mv0 = mu[0]
            md = mu[1:].mean(0)
            b[tag+'diff'] = 127+(mv0-md)*2.2
            b[tag+'dyn'] = mu[1:].std(0)*5
            b[tag+'maxchg'] = 127+2.8*(mv0-mu[1:].max(0))
            b[tag+'minchg'] = 127+2.8*(mv0-mu[1:].min(0))
            b[tag+'acc'] = 127+3*((mv0+mu[1])*.5-1.6*mu[2:5].mean(0)+.6*mu[5:].mean(0))
        # regional persistence at different spatial scales in the comoving frame
        # local squared differences of temporal high frequencies
        for s in (3, 10, 25):
            tag = 'T%d_'%s
            bands = np.array([v-gb(v, s) for v in F])
            rad = max(8, int(1.5*s))
            m0 = gb(np.mean(bands[:2]**2, 0), rad)
            m1 = gb(np.mean(bands[2:]**2, 0), rad)
            d0 = gb((bands[0]-bands[1])**2, rad)
            d1 = gb(np.mean((bands[1:-1]-bands[2:])**2, 0), rad)
            d2 = gb(np.mean((bands[:-3]-bands[3:])**2, 0), rad)
            b[tag+'signal'] = 5*cv.sqrt(np.maximum(0, m0))
            b[tag+'regularity'] = 255*m0/(m0+d0+3)
            b[tag+'regularhist'] = 255*m1/(m1+d1+3)
            b[tag+'trend'] = 255*m0/(m0+m1+3)
            b[tag+'life'] = 255*(m0+m1)/(m0+m1+d2+5)
            b[tag+'noise'] = 4*cv.sqrt(np.maximum(0, d1))
        # distinguish stationary from moving, and high-density systems
        avg = .5*self.x[-3].astype('f')+.3*self.x[-5]+.2*self.x[-8]
        for s in (7, 26, 55):
            tag = 'R%d_'%s
            e = gb(abs(f-avg), s)
            e1 = gb(abs(f-self.p1), s)
            if s == 26:
                b[tag+'static'] = gb(avg, s)
            if s != 55:
                b[tag+'track'] = 255*(e+4)/(e+e1+8)
            b[tag+'growth'] = 127+2*gb(f-avg, s)
            if s != 55:
                b[tag+'active'] = 255*cv.sqrt(np.maximum(0., gb(((f-154)/60).clip(0, 1), s)))
        # neighborhood and temporal maximum
        H = PA[1:]
        phi = H.max(0)
        plo = H.min(0)
        b['Rpk12_lo'] = mx(plo, 12)
        b['Rpk12_change'] = 127+2*(mx(f, 12)-mx(phi, 12))
        # persistent organized motion indicators
        fast, norm, fine, core, alpha, beta = self.extra
        for i, one in enumerate([fast,norm,core,alpha,beta]):
            if i != 1:
                b['Rmotion'+str(i)] = rf(one[:,:,:,2].mean(0))*255
        vs = np.stack([combine(self.ff[0], a[None], sz=12, shrink=.06) for a in norm])
        b['Rvar0'] = rf(mag(vs.std(0)))*120
        return b

    def sample(self, ids=None):
        vs = super().sample(ids)
        t = self.t
        s = self.s
        f = self.f
        def cut(u):
            if ids is None:
                return u
            return u.reshape((-1, 1)+u.shape[2:])[ids]
        rem = fast_remap
        wp = cut(self.src)
        # context-aware advective forecasts
        v = interp_vel(self.predict, t)
        smpt = cut(departure(v, t))
        vs['Usm'] = rem(self.sm, smpt)
        vel = initvel(self.m, t)
        y = .4*v+.6*vel
        vs['Umix'] = rem(self.sm, cut(departure(y, t)))
        vs['Uwide'] = rem(gb(f, s*1.5), smpt)
        # forward splat, plus scatter and convergence
        packet = np.stack((f, f*f, np.ones_like(f)), axis=-1)
        raw = splat(packet, self.v, t)
        for j, r in enumerate((s, 1.8*s)):
            im, im2, wt = cv.split(gb(raw, r))
            a = cut(im)
            b = cut(im2)
            c = cut(wt)
            z = vs['mean%d'%(1+j)]
            if j == 0:
                vs['Uw0'] = 127*c
            vs[f'Uv{j}'] = (a+.25*z)/(c+.25)
            vs[f'Uq{j}'] = cv.sqrt(np.maximum(0, (b+.25*z*z)/(c+.25)))
        # high-intensity moments at neighborhood scales
        energy = f**4
        other = self.p0**4
        for i in (1, 2):
            r = s if i == 1 else 1.8*s
            f0 = gb(energy, r)
            f1 = gb(other, r)
            a = rem(f0, wp)
            b = rem(f1, wp)
            vs[f'En{i}'] = cv.sqrt(cv.sqrt(np.maximum(0, a)))
            vs[f'Ed{i}'] = 127+150*(a-b)/(a+b+1700000)
        # nonlinear growth hypotheses: extrapolate smooth intensity changes
        dt = (vs['grow10']-127)*.4
        dt2 = (vs['grow21']-127)*.4
        wide = (vs['h1_26d']-127)/1.6
        dt1 = (vs['h0_10d']-127)/3
        r1 = min(1., t*.28)
        trend = (.16*dt+(.38-.15*r1)*dt1+.12*dt2+.33*wide*r1)
        vs['Gdv'] = 127+trend*6
        vs['Gwide'] = 127+(dt1*.5+wide*.5)*4
        q = .50*vs['mean1']+.22*vs['mean2']+.14*vs['Uv0']+.14*vs['alt']
        vs['G1'] = q+trend
        vs['G2'] = q+.3*(dt+dt2)
        vs['G3'] = .40*vs['Uq0']+.53*vs['En1']+.07*vs['En2']+trend*.75
        vs['G4'] = .28*vs['mean1']+.45*vs['mean2']+.27*vs['Umix']+trend*.6
        # empirical uncertainty axes
        vs['Gunc'] = t*((255-vs['T10_life'])*.06+vs['v_speed']*.042+vs['Rvar0']*.06+5)
        return vs


def small(a):
    return rf(a, cv.INTER_AREA, w=128)


def micro(x, m):
    # motion-adjusted lagged textures at 3 km resolution
    f = x[-1].astype('f')
    g = grid(128)
    past = [small(f)]
    for t in range(1, 13):
        pt = g-rf(initvel(m, t), w=128)*(t/3.)
        past.append(remap(small(x[12-t].astype('f')), pt))
    F = np.stack(past)
    dx = np.diff(F, axis=0)
    d = {}
    H = small(abs(f-blur(f, 1.1)))
    V = small(abs(f-gb(f, 4.)))
    for r in (3, 11):
        k = 'H%d_'%r
        err = gb((dx[1:]**2).mean(0), r)
        now = gb(dx[0]**2, r)
        d[k+'err'] = cv.sqrt(np.maximum(0, err))*5
        d[k+'rate'] = 255*(now+6)/(now+err+12)
        d[k+'tmp'] = 5*gb(F.std(0), r)
        d[k+'ac1'] = 127+120*gb((dx[1:]*dx[:-1]).mean(0), r)/(err+9)
        # fine scale texture
        H0 = gb(H, r)
        V0 = gb(V, r)
        d[k+'detail'] = H0*22
        d[k+'detail_ratio'] = H0*410/(V0+1.4)
        d[k+'relative'] = 255*H0/(H0+gb(abs(F[0]-F[1]), r)+1.)
        grad = vecgrad(F[0])
        a, b = cv.split(grad)
        p = gb(a*a-b*b, r)
        q = 2*gb(a*b, r)
        s = gb(a*a+b*b, r)+1
        d[k+'anisotropy'] = 255*cv.magnitude(p, q)/s
    for k in (155, 205):
        tag = 'L%d_'%k
        C = ((F-(k-24))/48).clip(0, 1)
        s0 = gb(C[0], 7)
        s1 = gb(C[1:4].mean(0), 7)
        s2 = gb(C[4:].mean(0), 7)
        d[tag+'prior'] = cv.sqrt(s2.clip(0, 1))*255
        d[tag+'cur'] = cv.sqrt(s0.clip(0, 1))*255
        d[tag+'grow'] = 127+120*(s0-s1)/(.01+s0+s1)
        d[tag+'rate'] = 127+120*(s0-s2)/(.01+s0+s2)
        rr = gb((C[1:]*C[:-1]).mean(0), 9)
        d[tag+'persist'] = 255*rr/(gb((C**2).mean(0), 9)+.002)
        m0 = C[:-3]
        m1 = C[3:]
        d[tag+'long'] = 255*gb((m0*m1).mean(0), 9)/(gb(.5*(m0**2+m1**2).mean(0), 9)+.002)
    return d


class Event(Advection):
    def __init__(self, x, ff, coef):
        self.extra = ff[6:]
        self.amplitude = (.02+rf(x[-1].astype('f'), cv.INTER_AREA, w=64)/120.).clip(.08, 1.8)[:,:,None]
        s, _, z = extended(x, ff[:6], self.extra)
        self.predict = pred_vel(s, z, coef)
        super().__init__(x, ff[:6])
        self.micro = micro(x, self.m)

    def sample(self, ids):
        vs = super().sample(ids)
        t = self.t
        rem = fast_remap
        wp = self.src.reshape(-1, 1, 2)[ids]
        pt = (wp-1)*(1./3)
        vs.update({k:rem(v, pt) for k, v in self.micro.items()})
        # alongside and across the local propagation direction
        wx = (self.grid.reshape(-1, 1, 2)[ids]-wp)/t
        def add(k, v, w):
            dn = rem(self.sm, wp+v)
            dp = rem(self.sm, wp-v)
            vs['D'+k+'x'] = 127+w*(dn-dp)
            vs['D'+k+'m'] = (dp+dn)*.5
        qr = rem(blur(self.m['a'], 2), (wp-2.5)/6.)
        add('along', wx*(.27*t), 1.35)
        cr = wx[:,:, [1, 0]]
        cr[:,:, 0] *= -1
        add('cross', cr*(.29*t), 1.35)
        add('slip', (wx-qr)*t, 1.3)
        # variants estimating movement at other spatial and temporal scales
        w1 = combine(self.ff[0], self.extra[0][:5], sz=9, shrink=.6)
        for k, z in enumerate([w1,blur(self.m['d'], 3.1),self.predict[0],self.predict[-1]]):
            ux = departure(z, t).reshape(-1, 1, 2)[ids]
            u = rem(self.sm, ux)
            vs['D%d'%k] = u
            vs['D%dd'%k] = 127+2*(u-rem(self.sm, wp))
        return vs


def pack(vs):
    n = next(iter(vs.values())).size
    X = np.empty((len(vs), n), np.uint8)
    for j, z in enumerate(vs.values()):
        X[j] = cv.convertScaleAbs(np.maximum(z, 0)).ravel()
    return X.T.copy(), list(vs.keys())


def training_data(x, y, ff, coef, seed, rate=1.):
    rng = np.random.default_rng(seed)
    a = []
    b = []
    ctx = Event(x, ff, coef)
    for j in range(12):
        ctx.warp(j+1)
        p = ctx.rate()*rate
        ids = np.flatnonzero(rng.random(p.shape, dtype=np.float32) < p)
        if len(ids) == 0:
            continue
        z, names = pack(ctx.sample(ids))
        a.append(z)
        b.append(y[j].ravel()[ids])
    return np.vstack(a), np.concatenate(b), names
