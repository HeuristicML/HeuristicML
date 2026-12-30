"""Decisions for pooled CSI, including storm-specific prior adjustment."""
import cv2
import numpy as np

TH = np.array([16, 74, 133, 160, 181, 219])
# An additional pixel of probability p contributes p expected hits
# and 1-p expected extra union. At pooled CSI c it is favorable if
# p > c/(1+c). Base cutoffs take into account grouped validation and
# small departures from calibration at different lead times.
BASE = np.tile(np.array([.432, .405, .299, .237, .207, .14]), (12, 1))
BASE[:3, 4] = .218
BASE[:2, 5] = .155
BASE[2:6, 5] = .139
BASE[6:, 5] = .136
BASE[6:, 2:5] -= .004


def cut(p, sizes, x):
    # Estimate the spatial coverage of each intensity, past and forecast,
    # from just this example. I and Q are observed and expected pixel counts.
    I = np.array([np.bincount(a.ravel(), minlength=256)[::-1].cumsum()[::-1][TH] for a in x])
    Q = []
    i = 0
    for n in sizes:
        Q.append(p[i:i+n*n, :6].mean(0, dtype=np.float64)*384**2)
        i += n*n
    # Partially restore the recent distribution. Use pseudocounts to
    # suppress spurious large log ratios if the coverage is small.
    s = np.array([1900, 900, 250, 128, 58, 15])
    past = (.48*np.log(I[-1]+s) + .36*np.log(I[-3:].mean(0)+s)
            + .16*np.log(I.mean(0)+s))
    predicted = np.log(np.array(Q)+s)
    r = past - (.4*predicted+.6*predicted.mean(0))
    # For extremes the ratio of strong to moderate is more informative
    # than absolute area, which is more affected by coverage and motion.
    r[:, 1:] -= np.array([.56, .27, .4, .72, .84])*r[:, :-1]
    strength = np.array([.08, .39, .45, .45, .46, .84])
    age = np.array([.3, .54, .75, .91, 1, 1.08, 1.12, 1.13, 1.14, 1.15, 1.16, 1.17])
    adjustment = (r-np.array([0., .002, .008, .018, .041, .054]))*strength*age[:, None]
    # Equivalent to adding this adjustment to the predicted log odds.
    boost = np.exp(np.clip(adjustment, -.50, .46))
    return (1./(1+boost*(1/BASE-1))).astype(np.float32)


def smooth(p, sizes):
    out = p.copy()
    i = 0
    for t, n in enumerate(sizes):
        q = p[i:i+n*n, :3].reshape(n, n, 3)
        z = cv2.GaussianBlur(q, (0, 0), .445*(t+1)*n/384, borderType=cv2.BORDER_REPLICATE)
        out[i:i+n*n, :3] = z.reshape(-1, 3)
        i += n*n
    return out
