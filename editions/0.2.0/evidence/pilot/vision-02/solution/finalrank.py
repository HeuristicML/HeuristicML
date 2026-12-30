from post import offset, diversify, complementary, adj, soft
from intervals import combine
import numpy as np


def messages(s,g,steps=3,power=1.57,temp=2.52,damp=.34):
    # balance galleries and use other captions' evidence to disambiguate the
    # picture. Keep returning to the image-based match to limit drift.
    v=offset(s,1.87,2.87,.98,.985,4)
    G=adj(g,power)
    y=v
    for _ in range(steps):
        t=complementary(y,G,temp,.77,.255)
        t=.74*offset(t,2.15,2.15,1.,1.,3)+.26*t
        y=(1-damp)*v+damp*t
    return t


def row_pref(s,g):
    v=offset(s,1.87,2.87,.98,.985,4)
    w=offset(s,1.38,2.35,.92,.97,3)
    t=.62*v+.38*w
    G=adj(g,1.5)
    z=soft(t,2.93)
    layer=(G@z.T).T
    a=t+.29/2.93*np.log1p(layer)
    a-=.48/2.7*np.log(np.exp((a*2.7).clip(-60.,60.)).mean(0))
    return a


def bidirectional(s,g):
    a=row_pref(s,g)
    r=diversify(a,g,.93)
    b=messages(s,g)
    return combine(r,b,5)
