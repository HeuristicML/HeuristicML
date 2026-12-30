import numpy as np


# Cross-normalization: discount items with high probability under many queries.
def lse(z,axis):
    return np.log(np.exp(z).sum(axis,keepdims=True))

def calibrate(s,temp=2.15,a=1.1,b=1.1):
    z=s*(temp/s.std())
    r=lse(z-.55*lse(z,1),0)
    c=lse(z-.85*lse(z,0),1)
    return z-a*r-b*c
