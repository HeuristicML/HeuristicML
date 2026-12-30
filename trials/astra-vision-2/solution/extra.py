from flex import *

def extra(**kw):
    run('tex',mode='texture',cell=7,B=2,d=56,k=208,sigma=.48,flip=False,scale=.48,start=1.,**kw)
    run('hog',mode='hog',cell=6,B=5,d=80,k=256,sigma=.65,flip=True,scale=.62,start=1.,**kw)
