from fusion import *

def post(d,s,ij,off,keep=6,low=.004,t=.03,v=.55,delta=.5,sw=0,alpha=9.,high=.55,drop=.07,boost=0.,cross=0.,sm=0.,other=0.,start=None):
    param=np.asarray([t,v,delta,sw,alpha,high,drop,boost,cross,sm,other],f32)
    idx=len(d.files)-len(off)+1 if start is None else start
    def f(i):
        a=off[i];b=off[i+1];out=np.empty((20*keep,6),f32)
        n=lib.post2(int(b-a),p(d.boxes[i+idx]),p(ij[a:]),p(s[a:]),p(param),keep,F(low),p(out));return out[:n]
    return list(parallel(f,range(len(off)-1)))
