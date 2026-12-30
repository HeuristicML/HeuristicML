import numpy as np

def bow(descs, pts, sizes, centers, levels=(0,1,2), soft=0, temp=0.1):
    n=len(descs); k=len(centers)
    ncell=sum(4**l for l in levels)
    out=np.zeros((n,k*ncell),np.float32)
    for i,(d,p) in enumerate(zip(descs,pts)):
        if len(d)==0: continue
        h,w=sizes[i]
        sim=d@centers.T
        if soft>0:
            top=np.argpartition(-sim,soft,axis=1)[:,:soft]
            vals=np.take_along_axis(sim,top,axis=1)
            wt=np.exp((vals-vals.max(1,keepdims=True))/temp)
            wt/=wt.sum(1,keepdims=True)
        else:
            top=sim.argmax(1)[:,None]; wt=np.ones((len(d),1),np.float32)
        x=np.clip((p[:,0]/w*2).astype(int),0,1)
        y=np.clip((p[:,1]/h*2).astype(int),0,1)
        # for level2 use 4x4
        off=0
        for l in levels:
            g=2**l
            xx=np.clip((p[:,0]/w*g).astype(int),0,g-1)
            yy=np.clip((p[:,1]/h*g).astype(int),0,g-1)
            cell=yy*g+xx
            for c in range(g*g):
                m=cell==c
                if not m.any(): continue
                labs=top[m]; wts=wt[m]
                hist=np.zeros(k,np.float32)
                for j in range(labs.shape[1]):
                    hist+=np.bincount(labs[:,j],weights=wts[:,j],minlength=k)
                out[i,off+c*k:off+(c+1)*k]=hist
            off+=g*g*k
    # weight levels hellinger
    off=0
    for l in levels:
        g=2**l; nc=g*g
        wgt=1.0/(2**(max(levels)-l)) if max(levels)>0 else 1.0
        seg=out[:,off:off+nc*k]*wgt
        seg=np.sqrt(seg/(seg.sum(1,keepdims=True)+1e-7))
        out[:,off:off+nc*k]=seg
        off+=nc*k
    return out
