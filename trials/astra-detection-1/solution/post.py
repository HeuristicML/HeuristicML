from data import *
post=ct.CDLL('./libpost.so')

def write(paths,dets):
    ids=[os.path.basename(p)[:-4] for p in paths]
    for c,name in enumerate(classes):
        with open('/output/comp3_det_test_'+name+'.txt','w') as out:
            for id,det in zip(ids,dets[:,c]):
                for s,x,y,r,b in det:
                    if s<-1.e6:break
                    out.write('%s %.7g %.2f %.2f %.2f %.2f\n'%(id,s,x+1,y+1,r,b))

def norm(x):
    # Standardize independent class scores over the candidate population.
    return (x-x.mean(0,dtype=float).astype('f'))/np.maximum(1.e-8,x.std(0,dtype=float).astype('f'))

def geom(rect,gt):
    # shape prior, Gaussian model for log aspect ratios and sizes per class
    def aspect(b):
        v=np.log(np.maximum(1,b[:,2:4]-b[:,:2])).astype('f')
        return (v[:,0]-v[:,1]),v.mean(1)
    g=np.vstack(gt);g=g[g[:,5]==0]
    a,r=aspect(g);ax,rx=aspect(rect)
    def fit(x,z,eps):
        u=np.array([x[g[:,4]==i].mean() for i in range(20)])
        v=np.array([x[g[:,4]==i].var() for i in range(20)])+eps**2
        return -np.minimum(6,.5*(z[:,None]-u)**2/v)
    return fit(a,ax,.18),fit(r,rx,.23)

def combine(local,ctx,rect,offsets,gt,context=.17,aspect=.55,size=.16,obj=.86):
    s=norm(local)
    a,r=geom(rect,gt)
    s+=a*aspect;s+=r*size;s+=np.log(rect[:,4:5]+.004)*obj
    imscore=norm(ctx)
    s+=context*np.repeat(imscore,np.diff(offsets),axis=0)
    return s

def nms2(rect,offsets,s,m=9,nms=.36,vote=.32,temp=1.65,inner=.38,pen=4.,gamma=1.3,expand=0.,offset=0.,support=0.,decay=.8,smooth=0.,adapt=0.,size=0.,stv=0.):
    v=np.full((len(offsets)-1,s.shape[1],m,5),-1e9,'f');cfg=np.float32([nms,vote,temp,inner,pen,gamma,expand,offset,support,decay,smooth,adapt,size,stv])
    call(post.nms2,len(offsets)-1,s.shape[1],np.int32(offsets),rect,rect.shape[1],np.ascontiguousarray(s,dtype='f'),m,cfg,v)
    return v

def rival(s,off,gt):
    # Strong evidence for another class can explain the entire scene;
    # adjust this effect for classes which frequently occur together.
    u=np.maximum.reduceat(s,off[:-1],axis=0)
    y=np.zeros((len(gt),20),'f')
    for i,g in enumerate(gt):y[i,g[:,4]]=1
    q=y.mean(0);rel=(y.T@y+2)/(len(gt)*q[None,:]*q[:,None]+2)
    bias=.5*np.clip(np.log(rel),-1.8,1.5)
    z=np.maximum(0,u[:,:,None]-bias[None]);z[:,np.arange(20),np.arange(20)]=0
    return np.repeat(z.max(1),np.diff(off),0)
