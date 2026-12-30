from vision import *
lib.colors.argtypes=[cp,ci,ci,cp,cp]
def colors(file):
    im=cv2.imread(file)
    h,w=im.shape[:2];f=240/max(w,h)
    sm=cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    h,w=sm.shape[:2]
    grey=cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY).astype(F)
    edge=cv2.magnitude(cv2.Sobel(grey,-1,1,0),cv2.Sobel(grey,-1,0,1))
    smooth=cv2.blur(sm,(5,5)).astype(F)
    contrast=smooth-cv2.blur(smooth,(73,73))
    att=(cv2.blur(edge,(11,11))+3.)*np.minimum(cv2.blur(np.abs(cv2.Laplacian(grey,-1)),(9,9)),30.)
    diff=(contrast*contrast).mean(2)
    data=np.stack([diff,att],axis=-1).copy(order='C')
    out=np.zeros((8,1416),F)
    lib.colors(sm.ctypes.data,w,h,data.ctypes.data,out.ctypes.data)
    return out

def colkernels(images):
    with ThreadPoolExecutor(4) as pool:col=np.array(list(pool.map(colors,images)))
    clock('colors',col.shape)
    for k,(idx,pow1,focus) in enumerate([([0,1,4,5,6],.45,False),([0,1,2,3],.23,True),([0,2,3,7],.38,True)]):
        a=(col[:,idx]/np.maximum(col[:,idx].sum(2,keepdims=True),1.))
        u=a[:,:,:720]**pow1;v=a[:,:,720:1368]**pow1;g=a[:,:,1368:]**pow1
        if k==1:
            u=a[:,:,:720].reshape(len(col),-1,36,4,5)
            u=np.concatenate([u.sum(4).reshape(len(col),len(idx),144),u.sum((3,4)),u[:,:,:,2:,:].sum((3,4)),u[:,:,:,2:,:].sum(3).reshape(len(col),len(idx),180)],axis=-1)**pow1
        A=np.concatenate([normalize(u),normalize(v)*(.58 if focus else 1.),normalize(g)*(.87 if focus else .63)],axis=-1)
        A=normalize(A.reshape(len(A),-1))
        K=gram(A)
        fn=['cl_lay','cl_acc','cl_obj'][k];np.save('cache/'+fn,K)
        clock('gram',fn,K.mean())
