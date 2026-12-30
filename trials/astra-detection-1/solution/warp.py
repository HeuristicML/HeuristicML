from feat import *

class Warp:
    def __init__(self,vocab,modes=(2,1)):
        self.cfg=[];models=[];self.boxdims=[];self.id=0
        for (d,k,v),m in zip(vocab,modes):
            self.cfg.extend([d,k,m,sum(map(len,models))]);models.append(v);self.boxdims.append([1,5,8][m]*d*k)
        self.boxdims.append(5952);self.d=sum(self.boxdims);self.cfg=np.int32(self.cfg);self.model=np.concatenate(models);self.n=len(models)
        self.norm=NORM*np.sqrt(np.float32([.255,.221,.152,.09,.084,.06,.198]))
    def encode(self,path,boxes,image=True):
        im=imread(path)
        H,W=im.shape[:2];lab=cv.cvtColor(im,cv.COLOR_BGR2LAB)
        rect=np.ascontiguousarray(boxes[:,:4]/np.float32([W,H,W,H]),'f')
        pyr=[lab]
        for i in range(1,6):
            sc=2**(-.5*i);pyr.append(cv.resize(lab,(round(W*sc),round(H*sc)),interpolation=cv.INTER_AREA))
        out=np.empty((len(boxes),self.d),np.int8)
        if len(boxes):
            wh=np.int32([p.shape[1::-1] for p in pyr]);U=np.concatenate([p.ravel() for p in pyr])
            call(feat.warped,len(wh),wh,U,len(boxes),rect,self.n,self.cfg,self.model,self.norm,self.d,out)
        return out,np.empty(0,np.int8)

