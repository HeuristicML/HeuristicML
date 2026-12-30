from prop import *
hoglib=ct.CDLL('./hog.so')
side=12; hd=32*side*side
def gethog(im,b,out=None):
 if out is None:out=np.empty((len(b),hd),np.uint8)
 call(hoglib.hog,im.shape[1],im.shape[0],im,np.ascontiguousarray(b[:,:4],np.float32),len(b),side,out)
 return out

def boxes(im):
 H,W=im.shape[:2]
 p=ssboxes(im,330,0)
 if len(p)==0:p=np.array([[0,0,W,H,0,-1,1,1,1]],'f')
 b=p[:,:4];w=b[:,2]-b[:,0];h=b[:,3]-b[:,1]
 # prioritize enclosing objects, consensus and large boxes
 rank=p[:,6]**.15*p[:,8]**.54*(p[:,7]+.2)**1.2*(w*h)**.17
 # dedup by quantizing location in units relative to box size
 z=np.round(np.column_stack((np.log(w)*11,np.log(h)*11,(b[:,0]+w*.5-W*.5)/w*14,(b[:,1]+h*.5-H*.5)/h*14)))
 r=(-rank).argsort()
 picks=np.unique(z[r].astype(np.int16).view('V8'),return_index=True)[1]
 k=r[np.sort(picks)[:1550]]
 p=p[k];b=p[:,:4];
 f=np.empty((len(p),16),'f');lab=cv2.cvtColor(cv2.GaussianBlur(im,(3,3),.7),cv2.COLOR_BGR2Lab)
 call(hoglib.edge,W,H,lab,np.ascontiguousarray(b),len(b),f)
 return np.column_stack((p,rank[k],f[:,:12],np.full((len(p),2),[W,H],'f'))).astype('f')

def gen(i):
 return boxes(cv2.imread(allpaths[i]))

if __name__=='__main__':
 train,test=paths();allpaths=train+test
 log('preparing',len(allpaths));
 os.makedirs('prop',exist_ok=True)
 def save(i):
  f='prop/'+os.path.basename(allpaths[i])+'.npy'
  np.save(f,gen(i))
 for a in range(0,len(allpaths),500):
  jobs(save,range(a,min(a+500,len(allpaths))))
  log('prop',a+500)
