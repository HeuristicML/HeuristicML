from region import *
import lin
# Temporary feature archive, packed to 4 bits per dimension
JITTER=6
NBOX=int(os.getenv('NR','356'))

def getrow(t,ps,nb,model,resize):
 i,p,g=t
 r,h=choose(p,nb);b=r[:,:4]
 if g is not None:
  good=g[(g[:,5]==0)&(area(g[:,1:5])>=180.)]
  if len(good):
   t=jitter(good[:,1:5],r[0,-2:],np.random.default_rng(i+742),JITTER)
   b=np.vstack([b,t])
 x,u=fvec.features(p,b,ps,resize=resize)
 if model is not None:
  pred=model(unpack(pack(x)))
  rm=np.column_stack([r,h,pred]);save(p,rm,'rg')
  return u,None,len(b)
 y=pack(x)
 save(p,np.column_stack((r,h)),'rg')
 return u,y,len(b)

def build(train,gs,stage):
 ps=fvec.load();os.makedirs('rg',exist_ok=True)
 model=None;fd=None;nb=NBOX
 if stage=='tr':fd=open(stage+'.bin','wb')
 else:
  w,mu,scale=np.load('model.npz').values();model=lin.Parts(w,mu,scale)
  nb=int(os.getenv('NTEST',str(NBOX)))
 size=[];A=np.empty((len(train),fvec.GD),'f');t=time.monotonic()
 log('FV',stage,'boxes',nb,'dim',fvec.FD)
 resize=1.;batch=24;timed=0
 with cf.ThreadPoolExecutor(4) as ex:
  def launch(l):
   return [ex.submit(getrow,(i,train[i],gs[i] if gs else None),ps,nb,model,resize) for i in range(l,min(l+batch,len(train)))]
  futures=launch(0)
  for l in range(0,len(train),batch):
   cur=futures;futures=launch(l+batch)
   for j,z in enumerate(cur):
    g,u,n=z.result();A[l+j]=g
    if fd is not None:u.tofile(fd)
    size.append(n)
   del cur
   if l%240==0:
    used=time.monotonic()-t
    log('cache',l,'time per image',round(used/len(size),4),'scale',resize)
    if model and l>0:
     # Only reduce resolution if the observed throughput would put
     # completion of inference at risk. Reserve context/forest time.
     estimate=(used-timed)/(240 if timed else len(size))*max(1,(len(train)-len(size)))
     available=max(1.,left()-355)
     if estimate>available and available>0:
      frac=available/estimate
      resize=max(.55,resize*max(.67,frac**.56))
      if resize<.8:nb=min(nb,230)
     timed=used
 if fd is not None:fd.close()
 log(stage,'archive',sum(size))
 np.save(stage+'-g.npy',A);np.save(stage+'-n.npy',np.array(size))

if __name__=='__main__':
 train,test,gs=pathdata()
 for stage in sys.argv[1:]:
  if stage=='tr':build(train,gs,'tr')
  else:build(test,None,'te')
