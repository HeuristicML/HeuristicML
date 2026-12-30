from common import *

def read(p,folder='prop'):
 return np.load(folder+'/'+os.path.basename(p)+'.npy')
def save(p,x,folder):
 np.save(folder+'/'+os.path.basename(p)+'.npy',x)

def asp(b):return np.log((b[:,2]-b[:,0])/(b[:,3]-b[:,1]))

def jitter(gt,wh,rng,m):
 w=gt[:,2:]-gt[:,:2];c=gt[:,:2]+.5*w
 d=rng.normal(size=(len(gt),m,4)).clip(-2.,2.)*.085
 a=w[:,None,:]*np.exp(d[:,:,2:]*1.75);t=c[:,None,:]+w[:,None,:]*d[:,:,:2]
 b=np.concatenate([np.maximum(t-a*.5,0),np.minimum(t+a*.5,wh)],axis=2)
 b[:,0]=gt
 return b.reshape(-1,4).astype('f')

def folds(n,K):return np.arange(n)%K

def pathdata():
 train,test=paths()
 return train,test,labels(train)
