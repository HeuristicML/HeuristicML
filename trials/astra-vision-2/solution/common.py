"""Data loading, numerical utilities and cache."""
import os, json, time
from pathlib import Path
import numpy as np

start = time.perf_counter()
def log(*args):
    print('%7.1f'%(time.perf_counter()-start), *args, flush=True)

test = Path(os.environ.get('TEST_DIR','/data/test'))
part = ['train'] if test.resolve()==Path('/data/dev/input').resolve() else ['train','dev']
inputs = [Path('/data')/s/'input' for s in part]+[test]
counts = [6000]+([1000] if 'dev' in part else [])+[1000]
n_train = sum(counts[:-1]); n_all=sum(counts)

def image_files():
    return [str(folder/'images'/('%04d.png'%i)) for folder,n in zip(inputs,counts) for i in range(n)]

def corpus():
    caps, owners = [],[]
    for p,n in zip(inputs,counts):
        if p!=test:
            owners.extend(len(caps)//5+i for i in json.load(open(p.parent/'owners.json')))
        caps.extend(json.load(open(p/'captions.json')))
    return caps,np.asarray(owners)

cache=Path(os.environ.get('CACHE','/output/workspace'))
cache.mkdir(exist_ok=True,parents=True)
def save(name,array): np.save(cache/(name+'.npy'),array)
def load(name,mmap=None): return np.load(cache/(name+'.npy'),mmap_mode=mmap)

def norm(x,axis=-1,keepdims=True):
    return np.sqrt((x*x).sum(axis=axis,keepdims=keepdims))
def unit(x,axis=-1):
    return x/np.maximum(norm(x,axis),1e-12)
def stand(x,axis=None):
    return (x-x.mean(axis=axis,keepdims=True))/np.maximum(x.std(axis=axis,keepdims=True),1e-12)
def cossim(k):
    w=1/np.sqrt(k.diagonal().clip(1e-9,None))
    return (k*w[None,:])*w[:,None]
def cenk(k,normalize=False):
    a=k.mean(0,dtype='d').astype('f')
    t=k-a[None,:]+(a.mean()-a[:,None])
    return cossim(t) if normalize else t
