import numpy as np

class Subset:
    """All captions of fit images first, followed by a gallery (whose labels are hidden)."""
    def __init__(self,data,fold=None,size=1000):
        self.data=data
        if fold is None:
            self.itr=np.arange(data.n)
            self.ite=np.arange(data.n,len(data.paths))
            self.ctr=np.arange(len(data.y))
            self.cte=np.arange(len(data.y),len(data.text))
            self.y=data.y
        else:
            h=np.zeros(data.n,bool)
            h[fold*size:(fold+1)*size]=True
            self.ite=np.where(h)[0]
            self.itr=np.where(~h)[0]
            self.cte=np.where(h[data.y])[0]
            self.ctr=np.where(~h[data.y])[0]
            self.y=np.searchsorted(self.itr,data.y[self.ctr])
        self.n=len(self.itr); self.m=len(self.ite)
        self.text=[data.text[i] for i in self.ctr]+[data.text[i] for i in self.cte]
    def truth(self):
        return np.searchsorted(self.ite,self.data.y[self.cte])
    def kernel(self,K):
        indices=np.r_[self.itr,self.ite]
        if len(indices)==len(K) and (indices==np.arange(len(K))).all():return K
        return K[indices[:,None],indices]
