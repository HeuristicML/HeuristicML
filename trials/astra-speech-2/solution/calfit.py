import numpy as np
T=np.fromfile('gramt','d').reshape(-1,97,97)
base=np.zeros(96);base[:3]=[1.6,1.25,-.6]
x=T
# Give greater influence to mixtures with lower normalized squared separation error.
energy=(x[:,:96,:96]@base)@base-2*x[:,96,:96]@base+1
h=1./np.maximum(energy,.02)**.7
gram=np.average(x,axis=0,weights=h)
w=np.linalg.solve(gram[:96,:96]+np.eye(96)*.000021,gram[96,:96]);w.astype('f').tofile('fit.cal')
