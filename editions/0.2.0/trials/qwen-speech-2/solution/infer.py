import sys, os, glob, time, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import train_model, separate_rf

def main():
    test_dir=sys.argv[1]; out_dir=sys.argv[2]
    t0=time.time()
    rf=train_model()
    sys.stderr.write('trained in %.1fs\n'%(time.time()-t0))
    files=sorted(glob.glob(os.path.join(test_dir,'input','*.wav')))
    for f in files:
        b=os.path.splitext(os.path.basename(f))[0]
        x,sr=sf.read(f,dtype='float64')
        if x.ndim>1: x=x.mean(1)
        est=separate_rf(rf,x)
        T=len(x);out=np.zeros((2,T),dtype='<f4')
        for i in range(2):
            y=est[i]
            if len(y)<T: y=np.pad(y,(0,T-len(y)))
            out[i]=y[:T]
        out.tofile(os.path.join(out_dir,b+'.f32'))
    sys.stderr.write('done %d files in %.1fs\n'%(len(files),time.time()-t0))

if __name__=='__main__':
    main()
