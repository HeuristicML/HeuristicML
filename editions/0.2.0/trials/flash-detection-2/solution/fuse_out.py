import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[_k]='1'
import sys,argparse,multiprocessing as mp
from collections import defaultdict
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import detlib as D

def _iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0: return 0.0
    inter=w*h; aa=(a[2]-a[0])*(a[3]-a[1]); ab=(b[2]-b[0])*(b[3]-b[1])
    return inter/(aa+ab-inter+1e-9)

def _proc(task):
    cls, dirs, outdir, nms, cap = task
    groups=defaultdict(list)
    for di in dirs:
        p=os.path.join(di,f'comp3_det_test_{cls}.txt')
        if not os.path.exists(p): continue
        with open(p) as f:
            for line in f:
                t=line.split()
                if len(t)!=6: continue
                iid=t[0]
                try:
                    sc=float(t[1]); x1=float(t[2]); y1=float(t[3]); x2=float(t[4]); y2=float(t[5])
                except ValueError:
                    continue
                groups[iid].append((sc,x1,y1,x2,y2))
    outp=os.path.join(outdir,f'comp3_det_test_{cls}.txt')
    with open(outp,'w') as fo:
        for iid,lst in groups.items():
            lst.sort(key=lambda z:-z[0])
            kept=[]
            for r in lst:
                box=(r[1],r[2],r[3],r[4])
                ok=True
                for k in kept:
                    if _iou(box,(k[1],k[2],k[3],k[4]))>=nms:
                        ok=False; break
                if ok:
                    kept.append(r)
                    if len(kept)>=cap: break
            for r in kept:
                fo.write(f'{iid} {r[0]:.6f} {r[1]:.3f} {r[2]:.3f} {r[3]:.3f} {r[4]:.3f}\n')
    return cls

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dirs',required=True)
    ap.add_argument('--out_dir',required=True)
    ap.add_argument('--nms',type=float,default=0.45)
    ap.add_argument('--cap',type=int,default=50)
    ap.add_argument('--nproc',type=int,default=4)
    args=ap.parse_args()
    dirs=[d for d in args.dirs.split(',') if d]
    os.makedirs(args.out_dir,exist_ok=True)
    tasks=[(c,dirs,args.out_dir,args.nms,args.cap) for c in D.CLASSES]
    with mp.get_context('fork').Pool(args.nproc) as pool:
        pool.map(_proc,tasks)
    print('fused',len(dirs),'prediction dirs into',args.out_dir,flush=True)
if __name__=='__main__': main()
