from trainer import *
import numba as nb
@nb.njit(nogil=True,cache=True,fastmath=True)
def nms_nb(b,s,thr,top,pre):
    o=np.argsort(-s)[:pre]; n=len(o); keep=np.empty(min(top,n),np.int64); m=0; dead=np.zeros(n,np.bool_)
    A=(b[:,2]-b[:,0]+1)*(b[:,3]-b[:,1]+1)
    for i in range(n):
        if dead[i]: continue
        a=o[i]; keep[m]=a; m+=1
        if m>=top: break
        for j in range(i+1,n):
            if dead[j]: continue
            c=o[j]; w=min(b[a,2],b[c,2])-max(b[a,0],b[c,0])+1; h=min(b[a,3],b[c,3])-max(b[a,1],b[c,1])+1
            if w>0 and h>0:
                I=w*h
                if I/(A[a]+A[c]-I)>thr: dead[j]=True
    return keep[:m]
@nb.njit(nogil=True,cache=True)
def match_ap(im,s,b,g_im,g_box,g_dif,nimg):
    # ground truth sorted by image
    st=np.zeros(nimg+1,np.int64)
    for i in g_im: st[i+1]+=1
    for i in range(nimg): st[i+1]+=st[i]
    used=np.zeros(len(g_im),np.bool_); npos=0
    for d in g_dif: npos+=(d==0)
    o=np.argsort(-s,kind='mergesort'); tp=0; fp_=0; best=np.zeros(11); 
    for r in o:
        i=im[r]; bo=0.; bj=-1
        for j in range(st[i],st[i+1]):
            w=min(b[r,2],g_box[j,2])-max(b[r,0],g_box[j,0])+1; h=min(b[r,3],g_box[j,3])-max(b[r,1],g_box[j,1])+1
            if w>0 and h>0:
                I=w*h; v=I/((b[r,2]-b[r,0]+1)*(b[r,3]-b[r,1]+1)+(g_box[j,2]-g_box[j,0]+1)*(g_box[j,3]-g_box[j,1]+1)-I)
                if v>bo: bo=v; bj=j
        if bo<.5: fp_+=1
        elif g_dif[bj]: continue
        elif used[bj]: fp_+=1
        else:
            used[bj]=True; tp+=1
            for l in range(11):
                if tp/max(npos,1)<l*0.1: break
                best[l]=max(best[l],tp/(tp+fp_))
    return 100*best.mean(),tp/max(npos,1)
def gtarr(anns,c):
    i=[];b=[];d=[]
    for q,a in enumerate(anns):
        a=a[a[:,0]==c]; i+= [q]*len(a); b.append(a[:,2:]); d.append(a[:,1])
    return np.array(i,np.int64),np.concatenate(b).astype(np.float64),np.concatenate(d).astype(np.int64)
def fast_eval(scores,boxes,anns,off=0,thr=.3,top=40,pre=300,classes=range(20)):
    N=len(boxes)
    def f(c):
        I=[];S=[];B=[]
        for i in range(N):
            v=scores[i][:,off+c].astype(np.float64); b=boxes[i].astype(np.float64); k=nms_nb(b,v,thr,top,pre); I.append(np.full(len(k),i)); S.append(v[k]); B.append(b[k])
        g=gtarr(anns,c); return match_ap(np.concatenate(I),np.concatenate(S),np.concatenate(B),g[0],g[1],g[2],N)
    r=pmap(lambda j:f(classes[j]),len(classes)); return np.array([x[0] for x in r]),np.array([x[1] for x in r])
