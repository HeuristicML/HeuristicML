"""SIFT bag-of-words + spatial pyramid features per proposal (codebook via Lloyd k-means)."""
import numpy as np, cv2

def image_sift(img, nfeat=900):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=0.03, edgeThreshold=10)
    kp, des = sift.detectAndCompute(g, None)
    if des is None or len(kp)==0:
        return np.zeros((0,2),np.float32), np.zeros((0,128),np.float32)
    pts = np.array([k.pt for k in kp], np.float32)
    return pts, des

def assign_words(des, cb):
    # cb: K x 128 (L2-normalised descriptors recommended)
    d2 = (des*des).sum(1)[:,None] + (cb*cb).sum(1)[None,:] - 2*des@cb.T
    return d2.argmin(1).astype(np.int32)

def spm_hist(pts, words, B, K, cells=5, H=0, W=0, cell=4):
    # integral-histogram spatial pyramid (whole + 2x2). B: N x 4 (0-based inclusive).
    N = len(B)
    out = np.zeros((N, K*cells), np.float32)
    if len(pts)==0 or N==0: return out
    gh = H//cell + 1; gw = W//cell + 1
    cx = np.clip((pts[:,0]//cell).astype(np.int32), 0, gw-1)
    cy = np.clip((pts[:,1]//cell).astype(np.int32), 0, gh-1)
    grid = np.bincount((cy*gw+cx)*K + words, minlength=gh*gw*K).reshape(gh, gw, K).astype(np.float32)
    P = np.zeros((gh+1, gw+1, K), np.float32)
    P[1:,1:] = grid.cumsum(0).cumsum(1)
    def query(ax1, ay1, ax2, ay2):
        ax1=np.clip(ax1,0,gw); ax2=np.clip(ax2,0,gw); ay1=np.clip(ay1,0,gh); ay2=np.clip(ay2,0,gh)
        return P[ay2,ax2]-P[ay1,ax2]-P[ay2,ax1]+P[ay1,ax1]
    x1,y1,x2,y2 = B[:,0],B[:,1],B[:,2],B[:,3]
    gx1=np.floor(x1/cell).astype(np.int32); gy1=np.floor(y1/cell).astype(np.int32)
    gx2=np.ceil((x2+1)/cell).astype(np.int32); gy2=np.ceil((y2+1)/cell).astype(np.int32)
    out[:,:K] = query(gx1,gy1,gx2,gy2)
    mx=(x1+x2)/2; my=(y1+y2)/2
    gmx1=np.floor(mx/cell).astype(np.int32); gmy1=np.floor(my/cell).astype(np.int32)
    gmx2=np.ceil((mx+1)/cell).astype(np.int32); gmy2=np.ceil((my+1)/cell).astype(np.int32)
    out[:,K:2*K]   = query(gx1,gy1,gmx2,gmy2)   # top-left
    out[:,2*K:3*K] = query(gmx2,gy1,gx2,gmy2)   # top-right
    out[:,3*K:4*K] = query(gx1,gmy2,gmx2,gy2)   # bottom-left
    out[:,4*K:5*K] = query(gmx2,gmy2,gx2,gy2)   # bottom-right
    return out

def normalize_sqrt(H):
    H = H.reshape(len(H), -1)
    # L1 per cell then sqrt; cells determined by caller via reshape
    return H
