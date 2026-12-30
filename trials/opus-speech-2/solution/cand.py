from segs import *
ND_C=lib.cand_nfeat(); NPC,NSC=40,8; NCC=NPC+NSC+1
_cf=ctypes.c_float; lib.fhmm2.restype=_cf; _Z=np.zeros(Q,np.float32)
GRP=np.zeros(12,np.int32); GW=np.ones(1,np.float32)
def score2(fh,y,B):
    T=len(y); S=np.empty((T,Q,Q),np.float32); lib.pm_full2(P(y),T,P(GRP),P(GW),len(GW),P(S)); L=fh.loc(S); L[:,1:,1:]+=B; return S,L
def viterbi(fh,L,U1=None,U2=None,mm=False,D=None):
    T=len(L); p=np.zeros((T,2),np.int32); D=np.empty_like(L) if D is None else D; M=np.empty_like(L) if mm else None
    U1=_Z if U1 is None else np.ascontiguousarray(U1,dtype=np.float32); U2=_Z if U2 is None else np.ascontiguousarray(U2,dtype=np.float32)
    s=lib.fhmm2(P(L),T,Q,P(U1),P(U2),int(U1.ndim==2),fh.R,P(fh.cv),_cf(fh.cj),_cf(fh.cb),_cf(fh.cd),P(p),P(D),P(M) if mm else None)
    return (p,s,M) if mm else (p,s)
def cand_features(y,lev,x,L,S,mm):
    T=len(y); fe=(frames(x)**2).sum(1); fe=np.maximum(10*np.log10(fe/fe.max()+1e-9),-90).astype(np.float32); C=np.zeros((T,NCC,2),np.int32); F=np.zeros((T,NCC,ND_C),np.float32)
    lib.cand_feats(P(y),P(np.ascontiguousarray(lev,dtype=np.float32)),T,Q,P(L),P(S),P(mm),P(fe),NPC,NSC,P(C),P(F)); return C,F,fe
def rescore(L,C,pr,w1=0.5,w2=3.0,floor=0.003,spread=0.7,ew=0.4,fe=None,pb=0.0):
    """Blend generative score with forest posterior of the candidates; frames are weighted by their energy."""
    T=len(L); e=10**(0.1*fe); g=np.clip((e/e.mean())**ew,0.1,3.).astype(np.float32) if ew>0 else np.ones(T,np.float32); O=np.empty_like(L)
    lib.rescore(P(L),T,Q,P(C),P(np.ascontiguousarray(pr,dtype=np.float32)),NCC,_cf(w1),_cf(w2),_cf(floor),_cf(spread),P(g),P(O))
    if pb: O[:,1:,1:]+=(pb*g)[:,None,None]
    return O
