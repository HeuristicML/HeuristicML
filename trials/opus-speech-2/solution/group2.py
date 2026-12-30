from group import *
def cont_feats(z):
    """contour level averages (pitch, envelope, reliability) attached to each stream entry"""
    c=z['c']; u,ci=np.unique(c,return_inverse=True); w=z['dur']*(z['R'].mean(1)+0.05); W=np.bincount(ci,w); z['cpm']=(np.bincount(ci,w*z['pm'])/W)[ci]; z['cdur']=np.bincount(ci,z['dur'])[ci]
    wb=z['dur'][:,None]*(z['R']+0.02); num=np.zeros((len(u),NB)); den=np.zeros((len(u),NB)); np.add.at(num,ci,wb*z['E']); np.add.at(den,ci,wb); z['cE']=(num/den)[ci]; z['cR']=(den/np.bincount(ci,z['dur'])[:,None])[ci]
    # rank inside the segment: +1 higher pitch stream, -1 lower, 0 alone
    r=np.zeros(len(c)); 
    for s in np.unique(z['s'][z['na']==2]): i=np.where(z['s']==s)[0]; r[i]=np.sign(z['pm'][i]-z['pm'][i[::-1]])
    z['rank']=r; return z
def pair_feats2(z,pl,i,j):
    gap=np.minimum(z['st'][j]-z['en'][i],150); near=gap<8; f=[gap,(z['c'][i]==z['c'][j]).astype(float),np.abs(z['pm'][i]-z['pm'][j]),z['pm'][i]+z['pm'][j],np.where(near,z['ps'][j]-z['pe'][i],-3.),np.minimum(z['dur'][i],z['dur'][j]),np.maximum(z['dur'][i],z['dur'][j]),z['lev'][i],z['lev'][j],np.abs(z['lev'][i]-z['lev'][j]),z['na'][i]*2+z['na'][j]]
    w=z['R'][i]*z['R'][j]+1e-3; D=(z['E'][i]-z['E'][j])**2*w
    for q in GR: f.append(np.sqrt(D[:,q].sum(1)/w[:,q].sum(1)))
    f.append(np.sqrt(D.sum(1)/w.sum(1))); D=(z['Ee'][i]-z['Es'][j])**2*w; f.append(np.where(near,np.sqrt(D.sum(1)/w.sum(1)),-1)); f.append(pl.llr(z['pj'][i],z['pj'][j])); f+=[z['R'][i].mean(1),z['R'][j].mean(1)]
    f+=[np.abs(z['cpm'][i]-z['cpm'][j]),pl.llr(z['cpj'][i],z['cpj'][j],.6,.6),np.minimum(z['cdur'][i],z['cdur'][j]),z['rank'][i]*z['rank'][j],np.abs(z['pj'][i,0]-z['pj'][j,0]),np.abs(z['pj'][i,1]-z['pj'][j,1]),np.abs(z['pj'][i,2]-z['pj'][j,2]),np.abs(z['pj'][i,3]-z['pj'][j,3])]
    return np.stack(f,1).astype(np.float32)
def allpairs(z):
    n=len(z['s']); i,j=np.triu_indices(n,1); m=z['s'][i]!=z['s'][j]; return i[m],j[m]
def prepz(d,pl):
    z=cont_feats(streams(d)); z['pj']=pl.proj(z['E']); z['cpj']=pl.proj(z['cE']); return z
def pair_llr(z,pl,rf):
    i,j=allpairs(z)
    if len(i)==0: return i,j,np.zeros(0),np.zeros(0)
    p=np.clip(rf.predict(pair_feats2(z,pl,i,j)),0.01,0.99); return i,j,np.log(p/(1-p)),z['st'][j]-z['en'][i]
def Js(n,z,i,j,l,gap,wp=0.5):
    ew=(np.minimum(z['dur'][i],10)*np.minimum(z['dur'][j],10)/100.)**wp; return [Jmat(n,z,i,j,l*ew*m) for m in (gap<3,(gap>=3)&(gap<25),gap>=25)]
def stageB_feats(d,z,J,o,pl):
    """signed evidence for orientation + of every segment given current orientations o"""
    n=d['n']; k=np.where(z['k']==0,1.,-1.); lab=k*o[z['s']]; w=np.minimum(z['dur'],12)*(z['R'].mean(1)+0.05); F=[]
    # leave-one-segment-out cluster statistics
    def stat(v):  # weighted sums by cluster, minus own segment
        out=[]
        for c in (1,-1):
            m=(lab==c)*w; S=(m[:,None]*v).sum(0); own=np.zeros((n,v.shape[1])); np.add.at(own,z['s'],m[:,None]*v); W=m.sum(); ow=np.bincount(z['s'],m,minlength=n); out.append(((S-own)/np.maximum(W-ow,1e-6)[:,None],W-ow))
        return out
    (p1,w1),(p2,w2)=stat(z['pm'][:,None]); (v1,_),(v2,_)=stat(z['pm'][:,None]**2); (e1,_),(e2,_)=stat(z['pj']); (l1,_),(l2,_)=stat(z['lev'][:,None])
    s=z['s']; sd=lambda v,p:np.sqrt(np.maximum(v-p*p,0)+0.1**2); a=np.abs(z['pm']-p1[s,0]); b=np.abs(z['pm']-p2[s,0]); dp=k*(b-a); dpn=k*((b/sd(v2,p2)[s,0])**2-(a/sd(v1,p1)[s,0])**2)
    neff=lambda w:1./(1.+w/6.); q=k*(pl.llr(z['pj'],e1[s],1.,neff(w1[s])[:,None])-pl.llr(z['pj'],e2[s],1.,neff(w2[s])[:,None])); lv=k*(np.abs(z['lev']-l2[s,0])-np.abs(z['lev']-l1[s,0]))
    Z=lambda v:np.bincount(s,v,minlength=n); F+=[Z(dp),Z(np.clip(dpn,-20,20)),Z(q),Z(lv)]
    F+=[J[0]@o,J[1]@o,J[2]@o]; prv=np.zeros(n); nxt=np.zeros(n); i=np.arange(1,n); prv[1:]=J[0][i,i-1]*o[:-1]; nxt[:-1]=J[0][i-1,i]*o[1:]; F+=[prv,nxt]
    F=np.stack(F,1); na=d['act'].sum(1); dur=d['en']-d['st']; sym=np.stack([na,dur,np.log(d['eng'].sum(1)+1e-9),np.abs(p1-p2)[:,0],np.minimum(w1,w2),np.maximum(w1,w2),np.abs(pl.llr(e1,e2,neff(w1)[:,None],neff(w2)[:,None])),np.full(n,np.abs(np.stack([J[0]@o,J[1]@o,J[2]@o])).sum(0).mean())],1)
    return F.astype(np.float32),sym.astype(np.float32)
