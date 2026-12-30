# Diagnostics of how much support there is for a proposed match, from
# individual terms, other texts, and nearest labeled training pairs.
import numpy as np
from scipy import sparse
from match import Match,vecnorm,lnorm,best
from joint import calibrate,lse
from model import unit
from words import mapping,snorm


def top_table(X):
    n=X.shape[0]; zn=np.diff(X.indptr); ix=np.arange(zn.max())[None,:]
    size=X.indptr[:-1,None]+ix
    valid=(ix<zn[:,None]); size=np.where(valid,size,0)
    return X.indices[size],X.data[size]*valid

class Extended(Match):
    def extract(self,lang,K):
        super().extract()
        self.agreement();self.tag('agreement')
        self.terms(lang);self.tag('terms')
        self.labeled(lang,K);self.tag('neighbors')
        return self.matrix()
    def agreement(self):
        i,j=self.i,self.j;p=self.P
        # Candidate links to other gallery captions
        n=20; near=best(p,n)
        ix=np.arange(len(p))[:,None]
        g=p[ix,near]
        prob=np.exp(lnorm(self.s0,0,1.16))
        # Agreement of the two likely-image distributions; expected
        # likelihood from each neighbor, conditional on this caption.
        small=prob**.68
        both=(small.T@small)[ix,near]
        eu=(prob.T@small)[ix,near]
        self.add((g*both).max(1)[j], ((g*both).sum(1)/(g.sum(1)+.1))[j])
        q=small[i[:,None],near[j]]
        w=g[j]
        v=q/(.007+eu[j])
        # Marginalized evidence, statistics of consistency
        self.add((w*v).sum(1), (w*(v-1)).sum(1), (w*v).max(1),
                 (np.log(np.maximum(.005,1-w+.01*v+w*v))).sum(1))
        # relative scores for near and competing captions
        t=best(self.s1,22);other=prob[i[:,None],t[i]]
        compat=p[j[:,None],t[i]]**.6
        u=other*(t[i]!=j[:,None]);Q=u*compat
        self.add(np.sort(Q,axis=1)[:,-2],(u-Q).sum(1), (u-Q).max(1),
                 (u*(compat>.2)).sum(1),(compat>.12).sum(1))
        # row and column ambiguity
        for s in (self.s0,self.s1):
            for axis,d in ((0,j),(1,i)):
                m=s.max(axis)
                self.add((lse(1.3*s,axis).ravel()-1.3*m)[d], (s.std(axis))[d])
    def terms(self,lang):
        i,j=self.i,self.j
        # Statistics based on single tokens (Porter stems)
        n=lang.nword; W=lang.W[:,:n].sign()
        Z=lang.Z[:,:n].tocsr();Z.sort_indices()
        count=W.sum(0).A1
        rep=mapping(lang.sub.y)@W
        repeat=(rep.multiply(rep).sum(0).A1-count)/4
        prob=count/len(lang.sub.y)
        rel=(repeat+1.5)/(count+9)
        proj=lang.tproj[:n]
        rho=vecnorm(proj)
        # term compatibility under the canonical model & direct regression
        C=unit(lang.A)@unit(proj).T
        X=lang.ridge_predictions[:,:n]
        tab,w=top_table(Z)
        valid=w>0;idx=tab[j];valid=valid[j]
        df=-np.log(prob+.0001)
        # reliability and relative distinctiveness of the particular words
        for sig in [rel,df,rho]:
            self.add((sig[tab]*w).sum(1)[j],(sig[tab]*(w>0)).max(1)[j])
        self.add((w>0).sum(1)[j])
        wt=w[j]*np.sqrt(rel[idx])
        wt/=.01+wt.sum(1,keepdims=True)
        for H in (C,X):
            std=H.std(axis=0)
            a=(H-H.mean(0))/(std+1.e-7)
            cs=a[i[:,None],idx]
            ll=cs*1.4-lse(a*1.4,axis=0).ravel()[idx]+np.log(len(H))
            # a candidate with strong evidence for one word may nevertheless
            # conflict with a second important word
            self.add((cs*wt).sum(1),(cs*wt).max(1),np.where(valid,cs,1.e3).min(1),
                     np.where(valid,cs,-1.e3).max(1),
                     (ll*wt).sum(1),(ll*wt).min(1),(wt*np.minimum(cs,0.)).sum(1),
                     (wt*np.logaddexp(0,cs)).sum(1),
                     (wt*np.logaddexp(0,-cs)).sum(1))
        # nonlinear word-level scores and evidence across related captions
        pweights=sparse.csr_matrix(self.P).power(1.3)
        C=C/(C.std(0)+1.e-5);X=X/(X.std(0)+1.e-6)
        W0=snorm(Z.multiply(np.sqrt(rel)[None]).tocsr())
        for a in (X,.5*(X+C)):
            h=np.arcsinh(.82*a)
            pred=(W0@h.T).T
            g=pred+(pweights@pred.T).T
            self.add(pred[i,j]/(.1+pred.std(0)[j]),g[i,j]/(.1+g.std(0)[j]))
    def labeled(self,lang,K):
        i,j=self.i,self.j
        tr=K[len(lang.T):,:len(lang.T)]
        # Nearest training images & closest sets of reference captions
        proj=unit(lang.T@lang.tproj)
        Y=unit(lang.B+.55*self.V)@proj.T
        l=best(tr,25);m=best(Y,25)
        x=tr[i[:,None],l[i]]
        y=Y[j[:,None],l[i]]
        self.add(x[:,0],x[:,-1],y[:,0],y.max(1),y.mean(1), (y*x).max(1))
        x=tr[i[:,None],m[j]]
        y=Y[j[:,None],m[j]]
        self.add(y[:,0],y[:,-1],x[:,0],x.max(1),x.mean(1),(y*x).max(1))
