// Core numeric routines for pitch-based two-speaker separation.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;
typedef float f32;
extern "C" {
// Single-speaker pitch tracker on clean speech (autocorrelation peaks + Viterbi).
// r: T x L normalised, window-compensated autocorrelation, en: frame peak amplitude rel. to global
void clean_track(const f32* r, const f32* en, int T, int L, int lmin, int lmax, f32* f0out, f32* strength){
    const int K=9; // candidate 0 = unvoiced
    vector<f32> cl(T*K,0), cs(T*K,-1e9f);
    for(int t=0;t<T;t++){
        const f32* q=r+t*L;
        f32 e=min(1.f,en[t]/0.03f);
        cs[t*K]=0.45f+max(0.f,2.f-(en[t]/0.03f)*(1.45f));
        int nc=0; vector<pair<f32,f32>> c;
        for(int l=lmin;l<=lmax;l++) if(q[l]>q[l-1]&&q[l]>=q[l+1]&&q[l]>0.2f){
            f32 a=q[l-1],b=q[l],d=q[l+1]; f32 den=a-2*b+d; f32 off=den<0?0.5f*(a-d)/den:0; f32 v=b-0.25f*(a-d)*off;
            f32 lag=l+off; v=min(v,1.0f);
            c.push_back({v-0.03f*log2f(lag/(f32)lmin),lag});
        }
        sort(c.begin(),c.end(),[](const pair<f32,f32>&a,const pair<f32,f32>&b){return a.first>b.first;});
        for(auto&p:c){ if(nc>=K-1)break; nc++; cl[t*K+nc]=p.second; cs[t*K+nc]=p.first; }
        (void)e;
    }
    vector<f32> D(T*K,-1e9f); vector<int> bp(T*K,0);
    for(int k=0;k<K;k++) D[k]=cs[k];
    for(int t=1;t<T;t++) for(int k=0;k<K;k++){ if(cs[t*K+k]<-1e8f) continue;
        f32 best=-1e18f;int bi=0;
        for(int j=0;j<K;j++){ if(D[(t-1)*K+j]<-1e8f) continue; f32 c;
            if(j==0&&k==0)c=0; else if(j==0||k==0)c=0.14f; else c=0.55f*fabsf(log2f(cl[t*K+k]/cl[(t-1)*K+j]))*1.0f;
            f32 v=D[(t-1)*K+j]-c; if(v>best){best=v;bi=j;} }
        D[t*K+k]=best+cs[t*K+k]; bp[t*K+k]=bi; }
    int k=0; for(int j=0;j<K;j++) if(D[(T-1)*K+j]>D[(T-1)*K+k])k=j;
    for(int t=T-1;t>=0;t--){ f0out[t]=k?8000.f/cl[t*K+k]:0; strength[t]=k?cs[t*K+k]:0; k=bp[t*K+k]; }
}
}
// ---------------------------------------------------------------- pair fit
struct PairModel{ int P,F,B; vector<f32> G; vector<int> lo,hi; vector<f32> W; // W[b*F+f]
  vector<f32> w1,G1,cpp,cpq; vector<f32> om; };
static PairModel PM;
extern "C" {
void pm_init(const f32* G,int P,int F,const f32* W,int B,const f32* om){
    PM.P=P;PM.F=F;PM.B=B;PM.G.assign(G,G+P*F);PM.W.assign(W,W+B*F);PM.om.assign(om,om+B);
    PM.lo.assign(B,F);PM.hi.assign(B,0);
    for(int b=0;b<B;b++)for(int f=0;f<F;f++)if(W[b*F+f]>0){PM.lo[b]=min(PM.lo[b],f);PM.hi[b]=max(PM.hi[b],f+1);}
    PM.w1.assign(B,0);PM.G1.assign(B*P,0);PM.cpp.assign(B*P,0);PM.cpq.assign((size_t)B*P*P,0);
    #pragma omp parallel for
    for(int b=0;b<B;b++){
        const f32*w=W+b*F; double s=0; for(int f=0;f<F;f++)s+=w[f]; PM.w1[b]=s;
        for(int p=0;p<P;p++){double a=0;for(int f=PM.lo[b];f<PM.hi[b];f++)a+=w[f]*G[p*F+f];PM.G1[b*P+p]=a;}
        for(int p=0;p<P;p++)for(int q=0;q<P;q++){double a=0;for(int f=PM.lo[b];f<PM.hi[b];f++)a+=w[f]*G[p*F+f]*G[q*F+f];
            PM.cpq[((size_t)b*P+p)*P+q]=a-(double)PM.G1[b*P+p]*PM.G1[b*P+q]/s;}
        for(int p=0;p<P;p++)PM.cpp[b*P+p]=PM.cpq[((size_t)b*P+p)*P+p]*1.02f+1e-6f;
    }
}
// y: T x F ; outputs: cand (T x N x 2) indices (-1 = none), feat (T x N x (1+B)) total score and per-band log residual ratio
// sing: T x P single scores; first NS candidates are singles, then pairs
void pm_run(const f32* y,int T,int NP,int NS,int minsep,int32_t* cand,f32* feat,f32* sing){
    const int P=PM.P,F=PM.F,B=PM.B,NC=NP+NS;
    vector<f32> cyp(B*P),cyy(B),es(B*P),S(P*P),yf(F),ls(B*P); vector<pair<f32,int>> v; 
    for(int t=0;t<T;t++){
        const f32* yt=y+t*F;
        for(int b=0;b<B;b++){
            int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0,s2=0;
            for(int f=lo;f<hi;f++){yf[f]=w[f]*yt[f];s1+=yf[f];s2+=yf[f]*yt[f];}
            cyy[b]=s2-s1*s1/PM.w1[b]+1e-9f;
            for(int p=0;p<P;p++){f32 a=0;const f32*g=&PM.G[p*F];for(int f=lo;f<hi;f++)a+=yf[f]*g[f];cyp[b*P+p]=a-s1*PM.G1[b*P+p]/PM.w1[b];}
            for(int p=0;p<P;p++){f32 c=max(cyp[b*P+p],0.f);es[b*P+p]=c*c/PM.cpp[b*P+p];ls[b*P+p]=logf(max(0.f,1-es[b*P+p]/cyy[b])+0.02f);}
        }
        for(int p=0;p<P;p++){f32 a=0;for(int b=0;b<B;b++)a+=PM.om[b]*ls[b*P+p];sing[t*P+p]=a;}
        fill(S.begin(),S.end(),0.f);
        for(int b=0;b<B;b++){ f32 icy=1.f/cyy[b],om=PM.om[b]; const f32*cq=&PM.cpp[b*P],*yq=&cyp[b*P],*eq=&es[b*P];
            for(int p=0;p<P;p++){ const f32*c=&PM.cpq[((size_t)b*P+p)*P]; f32 cp=cq[p],yp=yq[p],ep=eq[p]; f32*s=&S[p*P];
                for(int q=0;q<p;q++){ f32 det=cp*cq[q]-c[q]*c[q]+1e-6f*cp*cq[q]; f32 a=(yp*cq[q]-yq[q]*c[q]),bb=(yq[q]*cp-yp*c[q]);
                    f32 e2=(a*yp+bb*yq[q])/det; f32 e1=max(ep,eq[q]); f32 e=(a>0&&bb>0)?e2:e1;
                    s[q]+=om*logf(max(0.f,1-e*icy)+0.02f); } } }
        int32_t*C=cand+(size_t)t*NC*2; f32*Q=feat+(size_t)t*NC*(1+B);
        v.clear(); for(int p=1;p<P-1;p++){f32 a=sing[t*P+p]; if(a<=sing[t*P+p-1]&&a<=sing[t*P+p+1])v.push_back({a,p});}
        int n=min((int)v.size(),NS); partial_sort(v.begin(),v.begin()+n,v.end());
        for(int k=0;k<NS;k++){ if(k<n){int p=v[k].second;C[2*k]=p;C[2*k+1]=-1;Q[k*(1+B)]=v[k].first;for(int b=0;b<B;b++)Q[k*(1+B)+1+b]=ls[b*P+p];}
            else {C[2*k]=C[2*k+1]=-1;for(int b=0;b<=B;b++)Q[k*(1+B)+b]=0;} }
        v.clear(); for(int p=minsep+1;p<P-1;p++)for(int q=1;q<=p-minsep;q++){ f32 a=S[p*P+q];
            if(a<=S[(p-1)*P+q]&&a<=S[(p+1)*P+q]&&a<=S[p*P+q-1]&&a<=S[p*P+q+1]) v.push_back({a,p*P+q}); }
        n=min((int)v.size(),NP); partial_sort(v.begin(),v.begin()+n,v.end());
        for(int k=0;k<NP;k++){ int j=NS+k; if(k<n){int p=v[k].second/P,q=v[k].second%P;C[2*j]=p;C[2*j+1]=q;Q[j*(1+B)]=v[k].first;
              for(int b=0;b<B;b++){f32 cp=PM.cpp[b*P+p],cq=PM.cpp[b*P+q],c=PM.cpq[((size_t)b*P+p)*P+q],yp=cyp[b*P+p],yq=cyp[b*P+q];
                f32 det=cp*cq-c*c+1e-6f*cp*cq,a=(yp*cq-yq*c),bb=(yq*cp-yp*c);f32 e=(a>0&&bb>0)?(a*yp+bb*yq)/det:max(es[b*P+p],es[b*P+q]);
                Q[j*(1+B)+1+b]=logf(max(0.f,1-e/cyy[b])+0.02f);} }
            else {C[2*j]=C[2*j+1]=-2;for(int b=0;b<=B;b++)Q[j*(1+B)+b]=0;} }
    }
}
}
extern "C" {
// Full joint score matrix. S: T x (P+1) x (P+1); index 0 = unvoiced; entries are sum_b om_b * log residual (<=0 good)
void pm_full(const f32* y,int T,const f32* bw,f32* Sout){
    const int P=PM.P,F=PM.F,B=PM.B,Q=P+1;
    vector<f32> cyp(B*P),cyy(B),es(B*P),yf(F);
    for(int t=0;t<T;t++){
        const f32* yt=y+t*F; f32*S=Sout+(size_t)t*Q*Q; memset(S,0,sizeof(f32)*Q*Q);
        for(int b=0;b<B;b++){
            int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0,s2=0; f32 om=PM.om[b]*(bw?bw[t*B+b]:1.f);
            for(int f=lo;f<hi;f++){yf[f]=w[f]*yt[f];s1+=yf[f];s2+=yf[f]*yt[f];}
            cyy[b]=s2-s1*s1/PM.w1[b]+1e-9f; f32 icy=1.f/cyy[b];
            for(int p=0;p<P;p++){f32 a=0;const f32*g=&PM.G[p*F];for(int f=lo;f<hi;f++)a+=yf[f]*g[f];cyp[b*P+p]=a-s1*PM.G1[b*P+p]/PM.w1[b];}
            const f32*cq=&PM.cpp[b*P],*yq=&cyp[b*P]; f32*eq=&es[b*P];
            for(int p=0;p<P;p++){f32 c=max(cyp[b*P+p],0.f);eq[p]=c*c/cq[p];S[(p+1)*Q]+=om*logf(max(0.f,1-eq[p]*icy)+0.02f);}
            for(int p=0;p<P;p++){ const f32*c=&PM.cpq[((size_t)b*P+p)*P]; f32 cp=cq[p],yp=yq[p],ep=eq[p]; f32*s=&S[(p+1)*Q+1];
                for(int q=0;q<p;q++){ f32 det=cp*cq[q]-c[q]*c[q]+1e-6f*cp*cq[q]; f32 a=(yp*cq[q]-yq[q]*c[q]),bb=(yq[q]*cp-yp*c[q]);
                    f32 e2=(a*yp+bb*yq[q])/det; f32 e1=max(ep,eq[q]); f32 e=(a>0&&bb>0)?e2:e1;
                    s[q]+=om*logf(max(0.f,1-e*icy)+0.02f); } }
        }
        for(int p=1;p<Q;p++){ S[p*Q+p]=S[p*Q]; for(int q=0;q<p;q++) S[q*Q+p]=S[p*Q+q]; }
    }
}
// Factorial Viterbi. L: T x Q x Q local log scores (higher better), U1,U2: T x Q (or Q if ut=0) unary terms
// cv: R+1 voiced step costs, cj: jump cost, cb: birth cost, cd: death cost
f32 fhmm(const f32* L,int T,int Q,const f32* U1,const f32* U2,int R,const f32* cv,f32 cj,f32 cb,f32 cd,int32_t* path){
    const int QQ=Q*Q; vector<f32> D(QQ),E(QQ),N(QQ); vector<int16_t> bA((size_t)T*QQ),bB((size_t)T*QQ);
    vector<int> ix(Q);
    for(int i=0;i<Q;i++)for(int j=0;j<Q;j++)D[i*Q+j]=L[i*Q+j]+U1[i]+U2[j]-(i?cb:0)-(j?cb:0);
    vector<f32> best(Q); vector<int> bi(Q);
    for(int t=1;t<T;t++){
        int16_t*A=&bA[(size_t)t*QQ],*Bq=&bB[(size_t)t*QQ];
        // step A over j
        for(int i=0;i<Q;i++){ const f32*d=&D[i*Q]; f32*e=&E[i*Q]; int16_t*a=A+i*Q;
            f32 m=-1e18f;int mi=1; for(int j=1;j<Q;j++) if(d[j]>m){m=d[j];mi=j;}
            f32 u=d[0]; if(m-cd>u){e[0]=m-cd;a[0]=mi;}else{e[0]=u;a[0]=0;}
            f32 v0=max(d[0]-cb,m-cj); int16_t i0=(d[0]-cb>=m-cj)?0:mi;
            for(int j=1;j<Q;j++){e[j]=v0;a[j]=i0;}
            for(int r=-R;r<=R;r++){ int lo=max(1,1-r),hi=min(Q,Q-r); f32 c=cv[abs(r)]; const f32*dd=d+r;
                for(int j=lo;j<hi;j++){ f32 v=dd[j]-c; bool g=v>e[j]; e[j]=g?v:e[j]; a[j]=g?(int16_t)(j+r):a[j]; } } }
        // step B over i
        for(int j=0;j<Q;j++){best[j]=-1e18f;bi[j]=1;}
        for(int i=1;i<Q;i++){const f32*e=&E[i*Q];for(int j=0;j<Q;j++){bool g=e[j]>best[j];best[j]=g?e[j]:best[j];bi[j]=g?i:bi[j];}}
        for(int j=0;j<Q;j++){ f32 u=E[j],v=best[j]-cd; if(v>u){N[j]=v;Bq[j]=bi[j];}else{N[j]=u;Bq[j]=0;} }
        for(int i=1;i<Q;i++){ f32*n=&N[i*Q]; int16_t*b=Bq+i*Q; const f32*e0=&E[0];
            for(int j=0;j<Q;j++){ f32 v=e0[j]-cb,w=best[j]-cj; bool g=v>=w; n[j]=g?v:w; b[j]=g?0:(int16_t)bi[j]; }
            for(int r=-R;r<=R;r++){ int k=i+r; if(k<1||k>=Q)continue; const f32*e=&E[k*Q]; f32 c=cv[abs(r)];
                for(int j=0;j<Q;j++){ f32 v=e[j]-c; bool g=v>n[j]; n[j]=g?v:n[j]; b[j]=g?(int16_t)k:b[j]; } } }
        const f32*l=L+(size_t)t*QQ; 
        for(int i=0;i<Q;i++){f32 u=U1[i];f32*d=&D[i*Q];const f32*n=&N[i*Q],*ll=l+i*Q;for(int j=0;j<Q;j++)d[j]=n[j]+ll[j]+u+U2[j];}
    }
    int s=0; for(int k=0;k<QQ;k++) if(D[k]>D[s]) s=k; f32 sc=D[s]; int i=s/Q,j=s%Q;
    for(int t=T-1;t>=0;t--){ path[2*t]=i;path[2*t+1]=j; if(t){ int i2=bB[(size_t)t*QQ+i*Q+j]; int j2=bA[(size_t)t*QQ+i2*Q+j]; i=i2;j=j2; } }
    return sc;
}
}
extern "C" {
// Template least squares given a pitch-pair path; outputs level curves and Wiener style mask for source 1
void tmpl_mask(const f32* y,int T,const int32_t* path,int nb,const f32* cent,f32 df,f32* M1,f32* M2,f32* mask){
    const int P=PM.P,F=PM.F,B=PM.B; vector<f32> a(B),b2(B),c(B);
    for(int t=0;t<T;t++){ int p=path[2*t]-1,q=path[2*t+1]-1; const f32*yt=y+t*F;
        for(int b=0;b<B;b++){ int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0;for(int f=lo;f<hi;f++)s1+=w[f]*yt[f];
            f32 yp=0,yq=0,cp=1,cq=1,cc=0; const f32*gp=p>=0?&PM.G[p*F]:0,*gq=q>=0?&PM.G[q*F]:0;
            if(gp){for(int f=lo;f<hi;f++)yp+=w[f]*yt[f]*gp[f];yp-=s1*PM.G1[b*P+p]/PM.w1[b];cp=PM.cpp[b*P+p];}
            if(gq){for(int f=lo;f<hi;f++)yq+=w[f]*yt[f]*gq[f];yq-=s1*PM.G1[b*P+q]/PM.w1[b];cq=PM.cpp[b*P+q];}
            if(gp&&gq)cc=PM.cpq[((size_t)b*P+p)*P+q];
            f32 det=cp*cq-cc*cc+1e-6f*cp*cq,aa=(yp*cq-yq*cc)/det,bb=(yq*cp-yp*cc)/det;
            if(aa<0||bb<0){ f32 e1=yp>0?yp*yp/cp:0,e2=yq>0?yq*yq/cq:0; if(e1>=e2){aa=max(yp,0.f)/cp;bb=0;}else{aa=0;bb=max(yq,0.f)/cq;} }
            f32 m=s1/PM.w1[b]; f32 r=m-(gp?aa*PM.G1[b*P+p]/PM.w1[b]:0)-(gq?bb*PM.G1[b*P+q]/PM.w1[b]:0);
            a[b]=aa;b2[b]=bb;c[b]=max(r,0.05f*m);
            // unexplained part is shared in proportion to explained levels
            f32 s=aa+bb+1e-6f; f32 u=0.5f; if(gp||gq) u=(aa+0.02f)/(s+0.04f); a[b]=aa; b2[b]=bb; c[b]=max(r,0.05f*m); (void)u; }
        for(int k=0;k<nb;k++){ int f=min(2*k,F-1); f32 x=(f*df-cent[0])/(cent[1]-cent[0]); x=min(max(x,0.f),(f32)B-1.001f); int b=(int)x; f32 u=x-b;
            f32 A=a[b]*(1-u)+a[b+1]*u,Bq=b2[b]*(1-u)+b2[b+1]*u,C=c[b]*(1-u)+c[b+1]*u;
            f32 sh=(A+0.02f)/(A+Bq+0.04f);
            f32 m1=(p>=0?A*PM.G[p*F+f]:0)+C*sh, m2=(q>=0?Bq*PM.G[q*F+f]:0)+C*(1-sh);
            if(p<0&&q<0){m1=m2=yt[f];}
            M1[t*nb+k]=m1;M2[t*nb+k]=m2; f32 a4=m1*m1*m1*m1,b4=m2*m2*m2*m2; mask[t*nb+k]=(a4+1e-9f)/(a4+b4+2e-9f); }
    }
}
}
// ---------------------------------------------------------------- bagged variance-reduction trees on quantised features
#include <random>
struct Node{ int32_t l; int16_t f; uint8_t thr; uint8_t pad; float v; };
extern "C" {
// Xb: d x n uint8 (column major by feature), y, w; returns number of nodes written per tree. nodes buffer: ntree*maxnodes
void rf_train(const uint8_t* Xb,int64_t n,int d,const f32* y,const f32* w,int ntree,int mtry,double frac,double minw,int minn,int maxdepth,int maxnodes,uint64_t seed,int nthr,Node* nodes,int32_t* nn){
    #pragma omp parallel for schedule(dynamic,1) num_threads(nthr)
    for(int tr=0;tr<ntree;tr++){
        mt19937_64 rng(seed*1000003ull+tr); Node*N=nodes+(size_t)tr*maxnodes; int cnt=0;
        vector<int32_t> ix; ix.reserve(n*frac*1.05+10); uint64_t th=(uint64_t)(frac*4294967296.0);
        for(int64_t i=0;i<n;i++) if((rng()&0xffffffffull)<th) ix.push_back(i);
        int64_t m=ix.size(); vector<f32> yy(m),ww(m); for(int64_t i=0;i<m;i++){yy[i]=y[ix[i]]*w[ix[i]];ww[i]=w[ix[i]];}
        vector<int32_t> ix2(m); vector<f32> y2(m),w2(m); 
        struct It{int node;int64_t a,b;int dep;}; vector<It> st; st.push_back({0,0,m,0}); cnt=1; vector<int> feats(d); iota(feats.begin(),feats.end(),0);
        vector<double> hy(256),hw(256); vector<int> hn(256);
        while(!st.empty()){ It it=st.back(); st.pop_back(); double sy=0,sw=0; for(int64_t i=it.a;i<it.b;i++){sy+=yy[i];sw+=ww[i];}
            Node&nd=N[it.node]; nd.v=sw>0?sy/sw:0.5; nd.l=-1; nd.f=-1; nd.thr=0; nd.pad=0; int64_t len=it.b-it.a;
            if(it.dep>=maxdepth||len<2*minn||sw<2*minw||cnt+2>maxnodes) continue;
            double best=1e-12+1e-9*sw; int bf=-1,bt=0; double base=sy*sy/(sw+1e-30);
            for(int k=0;k<mtry;k++){ int j=k+rng()%(d-k); swap(feats[k],feats[j]); int f=feats[k]; const uint8_t*c=Xb+(size_t)f*n;
                f32 H[256][2]; int Hn[256]; memset(H,0,sizeof(H)); memset(Hn,0,sizeof(Hn));
                double Hd[256][2]; bool dbl=len>200000; if(dbl){memset(Hd,0,sizeof(Hd)); for(int64_t i=it.a;i<it.b;i++){int b=c[ix[i]];Hd[b][0]+=yy[i];Hd[b][1]+=ww[i];Hn[b]++;}}
                else for(int64_t i=it.a;i<it.b;i++){int b=c[ix[i]];H[b][0]+=yy[i];H[b][1]+=ww[i];Hn[b]++;}
                double ly=0,lw=0;int64_t ln=0; for(int b=0;b<255;b++){ if(!Hn[b])continue; if(dbl){ly+=Hd[b][0];lw+=Hd[b][1];}else{ly+=H[b][0];lw+=H[b][1];} ln+=Hn[b];
                    if(ln<minn||lw<minw)continue; if(len-ln<minn||sw-lw<minw)break; double ry=sy-ly,rw=sw-lw; double g=ly*ly/lw+ry*ry/rw-base; if(g>best){best=g;bf=f;bt=b;} } }
            if(bf<0)continue; const uint8_t*c=Xb+(size_t)bf*n; int64_t a=it.a,b=0;
            for(int64_t i=it.a;i<it.b;i++){ if(c[ix[i]]<=bt){ix[a]=ix[i];yy[a]=yy[i];ww[a]=ww[i];a++;}else{ix2[b]=ix[i];y2[b]=yy[i];w2[b]=ww[i];b++;} }
            for(int64_t i=0;i<b;i++){ix[a+i]=ix2[i];yy[a+i]=y2[i];ww[a+i]=w2[i];}
            nd.f=bf;nd.thr=bt;nd.l=cnt; int L=cnt; cnt+=2; st.push_back({L,it.a,a,it.dep+1}); st.push_back({L+1,a,it.b,it.dep+1}); }
        nn[tr]=cnt;
    }
}
// X: n x d uint8 (row major). out averaged prediction
void rf_eval(const Node* nodes,const int64_t* off,int ntree,const uint8_t* X,int64_t n,int d,f32* out){
    for(int64_t i=0;i<n;i++)out[i]=0; const int BL=512;
    for(int64_t s=0;s<n;s+=BL){ int64_t e=min(n,s+BL);
        for(int tr=0;tr<ntree;tr++){ const Node*N=nodes+off[tr];
            int64_t i=s; for(;i+4<=e;i+=4){ int a0=0,a1=0,a2=0,a3=0; const uint8_t*x0=X+i*d,*x1=x0+d,*x2=x1+d,*x3=x2+d;
                bool go=true; while(go){ go=false; const Node&n0=N[a0];const Node&n1=N[a1];const Node&n2=N[a2];const Node&n3=N[a3];
                    if(n0.f>=0){a0=n0.l+(x0[n0.f]>n0.thr);go=true;} if(n1.f>=0){a1=n1.l+(x1[n1.f]>n1.thr);go=true;}
                    if(n2.f>=0){a2=n2.l+(x2[n2.f]>n2.thr);go=true;} if(n3.f>=0){a3=n3.l+(x3[n3.f]>n3.thr);go=true;} }
                out[i]+=N[a0].v;out[i+1]+=N[a1].v;out[i+2]+=N[a2].v;out[i+3]+=N[a3].v; }
            for(;i<e;i++){int a=0;const uint8_t*x=X+i*d;while(N[a].f>=0)a=N[a].l+(x[N[a].f]>N[a].thr);out[i]+=N[a].v;} } }
    f32 r=1.f/ntree; for(int64_t i=0;i<n;i++)out[i]*=r;
}
struct N8{ union{int32_t l; float v;}; int16_t f; uint8_t thr,pad; };
void rf_pack(const Node* a,int64_t n,void* out){ N8*o=(N8*)out; for(int64_t i=0;i<n;i++){o[i].f=a[i].f;o[i].thr=a[i].thr;o[i].pad=0;if(a[i].f>=0)o[i].l=a[i].l;else o[i].v=a[i].v;} }
void rf_eval8(const void* nodes_,const int64_t* off,int ntree,const uint8_t* X,int64_t n,int d,f32* out){
    const N8*nodes=(const N8*)nodes_; for(int64_t i=0;i<n;i++)out[i]=0; const int BL=1024;
    for(int64_t s=0;s<n;s+=BL){ int64_t e=min(n,s+BL);
        for(int tr=0;tr<ntree;tr++){ const N8*N=nodes+off[tr]; int64_t i=s;
            for(;i+8<=e;i+=8){ int a[8]={0,0,0,0,0,0,0,0}; const uint8_t*x[8]; for(int j=0;j<8;j++)x[j]=X+(i+j)*d; bool go=true;
                while(go){ go=false; for(int j=0;j<8;j++){ const N8&q=N[a[j]]; if(q.f>=0){a[j]=q.l+(x[j][q.f]>q.thr);go=true;} } }
                for(int j=0;j<8;j++)out[i+j]+=N[a[j]].v; }
            for(;i<e;i++){int a=0;const uint8_t*x=X+i*d;while(N[a].f>=0)a=N[a].l+(x[N[a].f]>N[a].thr);out[i]+=N[a].v;} } }
    f32 r=1.f/ntree; for(int64_t i=0;i<n;i++)out[i]*=r;
}
// quantise row-major float features with per-feature sorted edges (d x 255)
void quantise(const f32* X,int64_t n,int d,const f32* edges,uint8_t* out){
    for(int j=0;j<d;j++){ const f32*e=edges+j*255; // uniform acceleration table
        f32 lo=e[0],hi=e[254]; const int M=1024; vector<int> tab(M+1); f32 sc=hi>lo?M/(hi-lo):0; 
        for(int m=0;m<=M;m++){ f32 v=lo+(hi-lo)*m/M; tab[m]=lower_bound(e,e+255,v)-e; }
        for(int64_t i=0;i<n;i++){ f32 v=X[i*d+j]; int b; if(!(v>lo))b=0; else if(v>hi)b=255; else { int m=(int)((v-lo)*sc); m=min(max(m,0),M-1); b=max(tab[m]-1,0); while(b<255&&e[b]<v)b++; } out[i*d+j]=b; } }
}
}
extern "C" {
// features for the time-frequency mask forest. lp: T x K log power (dB); fi: T x K instantaneous frequency (Hz)
// pf: T x 2 refined pitch in Hz (0 none), ord: T (stream index acting as A), m,EA,EB,EC: template results for stream 0/1
int mask_nfeat(){return 26;}
void mask_feats(int T,int K,const f32* lp,const f32* pw,const f32* fi,const f32* pf,const int32_t* ord,const f32* m,const f32* EA,const f32* EB,const f32* EC,const int32_t* fsel,int nf,f32* out){
    const int D=26; const f32 bw=8000.f/512; f32 gmax=-1e9; vector<f32> fm(T);
    for(int t=0;t<T;t++){f32 a=-1e9;for(int k=2;k<K;k++)a=max(a,lp[t*K+k]);fm[t]=a;gmax=max(gmax,a);}
    vector<f32> h0(K),h1(K),cs(K+1);
    // per-frame harmonicity curves computed on demand for t-1,t,t+1
    auto harm=[&](int t,f32 f0,vector<f32>&num,vector<f32>&den,int r){ // energy weighted cos over k+-r
        if(f0<=0){fill(num.begin(),num.end(),-2.f);return;}
        vector<f32> a(K+1),b(K+1); a[0]=b[0]=0; for(int k=0;k<K;k++){f32 e=pw[t*K+k]+1e-12f; a[k+1]=a[k]+e*cosf(6.2831853f*fi[t*K+k]/f0); b[k+1]=b[k]+e;}
        for(int k=0;k<K;k++){int l=max(0,k-r),h=min(K,k+r+1);num[k]=(a[h]-a[l])/(b[h]-b[l]+1e-12f);} };
    vector<f32> HA(K),HB(K),dm(K),HA1(K),HB1(K),HA2(K),HB2(K);
    for(int s=0;s<nf;s++){ int t=fsel[s]; int o=ord[t]; f32 fa=pf[2*t+o],fb=pf[2*t+1-o]; f32*O=out+(size_t)s*K*D;
        harm(t,fa,HA,dm,2);harm(t,fb,HB,dm,2);
        int tp=t>0?t-1:t,tn=t+1<T?t+1:t; f32 fap=pf[2*tp+o],fbp=pf[2*tp+1-o],fan=pf[2*tn+o],fbn=pf[2*tn+1-o];
        harm(tp,fap>0?fap:fa,HA1,dm,1);harm(tn,fan>0?fan:fa,HA2,dm,1);harm(tp,fbp>0?fbp:fb,HB1,dm,1);harm(tn,fbn>0?fbn:fb,HB2,dm,1);
        const f32*L=lp+t*K,*Lp=lp+tp*K,*Ln=lp+tn*K,*F=fi+t*K; const f32*ea=(o==0?EA:EB)+t*K,*eb=(o==0?EB:EA)+t*K,*ec=EC+t*K;
        f32 run=0; for(int k=0;k<K+1;k++)cs[k]=0; for(int k=0;k<K;k++)cs[k+1]=cs[k]+L[k];
        for(int k=0;k<K;k++){ f32*q=O+k*D; f32 f=k*bw; auto mm=[&](int tt,int kk){f32 v=m[tt*K+kk];return o==0?v:1-v;};
            q[0]=k;q[1]=fa>0?log2f(fa):0;q[2]=fb>0?log2f(fb):0;
            q[3]=fa>0?fabsf(f/fa-roundf(f/fa))*fa:-1; q[4]=fb>0?fabsf(f/fb-roundf(f/fb))*fb:-1;
            q[5]=fa>0?fabsf(F[k]/fa-roundf(F[k]/fa))*fa:-1; q[6]=fb>0?fabsf(F[k]/fb-roundf(F[k]/fb))*fb:-1;
            q[7]=mm(t,k); q[8]=log2f((ea[k]+0.02f)/(eb[k]+0.02f)); q[9]=ec[k]; q[10]=L[k]-fm[t]; q[11]=fm[t]-gmax;
            int l=max(0,k-6),h=min(K,k+7); q[12]=L[k]-(cs[h]-cs[l])/(h-l);
            q[13]=k>0?L[k-1]-L[k]:0;q[14]=k+1<K?L[k+1]-L[k]:0;q[15]=Lp[k]-L[k];q[16]=Ln[k]-L[k];
            q[17]=mm(tp,k);q[18]=mm(tn,k);q[19]=HA[k];q[20]=HB[k];q[21]=0.5f*(HA1[k]+HA2[k]);q[22]=0.5f*(HB1[k]+HB2[k]);
            q[23]=F[k]-f; q[24]=ea[k]+eb[k]; int l2=max(0,k-2),h2=min(K,k+3); f32 a=0;for(int j=l2;j<h2;j++)a+=mm(t,j);q[25]=a/(h2-l2); }
        (void)run; }
}
// as tmpl_mask but also returns interpolated level curves
void tmpl_mask2(const f32* y,int T,const int32_t* path,int nb,const f32* cent,f32 df,f32* EA,f32* EB,f32* EC,f32* mask){
    const int P=PM.P,F=PM.F,B=PM.B; vector<f32> a(B),b2(B),c(B);
    for(int t=0;t<T;t++){ int p=path[2*t]-1,q=path[2*t+1]-1; const f32*yt=y+t*F;
        for(int b=0;b<B;b++){ int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0;for(int f=lo;f<hi;f++)s1+=w[f]*yt[f];
            f32 yp=0,yq=0,cp=1,cq=1,cc=0; const f32*gp=p>=0?&PM.G[p*F]:0,*gq=q>=0?&PM.G[q*F]:0;
            if(gp){for(int f=lo;f<hi;f++)yp+=w[f]*yt[f]*gp[f];yp-=s1*PM.G1[b*P+p]/PM.w1[b];cp=PM.cpp[b*P+p];}
            if(gq){for(int f=lo;f<hi;f++)yq+=w[f]*yt[f]*gq[f];yq-=s1*PM.G1[b*P+q]/PM.w1[b];cq=PM.cpp[b*P+q];}
            if(gp&&gq)cc=PM.cpq[((size_t)b*P+p)*P+q];
            f32 det=cp*cq-cc*cc+1e-6f*cp*cq,aa=(yp*cq-yq*cc)/det,bb=(yq*cp-yp*cc)/det;
            if(aa<0||bb<0){ f32 e1=yp>0?yp*yp/cp:0,e2=yq>0?yq*yq/cq:0; if(e1>=e2){aa=max(yp,0.f)/cp;bb=0;}else{aa=0;bb=max(yq,0.f)/cq;} }
            f32 m=s1/PM.w1[b]; f32 r=m-(gp?aa*PM.G1[b*P+p]/PM.w1[b]:0)-(gq?bb*PM.G1[b*P+q]/PM.w1[b]:0);
            a[b]=gp?aa:0;b2[b]=gq?bb:0;c[b]=max(r,0.05f*m); }
        for(int k=0;k<nb;k++){ int f=min(2*k,F-1); f32 x=(f*df-cent[0])/(cent[1]-cent[0]); x=min(max(x,0.f),(f32)B-1.001f); int b=(int)x; f32 u=x-b;
            f32 A=a[b]*(1-u)+a[b+1]*u,Bq=b2[b]*(1-u)+b2[b+1]*u,C=c[b]*(1-u)+c[b+1]*u; f32 sh=(A+0.02f)/(A+Bq+0.04f);
            f32 m1=(p>=0?A*PM.G[p*F+f]:0)+C*sh, m2=(q>=0?Bq*PM.G[q*F+f]:0)+C*(1-sh);
            if(p<0&&q<0){m1=m2=1;} EA[t*nb+k]=A;EB[t*nb+k]=Bq;EC[t*nb+k]=C;
            f32 a4=m1*m1*m1*m1,b4=m2*m2*m2*m2; mask[t*nb+k]=(a4+1e-9f)/(a4+b4+2e-9f); } }
}
}
// ---------------------------------------------------------------- fast factorial Viterbi with max-marginals
static inline void trans_step(const f32* D,f32* E,f32* N,int Q,int R,const f32* cv,f32 cj,f32 cb,f32 cd,f32* best){
    // cb: cost 0->voiced, cd: cost voiced->0 ; N(i,j)=max_{i',j'} D(i',j')-c(i',i)-c(j',j)
    for(int i=0;i<Q;i++){ const f32*__restrict d=D+i*Q; f32*__restrict e=E+i*Q; f32 m=-1e18f; for(int j=1;j<Q;j++) m=d[j]>m?d[j]:m;
        e[0]=max(d[0],m-cd); f32 v0=max(d[0]-cb,m-cj); for(int j=1;j<Q;j++)e[j]=v0;
        for(int r=-R;r<=R;r++){ int lo=max(1,1-r),hi=min(Q,Q-r); f32 c=cv[abs(r)]; const f32*__restrict dd=d+r; 
            #pragma GCC ivdep
            for(int j=lo;j<hi;j++){ f32 v=dd[j]-c; e[j]=v>e[j]?v:e[j]; } } }
    for(int j=0;j<Q;j++)best[j]=-1e18f;
    for(int i=1;i<Q;i++){const f32*__restrict e=E+i*Q; for(int j=0;j<Q;j++)best[j]=e[j]>best[j]?e[j]:best[j];}
    for(int j=0;j<Q;j++)N[j]=max(E[j],best[j]-cd);
    for(int i=1;i<Q;i++){ f32*__restrict n=N+i*Q; const f32*__restrict e0=E; for(int j=0;j<Q;j++){f32 v=e0[j]-cb,w=best[j]-cj;n[j]=v>w?v:w;}
        int r0=max(-R,1-i),r1=min(R,Q-1-i); for(int r=r0;r<=r1;r++){ const f32*__restrict e=E+(i+r)*Q; f32 c=cv[abs(r)]; for(int j=0;j<Q;j++){f32 v=e[j]-c;n[j]=v>n[j]?v:n[j];} } }
}
extern "C" {
// Dbuf: T x Q x Q work buffer; mm (optional): T x Q x Q max-marginals (score of best path through state)
f32 fhmm2(const f32* L,int T,int Q,const f32* U1,const f32* U2,int ut,int R,const f32* cv,f32 cj,f32 cb,f32 cd,int32_t* path,f32* Dbuf,f32* mm){
    const int QQ=Q*Q; vector<f32> E(QQ),N(QQ),best(Q),Bk(QQ),Tm(QQ);
    auto add=[&](f32*d,const f32*n,int t){ const f32*u1=U1+(ut?t*Q:0),*u2=U2+(ut?t*Q:0); const f32*l=L+(size_t)t*QQ; for(int i=0;i<Q;i++){f32 u=u1[i];for(int j=0;j<Q;j++)d[i*Q+j]=(n?n[i*Q+j]:0)+l[i*Q+j]+u+u2[j];} };
    for(int i=0;i<Q;i++)for(int j=0;j<Q;j++)N[i*Q+j]=-(i?cb*0.5f:0)-(j?cb*0.5f:0);
    add(Dbuf,N.data(),0);
    for(int t=1;t<T;t++){ trans_step(Dbuf+(size_t)(t-1)*QQ,E.data(),N.data(),Q,R,cv,cj,cb,cd,best.data()); add(Dbuf+(size_t)t*QQ,N.data(),t); }
    const f32*DT=Dbuf+(size_t)(T-1)*QQ; int s=0; for(int k=0;k<QQ;k++)if(DT[k]>DT[s])s=k; f32 sc=DT[s]; int i=s/Q,j=s%Q;
    auto cst=[&](int a,int b)->f32{ if(a==0)return b==0?0:cb; if(b==0)return cd; int d=abs(a-b); return d<=R?min(cv[d],cj):cj; };
    vector<f32> cc(Q);
    for(int t=T-1;t>=0;t--){ path[2*t]=i;path[2*t+1]=j; if(!t)break; const f32*d=Dbuf+(size_t)(t-1)*QQ; for(int b=0;b<Q;b++)cc[b]=cst(b,j); f32 bv=-1e18f;int bi=0,bj=0;
        for(int a=0;a<Q;a++){ f32 ca=cst(a,i); const f32*dd=d+a*Q; f32 m=-1e18f; for(int b=0;b<Q;b++){f32 v=dd[b]-cc[b];m=v>m?v:m;} if(m-ca>bv){bv=m-ca;bi=a;for(int b=0;b<Q;b++)if(dd[b]-cc[b]==m){bj=b;break;}} }
        i=bi;j=bj; }
    if(mm){ fill(Bk.begin(),Bk.end(),0.f);
        for(int t=T-1;t>=0;t--){ const f32*d=Dbuf+(size_t)t*QQ; f32*o=mm+(size_t)t*QQ; for(int k=0;k<QQ;k++)o[k]=d[k]+Bk[k]-sc;
            if(t){ add(Tm.data(),Bk.data(),t); trans_step(Tm.data(),E.data(),Bk.data(),Q,R,cv,cj,cd,cb,best.data()); } } }
    return sc;
}
// faster joint score: product of residual ratios inside each weight group (grp ids per band, gw weights per group)
void pm_full2(const f32* y,int T,const int32_t* grp,const f32* gw,int ng,f32* Sout){
    const int P=PM.P,F=PM.F,B=PM.B,Q=P+1; vector<f32> cyp(B*P),es(B*P),yf(F),pr((size_t)ng*P*P),ps(ng*P);
    for(int t=0;t<T;t++){ const f32* yt=y+t*F; f32*S=Sout+(size_t)t*Q*Q; fill(pr.begin(),pr.end(),1.f); fill(ps.begin(),ps.end(),1.f);
        for(int b=0;b<B;b++){ int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0,s2=0;
            for(int f=lo;f<hi;f++){yf[f]=w[f]*yt[f];s1+=yf[f];s2+=yf[f]*yt[f];} f32 cyy=s2-s1*s1/PM.w1[b]+1e-9f,icy=1.f/cyy;
            for(int p=0;p<P;p++){f32 a=0;const f32*g=&PM.G[p*F];for(int f=lo;f<hi;f++)a+=yf[f]*g[f];cyp[b*P+p]=a-s1*PM.G1[b*P+p]/PM.w1[b];}
            const f32*cq=&PM.cpp[b*P],*yq=&cyp[b*P]; f32*eq=&es[b*P]; f32*pg=&pr[(size_t)grp[b]*P*P],*sg=&ps[grp[b]*P];
            for(int p=0;p<P;p++){f32 c=max(cyp[b*P+p],0.f);eq[p]=c*c/cq[p];sg[p]*=max(0.f,1-eq[p]*icy)+0.02f;}
            for(int p=1;p<P;p++){ const f32*__restrict c=&PM.cpq[((size_t)b*P+p)*P]; f32 cp=cq[p]*1.000001f,yp=yq[p],ep=eq[p]; f32*__restrict s=pg+p*P;
                for(int q=0;q<p;q++){ f32 det=cp*cq[q]-c[q]*c[q]; f32 a=(yp*cq[q]-yq[q]*c[q]),bb=(yq[q]*cp-yp*c[q]); f32 e2=(a*yp+bb*yq[q])/det; f32 e1=ep>eq[q]?ep:eq[q]; f32 e=(a>0&&bb>0)?e2:e1; f32 u=1-e*icy; s[q]*=(u>0?u:0)+0.02f; } } }
        memset(S,0,sizeof(f32)*Q*Q);
        for(int g=0;g<ng;g++){ f32 w=gw[g]; for(int p=0;p<P;p++){S[(p+1)*Q]+=w*logf(ps[g*P+p]); const f32*__restrict a=&pr[(size_t)g*P*P+p*P]; f32*__restrict s=S+(p+1)*Q+1; for(int q=0;q<p;q++)s[q]+=w*logf(a[q]);} }
        for(int p=1;p<Q;p++){ S[p*Q+p]=S[p*Q]; for(int q=0;q<p;q++) S[q*Q+p]=S[p*Q+q]; } }
}
// candidate features: for each frame top NP pairs by max-marginal + NS singles + none
int cand_nfeat(){ return 14+3*12; }
void cand_feats(const f32* y,const f32* lev,int T,int Q,const f32* L,const f32* S,const f32* mm,const f32* fe,int NP,int NS,int32_t* cand,f32* out){
    const int P=PM.P,F=PM.F,B=PM.B,QQ=Q*Q,NC=NP+NS+1,D=14+3*B; vector<f32> cyp(B*P),cyy(B),es(B*P),yf(F),bl(B); vector<pair<f32,int>> v;
    for(int t=0;t<T;t++){ const f32*yt=y+t*F,*m=mm+(size_t)t*QQ,*l=L+(size_t)t*QQ,*s=S+(size_t)t*QQ; f32 bmax=-1e9;
        for(int b=0;b<B;b++){ int lo=PM.lo[b],hi=PM.hi[b]; const f32*w=&PM.W[b*F]; f32 s1=0,s2=0,sl=0; for(int f=lo;f<hi;f++){yf[f]=w[f]*yt[f];s1+=yf[f];s2+=yf[f]*yt[f];sl+=w[f]*lev[t*F+f];}
            cyy[b]=s2-s1*s1/PM.w1[b]+1e-9f; bl[b]=4*log2f(sl/PM.w1[b]+1e-9f); bmax=max(bmax,bl[b]);
            for(int p=0;p<P;p++){f32 a=0;const f32*g=&PM.G[p*F];for(int f=lo;f<hi;f++)a+=yf[f]*g[f];cyp[b*P+p]=a-s1*PM.G1[b*P+p]/PM.w1[b];f32 c=max(cyp[b*P+p],0.f);es[b*P+p]=c*c/PM.cpp[b*P+p];} }
        f32 lm=-1e18f; for(int k=0;k<QQ;k++)lm=max(lm,l[k]);
        int32_t*C=cand+(size_t)t*NC*2; for(int c=0;c<NC;c++)C[2*c]=C[2*c+1]=-1;
        v.clear(); for(int p=2;p<Q-1;p++)for(int q=1;q<p;q++){ f32 a=m[p*Q+q]; if(a<-60)continue; bool ok=a>=m[(p-1)*Q+q]&&a>=m[(p+1)*Q+q]&&a>=m[p*Q+q+1]&&(q<2||a>=m[p*Q+q-1]); if(ok)v.push_back({-a,p*Q+q}); }
        int n=min((int)v.size(),NP); partial_sort(v.begin(),v.begin()+n,v.end()); for(int k=0;k<n;k++){C[2*k]=v[k].second/Q;C[2*k+1]=v[k].second%Q;}
        v.clear(); for(int p=1;p<Q-1;p++){ f32 a=m[p*Q]; if(a<-60)continue; if(a>=m[(p+1)*Q]&&(p<2||a>=m[(p-1)*Q]))v.push_back({-a,p}); }
        n=min((int)v.size(),NS); partial_sort(v.begin(),v.begin()+n,v.end()); for(int k=0;k<n;k++){C[2*(NP+k)]=v[k].second;C[2*(NP+k)+1]=0;}
        C[2*(NC-1)]=0;C[2*(NC-1)+1]=0;
        for(int c=0;c<NC;c++){ int p=C[2*c],q=C[2*c+1]; f32*o=out+((size_t)t*NC+c)*D; if(p<0){for(int k=0;k<D;k++)o[k]=0;continue;}
            o[0]=max(m[p*Q+q],-80.f);o[1]=l[p*Q+q]-lm;o[2]=s[p*Q+q];o[3]=s[p*Q];o[4]=s[q*Q];o[5]=p;o[6]=q;o[7]=p&&q?p-q:-1;o[8]=c<NP?c:(c-NP);o[9]=fe[t];
            f32 ra=0,rw=0; o[10]=max(m[p*Q],-80.f);o[11]=max(m[q*Q],-80.f);o[12]=max(m[0],-80.f);
            for(int b=0;b<B;b++){ f32 r12=1,r1=1,r2=1; if(p){r1=max(0.f,1-es[b*P+p-1]/cyy[b]);} if(q){r2=max(0.f,1-es[b*P+q-1]/cyy[b]);} r12=min(r1,r2);
                if(p&&q){ f32 cp=PM.cpp[b*P+p-1],cq=PM.cpp[b*P+q-1],cc=PM.cpq[((size_t)b*P+p-1)*P+q-1],yp=cyp[b*P+p-1],yq=cyp[b*P+q-1]; f32 det=cp*cq*1.000001f-cc*cc,a=yp*cq-yq*cc,bb=yq*cp-yp*cc; if(a>0&&bb>0){r12=max(0.f,1-(a*yp+bb*yq)/det/cyy[b]); f32 w=exp2f((bl[b]-bmax)*0.25f); ra+=w*log2f(a/bb);rw+=w;} }
                o[14+b]=logf(r12+0.02f);o[14+B+b]=p&&q?logf(r1+0.02f)-o[14+b]:0;o[14+2*B+b]=p&&q?logf(r2+0.02f)-o[14+b]:bl[b]-bmax; }
            o[13]=rw>0?ra/rw:0; } }
}
}
// ---------------------------------------------------------------- context features for the speaker-level mask forest
extern "C" {
int ctx_nfeat(){return 40;}
// S soft mask, H hard oriented mask, cf confidence per frame, act active count, lp log power (dB), pw power, pf oriented pitch (T x 2), lt LTAS difference (K)
void ctx_feats(int T,int K,const f32* S,const f32* H,const f32* cf,const int32_t* act,const f32* lp,const f32* pw,const f32* pf,const f32* lt,const int32_t* fsel,int nf,f32 g0,f32 g1,const f32* ev,const f32* em,f32* out){
    const int D=40; vector<f32> e1(T),e2(T),fm(T); f32 gm=-1e9; vector<f32> cs((size_t)(T+1)*K,0.f),cp((size_t)(T+1)*K,0.f);
    for(int t=0;t<T;t++){ f32 a=1e-12f,b=1e-12f,m=-1e9; for(int k=2;k<K;k++){f32 s=S[t*K+k],p=pw[t*K+k];s=min(max(s,0.f),1.f);a+=s*s*p;b+=(1-s)*(1-s)*p;m=max(m,lp[t*K+k]);} e1[t]=a;e2[t]=b;fm[t]=m;gm=max(gm,m);
        for(int k=0;k<K;k++){f32 p=sqrtf(pw[t*K+k])+1e-9f;cs[(size_t)(t+1)*K+k]=cs[(size_t)t*K+k]+p*S[t*K+k];cp[(size_t)(t+1)*K+k]=cp[(size_t)t*K+k]+p;} }
    vector<f32> l1(T),l2(T); for(int t=0;t<T;t++){l1[t]=10*log10f(e1[t]+1e-7f*powf(10,gm*0.1f));l2[t]=10*log10f(e2[t]+1e-7f*powf(10,gm*0.1f));}
    auto rat=[&](int a,int b){ f32 x=0,y=0; a=max(a,0);b=min(b,T-1); for(int t=a;t<=b;t++){x+=sqrtf(e1[t]);y+=sqrtf(e2[t]);} return (x+1e-9f)/(x+y+2e-9f); };
    auto lvl=[&](const vector<f32>&l,int a,int b){ f32 x=-200; a=max(a,0);b=min(b,T-1); for(int t=a;t<=b;t++)x=max(x,l[t]); return x-gm; };
    for(int s=0;s<nf;s++){ int t=fsel[s]; f32*O=out+(size_t)s*K*D; int a1=max(t-1,0),b1=min(t+1,T-1),a2=max(t-2,0),b2=min(t+2,T-1),a4=max(t-4,0),b4=min(t+4,T-1);
        f32 r0=rat(t,t),r2=rat(t-2,t+2),rp=rat(t-8,t-1),rn=rat(t+1,t+8),lp1=lvl(l1,t-4,t-1),lp2=lvl(l2,t-4,t-1),ln1=lvl(l1,t+1,t+4),ln2=lvl(l2,t+1,t+4);
        // running stats for common amplitude modulation over +-5 frames
        int w0=max(0,t-5),w1=min(T-1,t+5),n=w1-w0+1; f32 m1=0,m2=0;for(int u=w0;u<=w1;u++){m1+=l1[u];m2+=l2[u];}m1/=n;m2/=n;f32 v1=1,v2=1;for(int u=w0;u<=w1;u++){v1+=(l1[u]-m1)*(l1[u]-m1);v2+=(l2[u]-m2)*(l2[u]-m2);}
        vector<f32> mx(K,0),vx(K,1),c1(K,0),c2(K,0); for(int u=w0;u<=w1;u++)for(int k=0;k<K;k++)mx[k]+=max(lp[u*K+k],gm-70)/n; for(int u=w0;u<=w1;u++){f32 d1=l1[u]-m1,d2=l2[u]-m2;for(int k=0;k<K;k++){f32 d=max(lp[u*K+k],gm-70)-mx[k];vx[k]+=d*d;c1[k]+=d*d1;c2[k]+=d*d2;}}
        vector<f32> fs(K+1,0.f),fp(K+1,0.f); for(int k=0;k<K;k++){f32 p=sqrtf(pw[t*K+k])+1e-9f;fs[k+1]=fs[k]+p*S[t*K+k];fp[k+1]=fp[k]+p;}
        for(int k=0;k<K;k++){ f32*q=O+k*D; const f32*St=S+t*K; q[0]=k;q[1]=St[k];q[2]=H[t*K+k];q[3]=cf[t];q[4]=act[t]; q[5]=S[a1*K+k];q[6]=S[b1*K+k];q[7]=S[a2*K+k];q[8]=S[b2*K+k];
            q[9]=(cs[(size_t)(b4+1)*K+k]-cs[(size_t)a4*K+k])/(cp[(size_t)(b4+1)*K+k]-cp[(size_t)a4*K+k]); q[10]=k?St[k-1]:St[k];q[11]=k+1<K?St[k+1]:St[k]; int l=max(0,k-5),h=min(K,k+6); q[12]=(fs[h]-fs[l])/(fp[h]-fp[l]);
            q[13]=r0;q[14]=r2;q[15]=rp;q[16]=rn; q[17]=lp[t*K+k]-fm[t];q[18]=fm[t]-gm;q[19]=lp[a1*K+k]-lp[t*K+k];q[20]=lp[b1*K+k]-lp[t*K+k]; q[21]=lt[k];q[22]=pf[2*t]>0?log2f(pf[2*t]):0;q[23]=pf[2*t+1]>0?log2f(pf[2*t+1]):0;
            q[24]=c1[k]/sqrtf(v1*vx[k]);q[25]=c2[k]/sqrtf(v2*vx[k]); q[26]=lp1;q[27]=lp2;q[28]=ln1;q[29]=ln2; q[30]=cf[a1]; q[31]=cf[b1]; q[32]=g0; q[33]=g1; for(int j=0;j<4;j++)q[34+j]=ev[4*t+j]; q[38]=em[(size_t)2*(t*K+k)]; q[39]=em[(size_t)2*(t*K+k)+1]; } }
}
}
extern "C" {
// batched evidence 0.5*b'(I+L)^-1 b - 0.5*log|I+L| for sums of pairs (j<0: single entry)
void lml_pairs(const f32* L,const f32* b,int R,const int32_t* I,const int32_t* J,int64_t n,f32* out){
    vector<double> A(R*R),x(R);
    for(int64_t k=0;k<n;k++){ const f32*a=L+(size_t)I[k]*R*R,*c=J[k]>=0?L+(size_t)J[k]*R*R:0,*ba=b+(size_t)I[k]*R,*bc=J[k]>=0?b+(size_t)J[k]*R:0;
        for(int i=0;i<R*R;i++)A[i]=a[i]+(c?c[i]:0.f); for(int i=0;i<R;i++){A[i*R+i]+=1;x[i]=ba[i]+(bc?bc[i]:0.f);} double ld=0,q=0;
        for(int i=0;i<R;i++){ double*ai=&A[i*R]; for(int j=0;j<i;j++){ double*aj=&A[j*R]; double s=ai[j]; for(int m=0;m<j;m++)s-=ai[m]*aj[m]; ai[j]=s*aj[j]; } double s=ai[i]; for(int m=0;m<i;m++)s-=ai[m]*ai[m]; s=sqrt(max(s,1e-12)); ld+=log(s); ai[i]=1/s; double y=x[i]; for(int m=0;m<i;m++)y-=ai[m]*x[m]; x[i]=y*ai[i]; q+=x[i]*x[i]; }
        out[k]=0.5*q-ld; }
}
// blend generative score with forest log posteriors spread over neighbouring cells
void rescore(f32* L,int T,int Q,const int32_t* C,const f32* pr,int NC,f32 w1,f32 w2,f32 flo,f32 spread,const f32* g,f32* out){
    const int QQ=Q*Q; f32 lf=logf(flo); vector<f32> A(QQ);
    for(int t=0;t<T;t++){ fill(A.begin(),A.end(),lf); for(int c=0;c<NC;c++){ int p=C[((size_t)t*NC+c)*2],q=C[((size_t)t*NC+c)*2+1]; if(p<0)continue; f32 v=logf(max(pr[(size_t)t*NC+c],flo));
            for(int dp=-1;dp<=1;dp++){ if(dp&&(p==0||p+dp<1||p+dp>=Q))continue; for(int dq=-1;dq<=1;dq++){ if(dq&&(q==0||q+dq<1||q+dq>=Q))continue; f32 u=v-spread*(abs(dp)+abs(dq)); f32&a=A[(p+dp)*Q+q+dq]; a=max(a,u); f32&b=A[(q+dq)*Q+p+dp]; b=max(b,u); } } }
        const f32*l=L+(size_t)t*QQ; f32 m=-1e18f; for(int k=0;k<QQ;k++)m=l[k]>m?l[k]:m; f32*o=out+(size_t)t*QQ; f32 gt=g[t]; for(int k=0;k<QQ;k++)o[k]=gt*(w1*(l[k]-m)+w2*A[k]); }
}
}
