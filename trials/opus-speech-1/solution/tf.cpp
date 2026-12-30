// Time-frequency features (pitch salience, comb, profile) and bagged regression trees (histogram variance splits)
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <omp.h>
#include <immintrin.h>
typedef uint8_t u8;
#define NB 256
#define NP 126
static const float HZ=8000.f/512.f;
static float cand_f0(int p){ return 65.f*expf(0.015f*p); }
extern "C" {
int n_cand(){return NP;}
// y: T x NB log power (dB, floored). H: local-envelope-removed spectrum
static void whiten(const float* y,int T,float* H){
  std::vector<float> c(NB+1);
  for(int t=0;t<T;t++){ const float* a=y+(size_t)t*NB; float* h=H+(size_t)t*NB; c[0]=0; for(int f=0;f<NB;f++) c[f+1]=c[f]+a[f];
    for(int f=0;f<NB;f++){ int lo=std::max(0,f-9),hi=std::min(NB,f+10); float v=a[f]-(c[hi]-c[lo])/(hi-lo); h[f]=std::max(-12.f,std::min(12.f,v)); } }
}
struct Comb{ int n; int b[40]; float fr[40]; float w[40]; float norm; };
static std::vector<Comb> make_combs(){
  std::vector<Comb> C(NP);
  for(int p=0;p<NP;p++){ float f0=cand_f0(p); Comb&c=C[p]; c.n=0; float s=0; for(int h=1;h<=30&&h*f0<2200.f;h++){ float x=h*f0/HZ; int b=(int)x; c.b[c.n]=b; c.fr[c.n]=x-b; float w=powf(0.88f,h-1); if(h*f0>1500) w*=0.6f; c.w[c.n]=w; s+=w*w; c.n++; } c.norm=1.f/sqrtf(s); }
  return C;
}
static const std::vector<Comb>& combs(){ static std::vector<Comb> C=make_combs(); return C; }
// salience: T x NP
void salience(const float* y,int T,float* S){
  std::vector<float> H((size_t)T*NB); whiten(y,T,&H[0]); const auto& C=combs();
  for(int t=0;t<T;t++){ const float* h=&H[(size_t)t*NB]; float* s=S+(size_t)t*NP;
    for(int p=0;p<NP;p++){ const Comb&c=C[p]; float v=0; for(int k=0;k<c.n;k++) v+=c.w[k]*(h[c.b[k]]*(1-c.fr[k])+h[c.b[k]+1]*c.fr[k]); s[p]=v*c.norm; } }
}
// Viterbi pitch path with log-F0 prior (mean lm in candidate index units, sd)
void pitch_path(const float* S,int T,float mean,float sd,float lam,float smooth,int32_t* path){
  std::vector<float> a(NP),b(NP); std::vector<int16_t> bp((size_t)T*NP); std::vector<float> pr(NP);
  for(int p=0;p<NP;p++){ float z=(p-mean)/sd; pr[p]=-lam*std::min(z*z,16.f); }
  for(int p=0;p<NP;p++) a[p]=S[p]+pr[p];
  const int R=8;
  for(int t=1;t<T;t++){ float g=-1e30f; int gi=0; for(int p=0;p<NP;p++) if(a[p]>g){g=a[p];gi=p;}
    for(int p=0;p<NP;p++){ float m=g-smooth*R*1.5f; int mi=gi; for(int q=std::max(0,p-R);q<=std::min(NP-1,p+R);q++){ float v=a[q]-smooth*fabsf((float)(p-q)); if(v>m){m=v;mi=q;} } b[p]=m+S[(size_t)t*NP+p]+pr[p]; bp[(size_t)t*NP+p]=mi; }
    std::swap(a,b); }
  int p=std::max_element(a.begin(),a.end())-a.begin(); for(int t=T-1;t>=0;t--){ path[t]=p; if(t) p=bp[(size_t)t*NP+p]; }
}
#define NF0 66
#define NF1 32
int n_feat(int stage){ return stage?NF0+NF1:NF0; }
// prof: 2 x (NB+1): LTAS in dB then mean F0 candidate index. prev: optional T x NB previous mask (speaker 1), prev2 second mask
void tf_features(const float* y,int T,const float* prof,const float* prev,const float* prev2,const u8* actv,float* F){
  float* wr=F;
  const auto& C=combs(); int NF=prev?NF0+NF1:NF0;
  std::vector<float> H((size_t)T*NB),S((size_t)T*NP); whiten(y,T,&H[0]); salience(y,T,&S[0]);
  std::vector<int32_t> p1(T),p2(T);
  const float *l1=prof,*l2=prof+NB+1; float m1=l1[NB],m2=l2[NB];
  pitch_path(&S[0],T,m1,11.f,3.f,0.8f,&p1[0]); pitch_path(&S[0],T,m2,11.f,3.f,0.8f,&p2[0]);
  std::vector<float> fe(T),be((size_t)T*4),e1(T),e2(T);
  const int be0[5]={2,32,64,128,250};
  std::vector<float> pw((size_t)T*NB); for(size_t k=0;k<pw.size();k++) pw[k]=powf(10.f,y[k]*0.1f);
  for(int t=0;t<T;t++){ const float* a=&pw[(size_t)t*NB]; float s=0; for(int b=0;b<4;b++){ float v=0; for(int f=be0[b];f<be0[b+1];f++) v+=a[f]; s+=v; be[t*4+b]=10*log10f(v+1e-3f);} fe[t]=10*log10f(s+1e-3f);
    // envelope similarity with the two long-term spectra (over loud bins)
    float d1=0,d2=0,wt=1e-3f; for(int f=2;f<250;f++){ float w=std::max(0.f,y[(size_t)t*NB+f]+5.f); d1+=w*(y[(size_t)t*NB+f]-l1[f]); d2+=w*(y[(size_t)t*NB+f]-l2[f]); wt+=w; } e1[t]=d1/wt; e2[t]=d2/wt; }
  std::vector<float> ld(NB+1,0.f),lb(NB); for(int f=0;f<NB;f++) ld[f+1]=ld[f]+l1[f]-l2[f]; for(int f=0;f<NB;f++){ int lo=std::max(0,f-12),hi=std::min(NB,f+13); lb[f]=(ld[hi]-ld[lo])/(hi-lo); }
  std::vector<float> fm,fw;
  if(prev){ fm.assign(T,0.f); fw.assign(T,0.f); for(int t=0;t<T;t++){ float a=0,b=1e-3f; for(int f=2;f<250;f++){ float w=pw[(size_t)t*NB+f]; a+=w*prev[(size_t)t*NB+f]; b+=w; } fm[t]=a/b; fw[t]=b; } }
  // utterance-level evidence from the previous mask: pitch attribution, non-local band matches, smoothed masks
  std::vector<float> PA(NP,0.f),PB(NP,0.f),nl,nw,mt,mb,mb2;
  std::vector<int> qpA; std::vector<float> qsA;
  if(prev){
    const float cl=0.02f; qpA.resize((size_t)T*NB); qsA.resize((size_t)T*NB);
    std::vector<float> qs(NB); std::vector<int> qp(NB); std::vector<double> A(NP,0.),B(NP,0.);
    for(int t=0;t<T;t++){ const float* s=&S[(size_t)t*NP]; std::fill(qs.begin(),qs.end(),-20.f); std::fill(qp.begin(),qp.end(),0);
      for(int p=0;p<NP;p++){ float f0=cand_f0(p),v=s[p]; for(int h=1;h*f0<2200.f;h++){ int b=(int)lrintf(h*f0/HZ); for(int q=b-1;q<=b+1;q++) if(q>=0&&q<NB){ float vv=q==b?v:v-1.5f; if(vv>qs[q]){qs[q]=vv;qp[q]=p;} } } }
      for(int f=4;f<140;f++) if(qs[f]>5.f){ float w=sqrtf(pw[(size_t)t*NB+f])*(qs[f]-5.f); A[qp[f]]+=w*prev[(size_t)t*NB+f]; B[qp[f]]+=w; } }
    double tot=1e-6; for(double v:B) tot+=v;
    for(int p=0;p<NP;p++){ double a=0,b=0; for(int q=std::max(0,p-9);q<=std::min(NP-1,p+9);q++){ double k=exp(-0.5*(p-q)*(p-q)/9.0); a+=k*A[q]; b+=k*B[q]; } PA[p]=(a+0.5*cl*tot)/(b+cl*tot); PB[p]=log10(b/tot+1e-4); }
    nl.assign((size_t)T*NB,0.5f); nw.assign((size_t)T*8,0.f);
    static const int bd[9]={2,16,32,48,68,96,128,184,250}; const int KN=8;
    std::vector<float> em((size_t)T*NB); for(size_t k=0;k<em.size();k++) em[k]=sqrtf(pw[k]);
    std::vector<float> D(T); std::vector<std::pair<float,int>> o(T);
    for(int b=0;b<8;b++){ int f0=bd[b],f1=bd[b+1],n=f1-f0; std::vector<float> V((size_t)T*n); std::vector<float> mu(T);
      for(int t=0;t<T;t++){ float m=0; for(int f=f0;f<f1;f++) m+=y[(size_t)t*NB+f]; mu[t]=m/n; for(int f=f0;f<f1;f++) V[(size_t)t*n+f-f0]=H[(size_t)t*NB+f]; }
      for(int t=0;t<T;t++){ const float* v=&V[(size_t)t*n];
        for(int u=0;u<T;u++){ const float* z=&V[(size_t)u*n]; float d=0; for(int k=0;k<n;k++) d+=(v[k]-z[k])*(v[k]-z[k]); float g=mu[t]-mu[u]; D[u]=d/n+0.25f*g*g; }
        int c=0; for(int u=0;u<T;u++) if(abs(u-t)>4) o[c++]={D[u],u}; int kn=std::min(KN,c); if(kn<2) continue;
        std::partial_sort(o.begin(),o.begin()+kn,o.begin()+c); float h=0.5f*(o[kn-1].first+o[0].first)+1.f; nw[t*8+b]=o[0].first;
        for(int f=f0;f<f1;f++){ float a=0,q=1e-3f; for(int k=0;k<kn;k++){ int u=o[k].second; float w=expf(-(o[k].first-o[0].first)/h)*em[(size_t)u*NB+f]; a+=w*prev[(size_t)u*NB+f]; q+=w; } nl[(size_t)t*NB+f]=a/q; } } }
    mt.assign((size_t)T*NB,0.5f); mb=mt; mb2=mt;
    for(int f=0;f<NB;f++){ std::vector<double> a(T+1,0.),b(T+1,0.); for(int t=0;t<T;t++){ double w=pw[(size_t)t*NB+f]+1e-3; a[t+1]=a[t]+w*prev[(size_t)t*NB+f]; b[t+1]=b[t]+w; } for(int t=0;t<T;t++){ int lo=std::max(0,t-6),hi=std::min(T,t+7); mt[(size_t)t*NB+f]=(a[hi]-a[lo])/(b[hi]-b[lo]); } }
    for(int t=0;t<T;t++){ std::vector<double> a(NB+1,0.),b(NB+1,0.); for(int f=0;f<NB;f++){ double w=pw[(size_t)t*NB+f]+1e-3; a[f+1]=a[f]+w*prev[(size_t)t*NB+f]; b[f+1]=b[f]+w; } for(int f=0;f<NB;f++){ int lo=std::max(0,f-10),hi=std::min(NB,f+11); mb[(size_t)t*NB+f]=(a[hi]-a[lo])/(b[hi]-b[lo]); lo=std::max(0,f-32); hi=std::min(NB,f+33); mb2[(size_t)t*NB+f]=(a[hi]-a[lo])/(b[hi]-b[lo]); } }
  }
  static const int off[20][2]={{0,1},{0,-1},{0,2},{0,-2},{0,4},{0,-4},{0,8},{0,-8},{1,0},{-1,0},{2,0},{-2,0},{4,0},{-4,0},{8,0},{-8,0},{1,1},{1,-1},{-1,1},{-1,-1}};
  std::vector<float> qs(NB),qr((size_t)3*NB); std::vector<int> qp(NB);
  std::vector<float> hm(NP);
  for(int t=0;t<T;t++){
    const float* s=&S[(size_t)t*NP]; const float* yy=y+(size_t)t*NB;
    std::fill(qs.begin(),qs.end(),-20.f); std::fill(qr.begin(),qr.end(),-20.f); std::fill(qp.begin(),qp.end(),0);
    int b1=0; for(int p=1;p<NP;p++) if(s[p]>s[b1]) b1=p;
    int b2=-1; for(int p=0;p<NP;p++){ if(abs(p-b1)<7||abs(abs(p-b1)-46)<4) continue; if(b2<0||s[p]>s[b2]) b2=p; }
    for(int p=0;p<NP;p++){ float f0=cand_f0(p); int r=f0<125?0:f0<200?1:2; float v=s[p]; for(int h=1;h*f0<3900.f;h++){ int b=(int)lrintf(h*f0/HZ); for(int q=b-1;q<=b+1;q++) if(q>=0&&q<NB){ float vv=q==b?v:v-1.5f; if(vv>qs[q]){qs[q]=vv;qp[q]=p;} if(vv>qr[r*NB+q]) qr[r*NB+q]=vv; } } }
    if(prev){ for(int p=0;p<NP;p++){ const Comb&c=C[p]; float a=0,b=1e-3f; for(int k=0;k<c.n;k++){ int q=(int)lrintf(c.b[k]+c.fr[k]); float w=sqrtf(pw[(size_t)t*NB+q]); a+=w*prev[(size_t)t*NB+q]; b+=w; } hm[p]=a/b; } }
    float f1=cand_f0(b1),f2=cand_f0(b2),g1=cand_f0(p1[t]),g2=cand_f0(p2[t]);
    for(int f=0;f<NB;f++){
      if(!actv[(size_t)t*NB+f]) continue; float* o=wr; wr+=NF; float L0=yy[f]; int k=0; float hz=f*HZ;
      o[k++]=f; o[k++]=L0; o[k++]=H[(size_t)t*NB+f];
      for(int q=0;q<20;q++){ int tt=std::min(T-1,std::max(0,t+off[q][0])), ff=std::min(NB-1,std::max(0,f+off[q][1])); o[k++]=y[(size_t)tt*NB+ff]-L0; }
      o[k++]=fe[t]; for(int b=0;b<4;b++) o[k++]=be[t*4+b]-fe[t];
      o[k++]=fe[std::min(T-1,t+2)]-fe[t]; o[k++]=fe[std::max(0,t-2)]-fe[t]; o[k++]=fe[std::min(T-1,t+5)]-fe[t]; o[k++]=fe[std::max(0,t-5)]-fe[t];
      o[k++]=qp[f]; o[k++]=qs[f]; o[k++]=qr[f]-qs[f]; o[k++]=qr[NB+f]-qs[f]; o[k++]=qr[2*NB+f]-qs[f];
      o[k++]=b1; o[k++]=s[b1]; o[k++]=b2; o[k++]=s[b2];
      o[k++]=cosf(6.2831853f*hz/f1); o[k++]=cosf(6.2831853f*hz/f2);
      o[k++]=m1; o[k++]=m2; o[k++]=m1-m2; o[k++]=qp[f]-m1; o[k++]=qp[f]-m2; o[k++]=fabsf(qp[f]-m1)-fabsf(qp[f]-m2);
      float c1=cosf(6.2831853f*hz/g1),c2=cosf(6.2831853f*hz/g2);
      o[k++]=p1[t]-m1; o[k++]=p2[t]-m2; o[k++]=s[p1[t]]; o[k++]=s[p2[t]]; o[k++]=s[p1[t]]-s[p2[t]]; o[k++]=c1; o[k++]=c2; o[k++]=c1-c2; o[k++]=p1[t]-p2[t];
      o[k++]=l1[f]-l2[f]; o[k++]=L0-l1[f]; o[k++]=L0-l2[f]; o[k++]=lb[f]; o[k++]=e1[t]-e2[t]; o[k++]=e1[t];
      while(k<NF0) o[k++]=0;
      if(prev){ const float* P=prev; auto g=[&](int dt,int df){ int tt=std::min(T-1,std::max(0,t+dt)), ff=std::min(NB-1,std::max(0,f+df)); return P[(size_t)tt*NB+ff]; };
        float pv=g(0,0); o[k++]=pv; o[k++]=g(0,1); o[k++]=g(0,-1); o[k++]=0.5f*(g(0,3)+g(0,-3)); o[k++]=g(1,0); o[k++]=g(-1,0); o[k++]=g(3,0); o[k++]=g(-3,0);
        o[k++]=fm[t]; o[k++]=fm[std::min(T-1,t+2)]; o[k++]=fm[std::max(0,t-2)]; o[k++]=hm[qp[f]]; o[k++]=hm[p1[t]]; o[k++]=hm[p2[t]]; o[k++]=hm[b1]; o[k++]=hm[b2];
        o[k++]=prev2?prev2[(size_t)t*NB+f]:0.f; 
        float a=0,b=1e-3f; for(int tt=std::max(0,t-6);tt<=std::min(T-1,t+6);tt++){a+=fm[tt]*fw[tt]; b+=fw[tt];} o[k++]=a/b;
        static const int bix[9]={2,16,32,48,68,96,128,184,250}; int bb=0; while(bb<7&&f>=bix[bb+1]) bb++;
        o[k++]=PA[qp[f]]; o[k++]=PB[qp[f]]; o[k++]=PA[b1]; o[k++]=PA[b2]; o[k++]=nl[(size_t)t*NB+f]; o[k++]=nw[t*8+bb]; o[k++]=mt[(size_t)t*NB+f]; o[k++]=mb[(size_t)t*NB+f]; o[k++]=mb2[(size_t)t*NB+f];
        { float a=0,b=1e-3f; for(int bnd=0;bnd<8;bnd++){} for(int ff=std::max(0,f-24);ff<std::min(NB,f+25);ff++){ float w=pw[(size_t)t*NB+ff]; a+=w*nl[(size_t)t*NB+ff]; b+=w; } o[k++]=a/b; }
        while(k<NF) o[k++]=0; }
    }
  }
}
// ---- bagged regression trees ----
struct Node{ int32_t left; uint8_t feat,thr; uint16_t pad; float val; };
int64_t train_tree(const u8* X,const float* y,const float* w,int64_t n,int NF,int mtry,int maxdepth,int minleaf,float frac,int seed,Node* out,int64_t cap){
  std::mt19937 rng(seed); std::vector<int32_t> id; id.reserve(n*frac*1.1); std::uniform_real_distribution<float> U(0,1);
  for(int64_t i=0;i<n;i++) if(U(rng)<frac) id.push_back(i);
  struct Job{int64_t a,b;int node,depth;}; std::vector<Job> st; int64_t nn=1; st.push_back({0,(int64_t)id.size(),0,0});
  std::vector<int> fs(NF); for(int i=0;i<NF;i++) fs[i]=i;
  std::vector<float> h((size_t)NF*64*3); std::vector<int32_t> tmp(id.size());
  while(!st.empty()){
    Job j=st.back(); st.pop_back(); double sw=0,sy=0; for(int64_t k=j.a;k<j.b;k++){ int i=id[k]; sw+=w[i]; sy+=(double)w[i]*y[i]; }
    Node& nd=out[j.node]; nd.val=sy/(sw+1e-12); nd.left=-1; nd.feat=0; nd.thr=0;
    int64_t m=j.b-j.a; if(j.depth>=maxdepth||m<2*minleaf||nn+2>cap) continue;
    for(int q=0;q<mtry;q++){ int r=q+rng()%(NF-q); std::swap(fs[q],fs[r]); }
    std::fill(h.begin(),h.begin()+(size_t)mtry*64*3,0.f);
    for(int64_t k=j.a;k<j.b;k++){ if(k+12<j.b){ const char*p=(const char*)(X+(size_t)id[k+12]*NF); _mm_prefetch(p,_MM_HINT_T0); _mm_prefetch(p+64,_MM_HINT_T0);} int i=id[k]; const u8* x=X+(size_t)i*NF; float wi=w[i],wy=wi*y[i]; for(int q=0;q<mtry;q++){ float* g=&h[((size_t)q*64+x[fs[q]])*3]; g[0]+=wi; g[1]+=wy; g[2]+=1.f; } }
    double base=sy*sy/(sw+1e-12),bg=1e-7*sw; int bf=-1,bt=0;
    for(int q=0;q<mtry;q++){ double a=0,b=0,c=0; const float* g=&h[(size_t)q*64*3]; for(int v=0;v<63;v++){ a+=g[v*3]; b+=g[v*3+1]; c+=g[v*3+2]; if(c<minleaf) continue; if(m-c<minleaf) break; double ga=b*b/(a+1e-12)+(sy-b)*(sy-b)/(sw-a+1e-12)-base; if(ga>bg){bg=ga;bf=fs[q];bt=v;} } }
    if(bf<0) continue;
    int64_t l=j.a,r=0; for(int64_t k=j.a;k<j.b;k++){ int i=id[k]; if(X[(size_t)i*NF+bf]<=bt) id[l++]=i; else tmp[r++]=i; } memcpy(&id[l],&tmp[0],r*4);
    nd.left=nn; nd.feat=bf; nd.thr=bt; st.push_back({j.a,l,(int)nn,j.depth+1}); st.push_back({l,j.b,(int)nn+1,j.depth+1}); nn+=2;
  }
  return nn;
}
void train_forest(const u8* X,const float* y,const float* w,int64_t n,int NF,int nt,int mtry,int maxdepth,int minleaf,float frac,int seed,Node* out,int64_t cap,int64_t* sizes,int nth){
#pragma omp parallel for schedule(dynamic,1) num_threads(nth)
  for(int k=0;k<nt;k++) sizes[k]=train_tree(X,y,w,n,NF,mtry,maxdepth,minleaf,frac,seed+k,out+(size_t)k*cap,cap);
}
// quantise float features with per-feature edges (63 ascending edges -> code = number of edges below v)
void quantise(const float* F,int64_t n,int NF,const float* edges,u8* X){
  std::vector<float> E((size_t)NF*64,INFINITY); for(int k=0;k<NF;k++) memcpy(&E[(size_t)k*64],edges+(size_t)k*63,63*4);
#ifdef __AVX512F__
  for(int64_t i=0;i<n;i++) for(int k=0;k<NF;k++){ const float* e=&E[(size_t)k*64]; __m512 v=_mm512_set1_ps(F[i*NF+k]); int c=0;
    for(int q=0;q<64;q+=16) c+=_mm_popcnt_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(e+q),v,_CMP_LT_OQ)); X[i*NF+k]=c; }
#else
  for(int64_t i=0;i<n;i++) for(int k=0;k<NF;k++){ const float* e=&E[(size_t)k*64]; float v=F[i*NF+k]; int c=0; for(int q=0;q<64;q++) c+=e[q]<v; X[i*NF+k]=c; }
#endif
}
#ifdef __AVX512F__
// n samples; node = {int left; u8 feat; u8 thr; u16 pad; float val} (12 bytes)
void predict_forest(const u8* X,int64_t n,int NF,const Node* nodes,const int64_t* start,int nt,float* out){
  const int G=4; // 4 interleaved groups of 16
  std::vector<u8> pad; const u8* X0=X; (void)X0;
  for(int64_t i=0;i<n;i+=16*G){ int m=(int)std::min<int64_t>(16*G,n-i); alignas(64) int base[16*G]; for(int b=0;b<16*G;b++) base[b]=(b<m?b:0)*NF; const u8* xb=X+(size_t)i*NF;
    __m512 acc[G]; for(int g=0;g<G;g++) acc[g]=_mm512_setzero_ps(); __m512i bs[G]; for(int g=0;g<G;g++) bs[g]=_mm512_load_si512(base+16*g);
    for(int k=0;k<nt;k++){ const char* N=(const char*)(nodes+start[k]); __m512i c[G]; __mmask16 al[G]; for(int g=0;g<G;g++){c[g]=_mm512_setzero_si512(); al[g]=0xffff;}
      const __m512i three=_mm512_set1_epi32(3), ff=_mm512_set1_epi32(255), one=_mm512_set1_epi32(1); unsigned any=1;
      while(any){ any=0; for(int g=0;g<G;g++){ if(!al[g]) continue; __m512i ix=_mm512_mullo_epi32(c[g],three);
          __m512i l=_mm512_mask_i32gather_epi32(_mm512_set1_epi32(-1),al[g],ix,N,4); al[g]=_mm512_cmpge_epi32_mask(l,_mm512_setzero_si512()); if(!al[g]) continue;
          __m512i ft=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),al[g],ix,N+4,4); __m512i fe=_mm512_and_si512(ft,ff), th=_mm512_and_si512(_mm512_srli_epi32(ft,8),ff);
          __m512i xv=_mm512_and_si512(_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),al[g],_mm512_add_epi32(bs[g],fe),xb,1),ff);
          __mmask16 gt=_mm512_cmpgt_epi32_mask(xv,th); c[g]=_mm512_mask_mov_epi32(c[g],al[g],_mm512_mask_add_epi32(l,gt,l,one)); any=1; } }
      for(int g=0;g<G;g++) acc[g]=_mm512_add_ps(acc[g],_mm512_i32gather_ps(_mm512_mullo_epi32(c[g],three),N+8,4)); }
    alignas(64) float r[16*G]; for(int g=0;g<G;g++) _mm512_store_ps(r+16*g,acc[g]); for(int b=0;b<m;b++) out[i+b]=r[b]/nt; }
}
#else
void predict_forest(const u8* X,int64_t n,int NF,const Node* nodes,const int64_t* start,int nt,float* out){
  const int B=16; 
  for(int64_t i=0;i<n;i+=B){ int m=std::min<int64_t>(B,n-i); float acc[B]={0};
    for(int k=0;k<nt;k++){ const Node* N=nodes+start[k]; int c[B]; for(int b=0;b<m;b++) c[b]=0; bool any=true;
      while(any){ any=false; for(int b=0;b<m;b++){ const Node& q=N[c[b]]; if(q.left>=0){ c[b]=q.left+(X[(size_t)(i+b)*NF+q.feat]>q.thr); any=true; } } }
      for(int b=0;b<m;b++) acc[b]+=N[c[b]].val; }
    for(int b=0;b<m;b++) out[i+b]=acc[b]/nt; }
}
#endif

void fill_inactive(float* m,const u8* act,const float* y,int T){
  std::vector<double> a((size_t)(T+1)*(NB+1),0.),b((size_t)(T+1)*(NB+1),0.); int R=NB+1;
  for(int t=0;t<T;t++) for(int f=0;f<NB;f++){ double w=act[(size_t)t*NB+f]?1.0:0.0; size_t o=(size_t)(t+1)*R+f+1; a[o]=w*m[(size_t)t*NB+f]+a[o-1]+a[o-R]-a[o-R-1]; b[o]=w+b[o-1]+b[o-R]-b[o-R-1]; }
  for(int t=0;t<T;t++) for(int f=0;f<NB;f++) if(!act[(size_t)t*NB+f]){ int t0=std::max(0,t-3),t1=std::min(T,t+4),f0=std::max(0,f-7),f1=std::min(NB,f+8); auto q=[&](std::vector<double>&c){return c[(size_t)t1*R+f1]-c[(size_t)t0*R+f1]-c[(size_t)t1*R+f0]+c[(size_t)t0*R+f0];}; double n=q(b); m[(size_t)t*NB+f]=(q(a)+0.5)/(n+1.0); }
}
}
