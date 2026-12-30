// Fast integer codebook routines for factorial (max-model) spectral search.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <immintrin.h>
#include <omp.h>
typedef uint8_t u8;
#define FW 256   // feature width in bytes (multiple of 64)
extern "C" {

static inline int sad(const u8* a, const u8* b){
  __m512i s=_mm512_setzero_si512();
  for(int f=0;f<FW;f+=64) s=_mm512_add_epi64(s,_mm512_sad_epu8(_mm512_loadu_si512(a+f),_mm512_loadu_si512(b+f)));
  return (int)_mm512_reduce_add_epi64(s);
}
// nearest codeword by L1. X: n x FW, C: K x FW (both contiguous)
void assign_l1(const u8* X, int64_t n, const u8* C, int K, int32_t* idx, int32_t* dist, int nth){
#pragma omp parallel for schedule(dynamic,256) num_threads(nth)
  for(int64_t t=0;t<n;t++){
    const u8* x=X+t*FW; int best=1<<30,bi=0;
    for(int k=0;k<K;k++){ int d=sad(x,C+(size_t)k*FW); if(d<best){best=d;bi=k;} }
    idx[t]=bi; if(dist) dist[t]=best;
  }
}
// top-N nearest codewords by L1
void topn_l1(const u8* X, int64_t n, const u8* C, int K, int N, int32_t* idx, int32_t* dist, int nth){
#pragma omp parallel num_threads(nth)
  {
    std::vector<int64_t> v(K);
#pragma omp for schedule(dynamic,256)
    for(int64_t t=0;t<n;t++){
      const u8* x=X+t*FW;
      for(int k=0;k<K;k++) v[k]=((int64_t)sad(x,C+(size_t)k*FW)<<32)|k;
      std::partial_sort(v.begin(),v.begin()+N,v.end());
      for(int j=0;j<N;j++){ idx[t*N+j]=(int32_t)(v[j]&0xffffffff); dist[t*N+j]=(int32_t)(v[j]>>32);}
    }
  }
}
// Lloyd iterations with L1 assignment, mean update; empty cells reseeded
void kmeans_l1(const u8* X, int64_t n, u8* C, int K, int iters, int seed, double* obj, int nth){
  std::vector<int32_t> idx(n),dist(n);
  std::mt19937 rng(seed);
  for(int it=0;it<iters;it++){
    assign_l1(X,n,C,K,idx.data(),dist.data(),nth);
    std::vector<float> S((size_t)K*FW,0.f); std::vector<int> cnt(K,0);
    double o=0;
    for(int64_t t=0;t<n;t++) {cnt[idx[t]]++; o+=dist[t];}
    obj[it]=o/n;
#pragma omp parallel num_threads(nth)
    {
      int me=omp_get_thread_num(), nt=omp_get_num_threads();
      for(int64_t t=0;t<n;t++){ int k=idx[t]; if(k%nt!=me) continue;
        float* s=&S[(size_t)k*FW]; const u8* x=X+t*FW; for(int f=0;f<FW;f++) s[f]+=x[f]; }
    }
    for(int k=0;k<K;k++){
      u8* c=C+(size_t)k*FW;
      if(cnt[k]==0){ memcpy(c,X+(rng()%n)*FW,FW); continue; }
      float r=1.f/cnt[k];
      for(int f=0;f<FW;f++) c[f]=(u8)std::lrint(S[(size_t)k*FW+f]*r);
    }
  }
}

static inline int scoreA(const u8* y,const u8* c,__m512i cap,int wo){
  __m512i so=_mm512_setzero_si512(), su=so; const __m512i z=_mm512_setzero_si512();
  for(int f=0;f<FW;f+=64){
    __m512i a=_mm512_loadu_si512(y+f), b=_mm512_loadu_si512(c+f);
    so=_mm512_add_epi64(so,_mm512_sad_epu8(_mm512_subs_epu8(b,a),z));
    su=_mm512_add_epi64(su,_mm512_sad_epu8(_mm512_min_epu8(_mm512_subs_epu8(a,b),cap),z));
  }
  return (int)(_mm512_reduce_add_epi64(so)*wo/4+_mm512_reduce_add_epi64(su));
}
static inline int pairD(const __m512i* y,const u8* a,const u8* b,__m512i cap){
  __m512i s=_mm512_setzero_si512(); const __m512i z=s;
  for(int f=0,q=0;f<FW;f+=64,q++){
    __m512i m=_mm512_max_epu8(_mm512_loadu_si512(a+f),_mm512_loadu_si512(b+f));
    __m512i d=_mm512_or_si512(_mm512_subs_epu8(m,y[q]),_mm512_subs_epu8(y[q],m));
    s=_mm512_add_epi64(s,_mm512_sad_epu8(_mm512_min_epu8(d,cap),z));
  }
  return (int)_mm512_reduce_add_epi64(s);
}
static inline int pairD2(const __m512i* y,const u8* a,const u8* b,__m512i cap){
  __m512i s=_mm512_setzero_si512(); const __m512i one=_mm512_set1_epi16(1);
  for(int f=0,q=0;f<FW;f+=64,q++){
    __m512i m=_mm512_max_epu8(_mm512_loadu_si512(a+f),_mm512_loadu_si512(b+f));
    __m512i d=_mm512_min_epu8(_mm512_or_si512(_mm512_subs_epu8(m,y[q]),_mm512_subs_epu8(y[q],m)),cap);
    s=_mm512_add_epi32(s,_mm512_madd_epi16(_mm512_maddubs_epi16(d,d),one));
  }
  return (int)_mm512_reduce_add_epi32(s);
}
static inline int scoreA2(const u8* y,const u8* c,__m512i cap,__m512i cap2,int wo){
  __m512i so=_mm512_setzero_si512(), su=so; const __m512i one=_mm512_set1_epi16(1);
  for(int f=0;f<FW;f+=64){
    __m512i a=_mm512_loadu_si512(y+f), b=_mm512_loadu_si512(c+f);
    __m512i o=_mm512_min_epu8(_mm512_subs_epu8(b,a),cap2), u=_mm512_min_epu8(_mm512_subs_epu8(a,b),cap);
    so=_mm512_add_epi32(so,_mm512_madd_epi16(_mm512_maddubs_epi16(o,o),one));
    su=_mm512_add_epi32(su,_mm512_madd_epi16(_mm512_maddubs_epi16(u,u),one));
  }
  return (int)((int64_t)_mm512_reduce_add_epi32(so)*wo/4+_mm512_reduce_add_epi32(su));
}
// factorial search. Y: T x FW. returns for each frame N best pairs (i<=j) & cost
// M: candidates by single-source score; R: number of anchors for residual search; Q: extra candidates per anchor
void pair_search(const u8* Y,int T,const u8* C,int K,int M,int R,int Q,int capA,int wo,int capD,int N,int l2,
                 int32_t* I,int32_t* J,int32_t* D,int nth){
#pragma omp parallel num_threads(nth)
  {
    std::vector<int64_t> v(K), v2(K); std::vector<int> cand; std::vector<char> in(K);
    u8* B=(u8*)aligned_alloc(64,(size_t)(M+R*Q+8)*FW);
    std::vector<int64_t> heap;
    __m512i cA=_mm512_set1_epi8((char)capA), cD=_mm512_set1_epi8((char)capD);
#pragma omp for schedule(dynamic,4)
    for(int t=0;t<T;t++){
      const u8* y=Y+(size_t)t*FW; __m512i yy[FW/64]; for(int q=0;q<FW/64;q++) yy[q]=_mm512_loadu_si512(y+q*64);
      for(int k=0;k<K;k++) v[k]=((int64_t)(l2?scoreA2(y,C+(size_t)k*FW,cA,cD,wo):scoreA(y,C+(size_t)k*FW,cA,wo))<<32)|k;
      std::nth_element(v.begin(),v.begin()+M,v.end());
      std::sort(v.begin(),v.begin()+M);
      std::fill(in.begin(),in.end(),0); cand.clear();
      for(int m=0;m<M;m++){int k=(int)(v[m]&0xffffffff); in[k]=1; cand.push_back(k);}
      // residual search from strongest anchors
      for(int r=0;r<R;r++){
        const u8* a=C+(size_t)cand[r]*FW;
        for(int k=0;k<K;k++) v2[k]=((int64_t)(l2?pairD2(yy,a,C+(size_t)k*FW,cD):pairD(yy,a,C+(size_t)k*FW,cD))<<32)|k;
        std::nth_element(v2.begin(),v2.begin()+Q,v2.end());
        for(int q=0;q<Q;q++){int k=(int)(v2[q]&0xffffffff); if(!in[k]){in[k]=1;cand.push_back(k);} }
      }
      int m=cand.size();
      for(int a=0;a<m;a++) memcpy(B+(size_t)a*FW,C+(size_t)cand[a]*FW,FW);
      heap.clear(); int64_t thr=INT64_MAX;
      for(int a=0;a<m;a++) for(int b=a;b<m;b++){
        int64_t d=l2?pairD2(yy,B+(size_t)a*FW,B+(size_t)b*FW,cD):pairD(yy,B+(size_t)a*FW,B+(size_t)b*FW,cD);
        if((int)heap.size()<N){ heap.push_back((d<<32)|((int64_t)a<<16)|b); std::push_heap(heap.begin(),heap.end()); if((int)heap.size()==N) thr=heap[0]>>32; }
        else if(d<thr){ std::pop_heap(heap.begin(),heap.end()); heap.back()=(d<<32)|((int64_t)a<<16)|b; std::push_heap(heap.begin(),heap.end()); thr=heap[0]>>32; }
      }
      std::sort_heap(heap.begin(),heap.end());
      for(int n=0;n<N;n++){ int64_t h=heap[n]; I[(size_t)t*N+n]=cand[(h>>16)&0xffff]; J[(size_t)t*N+n]=cand[h&0xffff]; D[(size_t)t*N+n]=(int)(h>>32);}
    }
    free(B);
  }
}

// accumulate soft transition counts and per-group codeword counts. idx/wt: n x N soft assignment of frames
void soft_counts(const int32_t* idx,const float* wt,int N,const int64_t* off,int nu,const int32_t* grp,int G,int K,float* H,float* A,int nth){
#pragma omp parallel num_threads(nth)
  {
    int me=omp_get_thread_num(), nt=omp_get_num_threads();
    for(int u=0;u<nu;u++){
      for(int64_t t=off[u];t<off[u+1];t++) for(int a=0;a<N;a++){
        int i=idx[t*N+a]; if(i%nt!=me) continue; float w=wt[t*N+a];
        H[(size_t)grp[u]*K+i]+=w;
        if(A && t+1<off[u+1]){ float* r=A+(size_t)i*K; for(int b=0;b<N;b++) r[idx[(t+1)*N+b]]+=w*wt[(t+1)*N+b]; }
      }
    }
  }
}
// forward-backward over ordered pairs on a beam. E: T x N emission weights (linear, best=1). r1,r2: K speaker ratios
// A: K x K linear transition ratio  A(i,i')/w(i') (already smoothed). post: T x N x 2 output
double fb_pairs(const int32_t* I,const int32_t* J,const float* E,int T,int N,int K,const float* A,const float* r1,const float* r2,const float* w,float powA,float* post){
  int S=2*N; std::vector<float> al((size_t)T*S),be((size_t)T*S),em((size_t)T*S);
  std::vector<int> ua((size_t)T*S),ub((size_t)T*S),pos(K,-1); std::vector<std::vector<int>> uq(T);
  for(int t=0;t<T;t++){
    auto& q=uq[t];
    auto loc=[&](int k){ if(pos[k]<0){pos[k]=q.size(); q.push_back(k);} return pos[k]; };
    for(int n=0;n<N;n++){ int i=I[(size_t)t*N+n], j=J[(size_t)t*N+n]; int a=loc(i), b=loc(j); size_t o=(size_t)t*S+n;
      ua[o]=a; ub[o]=b; ua[o+N]=b; ub[o+N]=a; float e=E[(size_t)t*N+n]*w[i]*w[j];
      em[o]=e*r1[i]*r2[j]+1e-30f; em[o+N]=e*r1[j]*r2[i]+1e-30f; }
    for(int k:q) pos[k]=-1;
  }
  double ll=0;
  std::vector<std::vector<float>> TR(T);
  for(int t=1;t<T;t++){ auto&p=uq[t-1]; auto&q=uq[t]; TR[t].resize(p.size()*q.size());
    for(size_t a=0;a<p.size();a++){ const float* r=A+(size_t)p[a]*K; float* o=&TR[t][a*q.size()]; for(size_t b=0;b<q.size();b++) o[b]=r[q[b]]; }
    if(powA!=1.f) for(auto&v:TR[t]) v=powf(v,powA);
  }
  auto norm=[&](float* v){ double s=0; for(int k=0;k<S;k++) s+=v[k]; float r=1.0/(s+1e-300); for(int k=0;k<S;k++) v[k]*=r; return s; };
  for(int k=0;k<S;k++) al[k]=em[k];
  ll+=log(norm(&al[0])+1e-300);
  // factored propagation: sum_(i,j) al(i,j) A(i,i')A(j,j') = for each pair; use matrix form via dense local table
  std::vector<float> M1,M2;
  for(int t=1;t<T;t++){
    int P=uq[t-1].size(), Q=uq[t].size(); M1.assign((size_t)P*Q,0.f); // M1[j][i'] = sum_i al(i,j) A(i,i')
    const float* tr=&TR[t][0]; const float* a0=&al[(size_t)(t-1)*S]; size_t o0=(size_t)(t-1)*S, o1=(size_t)t*S;
    for(int k=0;k<S;k++){ float v=a0[k]; if(v<1e-12f) continue; const float* r=tr+(size_t)ua[o0+k]*Q; float* m=&M1[(size_t)ub[o0+k]*Q]; for(int q=0;q<Q;q++) m[q]+=v*r[q]; }
    for(int k=0;k<S;k++){ int ip=ua[o1+k], jp=ub[o1+k]; float s=0; for(int j=0;j<P;j++) s+=M1[(size_t)j*Q+ip]*tr[(size_t)j*Q+jp]; al[o1+k]=s*em[o1+k]; }
    ll+=log(norm(&al[o1])+1e-300);
  }
  for(int k=0;k<S;k++) be[(size_t)(T-1)*S+k]=1.f;
  std::vector<float> g(S);
  for(int t=T-1;t>0;t--){
    int P=uq[t-1].size(), Q=uq[t].size(); M2.assign((size_t)Q*P,0.f); // M2[j'][i] = sum_i' b(i',j') A(i,i')
    const float* tr=&TR[t][0]; size_t o0=(size_t)(t-1)*S, o1=(size_t)t*S;
    std::vector<float> trT((size_t)P*Q); for(int a=0;a<P;a++) for(int b=0;b<Q;b++) trT[(size_t)b*P+a]=tr[(size_t)a*Q+b];
    for(int k=0;k<S;k++) g[k]=be[o1+k]*em[o1+k];
    norm(&g[0]);
    for(int k=0;k<S;k++){ float v=g[k]; if(v<1e-12f) continue; const float* r=&trT[(size_t)ua[o1+k]*P]; float* m=&M2[(size_t)ub[o1+k]*P]; for(int p=0;p<P;p++) m[p]+=v*r[p]; }
    for(int k=0;k<S;k++){ int i=ua[o0+k], j=ub[o0+k]; float s=0; for(int q=0;q<Q;q++) s+=M2[(size_t)q*P+i]*trT[(size_t)q*P+j]; be[o0+k]=s; }
    norm(&be[o0]);
  }
  for(int t=0;t<T;t++){ size_t o=(size_t)t*S; for(int k=0;k<S;k++) g[k]=al[o+k]*be[o+k]; norm(&g[0]);
    for(int n=0;n<N;n++){ post[(size_t)t*N*2+n*2]=g[n]; post[(size_t)t*N*2+n*2+1]=g[N+n]; } }
  return ll;
}
// posterior-mean source spectra & wiener mask from ordered pair posteriors
void pair_masks(const int32_t* I,const int32_t* J,const float* post,int T,int N,const u8* C,const float* tab,float* m,float* e1,float* e2){
  for(int t=0;t<T;t++){
    float *mm=m+(size_t)t*FW,*a1=e1+(size_t)t*FW,*a2=e2+(size_t)t*FW; memset(mm,0,FW*4); memset(a1,0,FW*4); memset(a2,0,FW*4);
    for(int n=0;n<N;n++){ float p=post[(size_t)t*N*2+n*2], q=post[(size_t)t*N*2+n*2+1]; if(p+q<1e-5f) continue;
      const u8* a=C+(size_t)I[(size_t)t*N+n]*FW; const u8* b=C+(size_t)J[(size_t)t*N+n]*FW;
      for(int f=0;f<FW;f++){ float g=tab[255+(int)a[f]-(int)b[f]]; mm[f]+=p*g+q*(1.f-g); a1[f]+=p*a[f]+q*b[f]; a2[f]+=p*b[f]+q*a[f]; } }
  }
}
// log-likelihood of all group pairs. R: K x G ratios (row per codeword); LL: G x G
void pair_ll(const int32_t* I,const int32_t* J,const float* E,int T,int N,int G,const float* R,float eps,float* LL,int nth){
  memset(LL,0,(size_t)G*G*4);
#pragma omp parallel num_threads(nth)
  {
    std::vector<float> L((size_t)G*G,0.f),F((size_t)G*G);
#pragma omp for schedule(dynamic,4)
    for(int t=0;t<T;t++){
      std::fill(F.begin(),F.end(),0.f); float tot=0;
      for(int n=0;n<N;n++){ float e=E[(size_t)t*N+n]; tot+=e; if(e<1e-4f) continue; const float* a=R+(size_t)I[(size_t)t*N+n]*G; const float* b=R+(size_t)J[(size_t)t*N+n]*G;
        for(int g=0;g<G;g++){ float v=e*a[g]; float* f=&F[(size_t)g*G]; for(int h=0;h<G;h++) f[h]+=v*b[h]; } }
      for(int g=0;g<G;g++) for(int h=0;h<=g;h++){ L[(size_t)g*G+h]+=logf((F[(size_t)g*G+h]+F[(size_t)h*G+g])*0.5f/tot+eps); }
    }
#pragma omp critical
    for(size_t k=0;k<L.size();k++) LL[k]+=L[k];
  }
}

// best unordered pair path with orientation continuity. returns oriented path pi,pj and orientation log-odds c[t] between t-1,t
void viterbi_pairs(const int32_t* I,const int32_t* J,const float* E,int T,int N,int K,const float* A,const float* w,int32_t* pi,int32_t* pj,float* c){
  std::vector<float> al(N),nl(N); std::vector<int> bp((size_t)T*N);
  auto lg=[](float v){return logf(v+1e-12f);};
  for(int n=0;n<N;n++) al[n]=lg(E[n]*w[I[n]]*w[J[n]]);
  for(int t=1;t<T;t++){
    const int32_t *i0=I+(size_t)(t-1)*N,*j0=J+(size_t)(t-1)*N,*i1=I+(size_t)t*N,*j1=J+(size_t)t*N;
    for(int n=0;n<N;n++) nl[n]=-1e30f;
    std::vector<int> &B=bp;
    for(int m=0;m<N;m++){ const float *ai=A+(size_t)i0[m]*K,*aj=A+(size_t)j0[m]*K;
      for(int n=0;n<N;n++){ float a=ai[i1[n]]*aj[j1[n]], b=ai[j1[n]]*aj[i1[n]]; float v=al[m]+lg(a>b?a:b); if(v>nl[n]){nl[n]=v;B[(size_t)t*N+n]=m;} } }
    float mx=-1e30f; for(int n=0;n<N;n++){ nl[n]+=lg(E[(size_t)t*N+n]*w[i1[n]]*w[j1[n]]); mx=std::max(mx,nl[n]); }
    for(int n=0;n<N;n++) al[n]=nl[n]-mx;
  }
  int b=std::max_element(al.begin(),al.end())-al.begin(); std::vector<int> q(T);
  for(int t=T-1;t>=0;t--){ q[t]=b; if(t) b=bp[(size_t)t*N+b]; }
  pi[0]=I[q[0]]; pj[0]=J[q[0]]; c[0]=0;
  for(int t=1;t<T;t++){ int i=I[(size_t)t*N+q[t]], j=J[(size_t)t*N+q[t]]; const float *ai=A+(size_t)pi[t-1]*K,*aj=A+(size_t)pj[t-1]*K;
    float a=ai[i]*aj[j], d=ai[j]*aj[i]; if(a>=d){pi[t]=i;pj[t]=j;} else {pi[t]=j;pj[t]=i;} c[t]=fabsf(lg(a)-lg(d)); }
}
// orientation synchronisation: maximise 1/4 d'Md + sum c/2 s_t s_t+1 over signs, many restarts. X: T x d stream differences, M: d x d
double orient_sync(const float* X,int T,int d,const float* M,const float* c,int nstart,int iters,int seed,int32_t* best){
  std::mt19937 rng(seed); double bo=-1e300; std::vector<float> D(d),U(d),a(T); std::vector<int> s(T),bp(T);
  for(int r=0;r<nstart;r++){
    // start: a random contiguous window defines the initial direction
    int len=std::max(8,T/6), st=T>len?rng()%(T-len):0; std::fill(D.begin(),D.end(),0.f);
    for(int t=st;t<std::min(T,st+len);t++) for(int k=0;k<d;k++) D[k]+=X[(size_t)t*d+k];
    float scale=(float)T/len; for(auto&v:D) v*=scale;
    double obj=-1e300;
    for(int it=0;it<iters;it++){
      for(int k=0;k<d;k++){ float v=0; for(int l=0;l<d;l++) v+=M[(size_t)k*d+l]*D[l]; U[k]=0.5f*v; }
      for(int t=0;t<T;t++){ float v=0; for(int k=0;k<d;k++) v+=U[k]*X[(size_t)t*d+k]; a[t]=v; }
      float p=a[0],m=-a[0]; std::vector<int> b1(T),b2(T);
      for(int t=1;t<T;t++){ float h=c[t]*0.5f; float pp=p+h,pm=m-h,mp=p-h,mm=m+h; b1[t]=pp>=pm?1:-1; b2[t]=mp>mm?1:-1; p=std::max(pp,pm)+a[t]; m=std::max(mp,mm)-a[t]; }
      int q=p>=m?1:-1; for(int t=T-1;t>=0;t--){ s[t]=q; if(t) q=q>0?b1[t]:b2[t]; }
      std::fill(D.begin(),D.end(),0.f); for(int t=0;t<T;t++) for(int k=0;k<d;k++) D[k]+=s[t]*X[(size_t)t*d+k];
      double o=0; for(int k=0;k<d;k++){ float v=0; for(int l=0;l<d;l++) v+=M[(size_t)k*d+l]*D[l]; o+=0.25*v*D[k]; }
      for(int t=1;t<T;t++) o+=0.5*c[t]*s[t]*s[t-1];
      if(o<=obj+1e-6) {obj=std::max(obj,o);break;} obj=o;
    }
    if(obj>bo){ bo=obj; for(int t=0;t<T;t++) best[t]=s[t]; }
  }
  return bo;
}

// FHMM pass guided by an external mask: orientation-specific evidence, forward-backward on the beam, posterior mask + posterior spectra
// D: pair costs; M: T x FW mask in [0,1]; om: T x FW evidence weights
void guided_fb(const int32_t* I,const int32_t* J,const int32_t* D,int T,int N0,int N,int K,const u8* C,const float* A,const float* w,const float* tab,
               const float* M,const float* om,float tau,float beta,float* mask,float* e1,float* e2,float* act,const float* Em,int ed,float* xa,float* xb){
  int S=2*N; std::vector<float> al((size_t)T*S),be((size_t)T*S),em((size_t)T*S); std::vector<int> ua((size_t)T*S),ub((size_t)T*S),pos(K,-1); std::vector<std::vector<int>> uq(T);
  std::vector<float> lm(FW),l0(FW);
  for(int t=0;t<T;t++){
    auto& q=uq[t]; auto loc=[&](int k){ if(pos[k]<0){pos[k]=q.size(); q.push_back(k);} return pos[k]; };
    const float* m=M+(size_t)t*FW; const float* o=om+(size_t)t*FW; float c1=0,c0=0;
    for(int f=0;f<FW;f++){ float v=std::min(0.97f,std::max(0.03f,m[f])); float a=logf(v)*o[f],b=logf(1-v)*o[f]; lm[f]=a-b; c0+=b; c1+=a; }
    float mx=-1e30f; std::vector<float> le(S);
    for(int n=0;n<N;n++){ int i=I[(size_t)t*N0+n], j=J[(size_t)t*N0+n]; int a=loc(i), b=loc(j); size_t p=(size_t)t*S+n; ua[p]=a; ub[p]=b; ua[p+N]=b; ub[p+N]=a;
      const u8* x=C+(size_t)i*FW; const u8* z=C+(size_t)j*FW; float g1=0; for(int f=0;f<FW;f++) g1+=lm[f]*tab[255+(int)x[f]-(int)z[f]];
      float base=-(float)(D[(size_t)t*N0+n]-D[(size_t)t*N0])/tau+logf(w[i]*w[j]);
      le[n]=base+beta*(g1+c0); le[n+N]=base+beta*(c1-g1); mx=std::max(mx,std::max(le[n],le[n+N])); }
    for(int k=0;k<S;k++) em[(size_t)t*S+k]=expf(std::max(-60.f,le[k]-mx))+1e-26f;
    for(int k:q) pos[k]=-1;
  }
  std::vector<std::vector<float>> TR(T);
  for(int t=1;t<T;t++){ auto&p=uq[t-1]; auto&q=uq[t]; TR[t].resize(p.size()*q.size()); for(size_t a=0;a<p.size();a++){ const float* r=A+(size_t)p[a]*K; float* o=&TR[t][a*q.size()]; for(size_t b=0;b<q.size();b++) o[b]=r[q[b]]; } }
  auto norm=[&](float* v){ double s=0; for(int k=0;k<S;k++) s+=v[k]; float r=1.0/(s+1e-300); for(int k=0;k<S;k++) v[k]*=r; };
  for(int k=0;k<S;k++) al[k]=em[k]; norm(&al[0]); std::vector<float> M1,M2,g(S),trT;
  for(int t=1;t<T;t++){ int P=uq[t-1].size(), Q=uq[t].size(); M1.assign((size_t)P*Q,0.f); const float* tr=&TR[t][0]; const float* a0=&al[(size_t)(t-1)*S]; size_t o0=(size_t)(t-1)*S,o1=(size_t)t*S;
    for(int k=0;k<S;k++){ float v=a0[k]; if(v<1e-7f) continue; const float* r=tr+(size_t)ua[o0+k]*Q; float* m=&M1[(size_t)ub[o0+k]*Q]; for(int q=0;q<Q;q++) m[q]+=v*r[q]; }
    std::vector<float> X((size_t)Q*P),Y((size_t)Q*P); for(int a=0;a<P;a++) for(int b=0;b<Q;b++){ X[(size_t)b*P+a]=M1[(size_t)a*Q+b]; Y[(size_t)b*P+a]=tr[(size_t)a*Q+b]; }
    for(int k=0;k<S;k++){ if(em[o1+k]<1e-12f){al[o1+k]=0;continue;} const float* x=&X[(size_t)ua[o1+k]*P]; const float* z=&Y[(size_t)ub[o1+k]*P]; float s=0; for(int j=0;j<P;j++) s+=x[j]*z[j]; al[o1+k]=s*em[o1+k]; } norm(&al[o1]); }
  for(int k=0;k<S;k++) be[(size_t)(T-1)*S+k]=1.f;
  for(int t=T-1;t>0;t--){ int P=uq[t-1].size(), Q=uq[t].size(); M2.assign((size_t)Q*P,0.f); const float* tr=&TR[t][0]; size_t o0=(size_t)(t-1)*S,o1=(size_t)t*S; trT.resize((size_t)P*Q); for(int a=0;a<P;a++) for(int b=0;b<Q;b++) trT[(size_t)b*P+a]=tr[(size_t)a*Q+b];
    for(int k=0;k<S;k++) g[k]=be[o1+k]*em[o1+k]; norm(&g[0]);
    for(int k=0;k<S;k++){ float v=g[k]; if(v<1e-7f) continue; const float* r=&trT[(size_t)ua[o1+k]*P]; float* m=&M2[(size_t)ub[o1+k]*P]; for(int p=0;p<P;p++) m[p]+=v*r[p]; }
    std::vector<float> X((size_t)P*Q); for(int q=0;q<Q;q++) for(int p=0;p<P;p++) X[(size_t)p*Q+q]=M2[(size_t)q*P+p];
    for(int k=0;k<S;k++){ if(al[o0+k]<1e-9f){be[o0+k]=0;continue;} const float* x=&X[(size_t)ua[o0+k]*Q]; const float* z=tr+(size_t)ub[o0+k]*Q; float s=0; for(int q=0;q<Q;q++) s+=x[q]*z[q]; be[o0+k]=s; } norm(&be[o0]); }
  for(int t=0;t<T;t++){ size_t o=(size_t)t*S; for(int k=0;k<S;k++) g[k]=al[o+k]*be[o+k]; norm(&g[0]);
    float *mm=mask+(size_t)t*FW,*a1=e1+(size_t)t*FW,*a2=e2+(size_t)t*FW; memset(mm,0,FW*4); memset(a1,0,FW*4); memset(a2,0,FW*4); float ent=0;
    for(int n=0;n<N;n++){ float p=g[n],q=g[n+N]; if(p+q<1e-5f) continue; const u8* a=C+(size_t)I[(size_t)t*N0+n]*FW; const u8* b=C+(size_t)J[(size_t)t*N0+n]*FW; ent+=(p+q)*(p+q);
      for(int f=0;f<FW;f++){ float h=tab[255+(int)a[f]-(int)b[f]]; mm[f]+=p*h+q*(1.f-h); a1[f]+=p*a[f]+q*b[f]; a2[f]+=p*b[f]+q*a[f]; } }
    if(act) act[t]=ent;
    if(Em){ float *u=xa+(size_t)t*ed,*v=xb+(size_t)t*ed; memset(u,0,ed*4); memset(v,0,ed*4); for(int n=0;n<N;n++){ float p=g[n],q=g[n+N]; if(p+q<1e-5f) continue; const float* a=Em+(size_t)I[(size_t)t*N0+n]*ed; const float* b=Em+(size_t)J[(size_t)t*N0+n]*ed; for(int d=0;d<ed;d++){ u[d]+=p*a[d]+q*b[d]; v[d]+=p*b[d]+q*a[d]; } } } }
}
}
