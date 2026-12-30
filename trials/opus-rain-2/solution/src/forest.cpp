// Bagged impurity trees on uint8 features with six cumulative exceedance outputs (weighted Gini), event-level bagging.
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
using std::vector;typedef float f32;
struct Rng{uint64_t s;Rng(uint64_t x):s(x*0x9E3779B97F4A7C15ull+0x1234567){for(int i=0;i<4;i++)next();}uint64_t next(){s^=s<<13;s^=s>>7;s^=s<<17;return s*0x2545F4914F6CDD1Dull;}double u(){return (next()>>11)*(1.0/9007199254740992.0);}int k(int n){return (int)(u()*n);}};
struct Node{int32_t left;uint8_t f,thr;uint16_t d;};
struct Tree{vector<Node>nd;vector<f32>leaf;/*8 per node index via map*/vector<int32_t>lid;vector<uint8_t>bag;int depth;};
struct Forest{vector<Tree>t;int F;};
struct Par{double rlam;int ntree,mtry,maxdepth,minleaf,nthr;double evfrac,sampfrac,shrink;uint64_t seed;f32 lam[8];int F;int64_t N;int nev;};
static inline f32 hs(__m256 v){__m128 a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));a=_mm_hadd_ps(a,a);a=_mm_hadd_ps(a,a);return _mm_cvtss_f32(a);}
static void build(const uint8_t*X,const uint8_t*y,const f32*w,const Par&P,vector<int32_t>&idx,Tree&T,Rng&R){
  struct St{int64_t a,b;int node,d;f32 par[8];};
  const int F=P.F;vector<St>st;alignas(64) f32 one[7][8];
  for(int c=0;c<7;c++)for(int k=0;k<8;k++)one[c][k]=k<6?(c>=k+1):(1.f);
  vector<f32> hv((size_t)P.mtry*256*8+16);f32*H=(f32*)(((uintptr_t)hv.data()+63)&~63ull);
  vector<int> perm(F);for(int i=0;i<F;i++)perm[i]=i;
  __m256 lam=_mm256_loadu_ps(P.lam);
  T.nd.push_back({0,0,255,0});T.lid.push_back(-1);
  St r;r.a=0;r.b=idx.size();r.node=0;r.d=0;
  auto total=[&](int64_t a,int64_t b,f32*o){double s[8]={0};for(int64_t i=a;i<b;i++){int32_t j=idx[i];int c=y[j];double ww=w[j];for(int k=0;k<c&&k<6;k++)s[k]+=ww;s[6]+=ww;}s[7]=(double)(b-a);for(int k=0;k<8;k++)o[k]=(f32)s[k];};
  alignas(32) f32 tot[8];total(r.a,r.b,tot);for(int k=0;k<6;k++)r.par[k]=tot[k]/(tot[6]+1e-9f);
  st.push_back(r);T.depth=0;vector<int32_t> tmp;
  while(!st.empty()){St s=st.back();st.pop_back();int64_t n=s.b-s.a;total(s.a,s.b,tot);
    alignas(32) f32 pv[8]={0};for(int k=0;k<6;k++)pv[k]=(tot[k]+(f32)P.shrink*s.par[k])/(tot[6]+(f32)P.shrink);
    T.depth=std::max(T.depth,s.d);
    int bf=-1,bt=0;
    if(s.d<P.maxdepth&&n>=2*P.minleaf){
      for(int i=0;i<P.mtry;i++){int j=i+R.k(F-i);std::swap(perm[i],perm[j]);}
      int sh=n<3000?2:0,nb=256>>sh;const int mt=P.mtry;
      for(int i=0;i<mt;i++)memset(H+i*2048,0,nb*32);
      for(int64_t i=s.a;i<s.b;i++){int32_t j=idx[i];
        if(i+16<s.b){const char*p=(const char*)(X+(size_t)idx[i+16]*F);_mm_prefetch(p,_MM_HINT_T0);_mm_prefetch(p+64,_MM_HINT_T0);if(F>128)_mm_prefetch(p+128,_MM_HINT_T0);}
        const uint8_t*x=X+(size_t)j*F;__m256 v=_mm256_mul_ps(_mm256_set1_ps(w[j]),_mm256_load_ps(one[y[j]]));v=_mm256_blend_ps(v,_mm256_set1_ps(1.f),0x80);
        for(int q=0;q<mt;q++){f32*h=H+q*2048+(size_t)(x[perm[q]]>>sh)*8;_mm256_store_ps(h,_mm256_add_ps(_mm256_load_ps(h),v));}
      }
      __m256 tv=_mm256_load_ps(tot);f32 base=hs(_mm256_mul_ps(lam,_mm256_mul_ps(tv,tv)))/tot[6];f32 bg=base*(1+1e-6f)+1e-9f;
      for(int q=0;q<mt;q++){__m256 L=_mm256_setzero_ps();const f32*h=H+q*2048;
        for(int b=0;b<nb-1;b++){__m256 hb=_mm256_load_ps(h+b*8);if(h[b*8+7]==0)continue;L=_mm256_add_ps(L,hb);
          alignas(32) f32 l[8];_mm256_store_ps(l,L);if(l[7]<P.minleaf)continue;if(tot[7]-l[7]<P.minleaf)break;
          if(P.nthr>0&&nb==256&&(R.next()&255)>=(uint64_t)P.nthr)continue;
          __m256 Rr=_mm256_sub_ps(tv,L);f32 wl=l[6],wr=tot[6]-wl;if(wl<=0||wr<=0)continue;
          f32 g=hs(_mm256_mul_ps(lam,_mm256_add_ps(_mm256_div_ps(_mm256_mul_ps(L,L),_mm256_set1_ps(wl)),_mm256_div_ps(_mm256_mul_ps(Rr,Rr),_mm256_set1_ps(wr)))));
          if(g>bg){bg=g;bf=perm[q];bt=((b+1)<<sh)-1;}
        }}
    }
    if(bf<0){T.lid[s.node]=(int32_t)(T.leaf.size()/8);for(int k=0;k<8;k++)T.leaf.push_back(k<6?pv[k]:0);T.nd[s.node]={s.node,0,255,(uint16_t)s.d};continue;}
    int64_t a=s.a,b=s.b;
    // stable-ish partition
    tmp.clear();int64_t o=a;for(int64_t i=a;i<b;i++){int32_t j=idx[i];if(i+16<b)_mm_prefetch((const char*)(X+(size_t)idx[i+16]*F+bf),_MM_HINT_T0);if(X[(size_t)j*F+bf]<=bt)idx[o++]=j;else tmp.push_back(j);}
    memcpy(&idx[o],tmp.data(),tmp.size()*4);
    int l=(int)T.nd.size();T.nd.push_back({0,0,255,0});T.nd.push_back({0,0,255,0});T.lid.push_back(-1);T.lid.push_back(-1);
    T.nd[s.node]={l,(uint8_t)bf,(uint8_t)bt,(uint16_t)s.d};
    St A,B;A.a=a;A.b=o;A.node=l;A.d=s.d+1;B.a=o;B.b=b;B.node=l+1;B.d=s.d+1;memcpy(A.par,pv,32);memcpy(B.par,pv,32);
    st.push_back(B);st.push_back(A);
  }
}
extern "C" void* forest_fit(const uint8_t*X,int64_t N,int F,const uint8_t*y,const f32*w,const int32_t*ev,int nev,const double*par,const f32*lam){
  Par P;P.ntree=(int)par[0];P.mtry=(int)par[1];P.maxdepth=(int)par[2];P.minleaf=(int)par[3];P.nthr=(int)par[4];P.evfrac=par[5];P.sampfrac=par[6];P.shrink=par[7];P.seed=(uint64_t)par[8];P.rlam=par[9];
  P.F=F;P.N=N;P.nev=nev;for(int k=0;k<8;k++)P.lam[k]=k<6?lam[k]:0;
  Forest*Fo=new Forest;Fo->F=F;Fo->t.resize(P.ntree);
  #pragma omp parallel for schedule(dynamic,1)
  for(int t=0;t<P.ntree;t++){Rng R(P.seed*1000003ull+t+1);Tree&T=Fo->t[t];T.bag.assign(nev,0);
    vector<int> pe(nev);for(int i=0;i<nev;i++)pe[i]=i;int m=(int)std::lround(P.evfrac*nev);for(int i=0;i<m;i++){int j=i+R.k(nev-i);std::swap(pe[i],pe[j]);T.bag[pe[i]]=1;}
    vector<int32_t> idx;idx.reserve((size_t)(N*P.evfrac*P.sampfrac*1.1)+16);uint64_t cut=(uint64_t)(P.sampfrac*4294967296.0);
    for(int64_t i=0;i<N;i++)if(T.bag[ev[i]]&&(R.next()>>32)<cut)idx.push_back((int32_t)i);
    Par Q=P;if(P.rlam>0)for(int k=0;k<6;k++)Q.lam[k]*=(f32)std::exp(P.rlam*(2*R.u()-1));
    build(X,y,w,Q,idx,T,R);}
  return Fo;
}
// mean leaf vector.  ev!=NULL: only trees for which event ev[i] was out of bag
static void pred_block(const Forest&Fo,const uint8_t*Xb,int n,const int32_t*ev,f32*out){const int F=Fo.F,NT=(int)Fo.t.size();
  alignas(32) f32 acc[2048*8];memset(acc,0,sizeof(f32)*8*n);int cnt[2048]={0};
  for(int t=0;t<NT;t++){const Tree&T=Fo.t[t];const Node*nd=T.nd.data();const int32_t*lid=T.lid.data();const f32*lf=T.leaf.data();const int K=16;
    for(int i=0;i<n;i+=K){int m=std::min(K,n-i);int32_t c[K]={0};
      for(;;){int ch=0;for(int rep=0;rep<4;rep++){for(int j=0;j<m;j++){const Node&q=nd[c[j]];int32_t nx=q.left+(Xb[(size_t)(i+j)*F+q.f]>q.thr);if(rep==3)ch|=nx^c[j];c[j]=nx;}}if(!ch)break;}
      for(int j=0;j<m;j++){if(ev&&T.bag[ev[i+j]])continue;cnt[i+j]++;_mm256_storeu_ps(acc+(i+j)*8,_mm256_add_ps(_mm256_loadu_ps(acc+(i+j)*8),_mm256_loadu_ps(lf+(size_t)lid[c[j]]*8)));}
    }}
  for(int i=0;i<n;i++){f32 s=cnt[i]?1.f/cnt[i]:0.f;for(int k=0;k<6;k++)out[(size_t)i*6+k]=acc[i*8+k]*s;}
}
extern "C" void forest_predict(const void*h,const uint8_t*X,int64_t N,const int32_t*ev,f32*out,int nthreads){
  const Forest&Fo=*(const Forest*)h;const int64_t B=2048;
  if(nthreads<=1){for(int64_t b=0;b<N;b+=B)pred_block(Fo,X+b*Fo.F,(int)std::min(B,N-b),ev?ev+b:nullptr,out+b*6);return;}
  #pragma omp parallel for schedule(dynamic,1) num_threads(nthreads)
  for(int64_t b=0;b<N;b+=B)pred_block(Fo,X+b*Fo.F,(int)std::min(B,N-b),ev?ev+b:nullptr,out+b*6);
}
extern "C" void forest_free(void*h){delete (Forest*)h;}
extern "C" void forest_stats(const void*h,double*o){const Forest&Fo=*(const Forest*)h;double l=0,d=0;for(auto&t:Fo.t){l+=t.leaf.size()/8;d+=t.depth;}o[0]=l/Fo.t.size();o[1]=d/Fo.t.size();}
extern "C" void forest_usage(const void*h,double*o){const Forest&Fo=*(const Forest*)h;for(auto&t:Fo.t)for(size_t i=0;i<t.nd.size();i++)if(t.lid[i]<0)o[t.nd[i].f]+=std::pow(0.6,(double)t.nd[i].d);}
// ---- joint least squares on leaf indicators -------------------------------------------------------------
extern "C" int64_t forest_nleaf(const void*h,int64_t*off){const Forest&Fo=*(const Forest*)h;int64_t s=0;for(size_t t=0;t<Fo.t.size();t++){off[t]=s;s+=Fo.t[t].leaf.size()/8;}off[Fo.t.size()]=s;return s;}
extern "C" void forest_leaves(const void*h,const uint8_t*X,int64_t N,uint16_t*out /*T x N, leaf id within tree*/){
  const Forest&Fo=*(const Forest*)h;const int F=Fo.F,NT=(int)Fo.t.size();const int64_t B=2048;
  #pragma omp parallel for schedule(dynamic,1)
  for(int64_t b0=0;b0<N;b0+=B){int n=(int)std::min(B,N-b0);const uint8_t*Xb=X+b0*F;
    for(int t=0;t<NT;t++){const Tree&T=Fo.t[t];const Node*nd=T.nd.data();const int32_t*lid=T.lid.data();uint16_t*o=out+(size_t)t*N+b0;const int K=16;
      for(int i=0;i<n;i+=K){int m=std::min(K,n-i);int32_t c[K]={0};
        for(;;){int ch=0;for(int rep=0;rep<4;rep++){for(int j=0;j<m;j++){const Node&q=nd[c[j]];int32_t nx=q.left+(Xb[(size_t)(i+j)*F+q.f]>q.thr);if(rep==3)ch|=nx^c[j];c[j]=nx;}}if(!ch)break;}
        for(int j=0;j<m;j++)o[i+j]=(uint16_t)lid[c[j]];}}}
}
// G (P x P, double, lower blocks t1>=t2 filled and mirrored), Bv (P x 6), cnt (P)
extern "C" void leaf_gram(const uint16_t*lf,int64_t N,int NT,const int64_t*off,const uint8_t*y,const f32*w,f32*G,int64_t P,double*Bv,double*cnt){
  vector<std::pair<int,int>> pr;for(int a=0;a<NT;a++)for(int b=0;b<=a;b++)pr.push_back({a,b});
  #pragma omp parallel
  {vector<f32> H;
  #pragma omp for schedule(dynamic,1)
  for(int q=0;q<(int)pr.size();q++){int a=pr[q].first,b=pr[q].second;int64_t na=off[a+1]-off[a],nb=off[b+1]-off[b];const uint16_t*A=lf+(size_t)a*N,*Bq=lf+(size_t)b*N;
    if(a==b){vector<double> dg(na,0.0);for(int64_t i=0;i<N;i++){int64_t p=off[a]+A[i];dg[A[i]]+=w[i];cnt[p]+=1;int c=y[i];for(int k=0;k<c&&k<6;k++)Bv[p*6+k]+=w[i];}for(int64_t x=0;x<na;x++)G[(off[a]+x)*P+off[a]+x]=(f32)dg[x];}
    else{vector<double> D((size_t)na*nb,0.0);H.assign((size_t)na*nb,0.f);int64_t c=0;
      for(int64_t i=0;i<N;i++){H[(size_t)A[i]*nb+Bq[i]]+=w[i];if(++c==(1<<17)){for(size_t z=0;z<H.size();z++)D[z]+=H[z];std::fill(H.begin(),H.end(),0.f);c=0;}}
      for(size_t z=0;z<H.size();z++)D[z]+=H[z];
      for(int64_t x=0;x<na;x++)for(int64_t z=0;z<nb;z++){double v=D[x*nb+z];G[(off[a]+x)*P+off[b]+z]=(f32)v;}}
  }}
  #pragma omp parallel for schedule(dynamic,64)
  for(int64_t i=0;i<P;i++)for(int64_t j=0;j<i;j++)G[j*P+i]=G[i*P+j];
}
extern "C" void forest_set_leaves(void*h,const f32*A/*P x 6, scaled so that mean over trees gives prediction*/){Forest&Fo=*(Forest*)h;size_t p=0;for(auto&t:Fo.t)for(size_t l=0;l<t.leaf.size()/8;l++,p++)for(int k=0;k<6;k++)t.leaf[l*8+k]=A[p*6+k];}
