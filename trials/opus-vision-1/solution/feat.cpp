// Dense local descriptor maps, sampling and GMM-statistics pooling (plain signal processing / counting).
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
// indices of entries within `gap` of the maximum; returns count, writes maximum
static inline int near_max(const float* l,int K,float gap,float* mx,int* id){
  float m=l[0]; for(int k=1;k<K;k++) m=l[k]>m?l[k]:m; *mx=m; const float t=m-gap; int c=0; int k=0;
#ifdef __AVX512F__
  const __m512 T=_mm512_set1_ps(t);
  for(;k+16<=K;k+=16){unsigned q=_mm512_cmp_ps_mask(_mm512_loadu_ps(l+k),T,_CMP_GE_OQ); while(q){id[c++]=k+__builtin_ctz(q); q&=q-1;}}
#endif
  for(;k<K;k++) if(l[k]>=t) id[c++]=k;
  return c;
}
typedef float v8 __attribute__((vector_size(32),aligned(4)));
static inline int clampi(int a,int lo,int hi){return a<lo?lo:(a>hi?hi:a);}
extern "C" {
// add 8 soft orientation bins of the spatial derivative of a single channel image
void orient_maps(const float* im,int H,int W,float* out){
  const float S=8.0f/6.28318530718f;
  std::vector<float> mg(W),an(W);
  for(int y=0;y<H;y++){
    const float*u=im+(size_t)clampi(y-1,0,H-1)*W,*d=im+(size_t)clampi(y+1,0,H-1)*W,*c=im+(size_t)y*W;
    float*o=out+(size_t)y*W*8; memset(o,0,sizeof(float)*W*8);
    for(int x=0;x<W;x++){
      float gx=0.5f*(c[x+1<W?x+1:W-1]-c[x>0?x-1:0]),gy=0.5f*(d[x]-u[x]);
      mg[x]=sqrtf(gx*gx+gy*gy); an[x]=atan2f(gy,gx)*S+8.0f;
    }
    for(int x=0;x<W;x++){
      int b=(int)an[x]; float f=an[x]-b; o[x*8+(b&7)]+=mg[x]*(1-f); o[x*8+((b+1)&7)]+=mg[x]*f;
    }
  }
}
// rgb float interleaved HxWx3 -> r,g,b,r2,g2,b2,0,0
void color_maps(const float* im,int H,int W,float* out){
  size_t n=(size_t)H*W;
  for(size_t i=0;i<n;i++){float r=im[3*i],g=im[3*i+1],b=im[3*i+2];float*o=out+8*i;o[0]=r;o[1]=g;o[2]=b;o[3]=r*r;o[4]=g*g;o[5]=b*b;o[6]=0;o[7]=0;}
}
// separable triangular filter with half width c on 8 interleaved channels
void tri_filter(const float* in,int H,int W,int c,float* out){
  int K=2*c-1; std::vector<float> w(K); for(int k=0;k<K;k++) w[k]=(c-std::abs(k-(c-1)))/(float)(c*c);
  std::vector<float> tmp((size_t)H*W*8); std::vector<float> row((size_t)(W+2*c)*8);
  for(int y=0;y<H;y++){
    const float*s=in+(size_t)y*W*8;
    for(int x=-c;x<W+c;x++) memcpy(&row[(size_t)(x+c)*8],s+(size_t)clampi(x,0,W-1)*8,32);
    float*t=&tmp[(size_t)y*W*8];
    for(int x=0;x<W;x++){
      const float*r=&row[(size_t)(x+1)*8]; v8 a=*(const v8*)(r+8*(c-1))*w[c-1],b={0,0,0,0,0,0,0,0};
      int k=0; for(;k+1<c-1;k+=2){a+=(*(const v8*)(r+8*k)+*(const v8*)(r+8*(K-1-k)))*w[k];b+=(*(const v8*)(r+8*(k+1))+*(const v8*)(r+8*(K-2-k)))*w[k+1];}
      for(;k<c-1;k++) a+=(*(const v8*)(r+8*k)+*(const v8*)(r+8*(K-1-k)))*w[k];
      *(v8*)(t+8*x)=a+b;
    }
  }
  for(int y=0;y<H;y++){
    float*o=out+(size_t)y*W*8; memset(o,0,sizeof(float)*W*8);
    for(int k=0;k<K;k++){const float*t=&tmp[(size_t)clampi(y+k-(c-1),0,H-1)*W*8];float a=w[k];for(int x=0;x<W*8;x++)o[x]+=a*t[x];}
  }
}
// sample nx*ny cells spaced c apart, nb leading channels of each cell. desc N x (ny*nx*nb), pos N x 2 (x,y in 0..1)
int sample_desc(const float* m,int H,int W,int c,int nx,int ny,int nb,int stride,float* desc,float* pos){
  int n=0; int h=c/2; int xe=W-h-c*(nx-1), ye=H-h-c*(ny-1);
  for(int y=h;y<ye;y+=stride)for(int x=h;x<xe;x+=stride){
    float*d=desc+(size_t)n*nx*ny*nb;
    for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){memcpy(d,m+((size_t)(y+j*c)*W+(x+i*c))*8,sizeof(float)*nb);d+=nb;}
    pos[2*n]=(x+0.5f*c*(nx-1)+0.5f)/W; pos[2*n+1]=(y+0.5f*c*(ny-1)+0.5f)/H; n++;
  }
  return n;
}
// contrast-aware clipped L2 then root normalisation
void norm_root(float* d,int N,int D,float eps){
  for(int n=0;n<N;n++,d+=D){
    float s=0; for(int i=0;i<D;i++) s+=d[i]*d[i]; s=sqrtf(s); float a=1.0f/(s+1e-9f); float t=0;
    for(int i=0;i<D;i++){float v=d[i]*a; v=v>0.2f?0.2f:v; d[i]=v; t+=v;}
    float g=s/(s+eps)/sqrtf(t+1e-9f);
    for(int i=0;i<D;i++) d[i]=sqrtf(d[i])*g;
  }
}
// cells of (mean rgb, mean sq rgb) -> (mean, std)
void norm_color(float* d,int N,int cells){
  for(int n=0;n<N;n++)for(int c=0;c<cells;c++,d+=6)for(int k=0;k<3;k++){float v=d[3+k]-d[k]*d[k];d[3+k]=2.0f*sqrtf(v>0?v:0);}
}
// soft-assignment statistics. logp N x K unnormalised log densities, reg N region ids
void gmm_stats(const float* X,int N,int D,const float* logp,int K,const int* reg,float* S0,float* S1,float* S2){
  std::vector<float> g(K);
  for(int n=0;n<N;n++){
    const float*lp=logp+(size_t)n*K; float m; int idx[1024]; float gv[1024]; int cnt=near_max(lp,K,5.0f,&m,idx); float s=0;
    for(int q=0;q<cnt;q++){gv[q]=expf(lp[idx[q]]-m);s+=gv[q];}
    const float*x=X+(size_t)n*D; size_t r=(size_t)reg[n]*K;
    for(int q=0;q<cnt;q++){
      float a=gv[q]/s; size_t k=r+idx[q]; S0[k]+=a; float*__restrict u=S1+k*D; float*__restrict v=S2+k*D;
      for(int d=0;d<D;d++){float z=a*x[d];u[d]+=z;v[d]+=z*x[d];}
    }
  }
}

// expectation statistics for a block of samples given unnormalised log densities lp (N x K). hard=1 gives Lloyd counts
void em_accum(const float* X,const float* lp,int N,int D,int K,int hard,int nt,double* n0,double* s1,double* s2,double* ll){
  std::vector<std::vector<float>> P0(nt),P1(nt),P2(nt); std::vector<double> L(nt,0.0); std::vector<std::thread> th;
  for(int t=0;t<nt;t++) th.emplace_back([&,t](){
    P0[t].assign(K,0);P1[t].assign((size_t)K*D,0);P2[t].assign((size_t)K*D,0);
    int a=(int)((long long)N*t/nt),b=(int)((long long)N*(t+1)/nt);
    for(int n=a;n<b;n++){
      const float*x=X+(size_t)n*D,*l=lp+(size_t)n*K; float m; int id[1024]; float g[1024]; int cnt=near_max(l,K,hard?0.0f:6.0f,&m,id); if(hard) cnt=1;
      float s=0; for(int q=0;q<cnt;q++){g[q]=expf(l[id[q]]-m);s+=g[q];}
      L[t]+=m+logf(s);
      for(int q=0;q<cnt;q++){float w=g[q]/s;size_t k=id[q];P0[t][k]+=w;float*__restrict u=&P1[t][k*D];float*__restrict v=&P2[t][k*D];for(int e=0;e<D;e++){float z=w*x[e];u[e]+=z;v[e]+=z*x[e];}}
    }
  });
  for(auto&q:th) q.join();
  for(int t=0;t<nt;t++){for(int k=0;k<K;k++) n0[k]+=P0[t][k]; for(size_t k=0;k<(size_t)K*D;k++){s1[k]+=P1[t][k];s2[k]+=P2[t][k];} *ll+=L[t];}
}
}
