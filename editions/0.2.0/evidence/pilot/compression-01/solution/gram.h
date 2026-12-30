#pragma once
#include "base.h"
#include <barrier>
#include <thread>

// Direct statistical discrimination.  For a vector X of evidence, class
// orientation Y and reference strength R, accumulate the moments
//       B=sum W(Y,R) X Y, A=sum W(Y,R) X X^t
// for global and conditional populations. Estimate direction/strength by
// regularized least squares, pooling small populations with the global one.
// W is a fixed function; no parameter-dependent reweighting.
#ifndef DIM
#define DIM 128
#endif
#ifndef BIGDIM
#define BIGDIM 128
#endif
constexpr int D=DIM,H=BIGDIM;
constexpr int BATCH=4096,K=2304,L=10;
#ifndef NWORK
#define NWORK 3
#endif
struct alignas(64) Row {
 float x[H];
 float y;
 u16 idx[L];
};

template<int N> struct alignas(64) Moments {
 alignas(64) float b[N],a[N][N];
 u32 n,total,since;
 void decay(){
   for(int i=0;i<N;i++){
     b[i]*=.5f;
     for(int j=i/16*16;j<N;j++)a[i][j]*=.5f;
   }
   n/=2;
 }
 // Each tile of A is a small matrix product. Input rows are prescaled.
 __attribute__((noinline)) void add(const Row* const* p,int count){
   n+=count;total+=count;since+=count;
   for(int k=0;k<count;k++){
     auto &r=*p[k];
     for(int j=0;j<N;j++) b[j]+=r.x[j]*r.y;
   }
   for(int k0=0;k0<count;k0+=512)for(int i=0;i<N;i+=8){
     for(int j=i/16*16;j<N;j+=16){
       __m512 s[8];
       for(auto& v:s)v=_mm512_setzero_ps();
       for(int k=k0;k<min(count,k0+512);k++){
         const float *x=p[k]->x;
         __m512 q=_mm512_load_ps(x+j);
         #pragma GCC unroll 8
         for(int a=0;a<8;a++)s[a]=_mm512_fmadd_ps(_mm512_set1_ps(x[i+a]),q,s[a]);
       }
       for(int k=0;k<8;k++)_mm512_store_ps(a[i+k]+j,_mm512_add_ps(_mm512_load_ps(a[i+k]+j),s[k]));
     }
   }
 }
};
template<int N>
struct Fit {
 alignas(64) float f[N];
 template<int M,int P> __attribute__((noinline)) void solve(const Moments<M> &m,float ridge,const Moments<P>* p,float pseudo){
   alignas(64) float b[N],a[N][N];
   float v=p?pseudo/max(1.f,float(p->n)):0;
   for(int i=0;i<N;i++){
     b[i]=m.b[i]+(p?v*p->b[i]:0);
     for(int j=i/16*16;j<N;j++)a[i][j]=m.a[i][j]+(p?v*p->a[i][j]:0);
     a[i][i]+=ridge;
   }
   for(int i=0;i<N;i++){
     if(a[i][i]<.01f*ridge){memset(f,0,sizeof(f));return;}
     float e=1.f/a[i][i];
     float z=a[i][i];
     b[i]*=e;
     for(int j=i/16*16;j<N;j++)a[i][j]*=e;
     for(int k=i+1;k<N;k++){
       float s=a[i][k]*z;
       b[k]-=b[i]*s;
       for(int j=k/16*16;j<N;j+=16){
         _mm512_store_ps(a[k]+j,_mm512_fnmadd_ps(_mm512_set1_ps(s),_mm512_load_ps(a[i]+j),_mm512_load_ps(a[k]+j)));
       }
     }
   }
   for(int i=N-1;i>=0;i--){
     float sum=0;
     for(int k=i+1;k<N;k++)sum+=a[i][k]*f[k];
     f[i]=clamp(b[i]-sum,-8.f,8.f);
   }
 }
 float score(const float *x)const{
   __m512 sum=_mm512_setzero_ps();
   for(int i=0;i<N;i+=16)sum=_mm512_fmadd_ps(_mm512_load_ps(f+i),_mm512_load_ps(x+i),sum);
   return _mm512_reduce_add_ps(sum);
 }
};
struct Results {

  Fit<D> base,dev[K];
};
// Model fitting can run in parallel with coding.  Use a fixed one-block
// delay and barriers to make coefficients independent of thread timings.
struct Engine {

  Moments<D> small[3],m[K];
  Results cur,out;
  Row buffers[2][BATCH];
  Row *input=buffers[0],*work=buffers[1];
  int n=0,limit=256,count=0,done=0;
  barrier<> start{NWORK+1},stop{NWORK+1};
  thread workers[3];
  void fit(int id){
    const Row* ptr[BATCH];
    auto& bg=small[id];
    for(int i=0;i<count;i++)ptr[i]=work+i;
    if(bg.n>825000)bg.decay();
    bg.add(ptr,count);
    Fit<D> base;
    base.solve(bg,80.f,(Moments<D>*)nullptr,0);
    if(!id)out.base=base;
    static constexpr int job[L]={1,2,1,2,0,2,1,0,0,1};
    for(int j=0;j<L;j++)if(job[j]==id){
      int freq[K]={},ids[K],num=0;
      for(int i=0;i<count;i++){
        int u=work[i].idx[j];
        if(freq[u]++==0)ids[num++]=u;
      }
      int at=0;
      for(int i=0;i<num;i++){int k=ids[i];at+=freq[k];freq[k]=at;}
      for(int i=count-1;i>=0;i--){int k=work[i].idx[j];ptr[--freq[k]]=work+i;}
      for(int i=0;i<num;i++){
         int k=ids[i],len=(i+1<num?freq[ids[i+1]]:count)-freq[k];
         auto& h=m[k];
         if(h.n>195000)h.decay();
         h.add(ptr+freq[k],len);
         if(h.since>=1152){
           h.since=0;auto& f=out.dev[k];
           f.solve(h,52.f,&bg,12000.f);
           for(int k=0;k<D;k++)f.f[k]-=base.f[k];
         }
      }
    }
  }

  void begin(){
    for(int i=0;i<NWORK;i++)workers[i]=thread([&,i](){
      while(true){
        start.arrive_and_wait();if(!count)break;

        for(int j=i;j<3;j+=NWORK)fit(j);

        stop.arrive_and_wait();
      }
    });
  }
  void finish(){
    if(count)stop.arrive_and_wait();
    count=0;start.arrive_and_wait();
    for(int i=0;i<NWORK;i++)workers[i].join();

  }
  void step(){
    if(++n<limit)return;
    if(count){stop.arrive_and_wait();cur=out;done+=count;}
    swap(input,work);count=n;n=0;
    limit=done<4096?256:done<32768?1024:BATCH;
    start.arrive_and_wait();
  }
} eng;
