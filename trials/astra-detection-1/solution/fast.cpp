#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
extern "C" int byteops(){return 1;}
// Int8 (signed) dot products using the byte dot product instruction.
// Blocked for forming kernel matrices.
#include <immintrin.h>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <omp.h>
using namespace std;
using Q=int8_t;
constexpr int KC=2048, MR=10, NR=32;
static inline __m512i dp(__m512i accum,__m512i a,__m512i b){
   asm("vpdpbusd %2, %1, %0" : "+v" (accum) : "v"(a), "v"(b));
   return accum;
}
static __attribute__((noinline)) void micro(const Q* __restrict a,const Q* __restrict b,int32_t* __restrict c,
                  int k,int ldc){
    __m512i acc[MR][2];
    #pragma GCC unroll 16
    for(int i=0;i<MR;i++)for(int j=0;j<2;j++)acc[i][j]=_mm512_setzero_si512();
    for(int h=0;h<k;h+=4){
        __m512i b0=_mm512_loadu_si512(b+h*NR),b1=_mm512_loadu_si512(b+h*NR+64);
        #pragma GCC unroll 16
        for(int i=0;i<MR;i++){
            auto u=_mm512_set1_epi32(*(int32_t*)(a+i*4+h*MR));
            acc[i][0] =dp(acc[i][0],b0,u);
            acc[i][1] =dp(acc[i][1],b1,u);
        }
    }
    #pragma GCC unroll 16
    for(int i=0;i<MR;i++) for(int j=0;j<2;j++){
        auto p=c+i*ldc+j*16;
        _mm512_storeu_si512(p,_mm512_add_epi32(_mm512_loadu_si512(p),acc[i][j]));
    }
}
// Transpose/pack 32 rows with unsigned offset
static void pack(const Q* a,int lda,Q* b,int k){
    for(int h=0;h<k;h+=64){
        for(int i=0;i<NR;i++){
            auto x=(const uint32_t*)(a+i*lda+h);
            for(int j=0;j<16;j++) *(uint32_t*)(b+h*NR+i*4+NR*j*4)=x[j]^0x80808080;
        }
    }
}
constexpr int MC=160,NC=224;
// n_pad multiple of 160, m_pad multiple 32
static void dots(int n,int m,int d,const Q* a,int lda,const Q* b,int ldb,int32_t* c,int ldc,bool sym){
   assert(d%64==0 && ldc%NR==0);
   int np=(n+MC-1)/MC*MC,mp=(m+NR-1)/NR*NR;
   vector<Q> A(np*KC); vector<Q> Bv(mp*KC+64); Q*B=Bv.data()+(64-((uintptr_t)Bv.data()&63));
   vector<int32_t> corr(np,0);
   #pragma omp parallel
   {
   for(int u=0;u<d;u+=KC){
       int k=min(KC,d-u);
       #pragma omp for schedule(static)
       for(int i=0;i<np;i++){
         auto ai=A.data()+i*k;
         if(i<n){
            memcpy(ai,a+int64_t(i)*lda+u,k);
            __m512i sum=_mm512_setzero_si512();
            for(int h=0;h<k;h+=64)sum=_mm512_dpbusd_epi32(sum,_mm512_set1_epi8(1),_mm512_loadu_si512(ai+h));
            corr[i]+=_mm512_reduce_add_epi32(sum)*128;
         }else memset(ai,0,k);
       }
       #pragma omp for schedule(static)
       for(int j=0;j<mp;j+=NR){
          if(sym)pack(A.data()+j*k,k,B+j*k,k);
          else if(j+NR<=m)pack(b+int64_t(j)*ldb+u,ldb,B+j*k,k);
          else{
             alignas(64) Q tmp[NR*KC];memset(tmp,0,k*NR);
             for(int i=j;i<m;i++)memcpy(tmp+(i-j)*k,b+int64_t(i)*ldb+u,k);
             pack(tmp,k,B+j*k,k);
          }
       }
       #pragma omp for schedule(static)
       for(int i=0;i<np;i+=MR){
          auto p=A.data()+i*k;
          alignas(64) uint32_t t[MR*KC/4];
          for(int h=0;h<k;h+=64){
             for(int j=0;j<MR;j++) for(int r=0;r<16;r++)t[(h/4+r)*MR+j]=*(uint32_t*)(p+j*k+h+4*r);
          }
          memcpy(p,t,k*MR);
       }
       #pragma omp for collapse(2) schedule(dynamic)
       for(int j=0;j<mp;j+=NC)for(int i=0;i<np;i+=MC){
           if(sym && i+MC<=j)continue;
           int end=min(j+NC,mp);
           for(int y=j;y<end;y+=NR){
              if(sym&&i+MC<=y)break;
              for(int x=i;x<i+MC;x+=MR)
                 micro(A.data()+x*k,B+y*k,c+int64_t(x)*ldc+y,k,ldc);
           }
       }
   }
   #pragma omp for
   for(int i=0;i<n;i++){
      uint32_t *p=(uint32_t*)(c+int64_t(i)*ldc);
      for(int j=0;j<(sym?i+1:m);j++)p[j]-=corr[i];
   }
   }
}
extern "C" void gram(int n,int m,int d,const Q* a,int lda,const Q* b,int ldb,void* c,int ldc){
   dots(n,m,d,a,lda,b,ldb,(int32_t*)c,ldc,a==b&&n==m);
}
// Small matrix times a large prepacked bank of classifiers.
// The unsigned argument in the mixed-sign dot product is the descriptor.
extern "C" void small(int n,int d,int m,const Q* x,int ldx,const Q* weights,const int* off,int* result){
  // weights: (m/32,d/4,32,4); x in chunks of kc/4
  alignas(64) Q A[MC*KC];
  for(int i=0;i<n;i++)memcpy(result+i*m,off,m*4);
  for(int t=0;t<d;t+=KC){
     int k=min(KC,d-t);
     for(int i=0;i<n;i+=MC){
       int r=min(MC,n-i);
       for(int h=0;h<r;h++)for(int j=0;j<k;j+=64){
          auto z=_mm512_loadu_si512(x+(i+h)*ldx+t+j);
          _mm512_storeu_si512(A+h*k+j,_mm512_xor_si512(z,_mm512_set1_epi32(0x80808080)));
       }
       if(r%MR)memset(A+r*k,0,(MR-r%MR)*k);
       for(int j=0;j<m;j+=32){
          for(int h=0;h<r;h+=MR){
             auto c=result+(i+h)*m+j;
             auto a=A+h*k;
             auto b=weights+j*d+t*NR;
             __m512i acc[MR][2];
             #pragma GCC unroll 16
             for(int i=0;i<MR;i++)for(int j=0;j<2;j++)acc[i][j]=_mm512_setzero_si512();
             for(int h=0;h<k;h+=4){
                __m512i b0=_mm512_loadu_si512(b+h*NR),b1=_mm512_loadu_si512(b+h*NR+64);
                #pragma GCC unroll 16
                for(int i=0;i<MR;i++){
                    auto u=_mm512_set1_epi32(*(int32_t*)(a+i*k+h));
                    acc[i][0] =dp(acc[i][0],u,b0);
                    acc[i][1] =dp(acc[i][1],u,b1);
                }
             }
             #pragma GCC unroll 16
             for(int i=0;i<MR;i++) for(int j=0;j<2;j++){
                auto p=c+i*m+j*16;
                _mm512_storeu_si512(p,_mm512_add_epi32(_mm512_loadu_si512(p),acc[i][j]));
             }
          }
       }
     }
  }
}

#else
// On a different CPU use tiled floating-point BLAS instead (learn.py).
extern "C" int byteops(){return 0;}
#endif
