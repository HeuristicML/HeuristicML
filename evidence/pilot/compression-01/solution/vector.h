#pragma once
#include <immintrin.h>
// The normal build uses AVX-512. Pair the lanes for machines with AVX2.
#ifndef __AVX512F__
struct V16 {__m256 a,b;};
inline V16 broad(float x){return {_mm256_set1_ps(x),_mm256_set1_ps(x)};}
inline V16 vload(const float* x){return {_mm256_load_ps(x),_mm256_load_ps(x+8)};}
inline void vstore(float* x,V16 v){_mm256_store_ps(x,v.a);_mm256_store_ps(x+8,v.b);}
inline V16 vabs(V16 x){__m256 z=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));return {_mm256_and_ps(x.a,z),_mm256_and_ps(x.b,z)};}
inline V16 vadd(V16 x,V16 y){return {_mm256_add_ps(x.a,y.a),_mm256_add_ps(x.b,y.b)};}
inline V16 vmax(V16 x,V16 y){return {_mm256_max_ps(x.a,y.a),_mm256_max_ps(x.b,y.b)};}
inline V16 vmad(V16 x,V16 y,V16 z){return {_mm256_fmadd_ps(x.a,y.a,z.a),_mm256_fmadd_ps(x.b,y.b,z.b)};}
inline V16 vnmad(V16 x,V16 y,V16 z){return {_mm256_fnmadd_ps(x.a,y.a,z.a),_mm256_fnmadd_ps(x.b,y.b,z.b)};}
inline float reduce_add(V16 x){
   __m256 s=_mm256_add_ps(x.a,x.b);__m128 y=_mm_add_ps(_mm256_castps256_ps128(s),_mm256_extractf128_ps(s,1));
   y=_mm_add_ps(y,_mm_movehl_ps(y,y));return _mm_cvtss_f32(_mm_add_ss(y,_mm_shuffle_ps(y,y,1)));
}
inline float reduce_max(V16 x,int m=65535){alignas(64) float a[16];vstore(a,x);float z=0;for(int i=0;i<16;i++)if(m&(1<<i))z=std::max(z,a[i]);return z;}
#define __m512 V16
#define _mm512_set1_ps broad
#define _mm512_setzero_ps() broad(0.f)
#define _mm512_store_ps vstore
#define _mm512_load_ps vload
#define _mm512_abs_ps vabs
#define _mm512_max_ps vmax
#define _mm512_add_ps vadd
#define _mm512_fmadd_ps vmad
#define _mm512_fnmadd_ps vnmad
#define _mm512_reduce_add_ps reduce_add
#define _mm512_reduce_max_ps reduce_max
#define _mm512_mask_reduce_max_ps(mask,x) reduce_max(x,mask)
#endif
