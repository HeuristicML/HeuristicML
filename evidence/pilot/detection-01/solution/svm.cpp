#include "base.h"
// Linear SVM by decomposition of the dual QP. Each 1-variable subproblem
// is solved in closed form (maximizing a parabola on an interval).
namespace svm {
extern "C" void fit(int d,const byteu*x,const int*idx,int n,const float*target,const float*cost,
 const int*perm,const float*mu,float scale,float*of,float*alp,int epochs,float bias,float ridge,int seed){
 mt19937 rng(seed);
 vector<byteu> store;
 if(perm)store.resize(size_t(n)*d);
 vector<const byteu*> v(n);
 vector<float> q(n),a(n),c(n),w(d);
 vector<int> order(n);iota(order.begin(),order.end(),0);
 float t=0;
 for(int i=0;i<n;i++){
  int j=idx?idx[i]:i;
  const byteu*z=x+(long)(j<0?~j:j)*d;
  if(perm){
   byteu*p=store.data()+size_t(d)*i;
   if(j<0){for(int k=0;k<d;k++)p[k]=z[perm[k]];}
   else memcpy(p,z,d);
   z=p;
  }
  v[i]=z;float f=0;
  #pragma omp simd reduction(+:f)
  for(int k=0;k<d;k++) f+=sqr(z[k]-mu[k]);
  q[i]=f*(scale*scale)+bias*bias;
  c[i]=1.f/(q[i]+ridge/cost[i]);
 }
 vector<int> act=order;
 for(int e=0;e<epochs;e++){
  if(e==epochs-2||e%7==0)act=order;
  shuffle(act.begin(),act.end(),rng);int ne=0;
  for(int j=0;j<(int)act.size();j++){
   int i=act[j];const byteu*z=v[i];float f=0;
   #pragma omp simd reduction(+:f)
   for(int k=0;k<d;k++) f+=(z[k]-mu[k])*w[k];
   float y=target[i];
   // margin contribution from the rest, with the i'th example removed
   float margin=(f*scale+bias*t)*y-q[i]*a[i];
   float b=min(cost[i],max(0.f,(1.f-margin)*c[i]));
   if((b<=0&&margin>1.03f)||(b==cost[i]&&1.f-margin-b/c[i]>.03f)){
    if(e<1)act[ne++]=i;
   }else act[ne++]=i;
   if(abs(b-a[i])<.00008f)continue;
   float h=(b-a[i])*y;
   t+=bias*h;h*=scale;
   #pragma omp simd
   for(int k=0;k<d;k++) w[k]+=h*(z[k]-mu[k]);
   a[i]=b;
  }
  act.resize(ne);
 }
 for(int k=0;k<d;k++)of[k]=w[k];of[d]=t*bias;
 if(alp)copy(a.begin(),a.end(),alp);
}
// packed quantized classifier weights; matrix of windows times many classifiers
extern "C" void pack(int d,int m,const float* mu,float scale,const float*W,bytes*p,float*cal){
 int b=(m+31)/32;memset(p,0,size_t(d)*32*b);
 for(int j=0;j<m;j++){
  const float*w=W+j*(d+1);float a=1.e-10f;
  for(int k=0;k<d;k++)a=max(a,fabsf(w[k]));
  float s=127.f/a,iv=scale/s,bias=w[d];
  for(int k=0;k<d;k++){
   int q=lrintf(w[k]*s);
   p[(j/32)*d*32+(k&~3)*32+(j%32)*4+(k&3)]=q;
   bias-=mu[k]*q*iv;
  }
  cal[j*2]=iv;cal[j*2+1]=bias;
 }
}
#ifdef __AVX512VNNI__
template<int N>
__attribute__((noinline)) static void block(int d,const byteu*x,const bytes*w,int K,int32_t* y,int m,bool first){
 __m512i a[N],b[N];
 #pragma GCC unroll 16
 for(int i=0;i<N;i++)a[i]=b[i]=_mm512_setzero_si512();
 for(int k=0;k<K;k+=4){
  auto u=_mm512_loadu_si512(w+k*32),v=_mm512_loadu_si512(w+k*32+64);
  #pragma GCC unroll 16
  for(int i=0;i<N;i++){
   auto z=_mm512_set1_epi32(*(const int*)(x+i*d+k));
   a[i]=_mm512_dpbusd_epi32(a[i],z,u);b[i]=_mm512_dpbusd_epi32(b[i],z,v);
  }
 }
 #pragma GCC unroll 16
 for(int i=0;i<N;i++){
  if(!first){a[i]=_mm512_add_epi32(a[i],_mm512_loadu_si512(y+i*m));b[i]=_mm512_add_epi32(b[i],_mm512_loadu_si512(y+i*m+16));}
  _mm512_storeu_si512(y+i*m,a[i]);_mm512_storeu_si512(y+i*m+16,b[i]);
 }
}
#endif
extern "C" void mat(int d,int m,const bytes*p,const float*cal,int n,const byteu* x,float*out){
 constexpr int B=128;
 alignas(64) int32_t t[B*32];
 for(int l=0;l<n;l+=B)for(int j=0;j<m;j+=32){
  int R=min(B,n-l);const byteu*u=x+size_t(d)*l;
#ifdef __AVX512VNNI__
  const int step=6144;
  for(int k=0;k<d;k+=step){
   int h=min(step,d-k);int i=0;
   for(;i+8<=R;i+=8)block<8>(d,u+i*d+k,p+j*d+32*k,h,t+i*32,32,k==0);
   for(;i<R;i++)block<1>(d,u+i*d+k,p+j*d+32*k,h,t+i*32,32,k==0);
  }
#else
  fill(t,t+B*32,0);
  for(int i=0;i<R;i++)for(int k=0;k<d;k++)for(int r=0;r<32;r++) t[i*32+r]+=u[i*d+k]*p[j*d+(k&~3)*32+r*4+(k&3)];
#endif
  for(int i=0;i<R;i++)for(int s=0;s<min(32,m-j);s++)out[size_t(l+i)*m+j+s]=float(t[i*32+s])*cal[(j+s)*2]+cal[(j+s)*2+1];
 }
}
}
namespace svm {
extern "C" void matparts(int d,int m,const bytes*p,const float*cal,int n,const byteu*x,float*out,int groups,const int*length,const float*shift){
 constexpr int B=128;
 alignas(64) int32_t t[B*32];
 for(int l=0;l<n;l+=B)for(int j=0;j<m;j+=32){
  int R=min(B,n-l);const byteu*u=x+size_t(d)*l;
  int start=0;
  for(int g=0;g<groups;g++){
   int end=start+length[g];
#ifdef __AVX512VNNI__
   const int step=6144;
   for(int k=start;k<end;k+=step){
    int h=min(step,end-k);int i=0;
    for(;i+8<=R;i+=8)block<8>(d,u+i*d+k,p+j*d+32*k,h,t+i*32,32,k==start);
    for(;i<R;i++)block<1>(d,u+i*d+k,p+j*d+32*k,h,t+i*32,32,k==start);
   }
#else
   fill(t,t+B*32,0);
   for(int i=0;i<R;i++)for(int k=start;k<end;k++)for(int r=0;r<32;r++) t[i*32+r]+=u[i*d+k]*p[j*d+(k&~3)*32+r*4+(k&3)];
#endif
   for(int i=0;i<R;i++)for(int s=0;s<min(32,m-j);s++){
    float*o=out+size_t(l+i)*(groups+1)*m+j+s;
    float f=float(t[i*32+s])*cal[(j+s)*2];
    o[0]=(g?o[0]:cal[2*(j+s)+1])+f;
    o[(g+1)*m]=f-shift[g*m+j+s];
   }
   start=end;
  }
 }
}
}
