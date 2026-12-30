#include "base.h"
// SVM in adaptive prototype spaces. Use sliced inverse regression (means
// within rank strata) to construct a visual dictionary, expanding the span
// at each level. All fitting in this span is by a joint primal-dual
// interior-point method for the box QP, with Cholesky factorization.
extern "C" void cblas_dsyrk64_(int,int,int,int64_t,int64_t,double,const double*,int64_t,double,double*,int64_t);
namespace rankfit {
// Primal model f = sum_j theta[j] * prototype[j], with regularized bias.
// The original dual QP has 0<=a<=cost and diagonal penalty D=ridge/cost.
// For this subspace, the equations with lower/upper multipliers u,v are
//   R theta = Z' a,   Z theta + D a - 1 = u - v,
//   a*u = 0,   (cost-a)*v = 0.
// Approach complementarity from the strict interior, solving all these
// equations simultaneously. Eliminate da,du,dv so each solve only factors
// a (#prototypes+1)-dimensional matrix. No individual dual optimizations.
struct System {
 int n,m,k;
 // Z: signed responses of the samples to basis templates, bias first.
 // R: regularizer = Gram matrix of the (nonorthogonal) templates.
 vector<float> Z,R;vector<double> work,tmp;
 vector<double> a,u,v,lo,hi,iv,da,du,dv,theta,h,L,b;
 const float*cost;
 double ridge;
 System(int n,int m,const float*c,double r):n(n),m(m),k(1),Z(n*m),R(m*m),work(n*m),tmp(m*m),a(n),u(n,1),v(n,1),lo(n),hi(n),iv(n),da(n),du(n),dv(n),theta(m),h(n),L(m*m),b(m),cost(c),ridge(r){
  R[0]=1; for(int i=0;i<n;i++)a[i]=.5*c[i];
 }
 // Factor R + Z' diag(iv) Z. The diagonal iv is the reciprocal
 // of the dual curvature plus the two slack/multiplier ratios.
 void factor(){
  for(int i=0;i<n;i++){
   iv[i]=1./(ridge/cost[i]+u[i]/a[i]+v[i]/(cost[i]-a[i]));
   double s=sqrt(iv[i]);
   #pragma omp simd
   for(int j=0;j<k;j++)work[i*k+j]=s*Z[i*m+j];
  }
  cblas_dsyrk64_(101,122,112,k,n,1.f,work.data(),k,0.f,tmp.data(),k);
  for(int i=0;i<k;i++)for(int j=0;j<=i;j++){
   double f=double(tmp[i*k+j])+R[i*m+j];
   #pragma omp simd reduction(-:f)
   for(int t=0;t<j;t++)f-=L[i*k+t]*L[j*k+t];
   L[i*k+j]=i==j?sqrt(max(f,1.e-7)):f/L[j*k+j];
  }
 }
 // Solve the coupled linearized primal-dual equations, first an affine
 // predictor, then the centering/corrector using the same factorization.
 double solve(double tau,bool correct){
  fill_n(b.begin(),k,0.);
  for(int i=0;i<n;i++){
   double p=correct?(tau-da[i]*du[i])/a[i]:0.,q=correct?(tau+da[i]*dv[i])/(cost[i]-a[i]):0.;
   lo[i]=p;hi[i]=q;
   h[i]=1.-ridge/cost[i]*a[i]+p-q;
   double w=a[i]+iv[i]*h[i];
   #pragma omp simd
   for(int j=0;j<k;j++)b[j]+=w*Z[i*m+j];
  }
  for(int i=0;i<k;i++){
   double x=b[i];
   for(int j=0;j<i;j++)x-=L[i*k+j]*b[j];
   b[i]=x/L[i*k+i];
  }
  for(int i=k-1;i>=0;i--){
   b[i]/=L[i*k+i];
   for(int j=0;j<i;j++)b[j]-=L[i*k+j]*b[i];
  }
  double lim=1.;
  for(int i=0;i<n;i++){
   double z=0;
   #pragma omp simd reduction(+:z)
   for(int j=0;j<k;j++)z+=Z[i*m+j]*b[j];
   da[i]=iv[i]*(h[i]-z);
   du[i]=lo[i]-u[i]*(1.+da[i]/a[i]);
   dv[i]=hi[i]-v[i]*(1.-da[i]/(cost[i]-a[i]));
   lim=max(lim,max(max(-da[i]/a[i],da[i]/(cost[i]-a[i])),max(-du[i]/u[i],-dv[i]/v[i])));
  }
  return 1./lim;
 }
 double gap(double t=0){
  double z=0;
  for(int i=0;i<n;i++){
   double y=a[i]+t*da[i];z+=y*(u[i]+t*du[i])+(cost[i]-y)*(v[i]+t*dv[i]);
  }
  return z/(2.*n);
 }
 void fit(bool last){
  // Infeasible interior start; each discriminant is fitted afresh.
  for(int i=0;i<n;i++){a[i]=.5*cost[i];u[i]=v[i]=1.;}
  fill_n(theta.begin(),k,0.);
  double mu=gap(),left=1.;int j=0;
  for(;j<17;j++){
   factor();double t=solve(0,false);
   double z=clamp(gap(t)/mu,.01,.98);
   // Dampen the second-order correction for very short affine steps.
   if(t<.35)for(int i=0;i<n;i++)da[i]*=t/.35;
   double f=.994*solve(mu*z*z*z,true);
   // Fraction-to-boundary f is strictly feasible; floors below are
   // only roundoff guards for the divisions in the KKT systems.
   for(int i=0;i<n;i++){
    a[i]=clamp(a[i]+f*da[i],1.e-13,cost[i]-1.e-13);
    u[i]=max(1.e-13,u[i]+f*du[i]);v[i]=max(1.e-13,v[i]+f*dv[i]);
   }
   for(int i=0;i<k;i++)theta[i]=theta[i]*(1.-f)+b[i]*f;
   mu=gap();left*=1-f;
   if(mu<(last?.00000080:.000040)&&left<.0002)break;
  }
 }
 float margin(int i){
  double z=0;
  #pragma omp simd reduction(+:z)
  for(int j=0;j<k;j++)z+=Z[i*m+j]*theta[j];
  return z;
 }
};
#ifdef __AVX512VNNI__
// Project onto up to 16 quantized dictionary elements in a single pass.
template<int N>
static inline void project(const byteu**rows,int at,int d,const bytes*wt,int k,int m,const float*t,const float*u,const float*y,float*out){
 __m512i a[N];
 #pragma GCC unroll 16
 for(int j=0;j<N;j++)a[j]=_mm512_setzero_si512();
 for(int i=0;i<d;i+=4){
  auto w=_mm512_loadu_si512(wt+i*16);
  #pragma GCC unroll 16
  for(int j=0;j<N;j++){
   auto x=_mm512_set1_epi32(*(const int*)(rows[at+j]+i));
   a[j]=_mm512_dpbusd_epi32(a[j],x,w);
  }
 }
 auto T=_mm512_loadu_ps(t),U=_mm512_loadu_ps(u);
 for(int j=0;j<N;j++){
  auto z=_mm512_mul_ps(_mm512_set1_ps(y[at+j]),_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[j]),T,U));
  _mm512_mask_storeu_ps(out+(at+j)*m,(1<<k)-1,z);
 }
}
#endif
// Both HOG and Fisher examples use the same code. Negative indices denote
// examples with their feature indices permuted by reflection, as before.
extern "C" void fit(int d,const byteu*x,const int*idx,int n,const float*target,const float*cost,
 const int*perm,const float*mu,float scale,float*of,float*alp,int levels,float bias,float ridge,int bins){
 vector<byteu> store;
 if(perm)store.resize(size_t(n)*d);
 vector<const byteu*> v(n);
 int np=0;
 for(int i=0;i<n;i++){
  int j=idx?idx[i]:i;np+=target[i]>0;
  const byteu*z=x+(long)(j<0?~j:j)*d;
  if(perm){
   byteu*p=store.data()+size_t(d)*i;
   if(j<0){for(int k=0;k<d;k++)p[k]=z[perm[k]];}
   else memcpy(p,z,d);
   z=p;
  }
  v[i]=z;
 }
 int m=(2*bins-2)*levels+3;
 System sys(n,m,cost,ridge);
 vector<float> B((m-1)*d),means(2*d),rank(n),gram(16*m);
 vector<bytes> pack(d*16);
 vector<int> order(n),sum(d);iota(order.begin(),order.end(),0);
 for(int i=0;i<n;i++){
  sys.Z[i*m]=target[i]*bias;
  float norm=0;auto z=v[i];
  #pragma omp simd reduction(+:norm)
  for(int j=0;j<d;j++)norm+=sqr(z[j]-mu[j]);
  rank[i]=norm;
 }
 fill_n(of,d,0.f);of[d]=-1;fill_n(alp,n,0.f);
 for(int e=0;e<levels;e++){
  int first=sys.k,cols=0;
  float t[16]={},u[16]={};
  // Conditional means of descriptors, sliced by ranks only. Begin with
  // contrast (norm); then use the fitted discriminant as the slicing
  // variable. Finer quantiles near the high-scoring tail of backgrounds.
  for(int c=0;c<2;c++){
   int l=c?np:0,r=c?n:np;
   if(l==r)continue;
   sort(order.begin()+l,order.begin()+r,[&](int a,int b){return rank[a]<rank[b];});
   float*center=means.data()+d*c;
   if(!e){
    for(int i=l;i<r;i++){
     auto z=v[i];
     #pragma omp simd
     for(int j=0;j<d;j++)center[j]+=z[j];
    }
    for(int j=0;j<d;j++)center[j]/=r-l;
   }
   // From the second level on use within-label contrasts. Omit
   // the last contrast (dependent before quantization).
   int start=l;
   for(int g=0;g<bins-(e!=0);g++){
    double q=double(g+1)/bins;
    if(e&&c)q=pow(q,e%2?2.25:1.6);
    int end=l+irnd((r-l)*q);
    if(start>=end)continue;
    fill(sum.begin(),sum.end(),0);
    for(int i=start;i<end;i++){
     auto z=v[order[i]];
     #pragma omp simd
     for(int j=0;j<d;j++)sum[j]+=z[j];
    }
    int j=cols;float *w=B.data()+d*(first-1+j);
    float mx=0,s=1.f/(end-start);start=end;
    #pragma omp simd reduction(max:mx)
    for(int i=0;i<d;i++){
     w[i]=sum[i]*s-(e?center[i]:mu[i]);mx=max(mx,abs(w[i]));
    }
    if(mx<.0001f)continue;
    float b=0,g2=0;
    for(int i=0;i<d;i++){
     int a=lrintf(w[i]*(127.f/mx));
     pack[(i/4)*64+j*4+i%4]=a;w[i]=a;b+=mu[i]*a;g2+=a*a;
    }
    float z=1.f/sqrtf(g2);
    for(int i=0;i<d;i++)w[i]*=z;
    t[j]=scale*z;u[j]=-b*t[j];cols++;
   }
  }
  if(!cols)break;
  auto out=sys.Z.data()+first;
#ifdef __AVX512VNNI__
  int i=0;
  for(;i+12<=n;i+=12)project<12>(v.data(),i,d,pack.data(),cols,m,t,u,target,out);
  for(;i<n;i++)project<1>(v.data(),i,d,pack.data(),cols,m,t,u,target,out);
#else
  for(int i=0;i<n;i++)for(int j=0;j<cols;j++){
   int f=0;for(int l=0;l<d;l++)f+=v[i][l]*pack[l/4*64+j*4+l%4];
   out[i*m+j]=target[i]*(t[j]*f+u[j]);
  }
#endif
  sys.k+=cols;int h=sys.k-1;
  mm(cols,h,d,B.data()+(first-1)*d,B.data(),gram.data());
  for(int j=0;j<cols;j++)for(int l=0;l<h;l++)sys.R[(first+j)*m+l+1]=gram[j*h+l]+(first+j==l+1?.0005f:0.f);
  sys.fit(e+1==levels);
  for(int i=0;i<n;i++){rank[i]=sys.margin(i);if(!isfinite(rank[i])||abs(rank[i])>1e6f){fprintf(stderr,"bad factor at level %d/%d\n",e,levels);return;}}
  {
   fill(of,of+d,0);of[d]=sys.theta[0]*bias;
   for(int j=0;j<h;j++){
    float z=sys.theta[j+1];
    for(int i=0;i<d;i++)of[i]+=B[j*d+i]*z;
   }
   for(int i=0;i<n;i++)alp[i]=sys.a[i];
  }

 }
}
}
namespace linear {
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
namespace linear {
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
