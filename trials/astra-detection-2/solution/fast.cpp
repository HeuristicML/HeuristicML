#include "util.h"
extern "C" void cblas_sgemm64_(long,long,long,long,long,long,float,const float*,long,const float*,long,float,float*,long);
namespace fast {
struct Bin { int a,b,c,d,A,B,C,D,other; };
struct Code {float x,y;int a,b;float p,q;};
struct Event {int i,pos;float wt;};
// Compute groups of features in the cache, and directly score using the
// linear models, accumulating normalization constants over groups.
static const int V=16;
struct alignas(64) Pixel {float a[V],b[V];};

struct Enc {
 int n,D,K,sz,L;
 const float *feat,*mu,*isd,*pr,*sign;
 vector<vector<Event>> ev;
 vector<Pixel> ib;
 Enc(int n,int D,int K,const float *X,const Code *q,int w,int h,const float *mu,const float *isd,const float *pr,const float *sign,int nb,Bin *bins):n(n),D(D),K(K),feat(X),mu(mu),isd(isd),pr(pr),sign(sign){
   // During training compress the grid to the distinct bin boundaries.
   vector<int> tx(w+1),ty(h+1);
   if(nb<250){
    tx[w]=ty[h]=1;
    EACH(i,nb)EACH(j,8){int t=reinterpret_cast<int*>(bins)[i*9+j];tx[t%(w+1)]=ty[t/(w+1)]=1;}
    tx[0]=ty[0]=0;
    for(int i=1;i<=w;i++)tx[i]+=tx[i-1];
    for(int i=1;i<=h;i++)ty[i]+=ty[i-1];
    EACH(i,nb)EACH(j,8){int &t=reinterpret_cast<int*>(bins)[i*9+j];t=tx[t%(w+1)]+(tx[w]+1)*ty[t/(w+1)];}
   }else{iota(tx.begin(),tx.end(),0);iota(ty.begin(),ty.end(),0);}
   L=tx[w]+1;sz=L*(ty[h]+1);
   ev.resize(K);ib.resize(2*sz);
   vector<int> head(sz,-1),next(n);
   EACH(i,n){int j=(1+ty[min(h-1,int(q[i].y*h))])*L+1+tx[min(w-1,int(q[i].x*w))];next[i]=head[j];head[j]=i;}
   EACH(j,sz)for(int i=head[j];i>=0;i=next[i]){
     auto c=q[i];ev[c.a].push_back({i,j,c.p*pr[c.a]});if(c.q>0)ev[c.b].push_back({i,j,c.q*pr[c.b]});
   }
 }
 void part(int g,int offset,Pixel *buf){
   const float *a=isd+g*D+offset,*m=mu+g*D+offset;
   Pixel row{};
   auto curr=ev[g].data(),end=curr+ev[g].size();
   for(int j=L;j<sz;j+=L){
     int i=j+1; row={};
     while(i<j+L){
      int stop=curr==end?j+L:min(j+L,curr->pos);
      for(;i<stop;i++){
        Pixel &b=buf[i];const Pixel &u=buf[i-L];
        EACH(v,V){b.a[v]=u.a[v]+row.a[v];b.b[v]=u.b[v]+row.b[v];}
      }
      if(i==j+L)break;
      auto e=*curr++;
      const float *x=feat+e.i*D+offset;
      EACH(v,V){float z=(x[v]-m[v])*a[v];row.a[v]+=e.wt*z;row.b[v]+=e.wt*(.70710678f*(z*z-1));}
     }
   }
 }
#ifdef __AVX512F__
 static inline __m512 root(__m512 x){
   auto z=_mm512_max_ps(_mm512_set1_ps(5e-7f),_mm512_abs_ps(x));
   return _mm512_mul_ps(x,_mm512_rsqrt14_ps(z));
 }
 static inline __m512 sum(const Pixel *p,const Bin &r,int o){
   auto t=(const __m512*)p+o;
   __m512 a=t[2*r.a]+t[2*r.d]-t[2*r.b]-t[2*r.c];
   if(r.D)a-=t[2*r.A]+t[2*r.D]-t[2*r.B]-t[2*r.C];
   return a;
 }
#endif
 void get(int g,int j,float *q,int nb,const Bin *bins,int stride){
   auto a=ib.data(),b=a+sz;
   part(g,j,a);part(g+K/2,j,b);
#ifdef __AVX512F__
   auto s=_mm512_loadu_ps(sign+j);
   EACH(i,nb){
    auto &r=bins[i],&v=bins[r.other];
    auto x=root(sum(a,r,0))+s*root(sum(b,v,0));
    auto y=root(sum(a,r,1))+root(sum(b,v,1));
    _mm512_storeu_ps(q+i*stride+j,x);_mm512_storeu_ps(q+i*stride+j+D,y);
   }
#else
   EACH(i,nb){
    auto &r=bins[i],&v=bins[r.other];
    EACH(u,2)EACH(l,V){
     auto get=[&](const Pixel *p,Bin r){
      auto val=[&](int i){return u?p[i].b[l]:p[i].a[l];};
      float x=val(r.a)+val(r.d)-val(r.b)-val(r.c);
      if(r.D)x-=val(r.A)+val(r.D)-val(r.B)-val(r.C);
      return x/sqrtf(max(abs(x),5e-7f));};
     q[i*stride+j+u*D+l]=get(a,r)+sign[j+u*D+l]*get(b,v);
    }
   }
#endif
 }
};
}
extern "C" void scorefv(int n,int d,int k,const float *feat,const fast::Code *codes,int w,int h,int nb,fast::Bin *bins,const float *mu,const float *isd,const float *pr,const float *sign,
    int reps,int nout,const float *weights,float *dot,float *norm,float *out){
 using namespace fast;
 Enc enc(n,d,k,feat,codes,w,h,mu,isd,pr,sign,nb,bins);
 int f=d*2;
 vector<float> tmp(f*nb);
 EACH(g,k/2){
   int stride=weights?f:d*k;
   float *x=weights?tmp.data():out+g*f;
   for(int j=0;j<d;j+=V)enc.get(g,j,x,nb,bins,stride);
   if(!weights)continue;
   EACH(i,nout)memcpy(out+i*d*k+g*f,x+i*f,f*sizeof(float));
   EACH(i,nb){
    float s=0;
    const float *p=x+i*f;
    EACH(v,f)s+=p[v]*p[v];
    norm[i]+=s;
   }
   EACH(i,reps){
    cblas_sgemm64_(101,111,111,nb/reps,20,f,1.f,x+i*f,reps*f,weights+(i*d*k+g*f)*20,20,1.f,dot+i*20,reps*20);
   }
 }
}
