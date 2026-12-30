#pragma once
#include "rf.h"
#include <fftw3.h>
using C=complex<float>;
constexpr float sr=8000, pi=3.141592653589793f;
constexpr int N=1024,K=N/2+1,H=128,L=448;
constexpr float df=sr/N;
static float win[L],scale;
static fftwf_plan plan,iplan;
static void newwindow();
static void initfft(){
 float x[N];C y[K];
 plan=fftwf_plan_dft_r2c_1d(N,x,(fftwf_complex*)y,FFTW_ESTIMATE|FFTW_UNALIGNED);
 iplan=fftwf_plan_dft_c2r_1d(N,(fftwf_complex*)y,x,FFTW_ESTIMATE|FFTW_UNALIGNED);
 newwindow();
}
static void newwindow(){
 scale=0;for(int i=0;i<L;i++){win[i]=0.5f-0.5f*cos(2*pi*i/L);scale+=win[i]*win[i];}
 scale=sqrt(2.f/(N*scale));
}
static vector<float> readwav(string f){
 ifstream fp(f,ios::binary);if(!fp)abort();
 fp.seekg(12);uint32_t n;
 while(fp){char tag[4];fp.read(tag,4).read((char*)&n,4);if(!memcmp(tag,"data",4))break;fp.seekg((n+1)&~1,ios::cur);}
 if(!fp)abort();
 vector<int16_t> a(n/2);fp.read((char*)a.data(),a.size()*2);if(!fp)abort();
 vector<float> x(a.size());for(size_t i=0;i<x.size();i++)x[i]=a[i]/32768.f;return x;
}
static void transform(const vector<float>&x,int t,float rms,C *y){
 float w[N]={};int a=t*H-L/2;
 for(int j=max(0,-a);j<min(L,(int)x.size()-a);j++) w[(N-L/2+j)%N]=x[a+j]*win[j]*scale/rms;
 fftwf_execute_dft_r2c(plan,w,(fftwf_complex*)y);
}
static void inverse(C *y,int t,float rms,vector<float> &x){
 float w[N];int a=t*H-L/2;
 fftwf_execute_dft_c2r(iplan,(fftwf_complex*)y,w);
 for(int j=max(0,-a);j<min(L,(int)x.size()-a);j++)x[a+j]+=w[(N-L/2+j)%N]*win[j]*(rms/(scale*N));
}
static float totpower(const vector<float>& x){double s=0;for(float a:x)s+=a*a;return s/x.size();}
static inline float loga(float a){return log2f(a+1.e-10f);}
static inline float dot(C a,C b){return real(a*conj(b));}
static inline float mag(C a){return sqrt(norm(a));}
static inline float closeness(float x){float y=1+0.27f*x*x;return 1/(y*y);}
static inline float hsig(float hz){return 4.f+.011f*hz;}
constexpr int NOCT=96, NP=274;
static inline float pitchhz(float g){return 60.f*exp2f(g/NOCT);}
static inline float pitchg(float hz){return NOCT*log2f(max(hz,10.f)/60);}
struct Tune {
 float fit=0,sal=0,power=0,even=0,prim=0,second=0,low=0,n=0;
};
// Peak k and l/r extent are FFT indices. f is interpolated frequency in Hz,
// g is log pitch on a 96-bin/octave grid, order is the harmonic number.
// target, raw, reference and actual are for supervised labels only.
struct Peak {
 int k,l,r,rank,t,index=-1;
 float f,amp,w,logamp,sharp,shift,chirp;
 C phase;
 float target=0,raw=0,reference=0;int actual=0;
 // f0 candidates and pitch-related statistics
 float g=0,g2=0,prob=0,prob2=0,conf=0,otherg=0,otherprob=0;
 int order=0;
 float ene=0,otherene=0,local=0,opposite=0;
 float vote=0,mask=0;
};
struct Spectrum {
 float power=0,sw=0,best=0;
 vector<Peak> p;array<Tune,NP> score;
 void findpeaks(const C*x,int t){
  float a[K+3];for(int i=0;i<K;i++){a[i]=norm(x[i]);power+=a[i];}
  p.reserve(60);
  for(int k=4;k<K-3;k++)if(a[k]>a[k-1]&&a[k]>=a[k+1]&&a[k]>1.e-7f*power){
   int l=k-1,r=k+1;while(l>k-6&&l>1&&a[l-1]<=a[l])l--;while(r<k+6&&r<K-2&&a[r+1]<a[r])r++;
   float e=0;for(int j=l;j<=r;j++)e+=a[j]*((j==l||j==r)?.5f:1.f);
   Peak pk;pk.k=k;pk.l=l;pk.r=r;pk.t=t;
   float dl=loga(a[k]/max(a[k-1],1.e-30f)),dr=loga(a[k]/max(a[k+1],1.e-30f));
   float dfk=clip(.5f*(dl-dr)/(dl+dr+1.e-6f),-.5, .5);
   pk.f=(k+dfk)*df;pk.amp=sqrt(e); pk.logamp=loga(pk.amp);pk.w=sqrt(pk.amp);
   pk.sharp=dl+dr;
   C z=x[k];float u=norm(z)+1.e-30f;
   C zm=x[k-2]*conj(z)/u,zp=x[k+2]*conj(z)/u;
   pk.shift=imag(zm-zp);pk.chirp=imag(zm+zp);
   pk.phase=z/sqrt(u);p.push_back(pk);
  }
  sort(p.begin(),p.end(),[](auto&a,auto&b){return a.amp>b.amp;});
  if(p.size()>44)p.resize(44);
  for(int j=0;j<(int)p.size();j++){p[j].rank=j;sw+=p[j].w;}
 }
 void pitchscore(){
  // Harmonic sieve on a log-frequency grid.
  constexpr int MP=(NP+15)/16*16;
  struct Sieve {
   float hz[MP],period[MP];
   Sieve(){for(int i=0;i<MP;i++){hz[i]=pitchhz(i);period[i]=1/hz[i];}}
  };
  static const Sieve grid;
  alignas(64) float sal[MP]={},pwr[MP]={},even[MP]={},prim[MP]={},second[MP]={},low[MP]={},npeak[MP]={};
  for(auto& q:p){
   if(q.f<54)continue;
   float rsig=1.26f/hsig(q.f);
   #pragma omp simd
   for(int i=0;i<MP;i++){
    int k=int(.5f+q.f*grid.period[i]);
    float diff=(q.f-grid.hz[i]*k)*max(rsig,11.f*grid.period[i]);
    float a=k>0?closeness(diff):0;float u=q.w*a;
    sal[i]+=u;pwr[i]+=q.amp*q.amp*a;
    even[i]+=(k&1)?0:u;
    prim[i]+=k==1?u:0;
    second[i]+=k==2?u:0;
    low[i]+=k<=4?u:0;
    npeak[i]+=a;
   }
  }
  float hi=0;
  for(int i=0;i<NP;i++){
   auto&s=score[i];s.sal=sal[i];s.power=pwr[i];s.even=even[i];s.prim=prim[i];s.second=second[i];s.low=low[i];s.n=npeak[i];
   s.fit=(s.sal+1.0f*sqrtf(sqrtf(s.power))+.23f*s.low+.25f*s.prim)*(1+.0027f*(min(i,180)-125));
   if(s.fit>hi){hi=s.fit; best=i;}
  }
 }
};
struct Frame: Spectrum {
 C X[K],S[K];
 float hi=0;
 void init(const vector<float>&x,float rms,int t){
  transform(x,t,rms,X);findpeaks(X,t);pitchscore();hi=score[int(best)].fit;
 }
 void label(const vector<float>&s1,const vector<float>&s2,float rms,int t,bool doPitch){
  Spectrum a,b;C T[K];transform(s1,t,rms,S);transform(s2,t,rms,T);
  if(doPitch){a.findpeaks(S,t);b.findpeaks(T,t);a.pitchscore();b.pitchscore();}
  for(auto &q:p){
   float x=0,y=0,u=0,v=0;
   for(int k=q.l;k<=q.r;k++){
    u+=norm(S[k]);v+=norm(T[k]);x+=norm(X[k]);y+=dot(S[k]-T[k],X[k]);
   }
   q.target=clip((u-v)/(u+v+1.e-15f),-1,1); q.raw=clip(y/(x+1.e-15f),-2,2);
   if(doPitch){
    auto &ref=u>=v?a:b;float f0=pitchhz(ref.best);
    q.reference=ref.best;
    int h=ir(q.f/f0);
    if(h&&fabs(q.f-h*f0)<2.4f*hsig(q.f) && ref.score[int(ref.best)].power>.32f*ref.power) q.actual=h;
   }
  }
 }
};
struct Mix {
 vector<float>x,s1,s2;float rms=1;int T=0;
 vector<Frame> frames;vector<Peak*> nodes;
 void analyze(bool ref,bool doPitch){
  rms=sqrtf(totpower(x)+1.e-12f); T=(x.size()+H-1)/H+1;
  frames.resize(T);
  for(int t=0;t<T;t++){
   frames[t].init(x,rms,t);
   if(ref)frames[t].label(s1,s2,rms,t,doPitch);
  }
 }
};
