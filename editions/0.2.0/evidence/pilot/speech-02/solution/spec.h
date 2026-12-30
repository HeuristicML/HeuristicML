#pragma once
#include "base.h"
const int H=80, N=512, F=N/2+1, K=24;
const float DF=8000.f/N;
namespace Fourier {
 fftwf_plan fw,bw;
 thread_local float win[N],wscale;
 thread_local int W=368;
 void window(int);
 void init(){
  alignas(64) float x[N];alignas(64) Z y[F];
  fw=fftwf_plan_dft_r2c_1d(N,x,(fftwf_complex*)y,FFTW_ESTIMATE);
  bw=fftwf_plan_dft_c2r_1d(N,(fftwf_complex*)y,x,FFTW_ESTIMATE);
  window(368);
 }
 void window(int len){
  W=len;
  float s=0;for(int i=-W/2;i<W/2;i++)s+=sq(win[(i+N)%N]=.5f+.5f*cosf(twopi*i/W));
  wscale=1/sqrtf(s*N*.5f);
 }
 void fft(const VF &x,int c,Z*y){
  alignas(64) float a[N]={};alignas(64)Z b[F];
  for(int i=max(-W/2,-c);i<min(W/2,(int)x.size()-c);i++)a[(i+N)%N]=x[c+i]*win[(i+N)%N]*wscale;
  fftwf_execute_dft_r2c(fw,a,(fftwf_complex*)b);memcpy(y,b,sizeof(Z)*F);
 }
 void ifft(const Z*y,int c,VF &a,VF&w){
  alignas(64) float x[N];alignas(64)Z b[F];memcpy(b,y,F*sizeof(Z));
  fftwf_execute_dft_c2r(bw,(fftwf_complex*)b,x);
  for(int i=max(-W/2,-c);i<min(W/2,(int)a.size()-c);i++){int j=(i+N)%N; a[c+i]+=x[j]*(1.f/(N*wscale))*win[j];w[c+i]+=sq(win[j]);}
 }
}
struct Peak {
 float f,p,a; // Hz, power, amplitude
 int k,l,r;
 float wid,skew,qual;
 Z ph;
 float lab=0,weight=0;
};
struct Spec {
 Z z[F];float p[F];
 Peak pk[K];int n;float E,top;
 void calc(const VF&x,int c){
  Fourier::fft(x,c,z);
  E=1.e-10f;for(int i=0;i<F;i++)E+=(p[i]=norm(z[i]));
  struct Max{int k,l,r;float p;} u[F/2+2];int m=0;int lo=0;
  for(int i=0;i<F;i++)if((!i||p[i]>=p[i-1])&&(i==F-1||p[i]>p[i+1])){
   int r=i;while(r<F-1&&p[r+1]<=p[r])r++;if(r==F-1||r>i+1&&r-i>i-lo)r++;
   float s=1.e-17f;for(int b=lo;b<r;b++)s+=p[b];
   u[m++]={i,lo,r,s};lo=r;
  }
  if(!m)u[m++]={0,0,F,1.e-17f};
  auto cmp=[](auto a,auto b){return a.p>b.p;};
  if(m>K){nth_element(u,u+K,u+m,cmp);m=K;}
  sort(u,u+m,cmp);top=u[0].p;n=0;
  for(int i=0;i<m;i++){
   int k=u[i].k,l=u[i].l,r=u[i].r;
   if(i>8 && u[i].p<.00007f*top)break;
   Peak &v=pk[n++];v.k=k;v.l=l;v.r=r;v.p=u[i].p;v.a=sqrtf(v.p);
   float d=0;
   if(k&&k<F-1){float a=logf((p[k-1]+1.e-20f)/(p[k]+1.e-20f)),b=logf((p[k+1]+1.e-20f)/(p[k]+1.e-20f));d=.5f*(a-b)/(a+b-1.e-9f);}
   v.f=(k+d)*DF;
   float q=0,x=0;Z z0=0;
   for(int j=max(k-4,l);j<=min(k+4,r-1);j++){
    q+=p[j]*sq(j-k-d);x+=p[j]*(j-k-d);z0+=z[j]*p[j];
   }
   v.wid=sqrtf(q/v.p);v.skew=x/v.p;v.qual=p[k]/v.p;
   v.ph=unit(z0+(1.e-6f+0.f*p[k])*z[k]);
  }
 }
 int nearest(float f,int lim=K)const{int k=-1;float d=1.e5;for(int i=0;i<min(n,lim);i++)if(fabs(pk[i].f-f)<d){k=i;d=fabs(pk[i].f-f);}return k;}
};
const int OCT=96, NG=3*OCT+1, NC=10;
float grid[NG];
void init(){Fourier::init();for(int i=0;i<NG;i++)grid[i]=62.5f*exp2f(float(i)/OCT);}
inline int ind(float f0){return int(.5f+OCT*log2f(f0/62.5f));}
inline int gi(int i){return max(0,min(i,NG-1));}
inline int harm(float f,float f0){return max(1,(int)(f/f0+.5f));}
inline float dev(float f,float f0){return f-harm(f,f0)*f0;}
inline float hd(float f,float f0){return fabsf(dev(f,f0))/(7.f+.0055f*f);}
inline float hit(float d){return 1/(1+d*d);}
inline float match(float f,float f0){return hit(hd(f,f0));}
struct Pitch {
 float f,s,e; int g;
 float pred=0,p=0;
};
struct Sal {
 // pitch salience profiles
 float s[NG],e[NG];float w[K],sm;
 int nc;Pitch c[NC];
 void calc(const Spec &sp){
  fill(s,s+NG,0);fill(e,e+NG,0);float u=1.e-8f;
  // whitened peak train
  for(int i=0;i<sp.n;i++){
   auto &v=sp.pk[i];float f=v.f;
   float a=sqrtf(v.a/(sp.pk[0].a+1.e-9f))*clip((f-25.f)/45.f,.025f,1.f)/(1+sq(f/3000.f));
   w[i]=a;u+=a;
   float r=v.p/sp.E;
   float iw=1/(8.f+.006f*f);
   for(int j=0;j<NG;j++){
    float h=grid[j],rel=f/h,b=max(1.f,floorf(rel+.5f)),d=fabsf(rel-b);
    float t=pos(1-2*sq(d));
    float m=1/(1+sq((f-b*h)*iw));
    float score=m*.72f+(.28f*(3*sq(t)-2));
    s[j]+=a*score;e[j]+=r*m;
   }
  }
  sm=1/u;
  for(int j=0;j<NG;j++){
   s[j]=s[j]*sm-.100f*(120.f/grid[j]);
  }
  float v[NG];
  for(int j=0;j<NG;j++)v[j]=.75f*s[j]+.25f*e[j];
  nc=0;int idx[NG]={},n=0;
  for(int j=0;j<NG;j++)if((j==0||v[j]>=v[j-1])&&(j==NG-1||v[j]>v[j+1]))idx[n++]=j;
  while(n&&nc<NC){
   int k=0;for(int i=1;i<n;i++)if(v[idx[i]]>v[idx[k]])k=i;
   int j=idx[k];idx[k]=idx[--n];bool good=true;
   for(int i=0;i<nc;i++)if(abs(c[i].g-j)<5)good=false;
   if(!good)continue;
   float x=0;if(j>0&&j<NG-1)x=clip(.5f*(v[j+1]-v[j-1])/max(1.e-6f,(v[j]-v[j-1])+(v[j]-v[j+1])),-.5f,.5f);
   c[nc++]={grid[j]*(1+x*(.69314718f/OCT)),s[j],e[j],j};
  }
  if(!nc)c[nc++]={125,s[OCT],e[OCT],OCT};
 }
 float nearby(int j,int r=4)const{float a=-2;for(int i=max(0,j-r);i<=min(NG-1,j+r);i++)a=max(a,s[i]);return a;}
};
struct Truth{float f,voice,energy;};
using label2=array<Truth,2>;
void labelF0(const VF& x,int which,vector<Spec>&sp,vector<label2>&lab){
 int T=sp.size();
 struct Cand{float f,g,s,v;int prev;};
 struct Step{int n;Cand c[NC];float E;};
 vector<Step> v(T);
 for(int t=0;t<T;t++){
  Spec r;r.calc(x,t*H);Sal z;z.calc(r);
  Spec &a=sp[t];for(int i=0;i<a.n;i++){Peak&p=a.pk[i];float e=0;for(int j=p.l;j<p.r;j++)e+=r.p[j];if(!which){p.lab=e;p.weight=e;}else{p.weight+=e;p.lab=(p.lab-e)/(p.weight+1.e-14f);}}
  auto &u=v[t];u.n=z.nc;u.E=r.E;
  for(int k=0;k<u.n;k++){
   auto &p=z.c[k]; float f=p.f;
   float q=log2f(f/155);
   // robust harmonic fit, with likelihood corrected for line spacing and missing partials
   float sum=0,g=0,h=0,c=0,odd=0,third=0,lo=0,base=0;
   for(int i=0;i<r.n;i++){
    auto &v=r.pk[i];float z=v.f;
    float w=z<53?0:powf(v.p/r.top,.345f)/(1+sq(z/2900));
    float sig=6.5f+.006f*z,d=dev(z,f)/sig;int b=harm(z,f);
    float m=hit(.74f*d);
    float qual=logf(.235f+.76f*f/(sig*2.51f)*expf(-.47f*sq(d)));
    g+=w*qual;h+=w*m;c+=v.p/r.E*m;
    if(b%2)odd+=w*m;if(b%3)third+=w*m;
    if(b<=3)lo+=w*m;if(b==1)base+=w*m;sum+=w;
   }
   float us=1/(sum+.01f);
   float score=.42f*h*us+.148f*g*us+.21f*c+.095f*p.s-.047f*q*q+.1f*base*us;
   score-=.59f*pos(.15f-odd*us)+.53f*pos(.18f-third*us)+pos(.13f-lo*us);
   float best=-1.e5;int prev=-1;
   if(t)for(int j=0;j<v[t-1].n;j++){
    Cand &o=v[t-1].c[j];float dx=fabsf(p.g-o.g);
    float h=o.s-min(.67f,pos(dx-1.2f)*.033f);
    if(h>best){best=h;prev=j;}
   }else best=0;
   float voiced=clip((score-.10f)*1.96f)*clip((db(r.E)+43.f)/13.f);
   u.c[k]={f,float(p.g),score+best,voiced,prev};
  }
 }
 int k=0;for(int j=1;j<v.back().n;j++)if(v.back().c[j].s>v.back().c[k].s)k=j;
 for(int t=T-1;t>=0;t--){auto &p=v[t].c[k];lab[t][which]={p.f,p.v,v[t].E};k=p.prev;}
}
struct Clip {
 Wave &w;int T;
 vector<Spec> sp;vector<Sal> sal;vector<label2> lab;
 Clip(Wave&a,bool truth=false):w(a),T((w.len-1)/H+1),sp(T),sal(T){
  for(int t=0;t<T;t++){sp[t].calc(w.x,t*H);sal[t].calc(sp[t]);}
  if(truth){lab.resize(T);for(int j=0;j<2;j++)labelF0(w.r[j],j,sp,lab);}
 }
 void labels(){
  for(int t=0;t<T;t++){Z l[F],r[F];Fourier::fft(w.r[0],t*H,l);Fourier::fft(w.r[1],t*H,r);for(int i=0;i<sp[t].n;i++){Peak&p=sp[t].pk[i];float a=0,b=0;for(int k=p.l;k<p.r;k++)a+=norm(l[k]),b+=norm(r[k]);p.weight=a+b;p.lab=(a-b)/(p.weight+1.e-14f);}}
 }
 int at(int t)const{return min(T-1,max(t,0));}
 const Spec& get(int t)const{return sp[at(t)];}
 const Sal& pit(int t)const{return sal[at(t)];}
};
