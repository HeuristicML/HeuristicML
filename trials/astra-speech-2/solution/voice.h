#pragma once
#include "local.h"
// A short estimate of one voice, relative to the strongest peak in a frame.
constexpr int HARM=16,BANDS=32;
struct Voice {
 float g=0,quality=0,amplitude=0,weight=0,velocity=0,uncertain=0,pitchvar=0;
 float sharp=0,shift=0,chirp=0,clarity=0,dropoff=0,spread=0;
 float spec[BANDS]={},harm[HARM]={};
 C h[HARM]={};
 static float aweight(const Peak&q,float match,int dt){return q.amp*q.prob*sq(match)/(1.f+.45f*dt*dt);}
 void tune(const Mix&m,const Local&l,int t,int sign){
  int lo=max(0,t-CS),hi=min(m.T-1,t+CS);
  float alt=0,str=0;
  // Pick the locally supported pitch mode, use it for robustness to octave errors.
  struct Point {float g,w;int dt;};Point pts[128];int np=0;
  for(int j=lo;j<=hi;j++)for(auto &q:m.frames[j].p){
   if(q.index<0)break;
   float r=sign*l.corr(t,&q);if(r<=0)continue;
   if(np<128)pts[np++]={q.g,aweight(q,r,j-t),j-t};
  }
  for(int i=0;i<np;i++){
   float w=0;
   for(int j=0;j<np;j++)w+=pts[j].w*closeness((pts[j].g-pts[i].g)/(6+abs(pts[j].dt)*4));
   if(w>str)str=w,alt=pts[i].g;
  }
  float s=.0000001f,y=0,b=0,xy=0,x=0,xx=.025f;
  for(int i=0;i<np;i++){
   auto &p=pts[i];float u=p.w*closeness((p.g-alt)/(6+abs(p.dt)*4));
   s+=u;x+=u*p.dt;xx+=u*sq(p.dt);xy+=u*p.g*p.dt;y+=u*p.g;
   b+=u*sq(p.g-alt);weight+=p.w;
  }
  velocity=(xy-x*y/s)/(xx-x*x/s);
  g=clip((y-velocity*x)/s,0,NP-1);
  quality=str/(weight+.03f);pitchvar=sqrt(b/s);
  auto &f=m.frames[t];float w=0;
  for(auto &q:f.p){
   if(q.index<0)break;
   float r=sign*l.corr(t,&q);
   float e=sq(q.amp)*clip(.5f+.62f*r);
   amplitude+=e;
   if(r>0){
    float u=q.amp*r;
    w+=u;sharp+=u*q.sharp;shift+=u*q.shift;chirp+=u*q.chirp;
    clarity+=u*r;dropoff+=u*abs(q.shift);spread+=u*abs(q.chirp);
   }
  }
  amplitude=sqrt(amplitude);w+=.0001f;
  sharp/=w;shift/=w;chirp/=w;clarity/=w;dropoff/=w;spread/=w;
 }
 void spectrum(const Mix&m,const Local&l,int t,int sign,const Voice &other){
  auto &f=m.frames[t];float f0=pitchhz(g),f1=pitchhz(other.g);
  float comp=other.quality*clip(other.weight/(other.weight+weight+.001f)*2);
  float ha[HARM]={};
  for(auto &q:f.p){
   float u=closeness(harmonic_delta(q.f,f0)/(hsig(q.f)+1));
   float v=closeness(harmonic_delta(q.f,f1)/(hsig(q.f)+1));
   float r=sign*l.corr(t,&q);float p=.5f+.49f*r;
   float r2=(u*quality+.06f)/(u*quality+v*comp+.14f);
   float prob=q.index>=0 ?(.82f*p+.18f*r2):r2;
   int k=ir(q.f/f0)-1;
   if(k>=0&&k<HARM){
    float e=q.amp*sqrt(prob*u);
    harm[k]+=sq(e);
    if(e>ha[k])ha[k]=e,h[k]=q.phase*clip((.3f+.8f*prob)*sqrt(u));
   }
   float b=q.f*(BANDS/4000.f)-.5f;
   for(int i=max(0,int(floorf(b))-2);i<=min(BANDS-1,int(b)+3);i++)
    spec[i]+=closeness((b-i)*1.7f)*sq(q.amp*prob);
  }
  for(auto &v:spec)v=.5f*loga(v+1.e-7f);
  for(int i=0;i<HARM;i++){
   harm[i]=.5f*loga(harm[i]+2.e-6f);
   h[i]*=ha[i]/(ha[i]+.005f);
  }
 }
};
constexpr int ADIM=2560;
// Estimate part of the harmonic phase due to vocal tract resonances by
// a minimum-phase transform of the log amplitude at successive harmonics.
struct PhaseCorrection {
 float kernel[8][HARM];
 PhaseCorrection(){
  for(int j=1;j<=8;j++)for(int i=1;i<=HARM;i++){
   double value=0;
   for(int k=1;k<HARM;k++){
    float s=cos(k*pi*i/HARM)*(i==HARM?1:2)+(i==1);
    value-=s*sin(k*pi*j/HARM)/HARM;
   }
   kernel[j-1][i-1]=value*.69314718f;
  }
 }
 void correct(const Voice&v,C*h)const{
  float a[HARM];float maxh=*max_element(v.harm,v.harm+HARM);
  for(int j=0;j<HARM;j++)a[j]=max(v.harm[max(j,1)],maxh-6);
  for(int j=0;j<8;j++){
   float u=0;for(int k=0;k<HARM;k++)u+=kernel[j][k]*a[k];
   h[j]=v.h[j]*polar(1.f,-.58f*u);
  }
 }
};
static const PhaseCorrection phasefix;
struct Acoustic {
 int n=0;
 float x[ADIM];
 inline void add(float y){x[n++]=y;}
 inline void addc(C y){add(y.real());add(y.imag());}
};
struct View {
 int t;Voice v,w;
 float mix[BANDS]={},clarity=0;
 void analyze(const Mix&m,const Local&l,int i){
  t=i;auto&f=m.frames[t];
  if(auto a=l.anchor[t])clarity=l.corr(t,a);
  v.tune(m,l,t,1);w.tune(m,l,t,-1);
  v.spectrum(m,l,t,1,w);w.spectrum(m,l,t,-1,v);
  for(int k=0;k<K;k++){
   float u=k*(df*BANDS/4000)-.5f;
   int j=int(floorf(u));float a=u-j;float e=norm(f.X[k]);
   if(j>=0)mix[j]+=(1-a)*e;
   if(j+1<BANDS)mix[j+1]+=a*e;
  }
  for(auto &u:mix)u=.5f*loga(u+1.e-8f);
 }
 // Sample complex biphase and harmonic-band correlation on a comb.
 void harmonics(Acoustic&z,const Frame&f)const{
 // pitch-synchronous readout
 constexpr int NH=24;
 float hz=pitchhz(v.g),hz2=pitchhz(w.g);
 float c[NH]={};C h[NH]={};float a[NH]={},avg[NH]={};
 C u[NH]={},d[NH]={};
 float comp=w.quality*clip(w.amplitude/(v.amplitude+.01f));
 for(int j=0;j<NH;j++){
  float fr=(j+1)*hz;if(fr>3980)break;
  float k=fr/df;int i=ir(k);float b=k-i;
  C y=f.X[i]+b*.5f*((f.X[i+1]-f.X[i-1])+b*(f.X[i+1]+f.X[i-1]-2.f*f.X[i]));
  float mass=mag(y);a[j]=mass;
  u[j]=y/(mass+.0008f);
  float e=.0000001f;
  for(int r=max(0,i-6);r<=min(K-1,i+6);r++)e+=norm(f.X[r]);
  avg[j]=sqrt(e);
  d[j]=(f.X[i+1]-f.X[i-1])*conj(y)/(e+.00001f);
  float coh=clip(mass*1.8f/avg[j]);
  c[j]=coh;
  float wt=clip(1.25f*coh)*(1-comp*.45f*closeness(harmonic_delta(fr,hz2)/18));h[j]=u[j]*wt;
 }
 for(int j=0;j<12;j++)z.add(loga(a[j]+.0005f));
 for(int j=0;j<12;j++)z.add(loga(avg[j]+.0005f));
 for(int j=0;j<12;j++)z.add(c[j]);
 for(int j=0;j<6;j++)z.addc(d[j]);
 // 48
 for(int j=1;j<=4;j++)for(int i=j;i+j<=8;i++)z.addc(u[j-1]*u[i-1]*conj(u[i+j-1]));
 for(int j=1;j<=4;j++)for(int i=j;i+j<=8;i++)z.addc(h[j-1]*h[i-1]*conj(h[i+j-1]));
 // 112
 for(int d=1;d<=6;d++){
  C p=0,q=0,r=0,s=0;float wt=0;
  for(int j=2;j<NH-d;j++){
   C diff=h[j]*conj(h[j+d]);
   float y=sqrt(a[j]*a[j+d]);
   p+=diff;q+=diff*y;wt+=y;
   if(j>=5)r+=diff;
   if(j<8)s+=diff;
  }
  z.addc(p*h[d-1]);z.addc(q*h[d-1]/(wt+.003f));z.addc(r*h[d-1]);z.addc(s*h[d-1]);
 }
 }
 Acoustic acoustic(const Frame&fr)const{
  Acoustic z;
  z.add(v.g);z.add(w.g);z.add(v.quality);z.add(w.quality);
  z.add(loga(v.amplitude+.03f));z.add(loga(w.amplitude+.03f));z.add(loga(v.weight+.03f));z.add(loga(w.weight+.03f));
  z.add(v.velocity);z.add(v.pitchvar);z.add(v.sharp);z.add(v.shift);z.add(v.chirp);z.add(v.clarity);z.add(v.dropoff);z.add(v.spread);
  // 16
  for(float f:mix)z.add(f);
  for(float f:v.spec)z.add(f);
  for(float f:w.spec)z.add(f);
  // 112
  for(float f:v.harm)z.add(f);
  for(float f:w.harm)z.add(f);
  // 144
  for(auto *a:{&v,&w}){
   C p=a->h[0];
   for(int j=1;j<=4;j++)for(int i=j;i+j<=8;i++)z.addc(a->h[j-1]*a->h[i-1]*conj(a->h[i+j-1]));
   for(int j=2;j<=7;j++)z.addc(sq(1.f)*a->h[j-2]*a->h[j]*conj(a->h[j-1]*a->h[j-1]));
   C r=p*p;for(int j=2;j<=5;j++){r*=p;z.addc(r*conj(a->h[j]));}
  }
  // 248
  for(auto *a:{&v,&w}){
   C h[8];phasefix.correct(*a,h);
   for(int j=1;j<=4;j++)for(int i=j;i+j<=8;i++)z.addc(h[j-1]*h[i-1]*conj(h[i+j-1]));
  }
  // 312
  harmonics(z,fr);
  assert(z.n<=ADIM);return z;
 }
};
static vector<View> makeviews(const Mix&m,const Local&l){
 vector<View> out(m.T);for(int j=0;j<m.T;j++)out[j].analyze(m,l,j);return out;
}
