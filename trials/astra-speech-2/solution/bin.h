#pragma once
#include "mask.h"
#include "tracking.h"
// Analysis at alternate resolutions and a frequency reassignment window
struct ExtraWindow {
 float w[N];int n;
 void init(int size,bool deriv=false){
  n=size;
  for(int i=0;i<n;i++){
   float a=2*pi*i/n;
   w[i]=deriv?(.5f*sr/n*sinf(a)):(.5f-.5f*cosf(a))*float(L)/n;
  }
 }
 void run(const vector<float>&x,int t,float rms,C*y)const{
  float a[N]={};int i0=t*H-n/2;
  for(int i=max(0,-i0);i<min(n,(int)x.size()-i0);i++)a[(N-n/2+i)%N]=w[i]*x[i+i0]*scale/rms;
  fftwf_execute_dft_r2c(plan,a,(fftwf_complex*)y);
 }
};
static ExtraWindow winLong,winShort,winDeriv;
static void bin_init(){winLong.init(768);winShort.init(240);winDeriv.init(L,true);}
struct BinFrame {
 C Y[K],a[K],b[K],c[K],d[K],der[K];
 float M[K]={},mask=0;const Peak* best[K]={};
 void analyze(const Mix&m,const vector<float>&x,int t){
  transform(x,t,m.rms,Y);
  winLong.run(m.x,t,m.rms,a);winLong.run(x,t,m.rms,b);
  winShort.run(m.x,t,m.rms,c);winShort.run(x,t,m.rms,d);
  winDeriv.run(m.x,t,m.rms,der);
  float wt[K]={},highest[K]={},w=.000001f;
  for(auto&q:m.frames[t].p){
   for(int k=max(0,q.k-20);k<=min(K-1,q.k+20);k++){
    float u=closeness((q.f-k*df)/7)*q.w;
    wt[k]+=u;M[k]+=u*q.mask;
    if(u>highest[k])highest[k]=u,best[k]=&q;
   }
   w+=q.amp;mask+=q.amp*q.mask;
  }
  for(int k=0;k<K;k++)M[k]/=wt[k]+.00005f;
  mask/=w;
 }
};
static inline C cratio(C a,C b){return a*conj(b)/(norm(b)+1.e-12f);}
#include "harmonic_prior.h"
// Train at the frequency resolution of a 512-point DFT (even bins of
// the 1024-point FFT). Target is (S1-S2)/X up to a sign convention, i.e.
// a complex mask for the difference signal. The real and imaginary
// regression forests have separate sets of potential linear predictors.
struct BinModel {
 PhasePred prior;
 const Mix &m;const Notes&notes;float ev;
 TemporalFit tf; vector<BinFrame> f;
 vector<float> rough;
 BinModel(const Mix&m,const Notes&notes,float ev,TemporalFit&&track):m(m),notes(notes),ev(ev),tf(move(track)){
  rough=reconstruct(m,7);vector<float> diff=rough;
  for(int i=0;i<(int)diff.size();i++)diff[i]=2*rough[i]-m.x[i];
  f.resize(m.T);for(int t=0;t<m.T;t++)f[t].analyze(m,diff,t);
  for(int k=0;k<2;k++)prior.build(m,f,tf,notes.harm,k);
 }
 float features(Feat&z,int t,int k,Reg&lr,Reg&li)const{
  auto&fr=f[t];auto&g=m.frames[t];auto&tr=notes.harm[t].s;
  C x=g.X[k];float e=norm(x),amp=sqrt(e),hz=k*df;
  C y=cratio(fr.Y[k],x);float sign=dir(fr.M[k]+y.real());
  y*=sign;
  z.add(y.real(),-.35,1.35);z.sym(y.imag(),.14);z.pos(fabs(y.imag()),.14);
  z.add(fr.M[k]*sign,-1.12,1.12);z.add(fr.mask*sign,-1,1);
  z.pos(hz,550);z.add(loga(amp),-9,1);z.pos(g.power,1);
  z.add(ev,.35,.95);z.add(notes.chain.seq[t].sign*sign,-1,1);
  float near=0,pk=0,pconf=0;
  if(auto q=fr.best[k])near=q->f-hz,pk=q->amp,pconf=q->prob;
  z.sym(near,15);z.pos(abs(near),12);z.pos(pk,.35);z.pos(pk/(amp+.0001f),2);z.add(pconf);
  C inst=cratio(fr.der[k],x)*C(0,1);
  z.sym(real(inst),12);z.sym(imag(inst),6);z.pos(mag(inst),12);z.pos(abs(imag(inst)),6);
  for(int b:{1,2}){
   C u=b==1?fr.a[k]:fr.c[k],v=b==1?fr.b[k]:fr.d[k];
   C r=cratio(u,x),s=cratio(v,u)*sign,ms=cratio(v,x)*sign;
   z.pos(mag(r),1);z.sym(imag(r),.5);z.add(real(r),-.5,2);
   z.add(real(s),-1.5,1.5);z.sym(imag(s),.25);z.sym(imag(ms),.25);
   z.sym(real(ms),1);z.sym(real(s-y),.2);
  }
  float gap[2],dlt[2],ph[2],w[2];C u[2];
  for(int j=0;j<2;j++){
   int a=j^(sign<0);const auto&r=tr[a];
   z.add(r.p);z.pos(r.s,.65);
   int h=max(1,ir((hz+.3f*real(inst))/r.hz));float delta=h*r.hz-hz;
   gap[j]=delta;dlt[j]=delta-real(inst);
   ph[j]=closeness(dlt[j]/hsig(hz))*r.p;w[j]=closeness(delta/18)*r.p;
   z.sym(delta,20);z.pos(abs(delta),18);z.pos(abs(dlt[j]),12);
   z.add(ph[j]);z.add(w[j]);z.pos(abs(r.slope*h),6);
   u[j]=cratio(r.spec[k],x);
   z.pos(mag(u[j]),.5);z.add(real(u[j]),-.25,1.3);z.sym(imag(u[j]),.22);
  }
  C s=u[0]-u[1],sum=u[0]+u[1];
  z.add(real(s),-1.4,1.4);z.sym(imag(s),.18);z.sym(imag(sum),.2);z.add(real(sum),-.2,1.4);
  z.add(rel(mag(u[0]),mag(u[1]),.015f),-1,1);
  z.add(rel(ph[0],ph[1],.04),-1,1);z.add(rel(w[0],w[1],.04),-1,1);
  float h=gap[0]-gap[1];
  z.sym(h,25);z.pos(abs(h),22);
  z.sym((dlt[0]+dlt[1])*h/(50+sq(h)),.65);
  z.sym(imag(inst)*h/(50+sq(h)),.2);
  float W=.00001f,X=0,minp=1,maxp=-1;
  for(int i=max(0,t-1);i<=min(t+1,m.T-1);i++)for(int j=max(0,k-3);j<=min(K-1,k+3);j++){
   float a=mag(m.frames[i].X[j]);
   auto b=f[i].M[j]*sign;W+=a;X+=a*b;minp=min(minp,b);maxp=max(maxp,b);
  }
  z.add(X/W,-1,1);z.add(minp,-1,1);z.add(maxp,-1,1);
  tf.features(z,g,t,k,sign);
  C la=cratio(fr.b[k],fr.a[k])*sign,sm=cratio(fr.d[k],fr.c[k])*sign;
  C left=k>=2?cratio(fr.Y[k-2],g.X[k-2])*sign:y,right=k+2<K?cratio(fr.Y[k+2],g.X[k+2])*sign:y;
  C av=(left+right)*.5f;
  auto&tfs=tf.fit[t].part;
  C m1=cratio(tfs[sign<0][k],x),m2=cratio(tfs[sign>0][k],x);
  C prior=m1-m2, fitted=m1+m2;
  float den=50+sq(h);
  C instq=C(-(dlt[0]+dlt[1]),2*imag(inst))*h/den;
  C r0=prior*conj(fitted)/(norm(fitted)+.02f);
  C r1=s*conj(sum)/(norm(sum)+.02f);
  lr={1.f,fr.M[k]*sign,real(y),real(la),real(sm),real(av),real(s),real(prior),real(fitted),real(instq),real(r0),X/W};
  li={1.f,imag(y)*3,imag(la),imag(sm),imag(av),imag(s),imag(prior),imag(fitted),imag(instq),imag(sum),imag(r0),imag(r1)};
  this->prior.features(z,m,t,k,sign,lr,li);
  for(int i=0;i<NLIN;i++){lr[i]=clip(lr[i],-1.8,1.8);li[i]=clip(li[i],-1.3,1.3);}
  return sign;
 }
 float truth()const{
  double w=0;for(auto q:m.nodes)w+=q->target*q->mask*sq(q->amp);
  return w<0?-1:1;
 }
 void sample(Data&d,vector<float>&yi,RNG&rng,int count)const{
  float tar=truth();
  // sample proportionally to mixture magnitude with a saturation knee
  float frac=count/(m.T*2.8f);
  for(int t=0;t<m.T;t++){
   auto&g=m.frames[t];for(int k=2;k<K-1;k+=2){
    C x=g.X[k];float a=mag(x);
    if(a<.005f||uni(rng)>a*frac)continue;
    Feat z;Reg lr,li;float u=features(z,t,k,lr,li);
    C target=(cratio(g.S[k],x)*2.f-1.f)*(u*tar);
    d.z.push_back(lr);d.zi.push_back(li);
    d.add(z,clip(real(target),-1.8,1.8));yi.push_back(clip(imag(target),-1.4,1.4));
   }
  }
 }
 vector<array<C,K>> predict(const RF*realRF,const RF*imagRF,float threshold=.009f)const{
  vector<array<C,K>> a(m.T);
  for(int t=0;t<m.T;t++){
   auto&g=m.frames[t];for(int k=0;k<K;k+=2){
    C x=g.X[k];float r=f[t].M[k];float b=0;
    if(norm(x)>sq(threshold)){
     Feat z;Reg lr,li;float u=features(z,t,k,lr,li);
     if(realRF)r=u*realRF->pred(z,&lr);
     if(imagRF)b=u*imagRF->pred(z,&li);
    }
    a[t][k]=C(r,b);
   }
  }
  return a;
 }
};
