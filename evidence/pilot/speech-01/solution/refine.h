#pragma once
#include "resolve.h"
struct Tone {float f=100,r=0,v=0,sd=0,E=0;};
struct PitchPoint {float f,conf,e;};
struct CenterFFT {
 array<cx,K> rot;
 CenterFFT(){for(int k=0;k<K;k++)rot[k]=polar(1.f,float(k*pi*L/N));}
 void operator()(const Wave&w,int t,ST&b){ft.fft(w.x,t,b);for(int k=0;k<K;k++)b[k]*=rot[k];}
};
inline cx normphase(cx a){return a*(1.f/(abs(a)+1.e-10f));}
// Each row: signed alignment of the two pitch choices, and smoothed
// speaker-specific pitch tracks from a locally linear consensus fit.
struct Row {
 float post,sg,co,raw;
 Tone tone[2];PitchPoint pitch[2];
};
struct Paths {
 const Local&l;const Views&v;int T;vector<Row> r;
 Paths(const Local&l,const Views&v,const vf &post,const vf &p):l(l),v(v),T(l.T),r(T){
  for(int t=0;t<T;t++){
   auto &x=r[t];x.post=post[t];x.sg=sgn(post[t]);x.co=abs(post[t]);x.raw=p[t];
   auto &s=l.fr[t];auto &z=v.v[t];
   x.pitch[0]={s.p,s.h,exp2f(z.a.le)};
   x.pitch[1]={s.q,s.g,exp2f(z.b.le)};
  }
  for(int t=0;t<T;t++)for(int b:{0,1}){
   r[t].tone[b]=fit(t,b);
  }
 }
 Tone fit(int t,int b){
  auto &a=r[t];float ori=b?-a.sg:a.sg;
  // candidates from neighboring frames are important where the two
  // harmonic series overlap or one of them is much quieter.
  struct Cand {float f,w,dt,e;};Cand c[40];int n=0;
  for(int j=max(t-8,0);j<=min(t+8,T-1);j++){
   float dt=j-t;
   for(int k:{0,1}){
    float rel=(k?-1:1)*ori*hard(r[j].post,1.13f);
    auto y=r[j].pitch[k];
    float w=sq(y.conf)*(.514f+.486f*rel)*expkernel(dt*.29f);
    if(t==j)w=sq(y.conf)*(b==k?2.45f:.005f);
    if(w>.0004f)c[n++]={y.f,w,dt,y.e};
   }
  }
  float peak=a.pitch[b].f,best=0;
  auto weight=[](float p,const Cand&x){return expkernel((x.f-p)/((.026f+.012f*abs(x.dt))*p+1.f));};
  for(int j=-1;j<n;j++){
   if(j>=0&&(c[j].w<.015f||abs(c[j].dt)>4))continue;
   float p=j<0?a.pitch[b].f:c[j].f,w=0;
   for(int i=0;i<n;i++)w+=weight(p,c[i])*c[i].w;
   if(w>best){best=w;peak=p;}
  }
  float slope=0,err=0,E=0,tot=0;
  for(int it=0;it<2;it++){
   float su=0,suu=1.7f,sf=0,suf=0;err=0;E=0;tot=0;
   for(int i=0;i<n;i++){
    float u=c[i].dt,f=c[i].f,y=peak+u*slope;
    float w=c[i].w*weight(y,c[i]);
    su+=w*u;suu+=w*u*u;sf+=w*(f-peak);suf+=w*u*(f-peak);tot+=w;err+=w*sq(f-y);E+=w*c[i].e;
   }
   float den=tot*suu-su*su+.001f;
   slope=cl((suf*tot-su*sf)/den,-.035f*peak,.035f*peak);
   peak+=(sf*suu-suf*su)/den;
  }
  return {cl(peak,45,485),tot,slope,sqrt(err/(tot+.0001f)),E/(tot+.0001f)};
 }
};
// Adaptive, harmonic phase predictors for each voice. We collect normalized
// third-order products across an utterance, conditioned loosely on pitch.
const int NH=10, NPH=24;
struct Triads {
 int a[NPH],b[NPH],c[NPH],n=0;
 Triads(){for(int i=1;i<=4;i++)for(int j=i;i+j<=NH;j++){a[n]=i;b[n]=j;c[n++]=i+j;}assert(n<=NPH);}
};
const Triads tri;
struct Proto {
 cx v[NPH]={};float w[NPH]={};float sum=0;
 void add(const Proto&y,float s){for(int i=0;i<tri.n;i++){v[i]+=y.v[i]*s;w[i]+=y.w[i]*s;}sum+=s;}
};
struct Vote {
 cx z={};float w=0,s=0;
 void add(cx x,float p){z+=x;s+=abs(x);w+=p;}
};
struct Harmony {
 cx h[NH+1]={};float level[NH+1]={};
 Vote v[NH+1];
 Proto obs;
 void sample(const LF&l,const ST&x,float p,int sec){
  for(auto &a:l.a){
   int n=harm(a.f,p);if(n>NH)continue;
   float match=expkernel((a.f-n*p)/bandwidth(a.f));float amp=sqrt(a.energy);
   float w=match*(.55f+.45f*(sec?-a.mask:a.mask));
   float val=w*amp;
   if(val>level[n]){
    level[n]=val;int k=int(a.f/df+.5f);
    float wt=sqrt(w)*min(1.f,amp/(.005f+.035f*sqrt(l.E)));
    h[n]=normphase(x[k])*wt;
   }
  }
  for(int i=0;i<tri.n;i++){
   obs.v[i]=h[tri.a[i]]*h[tri.b[i]]*conj(h[tri.c[i]]);obs.w[i]=abs(obs.v[i]);
  }
 }
 void predict(const Proto&ref){
  for(int i=0;i<tri.n;i++){
   int a=tri.a[i],b=tri.b[i],c=tri.c[i];
   cx mean=ref.v[i]*(1.f/(ref.w[i]+.012f*ref.sum+1.f));
   v[a].add(mean*h[c]*conj(h[b]),abs(h[c]*h[b]));
   if(a!=b)v[b].add(mean*h[c]*conj(h[a]),abs(h[c]*h[a]));
   v[c].add(conj(mean)*h[a]*h[b],abs(h[a]*h[b]));
  }
 }
};
struct PitchStats {
 static const int M=25;
 array<Proto,M> bank={};
 float peak[K]={},energy[K]={},pw=0,mu=0,muu=0,wt=0;
 void init(const Paths&x,const vector<array<Harmony,2>>&h,int label){
  for(int t=0;t<x.T;t++){
   auto &q=x.r[t];auto &f=x.l.fr[t];int b=q.sg==label?0:1;
   float post=hard(q.post,1.15f)*label;
   for(auto &a:f.a){float z=.5f*(1+post*a.mask);int k=int(a.f/df+.5f);peak[k]+=sqrt(a.energy)*z;energy[k]+=a.energy*z;pw+=a.energy*z;}
   float p=q.pitch[b].f;float w=q.co*sq(q.pitch[b].conf)*(b?.5f:1.f)*sqrt(q.pitch[b].e);
   wt+=w;mu+=w*p;muu+=w*p*p;
   float l=(l2(p)-5.75f)*8;
   for(int j=0;j<M;j++)bank[j].add(h[t][b].obs,w*(.25f+expkernel((j-l)*.37f)));
  }
  mu/=wt+.00001f;muu=sqrt(max(0.f,muu/(wt+.00001f)-mu*mu)+50.f);
 }
 const Proto&lookup(float p)const{return bank[max(0,min(M-1,int((l2(p)-5.75f)*8+.5f)))];}
};
// Estimate residual harmonic phases by cancelling an approximate
// minimum-phase contribution from the current vocal tract. Capture the
// repeatable structure of these residuals separately for both voices.
struct Music {
 static const int H=10;
 struct Phase {
  cx correction[H+1];float loga[H+1],gain;
  Vote votes[H+1];Proto obs;
  void init(const Harmony&src){
   float tot=0;for(int k=1;k<=H;k++)tot+=src.level[k];
   gain=lg(tot+.001f);float mean=0;
   for(int k=1;k<=H;k++){
    loga[k]=lg(src.level[k]+.008f*tot+.0004f);mean+=loga[k]/H;
   }
   loga[0]=loga[1];
   for(int i=1;i<=H;i++){
    float p=0;
    for(int j=-H;j<=H;j++){
     int d=i-j;p+=d/(.16f+float(d*d))*(loga[abs(j)]-mean);
    }
    correction[i]=polar(1.f,.28f*p);
   }
   for(int i=0;i<tri.n;i++){
    cx a=correction[tri.a[i]]*correction[tri.b[i]]*conj(correction[tri.c[i]]);
    obs.v[i]=src.obs.v[i]*a;obs.w[i]=src.obs.w[i];
   }
  }
  void predict(const Harmony&src,const Proto&ref){
   for(int i=0;i<tri.n;i++){
    int a=tri.a[i],b=tri.b[i],c=tri.c[i];
    cx inv=conj(correction[a]*correction[b])*correction[c];
    cx mean=ref.v[i]*inv*(1.f/(ref.w[i]+.008f*ref.sum+.5f));
    if(a!=b){
     votes[a].add(mean*src.h[c]*conj(src.h[b]),abs(src.h[c]*src.h[b]));
     votes[b].add(mean*src.h[c]*conj(src.h[a]),abs(src.h[c]*src.h[a]));
    }
    votes[c].add(conj(mean)*src.h[a]*src.h[b],abs(src.h[a]*src.h[b]));
   }
  }
 };
 struct Profile {
  Proto proto;
  float wt=0,x[H+1]={},xx[H+1]={},d[H+1]={};
  void add(const Phase&f,float w){
   proto.add(f.obs,w);wt+=w;
   for(int i=1;i<=H;i++){x[i]+=w*f.loga[i];xx[i]+=w*sq(f.loga[i]);d[i]+=w*(f.loga[i]-f.gain);}
  }
  void finish(){
   for(int i=1;i<=H;i++){
    x[i]/=wt+.01f;xx[i]=sqrt(max(.09f,xx[i]/(wt+.01f)-sq(x[i])));d[i]/=wt+.01f;
   }
  }
 };
 vector<array<Phase,2>> v;
 static const int M=25;
 Profile p[2][M];
 static int bin(float f){return max(0,min(M-1,int((l2(f)-5.75f)*8+.5f)));}
 void init(const Paths&path,const vector<array<Harmony,2>>&hm){
  v.resize(path.T);
  for(int i=0;i<path.T;i++){
   auto &r=path.r[i];
   for(int b:{0,1}){
    auto &c=v[i][b];c.init(hm[i][b]);
    int s=b^(r.sg<0);float pitch=(l2(r.pitch[b].f)-5.75f)*8;
    float w=r.co*sq(r.pitch[b].conf)*(b?.35f:1.f)*sqrt(r.pitch[b].e);
    for(int j=0;j<M;j++)p[s][j].add(c,w*(.08f+expkernel((pitch-j)*.55f)));
   }
  }
  for(auto &side:p)for(auto &z:side)z.finish();
  for(int i=0;i<path.T;i++)for(int b:{0,1}){
   auto &r=path.r[i];int s=b^(r.sg<0);
   v[i][b].predict(hm[i][b],p[s][bin(r.pitch[b].f)].proto);
  }
 }
 void features(Feat&x,const Row&r,int t,float f,cx ph,float level,float im=1)const{
  float gain[2]={},shape[2]={},re[2]={},hi[2]={};
  for(int b:{0,1}){
   float pitch=r.pitch[b].f;int idx=bin(pitch);int s=b^(r.sg<0);auto &a=v[t][b];auto &q=p[s][idx];
   int k=harm(f,pitch);
   Vote z=k<=H?a.votes[k]:Vote();cx val=z.z*conj(ph)*(1.f/(z.w+.15f));
   x.add(val.real(),im*val.imag(),abs(val),val.real()/(abs(val)+.04f),z.w);
   k=min(H,k);
   float other=expf(a.gain)-expf(a.loga[k]);float est=lg(max(.0001f,other+expf(level)));
   float wanted=q.d[k]+est;
   x.add(q.x[k],q.d[k],q.xx[k],level-q.x[k],level-wanted,(level-q.x[k])/q.xx[k],a.gain,est,q.wt);
   gain[b]=q.x[k];shape[b]=wanted;re[b]=val.real();hi[b]=im*val.imag();
  }
  x.add(gain[0]-gain[1],shape[0]-shape[1],re[0]-re[1],hi[0]-hi[1]);
 }
};
struct Refine {
 Music music;
 const Local&l;const Views&v;Paths path;int T;float lam;
 vector<ST> st;
 vector<array<Harmony,2>> hm;PitchStats profiles[2];
 Refine(const Wave&w,const Local&l,const Views&v,const vf&post,const vf&p,float lam):l(l),v(v),path(l,v,post,p),T(l.T),lam(lam),st(T),hm(T){
  CenterFFT ft;
  for(int i=0;i<T;i++){
   ft(w,i,st[i]);
   for(int b:{0,1})hm[i][b].sample(l.fr[i],st[i],path.r[i].pitch[b].f,b);
  }
  music.init(path,hm);
  for(int k=0;k<2;k++)profiles[k].init(path,hm,2*k-1);
  for(int i=0;i<T;i++){
   auto &q=path.r[i];
   for(int b:{0,1})hm[i][b].predict(profiles[(b?-q.sg:q.sg)>0].lookup(q.pitch[b].f));
  }
 }
 void votes(Feat&x,int t,float f,cx phase){
  auto &r=path.r[t];
  float align[2]={};
  for(int b:{0,1}){
   int n=harm(f,r.pitch[b].f);
   auto &u=hm[t][b];
   Vote z=n<=NH?u.v[n]:Vote();
   cx e=z.z*conj(phase)*(1.f/(z.w+.3f));
   align[b]=e.real();
   x.add(e.real(),abs(e.imag()),abs(e),z.w,z.s,e.real()/(abs(e)+.04f));
  }
  x.add(align[0]-align[1],align[0]+align[1]);
 }
 void ridge(Feat&x,int t,int j){
  auto &s=l.fr[t];auto &q=path.r[t];auto &a=s.a[j];
  float freq=a.f,amp=sqrt(a.energy);
  int k=int(freq/df+.5f);cx z=normphase(st[t][k]);
  float sm=0,sw=0,sup=0,nm=0,ampm=0,hp=0,hw=0,ep=0,sgp=0;
  float side[2]={},si[2]={},cw=0,cm=0,ev=0,evw=0,mx0=0,mx1=0;
  float A=0,pl=0,pw=0,cp=0;
  for(int d:{1,2,3,4,6,8,11}){
   cx rot=polar(1.f,freq*d*(2*pi*H/8000.f));
   for(int b:{0,1}){
    int i=t+(b?d:-d);if(i<0||i>=T)continue;
    auto &r=path.r[i];auto &h=l.fr[i];float ori=q.sg*hard(r.post,1.2f);
    float raw=q.sg*r.raw;
    float w0=18.f+1.5f*d+freq*(.006f+.003f*d);
    float best=0,F=0,y=0,p=0,au=0,energy=0;
    for(auto &o:h.a){
     float del=abs(o.f-freq)/w0;if(del>3.5f)continue;
     float e=sqrt(o.energy),g=expkernel(del);
     float strength=g*e;
     energy+=strength;
     if(strength>best){best=strength;F=o.f;y=o.mask*ori;p=o.mask*raw;au=e;}
    }
    float wt=min(1.5f,sqrt(best/amp));
    sm+=y*wt;sw+=wt;sup+=abs(y)*wt;nm+=p*wt;side[b]+=y*wt;si[b]+=wt;A+=min(5.f,best/amp);
    mx0=max(mx0,y*wt);mx1=min(mx1,y*wt);
    float g=amp/(amp+abs(amp-au));
    ampm+=y*g*wt;
    float py=kern(freq,r.pitch[0].f)*r.pitch[0].conf,sy=kern(freq,r.pitch[1].f)*r.pitch[1].conf;
    hp+=ori*(py-sy);hw+=py+sy;
    ep+=ori*(r.pitch[0].e-r.pitch[1].e)/(r.pitch[0].e+r.pitch[1].e+1.e-6f);sgp+=ori;
    float freqm=(F+freq)*.5f;
    if(best>0){
     int kn=int(F/df+.5f);cx yphase=normphase(st[i][kn]);
     cx c=conj(z)*yphase;float h=(c*polar(1.f,(b?-1:1)*freqm*d*(2*pi*H/8000.f))).real();
     float w=wt*max(0.f,h);cm+=w*y;cw+=w;
     if(d<=2){pl+=wt*h;pw+=wt;cp+=wt*y*h;}
    }
   }
   if(d==2||d==6||d==11){
    x.add(sm,sm/(sw+.01f),sup,sw,nm,ampm,hp,hw,ep,sgp,min(side[0],side[1]),max(side[0],side[1]),mx0,mx1,cm,cm/(cw+.03f),A);
   }
  }
  x.add(pl,pw,cp);
 }
 void features(Feat&x,int t,int j){
  x.n=0;auto &y=l.fr[t];auto &q=path.r[t];auto &a=y.a[j];auto &g=v.v[t];int k=int(a.f/df+.5f);float f=a.f;
  float eta=q.sg*q.raw;
  x.add(a.mask,q.co,eta,q.co*a.mask,eta*a.mask,f,a.energy,a.energy/(y.E+1.e-9),y.E,lam,g.rho,g.avg,y.h,y.g,y.p,y.q,abs(y.p-y.q));
  int n=harm(f,y.p),m=harm(f,y.q);
  float d=f-n*y.p,e=f-m*y.q;
  x.add(n,m,d,e,abs(d),abs(e),abs(d)-abs(e),(d+e)/(abs(d-e)+1)*sgn(d-e));
  int pri=q.sg>0;
  float diff[2],en[2]={},pk[2]={};
  for(int b:{0,1}){
   auto &u=q.tone[b];int z=harm(f,u.f);float delta=f-z*u.f;diff[b]=delta;
   x.add(u.f,u.v,u.r,u.sd,u.E,z,delta,abs(delta),abs(delta)/u.f,abs(u.f-q.pitch[b].f),q.pitch[b].e);
   auto &s=profiles[pri^b];
   for(int i=max(0,k-3);i<=min(K-1,k+3);i++){
    float w=expkernel((i-k)*.65f);en[b]+=w*s.energy[i];pk[b]+=w*s.peak[i];
   }
   x.add(abs(y.p-s.mu)/s.muu,abs(y.q-s.mu)/s.muu,s.mu,s.muu,s.pw/T);
  }
  float u=diff[0],b=diff[1];
  x.add(abs(u)-abs(b),abs(u-b),(u+b)*sgn(u-b)/(abs(u-b)+1),q.tone[0].r-q.tone[1].r,(en[0]-en[1])/(en[0]+en[1]+.001f),(pk[0]-pk[1])/(pk[0]+pk[1]+.001f));
  float e1=0,e2=0,mass=0,m0=0,mt=0,ma=0,up=0,uq=0;
  for(int i=0;i<y.a.size();i++)if(i!=j){auto &r=y.a[i];
   float v=sqrt(r.energy),w=1/(1+sq((r.f-f)/250));
   e1+=v*r.mask*w;e2+=v*w;mass+=v;m0+=v*r.mask;mt+=v*abs(r.mask);ma+=r.energy*r.mask;
   up+=v*kern(r.f,q.tone[0].f);uq+=v*kern(r.f,q.tone[1].f);
  }
  x.add(e1/(e2+.0001f),e2,m0/(mass+.0001f),mt/(mass+.0001f),ma,up,uq);
  cx ph=normphase(st[t][k]);votes(x,t,f,ph);ridge(x,t,j);music.features(x,q,t,f,ph,.5f*lg(a.energy));
 }
 int align()const{float a=0;for(int i=0;i<T;i++)a+=l.fr[i].target*path.r[i].post;return sgn(a);}
 void samples(Data&d,Rng&r,int stride){
  int sign=align();Feat x;
  for(int t=0;t<T;t++)if(r(stride)==0){
   auto &q=l.fr[t];
   for(int j=0;j<q.a.size();j++){
    auto &a=q.a[j];if(a.energy<1.e-7f+.00008f*q.E)continue;
    if(r.fr()>min(1.f,.08f+3*sqrt(a.energy/(q.E+.005f))))continue;
    features(x,t,j);
    float y=sign*path.r[t].sg*cl(a.truth/(a.energy+1.e-10f),-1.08f,1.08f);
    d.add(x,y,.015f+min(1.5f,sqrt(a.energy)));
   }
  }
 }
 void apply(const Forest&m,Local&b){
  Feat x;
  for(int t=0;t<T;t++){
   auto &q=l.fr[t];
   for(int j=0;j<q.a.size();j++){
    auto &a=q.a[j];float val=path.r[t].post*a.mask;
    if(a.energy>=1.e-7f+.00008f*q.E){features(x,t,j);val=path.r[t].sg*m(x);}
    b.fr[t].a[j].mask=val;
   }
  }
 }
};
