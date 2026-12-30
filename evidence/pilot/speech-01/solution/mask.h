#pragma once
#include "pitch.h"
struct Atom {
 float mask=0,f,energy,truth;int lo,hi;
};
struct LF {
 vector<Atom> a;
 float p,q,h,g,E; // primary and secondary pitch values and confidence, power
 float target=0,corr=0,ratio=0; // ONLY for scoring/training
};
struct Local {
 vector<LF> fr;int T;
 void init(const Wave&w,const Track&tr){
  T=w.T;fr.resize(T);
  for(int t=0;t<T;t++){
   auto &s=tr.fr[t];auto &b=fr[t];
   b.p=s.pitch;b.q=s.pitch2;b.h=s.prob;b.g=s.prob2;b.E=s.power;
   ST x,y;ft.fft(w.x,t,x);if(w.ref())ft.fft(w.a,t,y);
   int lo=0;
   for(int j=0;j<s.v.size();j++){
    auto &p=s.v[j];int hi=K;
    if(j+1<s.v.size()){
     int k=p.i;
     for(int l=p.i+1;l<=s.v[j+1].i;l++)if(norm(x[l])<norm(x[k]))k=l;
     hi=k+1;
    }
    float en=0,dy=0;
    for(int k=lo;k<hi;k++){
     en+=norm(x[k]);if(w.ref())dy+=dot(x[k],2.f*y[k]-x[k]);
    }
    b.a.push_back({0,p.f,en,dy,lo,hi});lo=hi;
   }
  }
 }
 void labels(const Track&tr){
  for(int t=0;t<T;t++){
   auto &b=fr[t];float d=0,z=0;
   for(auto &v:b.a){d+=v.truth*v.mask;z+=v.energy*sq(v.mask);}
   b.target=d;b.corr=cl(d/(z+0.000001),-1,1);
   if(tr.truth.size()){auto q=tr.truth[t];b.ratio=(q.a.power-q.b.power)/q.ps();}
  }
 }
};
struct HContext {
 float pitch=0,other=0,weight=0,rel=0;int t;
};
struct Masker {
 const Track&tr;Local &loc;
 struct Aux {float kp,kq,ap,aq;};
 vector<vector<Aux>> aux;
 Masker(const Track&t,Local&l):tr(t),loc(l){
  aux.resize(tr.T);
  for(int t=0;t<tr.T;t++){
   auto &s=tr.fr[t];
   for(auto &v:s.v){
    float ap=0,aq=0;
    for(auto &u:s.choices){float m=kern(v.f,u.f);
     if(abs(u.f-s.pitch)<.065*s.pitch)ap=max(ap,m*u.qual);
     else aq=max(aq,m*max(u.second,.75f*u.qual));
    }
    aux[t].push_back({kern(v.f,s.pitch),kern(v.f,s.pitch2),ap,aq});
   }
  }
 }
 HContext ctx[2][10];
 void prep(int t){
  auto &s=tr.fr[t];
  for(int b=0;b<2;b++){
   float p=b?s.pitch2:s.pitch;
   int k=0;
   for(int step:{-1,1,-2,2,-3,3,-5,5,-8,8}){
    int r=min(tr.T-1,max(0,t+step));auto &q=tr.fr[r];
    float best=0,base=0,pit=p,other=0;
    for(auto &a:q.choices){
     float zz=max(a.qual,.85f*a.second);
     float h=zz*expkernel((p-a.f)/(p*(.022+.012*abs(step))+2));
     if(h>best){best=h;pit=a.f;base=zz;other=a.f==q.pitch?q.pitch2:q.pitch;}
    }
    ctx[b][k++]={pit,other,best,base,r};
   }
  }
 }
 void features(int t,int j,Feat &x){
  auto &s=tr.fr[t];auto &a=s.v[j];auto &m=aux[t][j];
  float f=a.f, inv=1.f/(s.suma+1.e-9f),p=s.pitch,q=s.pitch2;
  int n=harm(f,p),g=harm(f,q);
  float d=f-n*p,e=f-g*q;
  x.n=0;
  x.add(s.prob,s.prob2,p,q,s.power,f,a.a,a.a*inv,n,g,abs(d),abs(e),d,e,abs(d)-abs(e),abs(d)/p,abs(e)/q);
  x.add(m.kp,m.kq,m.kp-m.kq,m.ap,m.aq,m.ap-m.aq,abs(p-q),s.prob-s.prob2,s.v.size(),s.high,s.suma);
  float hp=0,hq=0,up=0,uq=0,bp=0,bq=0,bn=0,eb=0;
  float al=0,bl=0,tl=0,lo=1e5,hi=1e5,ac=0,bc=0;
  float nearby=0,loud=0;
  for(int k=0;k<s.v.size();k++)if(k!=j){
   auto &v=s.v[k];auto &r=aux[t][k];
   float del=v.f-f,u=abs(del),z=v.a;
   hp+=z*r.kp;hq+=z*r.kq;up+=z*r.kp*(1-r.kq);uq+=z*r.kq*(1-r.kp);
   float loc=1/(1+sq(u/380));
   bp+=z*loc*r.kp;bq+=z*loc*r.kq;bn+=z*loc*(1-r.kp)*(1-r.kq);eb+=z*loc;
   if(u<720){tl+=z;al+=z*r.kp;bl+=z*r.kq;}
   if(del<0)lo=min(lo,u);else hi=min(hi,u);
   float v0=(u/(p)+.5f);ac+=z*kern(u,p);bc+=z*kern(u,q);
   if(u<180.f)nearby=max(nearby,z);
   loud=max(loud,z);
  }
  x.add(hp*inv,hq*inv,up*inv,uq*inv,(hp-hq)*inv,up/(uq+1.e-6),bp*inv,bq*inv,bn*inv,bp/(eb+1.e-9),bq/(eb+1.e-9),bn/(eb+1.e-9),bp/(bq+1.e-9),a.a/(a.a+eb));
  x.add(al*inv,bl*inv,tl*inv,lo,hi,ac*inv,bc*inv,(ac-bc)*inv,nearby/a.a,a.a/(loud+1.e-9));
  float in[2][10];
  float sum0=0,max0=0,near0=0,near1=0;
  float sy[2]={},ws[2]={},amps[2]={},ma[2]={},nm[2]={},dn[2]={},side[2][2]={},elig[2]={},rel[2]={};
  for(int k=0;k<10;k++){
   auto &a0=ctx[0][k];auto &r=tr.fr[a0.t];
   // track nearby spectral ridge
   float maxz=0,F=f,am=0;
   for(auto &v:r.v){
    float d=abs(v.f-f);float w=1+sq(d/((k<4?21.f:34.f)+.009f*f));
    float y=v.a/(w*w);
    if(y>maxz){maxz=y;F=v.f;am=v.a;}
   }
   float cor=sqrt(maxz/a.a),weight=min(1.f,cor)*(k>=6?.55f:1.f);sum0+=cor;max0=max(max0,cor);
   if(k<2){near0+=am/a.a;near1+=abs(F-f);}
   for(int b:{0,1}){
    auto &c=ctx[b][k];float h=kern(F,c.pitch);
    float z=weight*c.weight;
    sy[b]+=h*z;ws[b]+=z;ma[b]=max(ma[b],z*h);nm[b]+=weight*c.rel*h;dn[b]+=c.weight;
    amps[b]+=sqrt(am/a.a)*c.weight;
    side[b][k%2]+=h*z;
    if(k<4){elig[b]+=z*h;rel[b]+=z;}
   }
  }
  x.add(sum0,max0,near0,near1);
  for(int b=0;b<2;b++)x.add(sy[b],sy[b]/(ws[b]+1.e-6),ws[b],ma[b],nm[b],dn[b],amps[b],min(side[b][0],side[b][1]),max(side[b][0],side[b][1]),elig[b],rel[b]);
  x.add(sy[0]-sy[1],sy[0]/(sy[1]+1.e-5),ma[0]-ma[1],elig[0]-elig[1]);
 }
 void process(const Forest&m,Data *d=nullptr,Rng*r=nullptr,int stride=1){
  Feat x;
  for(int t=0;t<tr.T;t++){
   if(d&&(*r)(stride))continue;
   auto &b=loc.fr[t];prep(t);
   int sign=d?tr.truth[t].orient(b.p):0;
   for(int j=0;j<b.a.size();j++){
    auto &a=b.a[j];
    if(a.energy<1.e-7+0.00015*b.E){a.mask=b.h*.55f;continue;}
    if(d){
     if(r->fr()>min(1.f,sqrt(a.energy/(b.E+.01f))*3+.08f))continue;
     features(t,j,x);
     d->add(x,cl(sign*a.truth/(a.energy+1.e-10),-1.04f,1.04f),min(1.5f,sqrt(a.energy)+.04f));
    }else{
     features(t,j,x);a.mask=m(x);
    }
   }
  }
 }
};
