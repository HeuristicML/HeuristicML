#pragma once
#include "mask.h"
const int NB=32;using Bands=array<float,NB>;
inline float mel(float f){return log1pf(f/800.f)*((NB-1)/logf(6));}
float bf[NB];
void band_init(){for(int i=0;i<NB;i++)bf[i]=800.f*(expf(i*logf(6)/(NB-1))-1);}
struct Voice {
 float lp,pr,le,la,lh,tilt,voiced,bright,low,cent,peaky,peak,first,env;
 Bands b;
 void extract(const LF &z,bool other){
  float p=other?z.q:z.p;lp=l2(p);pr=other?z.g:z.h;
  float e=0,ae=0,h=0,fhi=0,flo=0,ce=0,mx=0,f0=0;
  Bands raw={};
  for(auto &a:z.a){
   float f=a.f,c=.5f*(1+(other?-a.mask:a.mask)),v=c*sqrt(a.energy);
   float w=sq(v),k=kern(f,p);
   e+=w;ae+=v;h+=v*k;ce+=v*f;
   if(f>1300)fhi+=v;if(f<380)flo+=v;
   if(abs(f-p)<.23*p)f0+=v;
   if(w>mx){mx=w;peak=f;}
   float id=mel(f);int i=min(NB-2,int(id));float d=id-i;raw[i]+=v*(1-d);raw[i+1]+=v*d;
  }
  if(mx==0)peak=0;
  le=.5f*l2(e+1.e-8);la=l2(ae+1.e-4);lh=l2(h+1.e-4);peaky=mx/(e+1.e-9f);first=f0/(ae+1.e-6);
  tilt=l2(fhi+1.e-4)-la;low=l2(flo+1.e-4)-la;
  voiced=h/(ae+1.e-6);bright=l2(fhi+1.e-4);cent=ce/(ae+1.e-6);
  float avg=0;
  for(int i=0;i<NB;i++){
   float v=raw[i]+.62f*(raw[max(0,i-1)]+raw[min(NB-1,i+1)])+.18f*(raw[max(0,i-2)]+raw[min(NB-1,i+2)]);
   avg+=(b[i]=l2(v+.0016f*ae+.00035f));
  }
  env=avg/NB;for(auto &v:b)v-=env;
 }
};
struct Desc {
 Voice a,b;
 float z=0,zn=0,rho=0,le,wt,avg,pprob;
 float pos=0,pos2=0,rel=0,sep=0,rel2=0;
 Bands centered;
};
struct Distro {
 float mu=0,sd=0,mid=0,skew=0,balance=0,spread=0;
 float ep=0;Bands center={};vf samples,w;
 void fit(vector<Desc>&v){
  int T=v.size();float sum=0,sx=0,sxx=0;float sum2=0;
  for(auto &d:v){
   for(Voice *u:{&d.a,&d.b}){
    float x=u->lp,h=u->pr;
    float a=sq(h)*exp2f(.28f*max(-6.f,u->le));
    samples.push_back(x);w.push_back(a);sum+=a;sx+=a*x;
   }
   sum2+=d.wt;for(int i=0;i<NB;i++)center[i]+=d.wt*d.a.b[i];
   ep+=d.wt*d.a.le;
  }
  for(auto &v:center)v/=sum2;ep/=sum2;
  mu=sx/(sum+1.e-8);
  for(int j=0;j<w.size();j++)sxx+=w[j]*sq(samples[j]-mu);
  sd=sqrt(sxx/(sum+1.e-8)+.0025f);
  mid=mu;
  for(int it=0;it<4;it++){
   float a=0,b=0,u=0,v=0;
   for(int j=0;j<w.size();j++)if(samples[j]<mid){a+=w[j];u+=w[j]*samples[j];}else{b+=w[j];v+=w[j]*samples[j];}
   float lo=u/(a+1.e-8),hi=v/(b+1.e-8);mid=.5f*(lo+hi);balance=a/(sum+1.e-8);spread=hi-lo;
  }
  for(auto &d:v){
   for(int i=0;i<NB;i++)d.centered[i]=d.a.b[i]-center[i];
   d.pos=(d.a.lp-mu)/sd;d.pos2=(d.b.lp-mu)/sd;
   d.rel=(d.a.lp-mid)/(spread+.1);d.rel2=(d.b.lp-mid)/(spread+.1);
   d.sep=(d.a.lp-d.b.lp)*d.b.pr;
  }
 }
};
struct Summary {
 float sp=0,sq=0,hp=0,hq=0,e=0,f=0,b=0,c=0;
 Bands x={},y={};
 void add(const Desc&u,float pp,float qq){
  float w=abs(pp);
  auto &a=pp>0?u.a:u.b;auto &d=pp>0?u.b:u.a;
  sp+=w*a.pr*a.lp;hp+=w*a.pr;sq+=w*d.pr*d.lp;hq+=w*d.pr;
  e+=w*a.le;f+=w*d.le;
  float r=w*(.05f+a.pr),s=w*(.05f+d.pr);
  b+=r;c+=s;
  for(int i=0;i<NB;i++){x[i]+=r*a.b[i];y[i]+=s*d.b[i];}
 }
 void finish(float w,const Bands&center){
  sp/=hp+1.e-8;sq/=hq+1.e-8;e/=w+1.e-8;f/=w+1.e-8;
  hp/=w+1.e-8;hq/=w+1.e-8;
  for(int i=0;i<NB;i++){x[i]=x[i]/(b+1.e-8)-center[i];y[i]=y[i]/(c+1.e-8)-center[i];}
 }
};
inline float scprod(const Bands&a,const Bands&b){float s=0;for(int i=0;i<NB;i++)s+=a[i]*b[i];return s;}
inline float dist(const Bands&a,const Bands&b){float s=0;for(int i=0;i<NB;i++)s+=sq(a[i]-b[i]);return s;}
struct Views {
 int T;vector<Desc> v;Distro d;vector<Summary> sm;
 void init(const Local&l){
  T=l.T;v.resize(T);sm.resize(T);
  for(int t=0;t<T;t++){
   auto &q=v[t];auto &r=l.fr[t];q.a.extract(r,false);q.b.extract(r,true);
   q.le=.5f*l2(r.E+1.e-8);
   for(auto &a:r.a){q.z+=a.energy*sq(a.mask);q.zn+=a.energy*a.mask;}
   q.rho=q.z/(r.E+1.e-9);q.avg=q.zn/(r.E+1.e-9);q.wt=sqrt(.002f+q.z);
  }
  d.fit(v);
  for(int t=0;t<T;t++){
   float sw=0;auto &s=sm[t];
   float p=v[t].a.lp;
   for(int j=max(0,t-10);j<=min(T-1,t+10);j++){
    float r=abs(j-t);
    auto &u=v[j];
    float a=u.a.pr*expkernel((u.a.lp-p)/(.05f+.021f*r));
    float b=u.b.pr*expkernel((u.b.lp-p)/(.05f+.021f*r));
    float w=j==t?1.0f:((a>b?a:-b)*expkernel(r*.176f));
    s.add(u,w,0);sw+=abs(w);
   }
   s.finish(sw,d.center);
  }
 }
 void framefeats(Feat&x,const Desc&u){
  x.add(u.a.lp,u.b.lp,u.a.pr,u.b.pr,u.pos,u.pos2,u.rel,u.sep,u.a.le,u.b.le,u.le,u.avg,u.rho,u.a.voiced);
 }
 void features(int t,int j,Feat&x){
  if(v[t].z<v[j].z)swap(t,j);
  auto &a=v[t];auto &b=v[j];int dt=abs(j-t);
  x.n=0;x.add(dt,d.sd,d.mu,d.spread,d.balance,abs(d.mu-d.mid));
  framefeats(x,a);framefeats(x,b);
  float u=abs(a.a.lp-b.a.lp),v1=abs(a.a.lp-b.b.lp),w=abs(a.b.lp-b.a.lp),z=abs(a.b.lp-b.b.lp);
  x.add(u,v1,w,z,u-v1,u-w,u+z-v1-w,u*min(a.a.pr,b.a.pr));
  x.add(u/d.sd,abs(a.pos)+abs(b.pos),a.pos*b.pos,a.rel*b.rel,min(abs(a.rel),abs(b.rel)),a.sep*b.sep,a.rel*b.sep,a.sep*b.rel);
  x.add(abs(a.a.le-b.a.le),abs(a.le-b.le),abs(a.a.la-b.a.la),abs(a.a.tilt-b.a.tilt),abs(a.a.bright-b.a.bright),abs(a.a.low-b.a.low),abs(a.a.env-b.a.env),abs(a.a.cent-b.a.cent),abs(a.a.peaky-b.a.peaky),abs(a.a.first-b.a.first),abs(a.a.peak-b.a.peak));
  x.add((a.a.le-d.ep)*(b.a.le-d.ep),dist(a.a.b,b.a.b),scprod(a.centered,b.centered),dist(a.a.b,b.b.b),dist(a.b.b,b.a.b),dist(a.b.b,b.b.b));
  auto &s=sm[t];auto &h=sm[j];
  x.add(s.hp,h.hp,s.hq,h.hq,abs(s.e-h.e),abs(s.f-h.f),u-abs(s.sp-h.sp),abs(s.sp-h.sp),abs(s.sp-h.sq),abs(s.sq-h.sp),abs(s.sq-h.sq));
  x.add((s.sp-d.mu)*(h.sp-d.mu),(s.sp-d.mid)*(h.sp-d.mid),(s.sp-s.sq)*(h.sp-h.sq),(s.sp-d.mu)*(h.sp-h.sq),(s.sp-s.sq)*(h.sp-d.mu));
  x.add(dist(s.x,h.x),scprod(s.x,h.x),scprod(s.y,h.y),scprod(s.x,h.y),scprod(s.y,h.x));
  x.add((s.e-d.ep)*(h.e-d.ep),(s.e-s.f)*(h.e-h.f));
 }
};
