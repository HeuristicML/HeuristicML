#pragma once
#include "voice.h"
constexpr int R=2*CS,FACT=16,VS=4;
struct Rel {
 float dot=0,cos=0,rel=0,c1=0,c2=0,conf=0,ov=0,imp=0;
 void compute(int i,int j,const Mix&m,const Local&l){
  float w=0,a=0,b=0,c=0,z=0;int lo=max(max(i,j)-CS,0),hi=min(min(i,j)+CS,m.T-1);
  for(int t=lo;t<=hi;t++){
   for(const auto &q:m.frames[t].p){
    if(q.index<0)break;
    float u=l.corr(i,&q),v=l.corr(j,&q);
    float e=q.amp*q.w;
    a+=e*u*u;b+=e*v*v;c+=e*u*v;z+=e*fabs(u*v);w+=e;
   }
  }
  float x=.05f*sqrtf(w)+.002f;
  ov=w;dot=c/(w+x);cos=c/(sqrt(a*b)+x);conf=z/(w+x);
  if(l.anchor[i])c1=l.corr(j,l.anchor[i]);
  if(l.anchor[j])c2=l.corr(i,l.anchor[j]);
  imp=(max(i,j)-min(i,j)<=CS?(c1+c2)*.5f:cos);
  rel=(.25f*dot+.45f*cos+.3f*imp);
  if(i==j)rel=1;
 }
};
struct Neighbors {
 vector<array<Rel,2*R+1>> data;
 void init(const Mix&m,const Local&l){
  data.resize(m.T);
  for(int i=0;i<m.T;i++)for(int j=i;j<=min(m.T-1,i+R);j++){
   auto &r=data[i][R+j-i];r.compute(i,j,m,l);
   if(j>i){auto &s=data[j][R+i-j];s=r;swap(s.c1,s.c2);}
  }
 }
 float rel(int i,int j)const{return abs(i-j)<=R?data[i][R+j-i].rel:0;}
};
using Vec=array<float,FACT>;
static inline float inner(const Vec &a,const Vec &b){float v=0;for(int j=0;j<FACT;j++)v+=a[j]*b[j];return v;}
static inline void shift(Vec &a,const Vec &b,float w){for(int j=0;j<FACT;j++)a[j]+=b[j]*w;}
static inline float length(const Vec&a){return sqrtf(inner(a,a)+1.e-10f);}
struct Discriminant {
 int n,m;
 float weight[FACT][ADIM];
 void load(ifstream&fp){
  fp.read((char*)&n,4).read((char*)&m,4);assert(n<=FACT&&m<=ADIM);
  for(int j=0;j<n;j++)fp.read((char*)weight[j],m*4);
 }
 Vec project(const Acoustic&a)const{
  Vec y={};assert(a.n>=m);
  for(int j=0;j<n;j++)for(int i=0;i<m;i++)y[j]+=a.x[i]*weight[j][i];
  return y;
 }
};
struct Basis {
 Discriminant d[VS];int np;
 int indices[64];float scales[64];
 vector<Acoustic> acoustic(const vector<View>&vv,const Local&l,const Mix&m)const{
  vector<Acoustic> z(vv.size());float center[64]={},var[64]={};float w=.0001f;
  for(int i=0;i<(int)vv.size();i++){
   z[i]=vv[i].acoustic(m.frames[i]);float u=l.anchor[i]?powf(min(l.anchor[i]->amp,.4f),.75f):0;
   for(int k=0;k<np;k++)center[k]+=z[i].x[indices[k]]*u;
   w+=u;
  }
  for(float &a:center)a/=w;
  float den=.00001f;
  for(int i=0;i<(int)vv.size();i++){
   float u=l.anchor[i]?powf(min(l.anchor[i]->amp,1.2f),1.1f):0;
   for(int k=0;k<np;k++)var[k]+=u*sq(z[i].x[indices[k]]-center[k]);
   den+=u;
  }
  for(int k=0;k<np;k++)var[k]=1/sqrtf(.55f/sq(scales[k])+.45f*var[k]/den);
  for(auto&x:z){
   float y[64];
   for(int k=0;k<np;k++)y[k]=clip((x.x[indices[k]]-center[k])*var[k],-3,3);
   for(int j=0;j<np;j++)for(int k=j;k<np;k++)x.add(y[j]*y[k]);
  }
  return z;
 }
 void load(string path="lda.bin"){
  ifstream fp(path,ios::binary);if(!fp)abort();for(auto&dd:d)dd.load(fp);
  fp.read((char*)&np,4);assert(np<=64);fp.read((char*)indices,np*4);fp.read((char*)scales,np*4);if(!fp)abort();
 }
};
static inline float awt(Peak*p){return p?sqrt(clip(p->amp-.025f,.002f,.36f)):0;}
struct Cue {
 Vec x={},smooth={};
 float w=0,raw=0,len=0,pca=0,pcaraw=0,loud=0;
};
struct Space {
 vector<Cue> a;
 float ev=0,tr=0,cov=0;
 void init(const vector<Acoustic>&vv,const Local&l,const Discriminant&D,const Neighbors&near){
  int n=vv.size();a.resize(n);float w=0,v=0;
  Vec mean={},loud={};
  for(int i=0;i<n;i++){
   auto &p=a[i];p.x=D.project(vv[i]);
   float z=awt(l.anchor[i]);p.w=z;w+=z;shift(mean,p.x,z);
   float q=l.anchor[i]?sq(l.anchor[i]->amp):0;v+=q;shift(loud,p.x,q);
  }
  for(auto&x:mean)x/=(w+1.e-7f);
  for(auto&x:loud)x/=(v+1.e-7f);
  shift(loud,mean,-1);
  for(auto&p:a){shift(p.x,mean,-1);p.raw=length(p.x);}
  // Local linear pooling with orientation from the overlap of the two masks.
  Vec C[FACT]={};
  for(int i=0;i<n;i++){
   auto&p=a[i];float s=0;
   for(int j=max(0,i-R);j<=min(n-1,i+R);j++){
    float wt=sqrtf(a[j].w+.035f)*near.rel(i,j)/(1.f+.025f*sq(i-j));
    s+=fabs(wt);shift(p.smooth,a[j].x,wt);
   }
   for(float&x:p.smooth)x/=(s+.01f);
   p.len=length(p.smooth);p.loud=inner(p.smooth,loud);
   for(int k=0;k<FACT;k++)shift(C[k],p.smooth,p.smooth[k]*p.w);
  }
  Vec u;u.fill(1.f);
  for(int it=0;it<17;it++){
   Vec z;for(int j=0;j<FACT;j++)z[j]=inner(C[j],u);
   ev=length(z);for(int j=0;j<FACT;j++)u[j]=z[j]/ev;
  }
  for(auto&p:a){p.pca=inner(u,p.smooth);p.pcaraw=inner(u,p.x);}
  for(int j=0;j<FACT;j++){tr+=C[j][j];cov+=inner(C[j],C[j]);}
  cov=sqrtf(cov)/(tr+.00001f);tr/=w+.0001f;ev/=w+.0001f;
 }
 void features(Feat&z,int i,int j)const{
  auto&x=a[i];auto&y=a[j];float b=inner(x.smooth,y.smooth);float aa=inner(x.x,y.x);
  z.sym(b,.4);z.add(b/(x.len*y.len+.001f),-1,1);
  z.sym(aa,.5);z.add(aa/(x.raw*y.raw+.001f),-1,1);
  z.pos(sq(x.len)+sq(y.len)-2*b,1.5);
  z.pos(sq(x.raw)+sq(y.raw)-2*aa,2);
  z.sym(x.pca*y.pca,.3);z.sym(x.pcaraw*y.pcaraw,.4);
  z.sym(x.loud*y.loud,.05);
  z.add(ev/(tr+.0001f));z.pos(ev,.55);z.add(cov);
  z.pos(x.len,1);z.pos(y.len,1);
 }
};
#include "continuity.h"
struct Orient {
 vector<View> vv;
 Neighbors near;
 Space sp[VS];
 Continuity cont;Separation sep[2];
 void init(const Mix&m,const Local&l,const Basis&basis,const RF*rtc=nullptr){
  vv=makeviews(m,l);near.init(m,l);
  auto z=basis.acoustic(vv,l,m);
  for(int k=0;k<VS;k++)sp[k].init(z,l,basis.d[k],near);
  if(rtc){
   cont.init(*this,l,*rtc);
   sep[0].init(sp[0],cont,l,.045f,.8f,.58f,.008f);
   sep[1].init(sp[3],cont,l,.16f,.7f,.5f,.018f);
  }
 }
 void features(int i,int j,Feat&z,const Local&l)const{
  if(vv[i].v.amplitude<vv[j].v.amplitude)swap(i,j);
  auto&a=vv[i];auto&b=vv[j];int d=abs(i-j);
  auto&u=a.v;auto&v=b.v;
  z.pos(d,10);z.pos(d,2);
  auto r=d<=R?near.data[i][j-i+R]:Rel();
  z.add(r.dot,-1,1);z.add(r.cos,-1,1);z.add(r.rel,-1,1);z.add(r.c1,-1,1);z.add(r.c2,-1,1);z.add(r.conf);z.pos(r.ov,3);
  z.pos(u.amplitude,.7);z.pos(v.amplitude,.7);z.pos(u.weight,2);z.pos(v.weight,2);
  z.add(a.clarity);z.add(b.clarity);z.add(u.quality);z.add(v.quality);
  z.add(u.g,0,NP);z.add(v.g,0,NP);z.pos(abs(u.g-v.g),25);
  z.pos(abs(a.w.g-v.g),25);z.pos(abs(b.w.g-u.g),25);z.pos(abs(a.w.g-b.w.g),25);
  z.sym((u.g-l.ps.centr)*(v.g-l.ps.centr),500);
  z.sym((u.g-a.w.g)*(v.g-b.w.g),500);
  z.add(a.w.quality);z.add(b.w.quality);z.pos(a.w.weight,1);z.pos(b.w.weight,1);
  z.add(u.amplitude/(u.amplitude+a.w.amplitude+.00001f));z.add(v.amplitude/(v.amplitude+b.w.amplitude+.00001f));
  // Low harmonic phase comparisons
  C p=u.h[0]*conj(v.h[0]),q=u.h[1]*conj(v.h[1]);
  z.sym(real(p*p*conj(q)),.08);z.pos(mag(p)*mag(q),.18);
  z.sym(real(p*q*conj(u.h[2])*v.h[2]),.08);
  z.pos(fabs(u.harm[0]-v.harm[0]),1.5);z.pos(fabs(u.spec[0]-v.spec[0]),2);
  for(auto &s:sp)s.features(z,i,j);
  if(!cont.path.empty()){
   z.add(d<=RR?cont.rel(i,j):0,-1,1);
   for(auto&s:sep)s.features(z,i,j);
  }
 }
 Data sample(const Local&l,RNG&rng,int n)const{
  vector<float> w;float a=0;
  int T=vv.size();for(auto q:l.anchor){a+=q?q->amp+.1f:0;w.push_back(a);}
  auto draw=[&](){return int(lower_bound(w.begin(),w.end(),uni(rng)*a)-w.begin());};Data d;
  for(int k=0;k<n;k++){
   int i=draw(),j=draw();if(rng()%100<18)j=i+(rng()%2?1:-1)*(1+int(7*uni(rng)));
   if(j<0||j>=T||i==j||!l.anchor[i]||!l.anchor[j])continue;
   float target=l.anchor[i]->target*l.anchor[j]->target;
   Feat z;features(i,j,z,l);d.add(z,target>0?1:-1);
  }
  return d;
 }
};
// Predicted signed correlations between the two-way orientations of frames.
// For a tractable eigenproblem use short range and sampled long range pairs,
// normalize their rows separately, and take a weighted sum. The iteration
// below is a linear power method (with a small shift and removal of some DC).
struct Pairset {
 vector<Edge> longrange,shortrange;
 void build(const Orient&o,const Local&l,const RF&rf,int ng=opt("NG",64)){
  RNG rng(3021);int n=o.vv.size();
  for(int i=0;i<n;i++){
   if(!l.anchor[i])continue;
   float w=awt(l.anchor[i]);
   for(int k=-R;k<ng;k++){
    int j=k<0?i-k:rng()%n;
    if(j>=n||!l.anchor[j]||(k>=0&&abs(j-i)<=R))continue;
    Feat z;o.features(i,j,z,l);float p=rf.pred(z);
    float wt=w*awt(l.anchor[j]);
    if(k>=0)longrange.push_back({i,j,wt,p});
    else shortrange.push_back({i,j,wt,p});
   }
  }
 }
 float solve(const Orient&o,vector<float>&x,float lm=.36f,float ce=.02f){
  int n=o.vv.size();x.resize(n);vector<float>wt(n),dg(n),dl(n);
  float den=0;
  for(int i=0;i<n;i++){x[i]=o.sp[0].a[i].pca;wt[i]=o.sp[0].a[i].w;den+=wt[i];}
  for(auto&e:longrange){dg[e.i]+=e.wt;dg[e.j]+=e.wt;}
  for(auto&e:shortrange){dl[e.i]+=e.wt;dl[e.j]+=e.wt;}
  for(int i=0;i<n;i++){
   dg[i]=(1-lm)/(dg[i]+.01f);dl[i]=lm/(dl[i]+.05f);
  }
  float ev=0;vector<float>u(n),v(n);
  auto multiply=[&](vector<float>&y,const vector<Edge>&pairs){
   fill(y.begin(),y.end(),0.f);
   for(auto &e:pairs){float a=e.wt*e.val;y[e.i]+=a*x[e.j];y[e.j]+=a*x[e.i];}
  };
  for(int it=0;it<20;it++){
   multiply(u,longrange);multiply(v,shortrange);
   float avg=0;
   for(int i=0;i<n;i++){x[i]=dg[i]*u[i]+dl[i]*v[i]+.025f*x[i];avg+=wt[i]*x[i];}
   avg/=den+.000001f;float s=0;
   for(int i=0;i<n;i++){x[i]-=ce*avg;s+=wt[i]*sq(x[i]);}
   ev=sqrt(s/(den+.000001f));for(auto&a:x)a/=ev+1.e-10f;
  }
  return ev-.025f;
 }
};
static void anchor_masks(Mix&m,const Local&l,const vector<float>&x,float temp=1.f,float boost=1.25f){
 for(auto q:m.nodes){
  float a=0,b=0;
  for(int j=max(0,q->t-CS);j<=min(q->t+CS,m.T-1);j++)if(l.anchor[j]){
   float u=l.corr(j,q);float w=(1+abs(u))*(j==q->t?2:1)/(1+.14f*sq(j-q->t));
   a+=w*clip(x[j]*temp,-1,1)*u;b+=w;
  }
  q->mask=clip(a*boost/(b+.00001f),-1,1);
 }
}
