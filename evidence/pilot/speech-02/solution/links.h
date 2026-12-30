#pragma once
#include "local.h"
const int J=16; // time-neighbor radius
const int NB=16;
float bark(float f){return log1pf(f/450.f)*(NB-1.001f)/log1pf(4000.f/450.f);}
struct FSlot {
 float e=0;float f=0,p=0,p1=0,alt=0,q=0;
 float cand[NC]={};int best=0;
 float band[NB]={}; // sqrt energy
};
struct Frame {
 FSlot a[2];
 float P=0,Pr=0,S=0,label=0;
 void get(const Clip&z,const Mask&r,int t){
  auto &s=z.sp[t];auto&x=z.sal[t];
  float expo[K][2]={};
  for(int i=0;i<s.n;i++){
   float m=r.m[i];auto &v=s.pk[i];float loc=bark(v.f);int b=loc;
   P+=abs(m)*v.p;Pr+=m*v.p;
   for(int j=0;j<2;j++){
    float w=.5f*(1+(j?-m:m));float h=sq(w)/(sq(w)+sq(1-w));
    expo[i][j]=h;
    float e=h*v.p; a[j].e+=e;a[j].band[b]+=e*(1-(loc-b));a[j].band[b+1]+=e*(loc-b);
   }
   S+=v.p;
  }
  label=s.pk[0].lab>=0?1:-1;
  for(int j=0;j<2;j++){
   auto &u=a[j];float am=0,pw=0;
   for(int k=0;k<x.nc;k++){
    auto &c=x.c[k];
    float m=0,w=0,e=0;
    for(int i=0;i<s.n;i++){
     float h=hit(hd(s.pk[i].f,c.f)*.68f);
     m+=x.w[i]*h*expo[i][j];w+=x.w[i]*h;e+=s.pk[i].p*h*expo[i][j];
    }
    float h0=hit(.65f*hd(s.pk[0].f,c.f));
    float support=(m+.05f)/(w+.1f),match=e/(u.e+1.e-10f);
    float rel=c.p*(.3f+.7f*support)*(.48f+.52f*match)*(j?(1-.68f*h0):(.46f+.54f*h0));
    rel=clip(rel*(j?2.2f:1.12f));u.cand[k]=rel;
    if(rel>u.p)u.p1=u.p,u.p=rel,u.best=k;
    else u.p1=max(u.p1,rel);
   }
   u.f=x.c[u.best].f;u.alt=u.p-u.p1;
   u.q=u.p*clip(3*u.e/(s.E+.01f));
   for(float& v:u.band)v=sqrtf(v/(u.e+1.e-10f));
  }
  P/=s.E;Pr/=s.E;
 }
};
using Frames=vector<Frame>;
Frames makeframes(const Clip&a,const Masks&y,bool ev){
 Frames b(a.T);
 for(int t=0;t<a.T;t++){
  b[t].get(a,y[t],t);
  
 }
 return b;
}
inline float dot(const float*a,const float*b,int n){float s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;}
inline void fitpitch(Feat&x,const FSlot&a,const FSlot&b,const Sal&u,const Sal&v){
 float d=abs(logf(a.f/b.f)),w=a.q*b.q;
 float sc=0,sm=0,cl=0,dd=0;
 for(int i=0;i<min(5,u.nc);i++)for(int j=0;j<min(5,v.nc);j++){
  float r=a.cand[i]*b.cand[j],dis=abs(u.c[i].g-v.c[j].g),z=r*hit(.15f*dis);
  sc+=z;sm=max(sm,z);cl=max(cl,r*hit(.054f*dis));dd+=r;
 }
 x(d,abs(a.f-b.f),a.p*b.p,w,w*hit(d*11),sc,sm,cl,sc/(dd+.02f),dot(a.band,b.band,NB),mn(a.e,b.e));
}
inline void tcompare(Feat&x,const Clip&a,const Track&tr,const Frames&b,const Masks&y,int t,int u){
 auto&s=a.sp[t];auto&r=a.sp[u];auto&p=s.pk[0],&q=r.pk[0];auto&f=b[t],&g=b[u];
 auto &aa=f.a[0],&bb=f.a[1];int dt=u-t;
 x(p.f,p.p/s.E,db(p.p),db(s.E),f.P,f.Pr,aa.f,aa.p,aa.p1,aa.alt,bb.f,bb.p,bb.alt,db(bb.e),hd(p.f,aa.f),p.f/aa.f,abs(bb.f-aa.f));
 x(hd(p.f,g.a[0].f),hd(p.f,g.a[1].f));
 int k=r.nearest(p.f);x(abs(p.f-r.pk[k].f),y[u].m[k],r.pk[k].p/r.E);
 for(int z=0;z<2;z++){
  float mx=-1,v=0,dist=0,h=0;
  for(int i=0;i<r.n;i++){
   float w=hit((p.f-r.pk[i].f)/(15+abs(dt)*3+.017f*p.f))*sqrtf(r.pk[i].p/r.top);
   w*=.5f+.5f*(z?-1:1)*y[u].m[i];
   if(w>mx)mx=w,v=y[u].m[i],dist=abs(p.f-r.pk[i].f);
   h+=r.pk[i].p*match(r.pk[i].f,aa.f)*(.5f+.5f*(z?-1:1)*y[u].m[i]);
  }
  x(mx,v,dist,h/(1.e-10f+g.a[z].e));
 }
 float s1=0,s2=0,s3=0,s4=0,s5=0,sa=0,sb=0,sz=0;
 int d=dt>0?1:-1;
 for(int i=0;i<min(9,s.n);i++){
  int j=i;float c=1;
  if(abs(dt)<=R){auto &e=tr.pk[t][i].span[R+dt];j=e.k;c=e.conf;}
  else for(int l=t;l!=u;l+=d){auto &e=tr.pk[l][j].step[(d+1)/2];c*=e.c;j=e.k;}
  float r1=y[t].m[i],r2=y[u].m[j];
  float w1= r.pk[j].p/r.top, w0=s.pk[i].p/s.top;
  if(!i)x(c,r2,r2*c,w1,w1*c,j,abs(p.f-r.pk[j].f));
  float w=c*sqrtf(w0*w1);s1+=r1*r2*w;s2+=w;s3+=r1*r2*c;s4+=c;s5+=abs(r1*r2)*w;
  sa=max(sa,r1*r2*w);sb=min(sb,r1*r2*w);sz+=r1*r2*w*c;
 }
 x(s1,s3,s1/(s2+.05f),s3/(s4+.2f),s1/(s5+.05f),sa,sb,sz);
}
void tfeat(Feat&x,const Clip&a,const Track&tr,const Frames&b,const Masks&y,int t,int u){
 auto &s=a.sp[t];auto&r=a.sp[u];auto&p=s.pk[0];auto&q=r.pk[0];int dt=u-t;
 x(dt,mn(s.E,r.E),p.f-q.f,abs(p.f-q.f),abs(p.f-q.f)/(p.f+30),mn(p.p,q.p),pcost(p,q,dt));
 tcompare(x,a,tr,b,y,t,u);tcompare(x,a,tr,b,y,u,t);
 auto &f=b[t],&g=b[u];
 for(int i=0;i<2;i++)for(int j=0;j<2;j++)fitpitch(x,f.a[i],g.a[j],a.sal[t],a.sal[u]);
 float overlap=0,c=0,d=0,w=0,ca=0,cb=0,sa=0,sd=0;
 for(int i=0;i<min(s.n,10);i++)for(int j=0;j<min(r.n,10);j++){
  float dis=abs(s.pk[i].f-r.pk[j].f), m=y[t].m[i]*y[u].m[j];
  float e=sqrtf(s.pk[i].p*r.pk[j].p/(s.E*r.E)),q=hit(dis/(15+dt*3+.018f*s.pk[i].f))*e;
  w+=q;overlap+=q*m;d+=e*hit(dis/100);c+=e*m*hit(dis/100);
  ca=max(ca,q*m);cb=min(cb,q*m);sa+=m*hit(dis/20)*e;sd+=hit(dis/20)*e;
 }
 x(w,overlap,overlap/(.04f+w),c,d,c/(d+.1f),ca,cb,sa,sa/(sd+.03f));
 float low=1.e8f,high=0,mdp=1,mp=1,other=0,similar=0,mx=0,cv=1,mm=1,md=1;
 for(int l=t;l<=u;l++){
  auto&z=a.sp[l];auto&v=b[l];
  low=min(low,z.E);high=max(high,z.E);mdp=min(mdp,z.top/z.E);mp=min(mp,v.P);
  other=max(other,v.a[1].q);similar+=v.a[0].q;
  float v0=f.a[0].f+(g.a[0].f-f.a[0].f)*float(l-t)/dt;
  float q=0;for(int j=0;j<a.sal[l].nc;j++){
   auto &h=a.sal[l].c[j];q=max(q,h.p*hit((h.f-v0)/(.066f*v0)));
  }
  cv=min(cv,q);mx+=q;
  float q0=0,q1=0;
  for(int j=0;j<2;j++){
   float h=v.a[j].f;q0=max(q0,v.a[j].q*hit((h-f.a[0].f)/(.08f*f.a[0].f)));q1=max(q1,v.a[j].q*hit((h-g.a[0].f)/(.08f*g.a[0].f)));
  }
  mm=min(mm,max(q0,q1));md=min(md,min(q0,q1));
 }
 x(db(low),db(high),low/high,low/min(s.E,r.E),mdp,mp,other,similar/(1+dt),cv,mx/(1+dt),mm,md);
}
RF ftime;int bt=999;
struct Links {
 using Row=array<float,J*2+1>;
 vector<Row> a;
 int T;
 Links(const Clip&z,const Track&tr,const Frames&b,const Masks&y,Trainset*data,bool ev):T(z.T){
  a.resize(T);
  Rng rng(z.w.file.index*371UL+7);
  for(int t=0;t<T;t++){
   a[t][J]=1;
   for(int l=1;l<=J&&t+l<T;l++){
    int u=t+l;
    if(data&&!rng.prob((l<=5?.43f:.25f)*clip(1.5f*sqrtf(min(z.sp[t].E,z.sp[u].E)),.1f,1.f)))continue;
    Feat x;tfeat(x,z,tr,b,y,t,u);
    float v=b[t].label*b[u].label;
    if(data)data->add(x,v);
    else{
     float r=ftime.pred(x,bt);a[u][J-l]=a[t][J+l]=r;
     
    }
   }
  }
 }
 float get(int i,int j)const{return abs(i-j)<=J?a[i][J+j-i]:0;}
};
