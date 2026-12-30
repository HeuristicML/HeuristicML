#pragma once
#include "pair.h"
// An oriented, confidence weighted summary for each estimated speaker
// represented in several complementary feature spaces.
inline float hard(float z,float mult=1.6f){return cl(z*mult,-1,1);}
inline float sgn(float z){return z>=0?1:-1;}
struct Profile {
 float w=0,e=0,sum=0,sqsum=0,wp=0,wp2=0,ple=0,pp2=0,tilt=0,br=0;
 Vector tim={},phase={};Bands shape={};
 void add(const Desc&d,const Person&u,int i,float x){
  w+=x;e+=x*d.a.le;sum+=x*d.a.lp;sqsum+=x*sq(d.a.lp);tilt+=x*d.a.tilt;br+=x*d.a.bright;
  wp+=x*d.a.pr;wp2+=x*d.b.pr;ple+=x*d.b.pr*d.b.lp;pp2+=x*d.b.pr*sq(d.b.lp);
  for(int k=0;k<D;k++){tim[k]+=x*u.timbre.X[i][k];phase[k]+=x*u.phase.X[i][k];}
  for(int k=0;k<NB;k++)shape[k]+=x*d.centered[k];
 }
 void norm(){
  float a=1.f/(w+1.e-7);e*=a;sum*=a;sqsum=sqrt(max(0.f,sqsum*a-sq(sum))+.006f);
  tilt*=a;br*=a;wp*=a;
  ple/=(wp2+1.e-7f);pp2=sqrt(max(0.f,pp2/(wp2+1.e-7f)-sq(ple))+.006f);
  for(float &x:tim)x*=a;for(float &x:phase)x*=a;for(float &x:shape)x*=a;
 }
};
struct Resolve {
 const Views&v;const Person&u;const Graph&g;const vf&raw;
 float lam;
 int T;
 Resolve(const Views&v,const Person&u,const Graph&g,const vf&p,float eig):v(v),u(u),g(g),raw(p),lam(eig),T(v.T){}
 void anchored(int t,Feat&x,float ori){
  float ws=0,y=0,strong=0,agree=0,conf=0,pair=0,pair2=0,su=0,so=0;
  Profile pm[2];
  for(int a=0;a<g.R;a++){
   int i=g.anchor[a];if(abs(i-t)<12)continue;
   float q=raw[i]*ori;float wt=g.weight[a],c=hard(q);auto &d=v.v[i];
   float z=g.mat[t*g.R+a]*sgn(q);
   ws+=wt;strong+=wt*(z>.5f);agree+=wt*(z>0);y+=wt*z;conf+=wt*abs(c);pair+=wt*abs(z);pair2+=wt*z*abs(z);
   su+=q>0?wt*z:0;so+=q<=0?wt*z:0;
   pm[q<0].add(d,u,i,wt*abs(c)*(.2f+d.a.pr));
  }
  float r=1.f/(ws+1.e-7);
  x.add(strong*r,agree*r,y*r,conf*r,pair*r,pair2*r,su*r,so*r);
  auto &a=pm[0],&b=pm[1];a.norm();b.norm();
  auto &f=v.v[t];
  float p=f.a.lp,q=f.b.lp,e=f.a.le;
  x.add(a.w,b.w,a.w-b.w,a.sum,b.sum,a.sqsum,b.sqsum,a.e,b.e);
  float l=abs(p-b.sum)-abs(p-a.sum),m=abs(q-a.sum)-abs(q-b.sum);
  x.add(l,m,l+m,abs(p-a.sum),abs(p-b.sum),abs(p-b.sum)/b.sqsum-abs(p-a.sum)/a.sqsum);
  x.add(abs(e-b.e)-abs(e-a.e),abs(a.tilt-f.a.tilt)-abs(b.tilt-f.a.tilt),abs(a.br-f.a.bright)-abs(b.br-f.a.bright));
  x.add(scprod(f.centered,a.shape)-scprod(f.centered,b.shape),dist(a.shape,b.shape));
  for(auto *s:{&u.timbre,&u.phase}){
   auto &c=s==&u.timbre?a.tim:a.phase;auto &d=s==&u.timbre?b.tim:b.phase;
   for(auto *sample:{&s->X[t],&s->S[t],&s->Z[t],&s->V[t]}){
    float h=0,ha=0,hb=0,r=0,pos=0,neg=0,n=0;
    for(int j=0;j<D;j++){
     float z=(*sample)[j];float e=(c[j]-d[j])*s->scale[j];
     h+=e*z;r+=z*(c[j]-d[j]);n+=e*(c[j]-d[j]);
     ha+=s->scale[j]*sq(c[j]-z);hb+=s->scale[j]*sq(d[j]-z);
     if(e*z>0)pos+=e*z;else neg+=e*z;
    }
    x.add(h,r,hb-ha,h/(n+.03f));
    if(sample==&s->V[t])x.add(ha,hb,n,pos,neg);
   }
  }
 }
 void context(int t,Feat&x,float ori){
  auto &f=v.v[t];
  float mean=0,sw=0,nw=0,cw=0,ws=0,hp=0,hq=0,xp=0,xq=0,es=0,ew=0,sg=0;
  float y[2]={},yw[2]={},cmin=0,cmax=0,cs=0,wt=0,sp=0,sgt=0,rg=0;
  for(int r=1;r<=28;r++){
   for(int side:{0,1}){
    int j=t+(side?1:-1)*r;if(j<0||j>=T)continue;
    auto &a=v.v[j];float c=ori*hard(raw[j]);float z=expkernel(r/16.f)*(.25f+sqrt(a.wt));
    float b=.039f+.014f*r;
    float u=expkernel((a.a.lp-f.a.lp)/b)*a.a.pr,v0=expkernel((a.b.lp-f.a.lp)/b)*a.b.pr;
    float k=expkernel((a.a.lp-f.b.lp)/b)*a.a.pr,l=expkernel((a.b.lp-f.b.lp)/b)*a.b.pr;
    float h=(u-v0)*(.25f+f.a.pr)+(l-k)*f.b.pr;
    float p=expkernel(sqrt(dist(f.a.b,a.a.b))*.22f/(1+.07f*r));
    float neg=expkernel(sqrt(dist(f.a.b,a.b.b))*.22f/(1+.07f*r));
    float e=expkernel((f.a.le-a.a.le)/(.43f+.15f*r));
    mean+=z*c;sw+=z;nw+=z*abs(c);ws+=z*abs(h);cw+=z*c*h;
    hp+=z*c*(u-v0);hq+=z*c*(l-k);xp+=z*(u+v0);xq+=z*(k+l);
    es+=z*c*p*e;ew+=z*p*e;sg+=z*c*p;sgt+=z*c*(p-neg);
    y[side]+=z*c*h;yw[side]+=z*abs(h);
    float am=abs(c);cmin=min(cmin,c);cmax=max(cmax,c);cs+=c*am;wt+=am;
    float m=expkernel(r*.2f);sp+=m*c*h;rg+=m*c*p;
   }
   if(r==2||r==8||r==27){
    x.add(mean/(sw+.0001f),nw/(sw+.0001f),cw,cw/(ws+.02f),ws,hp,hq,xp,xq,es,es/(ew+.02f),sg,sgt,min(y[0],y[1]),max(y[0],y[1]),min(yw[0],yw[1]),cmin,cmax,cs/(wt+.01f));
   }
  }
 }
 void neighbors(int t,Feat&x,float ori){
  // Posterior speaker profiles, averaged over all voiced regions and
  // also taken over a soft neighborhood of each candidate's F0.
  struct VoiceMean {
   Vector tim={},ph={};float w=0;
   void add(const Vector&a,const Vector&b,float wt){
    w+=wt;
    for(int k=0;k<D;k++){tim[k]+=wt*a[k];ph[k]+=wt*b[k];}
   }
   void finish(){for(int i=0;i<D;i++){tim[i]/=w+.03f;ph[i]/=w+.03f;}}
  };
  VoiceMean profile[3][2];
  float p=v.v[t].a.lp,q=v.v[t].b.lp;
  for(int i=0;i<T;i+=3){
   if(abs(i-t)<10)continue;
   auto &f=v.v[i];int b=raw[i]*ori>0;float w=sqrt(f.wt)*abs(hard(raw[i],1.15f));
   float aa=w*sq(f.a.pr),bb=.5f*w*sq(f.b.pr);
   profile[0][b].add(u.timbre.X[i],u.phase.X[i],aa);profile[0][1-b].add(u.timbre.S[i],u.phase.S[i],bb);
   for(int j=1;j<=2;j++){
    float h=j==1?p:q;
    float m=aa*expkernel((h-f.a.lp)*5.5f),n=bb*expkernel((h-f.b.lp)*5.5f);
    profile[j][b].add(u.timbre.X[i],u.phase.X[i],m);profile[j][1-b].add(u.timbre.S[i],u.phase.S[i],n);
   }
  }
  for(auto &p:profile)for(auto &h:p)h.finish();
  for(int j=0;j<3;j++){
   x.add(profile[j][1].w,profile[j][0].w,(profile[j][1].w+.1f)/(profile[j][0].w+.1f));
   for(auto *s:{&u.phase,&u.timbre}){
    auto &p=profile[j][1],&q=profile[j][0];auto &a=s==&u.phase?p.ph:p.tim;auto &b=s==&u.phase?q.ph:q.tim;
    for(auto *y:{&s->X[t],&s->S[t],&s->V[t]}){
     float v=0,z=0,w=0,c=0,n=0;
     for(int k=0;k<D;k++){
      float m=(*y)[k],d=a[k]-b[k],r=sqrt(s->scale[k]);
      v+=m*d*r;z+=r*d*(m-.5f*(a[k]+b[k]));w+=d*d*r;c+=sq(m)*r;n+=m*d;
     }
     x.add(v,z,n,v/sqrt((c+.2f)*(w+.2f)));
    }
   }
  }
 }
 void features(int t,Feat&x){
  x.n=0;auto &q=v.v[t];float ori=sgn(raw[t]);
  x.add(abs(raw[t]),lam,q.z,q.a.pr,q.b.pr,q.a.lp,q.b.lp,q.rho,q.avg,q.le,q.a.voiced,q.b.voiced,q.a.peaky,q.b.peaky,q.a.tilt,q.b.tilt,q.a.le,q.b.le,abs(q.a.lp-q.b.lp),v.d.sd,abs(q.rel));
  anchored(t,x,ori);context(t,x,ori);neighbors(t,x,ori);
 }
 vf apply(const Forest&m) {
  Feat x;vf p(T);
  for(int t=0;t<T;t++){features(t,x);p[t]=sgn(raw[t])*m(x);}
  return p;
 }
 int align(const Local&l){
  float a=0;for(int i=0;i<T;i++)a+=hard(raw[i])*l.fr[i].target;
  return sgn(a);
 }
 void samples(const Local&l,Data&d){
  int sign=align(l);Feat x;
  for(int t=0;t<T;t++){
   auto &q=l.fr[t];features(t,x);
   float y=sign*sgn(q.target)*sgn(raw[t]);
   float wt=.01f+sqrt(abs(q.target));
   d.add(x,y,wt);
  }
 }
};
