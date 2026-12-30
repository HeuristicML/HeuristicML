#pragma once
#include "spec.h"
RF fpitch;
void pitchfeat(Feat &x,const Clip &a,int t,int k){
 const Sal& z=a.sal[t]; const Pitch &p=z.c[k];float f=p.f;int g=p.g;
 const Spec &b=a.sp[t];
 float s=z.c[0].s,e=z.c[0].e,alt=z.c[min(z.nc-1,k==0?1:0)].s;
 x(f,k,p.s,p.e,s,e,s-p.s,e-p.e,p.s-alt,e-p.e+s-p.s,z.sm,db(b.E),b.top/b.E);
 for(int m:{-OCT,OCT,-152,152,-56,56}){int j=g+m;x((j>=-2&&j<NG+2)?z.nearby(j,4)-p.s:-1.f);}
 for(int m:{4,9,18})x(z.s[gi(g-m)]-p.s,z.s[gi(g+m)]-p.s);
 const Pitch &o=z.c[min(z.nc-1,k==0?1:0)];
 float f2=o.f;
 x(f2,f/f2,abs(f-f2)/f,hd(f,f2),hd(f2,f));
 float r=0,ra=0,r2=0,pw=0,p2=0,ma=0,mp=0,w=0,odd=0,low=0,solo=0,ss=0,sk=0,qu=0,ba=0,br=0;
 float av[10]={},ad[10],dev1=0,dev2=0;
 fill(ad,ad+10,10);
 for(int i=0;i<b.n;i++){
  const auto &v=b.pk[i];float d=dev(v.f,f);float m=match(v.f,f);int h=harm(v.f,f);
  float u=match(v.f,f2),q=z.w[i]*z.sm;
  if(i<4)x(v.f,v.p/b.E,abs(d),m,h);
  ra+=q*m;r+=q*m*m;w+=q*sqrtf(m);pw+=m*v.p;p2+=v.p*m*m;ma=max(ma,m*v.p);mp=max(mp,q*m);odd+=q*m*(h%2);low+=q*m*(h<=3);solo+=q*m*(1-u);ss+=q*pos(m-u);sk+=q*m*abs(v.skew);qu+=q*m*v.qual;
  r2+=q*u*pos(1-m);ba+=v.p*pos(m-u);br+=v.p*pos(u-m);
  if(h<=10){av[h-1]=max(av[h-1],z.w[i]*m);ad[h-1]=min(ad[h-1],abs(d)/(8+.005f*v.f));}
  dev1+=q*m*d;dev2+=q*m*d*d;
 }
 for(int i=b.n;i<4;i++)x(0,0,300,0,1);
 x(r,ra,w,pw/b.E,p2/b.E,ma/b.E,mp,odd,odd/(ra+.01f),low,r-mp,ra-mp,pw/b.E-ma/b.E,solo,ss,r2,ss-r2,ba/b.E,br/b.E,sk/(ra+.01f),qu/(ra+.01f),dev1,dev2);
 x.put(10,av);x.put(6,ad);
 for(int l:{1,3,6}){
  float mx=-2,mn=2,mi=2,me=0,dp=0,dm=0,rt=0;
  for(int j:{-l,l}){
   const auto &u=a.pit(t+j);int rad=2+2*l;float sm=-2;int idx=g;
   for(int h=gi(g-rad);h<=gi(g+rad);h++)if(u.s[h]>sm)sm=u.s[h],idx=h;
   float c=u.s[g];mx=max(mx,sm);mn=min(mn,sm);mi=min(mi,c);me+=c;dp+=idx-g;dm+=abs(idx-g);rt+=sm-u.c[0].s;
  }
  x(mx,mn,mi,me,dp,dm,rt,mx+mn-rt,mx+mn-2*p.s,mx+mn+2*p.s);
 }
}
float labpitch(const Pitch& p,const label2& l){
 float q=0;for(int j=0;j<2;j++){
  float m=l[j].energy/(l[0].energy+l[1].energy);
  q=max(q,l[j].voice*sqrtf(sqrtf(m))*clip(2.65f-abs(p.f-l[j].f)/(1.4f+.015f*l[j].f)));
 }
 return q;
}
int bp=999;
void pitches(Clip &a,Trainset *tr=nullptr,bool ev=false){
 Rng r(a.w.file.index*71+12);
 for(int t=0;t<a.T;t++){
  auto &s=a.sal[t];auto &sp=a.sp[t];
  for(int k=0;k<s.nc;k++){
   if(tr&&k>=3&&!r.prob(.23f))continue;
   Feat x;pitchfeat(x,a,t,k);
   if(tr)tr->add(x,labpitch(s.c[k],a.lab[t]));
   else s.c[k].pred=fpitch.pred(x,bp);
  }
 }
 if(tr)return;
 for(int t=0;t<a.T;t++){
  auto &s=a.sal[t];auto &sp=a.sp[t];
  for(int k=0;k<s.nc;k++){
   auto &v=s.c[k];float m=0;
   for(int dt:{-3,-2,-1,1,2,3}){
    auto &z=a.pit(t+dt);float b=0;
    for(int j=0;j<z.nc;j++){auto &c=z.c[j];float d=abs(c.g-v.g)/(4.f+abs(dt)*2.f);b=max(b,c.pred*pos(1-.35f*d*d));}
    m+=b;
   }
   v.p=v.pred*.74f+m*(.26f/6);
  }
  sort(s.c,s.c+s.nc,[](auto &a,auto &b){return a.p>b.p;});
  
 }
}
