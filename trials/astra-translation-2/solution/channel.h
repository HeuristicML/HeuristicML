#pragma once
#include "decoder.h"
// Score a complete hypothesis, marginalizing over word positions in both
// directions. Unlike the phrase model this is independent of derivation.
namespace Channel {
const int R=14;
struct Distributions {
 struct Jump {float h[2*R+1]={};float n=0;
  void see(int d){h[clamp(d,-R,R)+R]++;n++;}
  void smooth(const Jump&p,float tau){for(int i=0;i<=2*R;i++)h[i]=(h[i]+tau*p.h[i])/(n+tau);}
 };
 Jump global;
 vector<Jump> before,after,both;
 int k;bool dir;const VI*c;
 void fit(bool reverse){
  dir=reverse;auto&classes=dir?ty:sx;c=&classes.c;k=classes.k;
  both.resize(k*k);before.resize(k);after.resize(k);
  for(auto&p:train){
   const VI&x=dir?p.y:p.x;const VI&y=dir?p.x:p.y;
   VI j(y.size(),-1);for(auto[a,b]:p.a){int u=dir?b:a,v=dir?a:b;if(j[v]<0)j[v]=u;}
   int prev=Bos,last=-1;j.push_back(x.size());
   for(int i:j)if(i>=0){int next=i<x.size()?(*c)[x[i]]:Eos;
    int d=i-last;global.see(d);before[prev].see(d);after[next].see(d);both[prev*k+next].see(d);
    prev=next;last=i;
   }
  }
  for(auto&v:global.h)v=(v+1)/(global.n+2*R+1);
  for(auto&d:before)d.smooth(global,150);
  for(auto&d:after)d.smooth(global,150);
  for(int i=0;i<k;i++)for(int j=0;j<k;j++){
   auto &r=both[i*k+j];Jump z;float sum=0;
   for(int d=0;d<=2*R;d++)sum+=(z.h[d]=before[i].h[d]*after[j].h[d]/global.h[d]);
   for(auto&v:z.h)v/=sum;
   r.smooth(z,450);
   r.h[0]*=.1f;r.h[R*2]*=.1f;
  }
 }
 float get(int a,int b,int d)const{return both[a*k+b].h[clamp(d,-R,R)+R];}
};
struct Work {
 VF tr,s,t,em,loc,post,fw;VI cls;
 int n;
 void set(const Distributions&model,const VI&words,float p0){
  n=words.size();cls.resize(n+1);cls[n]=Bos;
  for(int i=0;i<n;i++)cls[i]=(*model.c)[words[i]];
  tr.resize((n+1)*(n+1));
  for(int i=0;i<=n;i++){
   auto*d=&tr[i*(n+1)];float z=0;
   for(int j=0;j<=n;j++)z+=(d[j]=model.get(cls[i],j==n?Eos:cls[j],j-(i==n?-1:i)));
   z=(1-p0)/z;for(int j=0;j<=n;j++)d[j]*=z;
  }
 }
 float calc(int m,float p0){
  s.assign(n+1,0);s[n]=1;t.resize(n+1);
  float ll=0;
  for(int j=0;j<m;j++){
   float*e=&em[j*(n+1)];fill(t.begin(),t.end(),0);
   for(int i=0;i<=n;i++)if(s[i]>1.e-11f){
    float a=s[i];float*d=&tr[i*(n+1)];
    #pragma omp simd
    for(int b=0;b<n;b++)t[b]+=d[b]*a;
   }
   float z=0;float v=e[n]*p0;
   for(int i=0;i<n;i++)z+=(t[i]=t[i]*e[i]+s[i]*v);
   z+=(t[n]=s[n]*v);z=max(1.e-26f,z);ll+=logf(z);z=1/z;
   for(int i=0;i<=n;i++)s[i]=t[i]*z;
  }
  float end=0;for(int i=0;i<=n;i++)end+=s[i]*tr[i*(n+1)+n];
  return ll+logf(end+1.e-10f);
 }
};
struct Model {
 Distributions forward,backward;float p0;
 void one(int id,List&v)const{
  auto&x=query[id].x;int n=x.size();Work u,w;
  u.set(forward,x,p0);
  Dict<int> yi;VI yy;
  for(auto&h:v)for(int y:h.y){int &b=yi[y];if(!b){b=yy.size()+1;yy.push_back(y);}}
  int l=yy.size();VF f((n+1)*l),r(f.size()),un(n);
  for(int i=0;i<n;i++)un[i]=lex.counts.at(ij(x[i],0)).fe+.0000001f;
  for(int b=0;b<l;b++){
   int y=yy[b];int start=b*(n+1);f[start+n]=lex.counts.at(y).ef+1.e-7f;
   for(int i=0;i<n;i++){
    auto z=lex.counts.at(ij(x[i],y));
    if(z.c>0){float d=1-.25f/z.c;f[start+i]=d*z.ef;r[start+i]=d*z.fe;}
    else if(copy_id[x[i]]==y)f[start+i]=r[start+i]=.1f;
   }
  }
  for(auto&h:v){
   auto&y=h.y;int m=y.size();w.set(backward,y,p0);
   u.em.resize((n+1)*m);w.em.resize((m+1)*n);
   for(int i=0;i<n;i++)w.em[i*(m+1)+m]=un[i];
   for(int j=0;j<m;j++){
    int b=yi.at(y[j])-1;copy_n(&f[b*(n+1)],n+1,&u.em[j*(n+1)]);
    for(int i=0;i<n;i++)w.em[i*(m+1)+j]=r[b*(n+1)+i];
   }
   float a=u.calc(m,p0),b=w.calc(n,p0);
   h.f[Cxy]=a+3.8f*m;h.f[Cyx]=b;

  }
 }
 void run(vector<List>&r){
  forward.fit(false);backward.fit(true);p0=cfg.F("cp0",.16);
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<r.size();i++)one(i,r[i]);
  tick("channel likelihoods");
 }
};
}
