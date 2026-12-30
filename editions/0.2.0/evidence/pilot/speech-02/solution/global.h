#pragma once
#include "voice.h"
int stride=4;
void gfeat(Feat &x,const Scene&s,const vector<Proj>&p,int i,int j){
 auto&a=s.k[i];auto&b=s.k[j];auto&u=p[i];auto&v=p[j];
 x(s.fmean,s.fsd,s.emean,s.esd);
 auto self=[&](const Key&k){
  auto&r=k.h[0];auto&o=k.h[1];x(r.f,r.f-s.fmean,r.w,r.conf,r.dev,r.sl,r.pa,r.alt-r.f,r.mx,o.f,o.w,o.conf,o.dev,abs(o.f-r.f),o.w/(r.w+.01f),k.lev,k.maxe,db(k.e),k.conf,k.co,k.opp,k.pur,k.ov,k.dur);
 };
 self(a);self(b);
 float d=abs(a.h[0].f-b.h[0].f),pr=(a.h[0].f-s.fmean)*(b.h[0].f-s.fmean),e=(a.lev-s.emean)*(b.lev-s.emean);
 x(d,d/(s.fsd+.03f),pr,pr/(.001f+sq(s.fsd)),abs(a.lev-b.lev),abs(a.maxe-b.maxe),abs(db(a.e)-db(b.e)),e,e/(1+sq(s.esd)),abs(a.pur-b.pur),abs(a.ov-b.ov),abs(a.conf-b.conf),abs(a.h[0].dev-b.h[0].dev));
 for(int l=0;l<2;l++)for(int m=0;m<2;m++){
  auto &k=a.h[l];auto&h=b.h[m];
  float d=abs(k.f-h.f),w=min(k.conf,h.conf);
  x(d,w,d*w,w*hit(7*d),abs(k.sl-h.sl),min(abs(k.f-h.alt),abs(k.alt-h.f)));
 }
 float pos=abs(a.h[1].f-b.h[1].f)+d,neg=abs(a.h[0].f-b.h[1].f)+abs(a.h[1].f-b.h[0].f);
 x(pos-neg,abs(a.h[0].f-b.h[1].f)-d,abs(a.h[1].f-b.h[0].f)-d,(a.h[0].f-a.h[1].f)*(b.h[0].f-b.h[1].f));
 auto align=[&](const Voice &p,const Voice&q,const Voice& a,const Voice&b,int lo,int hi){
  float x1=dot(p.v+lo,q.v+lo,hi-lo),x2=dot(a.v+lo,q.v+lo,hi-lo),x3=dot(p.v+lo,b.v+lo,hi-lo);
  x(x1,x1/(.05f+sqrtf(::pos(x2*x3))),x3+x2-2*x1,x3,x2);
 };
 for(auto [l,r]:vector<pair<int,int>>{{0,SR},{SR,SR+SH},{SR+SH,S0},{S0,S1},{S1,S2},{S2,SV},{0,S0},{0,SV}}){
  align(u.centered,v.pr1,v.centered,u.pr1,l,r);
  align(u.local,v.pr3,v.local,u.pr3,l,r);
 }
 align(u.centered,v.pr2,v.centered,u.pr2,0,SV);align(u.local,v.pr4,v.local,u.pr4,0,SV);
 float mid=dot(u.local.v,v.pr4.v,SV),l=dot(u.opp.v,v.pr4.v,SV),r=dot(v.opp.v,u.pr4.v,SV),nd=dot(u.opp.v,v.pr5.v,SV);
 x(l,r,nd,mid-l-r+nd,mid-l,mid-r,l+r);
 for(int m=0;m<2;m++){
  int lo=m?B1*2:0,n=m?B2:B1;
  for(int k=0;k<2;k++){
   float ca=0,cb=0,cc=0,d=0,l1=0,s=0;
   for(int z=lo+n*k;z<lo+n*k+n;z++){
    float f=a.v.v[z],g=b.v.v[z];ca+=f*f;cb+=g*g;cc+=f*g;d+=sq(f-g);l1+=abs(f-g);s+=u.local.v[z]*v.local.v[z];
   }
   x(cc/(sqrtf(ca*cb)+1.e-7f),d,l1,s);
  }
 }
 for(int k=SR+SH;k<S0;k++)x(abs(a.v.v[k]-b.v.v[k]),u.local.v[k]*v.local.v[k]);
}
RF fpair;int bg=999;
struct Graph {
 int n;VF w;
 Graph(int n=0):n(n),w(n*n){}
 float& operator()(int i,int j){return w[i*n+j];}
 float operator()(int i,int j)const{return w[i*n+j];}
 float* operator[](int i){return w.data()+i*n;}
};
Graph global(const Scene&s,int ix,Trainset *data,bool ev){
 int n=s.n();vector<Proj> p(n);Rng rng(ix*77185+233);Graph M(n);
 for(int i=0;i<n;i++)p[i].calc(s,i);
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
  auto&a=s.k[i];auto&b=s.k[j];
  float w=a.wgt*b.wgt;
  if(data&&(a.t-b.t<=21||!rng.prob(min(.8f,7200.f/(n*n))*clip(1.25f*w,.12f,1.f))))continue;
  Feat x;gfeat(x,s,p,i,j);
  float v=a.label*b.label;
  if(data)data->add(x,v);
  else {
   float r=M(i,j)=M(j,i)=fpair.pred(x,bg);
   
  }
 }
 return M;
}
