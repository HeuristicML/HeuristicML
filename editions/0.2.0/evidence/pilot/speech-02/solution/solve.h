#pragma once
#include "global.h"
struct Sol{
 VF r,prob;float rms=0,cor=0;
};
struct Params{
 float loc=2.f,bias=.04f,shrink=3.f,soft=2.6f,damp=0.f;
};
Sol solve(const Scene&s,const Graph&M,const Neighbors&D,Params p){
 int n=s.n();Graph A(n);VF r0(n),norm(n),w(n);
 for(int j=0;j<n;j++)w[j]=s.k[j].wgt;
 for(int i=0;i<n;i++){
  float sc=1.e-6f;
  for(int j=0;j<n;j++)if(i!=j){
   auto&a=s.k[i],&b=s.k[j];float c=D(a.t,b.t),q=abs(c)*p.loc*(s.n()/125.f);
   float g=M(i,j);
   A(i,j)=w[j]*(g-p.bias)+q*c;
   sc+=w[j]+q;
  }
  norm[i]=sc;for(int j=0;j<n;j++)A(i,j)/=sc;
 }
 Rng rng(1234);Sol best;float score=0;
 for(int b=0;b<5;b++){
  VF u(n),r(n);float v=0;
  for(int i=0;i<n;i++)u[i]=rng.unif()-.5f;
  for(int it=0;it<30;it++){
   float tot=0;for(int i=0;i<n;i++){r[i]=dot(A[i],u.data(),n);tot+=sq(r[i]);}
   v=sqrtf(tot/n);
   for(int i=0;i<n;i++)u[i]=tanhf((it<10?.85f/(.00001f+v):p.soft*sqrtf(.46f/(.075f+v)))*r[i]);
  }
  if(v>=score){best={r,u,v};score=v;}
 }
 for(int i=0;i<n;i++)best.prob[i]=tanhf(p.shrink*best.r[i]);return best;
}
VF expand(const Scene&s,const Sol&r,const Neighbors&D,float bandwidth=4.f){
 VF pr(s.T);int n=s.n();
 for(int t=0;t<s.T;t++){
  float sc=0,tot=0;
  for(int i=0;i<n;i++){
   const auto&k=s.k[i];int d=abs(k.t-t);if(d>18)continue;
   float m=D(t,k.t),w=hit(d/bandwidth)*(.42f+.58f*k.wgt);
   w*=.12f+sq(m);
   sc+=w*m*r.prob[i];tot+=w;
  }
  pr[t]=clip(sc/(tot+.012f),-1,1);
 }
 return pr;
}
