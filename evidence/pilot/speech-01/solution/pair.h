#pragma once
#include "discrim.h"
struct Graph {
 int T,R;vi anchor;vf mat,weight;
 float& link(int t,int a){return mat[t*R+a];}
 void init(const Views &w,int stride){
  T=w.T;stride=max(stride,(T+47)/48);
  for(int i=0;i<T;i+=stride){
   int t=i;float sw=0;
   for(int j=i;j<min(T,i+stride);j++){
    if(w.v[j].z>w.v[t].z)t=j;
    sw+=w.v[j].wt;
   }
   anchor.push_back(t);weight.push_back(sw);
  }
  R=anchor.size();mat.resize(R*T);
  float s=accumulate(weight.begin(),weight.end(),0.f);for(float &x:weight)x/=s;
 }
 void fill(Views&w,const Person&u,const Forest&m){
  Feat x;
  for(int t=0;t<T;t++)for(int a=0;a<R;a++){
   int j=anchor[a];w.features(t,j,x);u.features(t,j,x);link(t,a)=j==t?.96f:m(x);
  }
 }
 float power(vf &p)const{
  vf s(R);float scale=0;
  for(int it=0;it<18;it++){
   for(int j=0;j<R;j++)s[j]=weight[j]*p[j];
   scale=0;
   for(int j=0;j<R;j++){
    float v=0;auto q=mat.data()+anchor[j]*R;
    for(int i=0;i<R;i++)v+=q[i]*s[i];
    scale+=v*v*weight[j];p[j]=v;
   }
   scale=sqrt(scale+1.e-12);for(float &v:p)v/=scale;
  }
  return scale;
 }
 vf solve(float &lam)const{
  vf p(R,1);lam=power(p);
  int a=max_element(weight.begin(),weight.end())-weight.begin();
  vf q(R);for(int j=0;j<R;j++)q[j]=mat[anchor[a]*R+j];
  float b=power(q);if(b>lam){p=q;lam=b;}
  for(int i=0;i<R;i++)p[i]*=weight[i]/sqrt(lam+.0001f);
  vf out(T);for(int t=0;t<T;t++){
   float v=0;for(int i=0;i<R;i++)v+=p[i]*mat[t*R+i];out[t]=v;
  }
  return out;
 }
};
void pairtrain(const Local&l,Views&w,const Person&u,Data&d,Rng&r,int cnt){
 Feat x;
 for(int k=0;k<cnt;k++){
  int t=r(l.T),j=r(l.T);
  if(r.fr()<.33f){int lag=1+r(1+r(30));j=t+lag;if(j>=l.T)j=t-lag;}
  if(t==j)continue;
  auto &a=l.fr[t];auto &b=l.fr[j];float wt=abs(a.target*b.target);
  w.features(t,j,x);u.features(t,j,x);
  d.add(x,a.target*b.target>=0?1:-1,.02f+min(2.f,sqrt(sqrt(wt))));
 }
}
