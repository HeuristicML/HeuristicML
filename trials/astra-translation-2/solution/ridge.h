#pragma once
#include "bleu.h"

// Analytic (ridge) least-squares diagnostics on *within list* variation
// of features and clipped n-gram matches. Used as a starting point for
// discrete corpus-score tuning, not an iterative parameter fit.
namespace Ridge {
using DVec=array<double,NF>;
using Matrix=array<DVec,NF>;
DVec solve(Matrix a,DVec b){
 for(int i=0;i<NF;i++){
  double h=1./a[i][i];
  for(int j=i;j<NF;j++)a[i][j]*=h;
  b[i]*=h;
  for(int j=0;j<NF;j++)if(i!=j){double m=a[j][i];for(int k=i;k<NF;k++)a[j][k]-=m*a[i][k];b[j]-=m*b[i];}
 }
 return b;
}
struct Fit {
 Matrix cov={};DVec cs={},cu={};double var=0,cus=0;
 void measure(const vector<List>&r,Fea w){
  float t=cfg.F("rt",1.15f);
  for(auto&v:r)if(v.size()>1){
   int best=winner(v,w);VF p(v.size());double z=0;
   for(size_t i=0;i<v.size();i++)z+=(p[i]=expf(t*(dot(v[i].f,w)-dot(v[best].f,w))));
   DVec mu={};
   for(size_t i=0;i<v.size();i++)for(int j=0;j<NF;j++)mu[j]+=p[i]/z*v[i].f[j];
   for(size_t i=0;i<v.size();i++){
    auto&c=v[i].c;
    double prob=p[i]/z,s=0;
    double u=.25*(c.match[0]/.67+c.match[1]/.405+c.match[2]/.262+c.match[3]/.175)-.72*c.len;
    DVec d;for(int j=0;j<NF;j++){d[j]=v[i].f[j]-mu[j];s+=d[j]*w[j];}
    for(int j=0;j<NF;j++){
     cs[j]+=prob*s*d[j];cu[j]+=prob*u*d[j];
     for(int k=0;k<NF;k++)cov[j][k]+=prob*d[j]*d[k];
    }
   }
  }
  // Compare tradeoffs at fixed expected output length
  double vs=0,us=0;for(int i=0;i<NF;i++){vs+=w[i]*cs[i];us+=w[i]*cu[i];}
  var=vs-cs[WP]*cs[WP]/cov[WP][WP];cus=us-cs[WP]*cu[WP]/cov[WP][WP];
 }
 Fea estimate(Fea w,float reg){
  double ratio=var/cus;
  double shift=(cs[WP]-ratio*cu[WP])/cov[WP][WP];
  DVec b;Matrix a=cov;
  for(int j=0;j<NF;j++){
   b[j]=ratio*cu[j]-cs[j]+shift*cov[j][WP];
   if(scale[j])a[j][j]+=reg/(scale[j]*scale[j]);
   else a[j][j]+=1e11;
  }
  auto dif=solve(a,b);auto len=solve(a,cov[WP]);
  double delta=0,z=0;
  for(int j=0;j<NF;j++){delta+=dif[j]*cov[j][WP];z+=len[j]*cov[j][WP];}
  if(abs(z)>1.e-8)for(int j=0;j<NF;j++)dif[j]-=len[j]*delta/z;
  Fea v=w;
  if(cfg.I("verbose")>1)fprintf(stderr,"ridge scale=%.3g\n",ratio);
  for(int j=0;j<NF;j++)if(scale[j]){
   v[j]=clamp(float(w[j]+dif[j]),lo[j],hi[j]);
   if(cfg.I("verbose")>1)fprintf(stderr," %8s cov %.3g imp %.3g delta %.3g\n",names[j],cov[j][j],b[j]/sqrt(1+cov[j][j]),dif[j]);
  }
  return v;
 }
};
}
