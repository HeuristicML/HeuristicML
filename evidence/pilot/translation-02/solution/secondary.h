#pragma once
#include "defs.h"
struct Secondary{
 LM rev,bi,bic;
 Map pairs,groups;
 int get(const Corpus&z,Map&m,int x,int y,bool cl){
  u64 key=cl?keypair(x?z.dc[x]+1:0,z.ec[y]+1):keypair(x,y);
  int&r=m[key];if(!r)r=m.n+2;return r;
 }
 void trainbi(const Corpus&z,bool cl){
  Map&m=cl?groups:pairs;
  VV data(z.tx.size());
  for(int s=0;s<(int)z.tx.size();s++){
   auto&x=z.tx[s];auto&y=z.ty[s];VI g(y.size());
   for(auto a:z.al[s])if(!g[a.e])g[a.e]=x[a.d];
   for(int j=0;j<(int)y.size();j++)data[s].push_back(get(z,m,g[j],y[j],cl));
  }
  (cl?bic:bi).train(data,m.n+3,cl?5:4);
 }
 void train(const Corpus&z){
  #pragma omp parallel sections
  {
   #pragma omp section
   {VV y=z.ty;for(auto&v:y)reverse(v.begin(),v.end());rev.train(y,z.esize,5);}
   #pragma omp section
   trainbi(z,true);
   #pragma omp section
   trainbi(z,false);
  }
  msg("secondary models",pairs.n,groups.n);
 }
};
