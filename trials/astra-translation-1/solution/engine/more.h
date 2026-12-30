#pragma once
#include "decode.h"
// Candidate word links: fertility, internal inversions, novelty and length
inline void more_features(const Decoder& dec,const Bitext& a,vector<List>& ls){
 auto& c=dec.c;
 using Hist=array<float,5>;
 auto fit=[&](bool rev){
  vector<Hist> ct(c.str.size());
  for(U l=0;l<a.size();l++){
   auto& s=rev?c.tgt[l]:c.src[l];Str count(s.size());
   for(auto [i,j]:a[l])if(i>=0&&j>=0)count[rev?j:i]++;
   for(U i=0;i<s.size();i++)ct[s[i]][min(count[i],4u)]++;
  }
  for(auto& v:ct){
   float n=accumulate(v.begin(),v.end(),0.f);
   for(int i=0;i<=4;i++)v[i]=logf((v[i]+(i==1?1.5f:.12f))/(n+1.98f));
  }
  return ct;
 };
 auto f=fit(0),e=fit(1);
 #pragma omp parallel for schedule(dynamic,8)
 for(U l=0;l<ls.size();l++){
  auto& s=c.test[l];int n=s.size();auto& ord=dec.t.ord[l];
  vector<float> odds(n*n);for(int i=0;i<n*n;i++)odds[i]=logf((ord[i]+.01f)/(1.01f-ord[i]));
  for(auto& r:ls[l]){
   auto& t=r.out;int m=t.size();auto& sc=r.features;
   vector<int> x(n),y(m),dest(n,-1);
   float inner=0,swap=0,lp=0;
   for(auto& p:r.pieces){
    for(L mask=p.links;mask;mask&=mask-1){
     int h=__builtin_ctzll(mask),i=p.a+h/8,j=p.l+h%8;
     x[i]++;y[j]++;dest[i]=j;
     if(s[i]==t[j])lp+=1;
    }
    for(int i=p.a;i<p.b;i++)for(int j=i+1;j<p.b;j++)if(dest[i]>dest[j]&&dest[j]>=0){
     swap++;inner+=odds[i*n+j];
    }
   }
   float ff=0,fe=0,nov=0;int multi=0,del=0,ins=0;U state=BOS;
   for(int i=0;i<n;i++){
    ff+=f[s[i]][min(x[i],4)];del+=x[i]==0;multi+=x[i]>1;
   }
   for(int i=0;i<m;i++){
    fe+=e[t[i]][min(y[i],4)];ins+=y[i]==0;multi+=y[i]>1;
    dec.lm.step(state,t[i]);
    if(state<dec.c.str.size())nov++;
   }
   sc[DEL]=del;sc[INS]=ins;sc[MULTI]=multi;
   sc[SAME]=lp;sc[LEN]=-abs(float(m)-n*1.04f);
   sc[FF]=ff;sc[FT]=fe;sc[INNER]=inner;sc[FLIP]=swap;sc[NOVEL]=nov;
   sc[TLEN]=m*logf(max(n,1)*.05f);
  }
 }

}
