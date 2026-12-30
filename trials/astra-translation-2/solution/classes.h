#pragma once
#include "common.h"
// Discrete exchange clustering for a class bigram model. For each type,
// explicitly compare likelihoods for *all* possible class assignments.
struct Exchange {
 const Vocab &voc;
 int k;
 vector<vector<pair<int,int>>> fw,bw;
 vector<int> cc,ct,cls,total,order;
 int size;
 vector<double> f;
 Exchange(bool source,int k): voc(source?src:tgt),k(k),fw(voc.size()),bw(voc.size()),cc(k*k),ct(k*k),cls(voc.size(),Unk),total(k) {
  vector<VI> edges(voc.size());size=0;
  for(auto &p:train){int prev=Bos;
   for(int x:(source?p.x:p.y)){edges[prev].push_back(x);prev=x;size++;}edges[prev].push_back(Eos);size++;
  }
  for(int i=0;i<(int)edges.size();i++)if(edges[i].size()){
   auto &v=edges[i];sort(v.begin(),v.end());
   for(int j=0,w;j<(int)v.size();j=w){w=j+1;while(w<(int)v.size()&&v[w]==v[j])w++;
    fw[i].push_back({v[j],w-j});bw[v[j]].push_back({i,w-j});}
   if(i>=WBase)order.push_back(i);
  }
  sort(order.begin(),order.end(),[&](int a,int b){return voc.f[a]>voc.f[b];});
  f.resize(size+1);for(int i=1;i<=size;i++)f[i]=i*log((double)i);
 }
 void inc(int c,int d,int a){cc[c*k+d]+=a;ct[d*k+c]+=a;}
 void init(int seed){
  mt19937 g(seed);iota(cls.begin(),cls.begin()+WBase,0);
  for(int i=0;i<(int)order.size();i++){
   int x=order[i];int maxc=k-WBase;
   int c=WBase+(i<maxc*.75?i:(int)(maxc*.75)+int(g()%(maxc-(int)(maxc*.75))));
   cls[x]=c;total[c]+=voc.f[x];
  }
  for(int i=0;i<fw.size();i++)for(auto [j,n]:fw[i])inc(cls[i],cls[j],n);
 }
 VI out,in,active;
 double obj(){double z=0;for(int c:cc)z+=f[c];for(int c:total)z-=2*f[c];return z;}
 int round(int minfreq){
  out.assign(k,0);in.assign(k,0);vector<double> score(k);int changes=0;
  for(int w:order){
   int n=voc.f[w];if(n<minfreq)break;
   int old=cls[w],self=0;
   auto count=[&](int c,int num,bool left){
    if(!out[c]&&!in[c])active.push_back(c);
    (left?in[c]:out[c])+=num;
   };
   for(auto [d,num]:fw[w])if(d==w)self=num;else count(cls[d],num,false);
   for(auto [d,num]:bw[w])if(d!=w)count(cls[d],num,true);
   auto apply=[&](int c,int sign){
    total[c]+=sign*n;
    for(auto d:active){inc(c,d,sign*out[d]);inc(d,c,sign*in[d]);}inc(c,c,sign*self);
   };
   apply(old,-1);
   for(int i=WBase;i<k;i++)score[i]=-2*(f[total[i]+n]-f[total[i]]);
   for(int d:active){
    if(int b=out[d])for(int i=WBase;i<k;i++){
     int a=ct[d*k+i];score[i]+=f[a+b]-f[a];
    }
    if(int b=in[d])for(int i=WBase;i<k;i++){
     int a=cc[d*k+i];score[i]+=f[a+b]-f[a];
    }
    if(out[d]&&in[d]){int a=cc[d*k+d];score[d]+=f[a+in[d]+out[d]]+f[a]-f[a+in[d]]-f[a+out[d]];}
   }
   if(self)for(int i=WBase;i<k;i++){int a=cc[i*k+i]+in[i]+out[i];score[i]+=f[a+self]-f[a];}
   int best=old;for(int i=WBase;i<k;i++)if(score[i]>score[best]+1e-8)best=i;
   if(best!=old){cls[w]=best;changes++;}
   apply(best,1);for(int d:active)out[d]=in[d]=0;active.clear();
  }
  return changes;
 }
 void fit(int seed,int iters){
  init(seed);
  for(int i=0;i<iters;i++){
   int changes=round(i<2?3:i<4?2:1);
   if(cfg.I("verbose")>1)fprintf(stderr,"[%.2f] iteration %d: changed %d; ll %.3f\n",now(),i,changes,obj()/size);
  }
 }
};
struct Classes {
 int k=0;
 VI c;
 VF word;
 void fit(bool source,int K){
  k=K+WBase;auto&v=source?src:tgt;
  {Exchange x(source,k);x.fit(cfg.I("cseed",7051),cfg.I("citer",12));c.swap(x.cls);}
  VF tot(k);word.resize(v.size());
  for(int i=WBase;i<(int)c.size();i++)tot[c[i]]+=v.f[i];
  int largest=WBase;for(int i=WBase;i<(int)c.size();i++)if(v.f[i]&&tot[c[i]]>tot[largest])largest=c[i];
  VI single(k);for(int i=WBase;i<v.size();i++){
   if(v.f[i])word[i]=logf(v.f[i]/tot[c[i]]);
   if(v.f[i]==1)single[c[i]]++;
  }
  int fallback=max_element(single.begin(),single.end())-single.begin();
  for(int i=WBase;i<(int)c.size();i++)if(!v.f[i]){c[i]=fallback;word[i]=-logf(tot[fallback]);}
  fprintf(stderr,"[%.2f] %c %d classes, max freq %.0f\n",now(),source?'X':'Y',k,tot[largest]);
 }
};
Classes sx,ty;
