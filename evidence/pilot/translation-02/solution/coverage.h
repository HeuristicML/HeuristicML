#pragma once
#include "rerank.h"
// Adequacy estimates independent of the chosen segmentation. Softly
// explain the source words, count each predicted type only once, and
// account for target-side repetitions.
struct Coverage{
 struct Info{int freq=0;float confidence=0;vector<pair<int,float>> links;};
 const Corpus&z;
 const Counts&cnt;
 const VI&x;
 const Ctx&ctx;
 const Presence&pres;
 vector<float> del,score;
 unordered_map<int,Info> prob;
 Coverage(const Corpus&z,const PhraseTable&pt,const VI&x):z(z),cnt(pt.count),x(x),ctx(comp.at(seqkey(x))),pres(glx.at(seqkey(x))){
  for(int i=0;i<(int)x.size();i++){
   auto d=x[i];float p=cnt.cd[d]?float(cnt.pairs.get(keypair(d,0)))/cnt.cd[d]:.1f;
   del.push_back(.015f+.48f*p*expf(ctx[i](0)));
  }
 }
 void add(Path&p){
  score=del;
  for(auto&kv:prob)kv.second.freq=0;
  auto&y=p.words;auto&f=p.f;
  for(int j=0;j<(int)y.size();j++){
   int t=y[j];auto it=prob.emplace(t,Info{});auto&q=it.first->second;
   if(it.second){
    float b=probOf(pres,t,z.esize);
    q.confidence=logf((.02f+b)/(1.13f-b));
    for(int i=0;i<(int)x.size();i++){
     int d=x[i];float c=cnt.pairs.get(keypair(d,t));
     float u=c?c/cnt.cd[d]*expf(ctx[i](t)):0;
     if(!u&&z.de.word[d]==z.en.word[t]&&!z.de.cnt[d])u=.95f;
     if(u>0)q.links.emplace_back(i,u);
    }
   }
   if(!q.freq){
    f[KNOWN]+=q.confidence;
    for(auto [i,a]:q.links)score[i]+=a;
   }else{
    f[REPEAT]-=1;
    for(int k=1;k<j;k++)if(y[k]==t&&y[k-1]==y[j-1]){f[BIGREP]-=1;break;}
   }
   q.freq++;
  }
  for(float r:score)f[COV]+=logf(r);
 }
};
