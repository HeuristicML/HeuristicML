#pragma once
#include "base.h"
struct LM {
 struct State {U lo;float bow;L mask=0;};
 struct Arc {U to;float score;};
 vector<State> st;
 vector<Arc> uni;
 Flat<Arc> arcs;
 U start=BOS;
 void build(const Text& tgt,int V,int order=5);
 inline float step(U& s,U w)const{
  float score=0;
  while(s){
   State x=st[s];
   if(x.mask&(1ULL<<(w&63))){
    auto hit=arcs.find(pairKey(s,w));
    if(hit){s=hit->to;return score+hit->score;}
   }
   score+=x.bow;s=x.lo;
  }
  Arc x=uni[w];s=x.to;return score+x.score;
 }
 float cost(const Str& sentence)const{
  float sum=0;U s=start;
  for(U w:sentence)sum+=step(s,w);
  return sum+step(s,EOS);
 }
};

// Small, thread-private transposition cache for hot state transitions
struct LMCache {
 struct Memo {L h;LM::Arc arc;};
 static constexpr int BITS=14;
 Memo a[1<<BITS];
 float step(const LM& lm,U& s,U w){
  L h=pairKey(s,w);
  auto& x=a[((h*0x9e3779b97f4a7c15ULL)>>(64-BITS))];
  if(x.h==h){s=x.arc.to;return x.arc.score;}
  float z=lm.step(s,w);x={h,{s,z}};return z;
 }
};
struct ClassLM {
 LM lm;Str id;vector<float> emit;
 void build(const Corpus& c,const Str& cls,int order,bool rev=false){
  id=cls;int n=*max_element(id.begin(),id.end())+1;
  vector<int> count(n);
  Text text=c.tgt;
  for(auto& l:text)for(U& w:l)w=id[w],count[w]++;
  emit.resize(id.size());
  for(U i=4;i<id.size();i++){
   if(!id[i])id[i]=UNK;
   else emit[i]=log(float(c.ec[i])/max(1,count[id[i]]));
  }
  if(rev)for(auto& x:text)reverse(x.begin(),x.end());
  lm.build(text,n,order);
 }
 float cost(const Str& sentence)const{
  float z=0;U s=lm.start;
  for(U w:sentence)z+=lm.step(s,id[w])+emit[w];
  return z+lm.step(s,EOS);
 }
};
