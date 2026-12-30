#pragma once
#include "phrase.h"
// Language models for the jointly realized source-target symbols, in translation order.
namespace Joint {
struct Stats {
  int count=0,word=0,tag=0;
  float reliability=0;
};
struct DB {
 LM lex,tag;
 vector<U> keys;
 vector<Stats> stats;
 unordered_map<U,int,Hasher> idx;
 void loadDB(){
   lex.read("jlm");tag.read("jclm");
   FILE*f=fopen("joint.bin","rb");load(f,keys);load(f,stats);fclose(f);
   idx.reserve(keys.size()*2);for(int i=4;i<keys.size();i++)idx[keys[i]]=i;
 }
 const Stats &lookup(int f,int e)const{
   auto it=idx.find(pairid(f,e));return it==idx.end()?stats[UNK]:stats[it->second];
 }
} db;
struct Events {
 int x[L],y[L];
 float base=0,basec=0,reliability=0,unaligned=0;
 void init(const PairEntry*p,int i,const V&s){
   for(int j=0;j<p->len;j++){
     int a=p->links>>(8*j)&255;
     int f=a?s[i+__builtin_ctz(a)]:0,w=p->p[j];
     auto&ev=db.lookup(f,w);
     x[j]=ev.word;y[j]=ev.tag;
     if(!a)unaligned+=logf((ev.count+.31f)/(tgt.freq[w]+1));
     else reliability+=ev.reliability;
     base-=db.lex.arc[x[j]].lp;basec-=db.tag.arc[y[j]].lp;
   }
 }
};
}
