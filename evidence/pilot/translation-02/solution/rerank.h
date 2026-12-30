#pragma once
#include "tune.h"
struct AuxScore{
 const Corpus&z;const Secondary&model;
 LMCache rev,bi,bic;
 AuxScore(const Corpus&z,const Secondary&s):z(z),model(s),rev(s.rev),bi(s.bi),bic(s.bic){}
 void score(const VI&x,Path&p){
  auto&f=p.f;
  int a=LM::begin,b=a,c=a;
  float l=0,g=0,u=0,h=0;
  for(auto it=p.words.rbegin();it!=p.words.rend();++it){auto r=rev.get(a,*it);a=r.state;l+=r.lm;}
  f[REV]=l+rev.get(a,2).lm-f[LMW];
 }
};
struct NGram{
 int last=-1,count=0;float mass[2]{};float guess=-1;int match=0;
};
struct Consensus{
 Map map;
 vector<NGram> grams;
 int tick=0;
 float sum[2]={};
 Consensus():map(2048),grams(1){grams.reserve(2000);}
 int index(u64 h){int&i=map[h];if(!i){i=grams.size();grams.emplace_back();}return i;}
 template<class F>void visit(const VI&v,F fn){
  ++tick;int m=v.size();
  for(int i=0;i<m;i++){
   u64 h=0;
   for(int j=i;j<min(i+4,m);j++){
    h=fold(h,v[j]);int q=index(h);auto&a=grams[q];
    if(a.last!=tick)a.last=tick,a.count=0;
    int c=a.count++;
    if(c)q=index(fold(h,10000000+c));
    fn(i,j-i,q);
   }
  }
 }
 void add(const VI&v,int k,float p){sum[k]+=p;visit(v,[&](int i,int l,int q){grams[q].mass[k]+=p;});}
 void samples(const Decoder&d,int count,float temp,int seed){
  // forward summation and ancestral sampling on the packed lattice
  auto&st=d.stacks;
  st[0].keep[0]->mass=0;
  for(int i=1;i<=d.n;i++)for(auto*p:st[i].keep){
   float s=0;
   for(const Node*u=p;u;u=u->next){float a=u->prev->mass+(u->score-p->score)/temp;u->prob=expf(min(a,75.f));s+=u->prob;}
   p->mass=logf(s);
  }
  float best=-1e30;
  for(auto*p:st[d.n].keep)best=max(best,p->score/temp+p->mass);
  vector<float>weights;
  for(auto*p:st[d.n].keep)weights.push_back(expf(p->score/temp+p->mass-best));
  mt19937 gen(seed);
  discrete_distribution<int>dis(weights.begin(),weights.end());VI v;
  for(int t=0;t<count;t++){
   const Node*p=st[d.n].keep[dis(gen)];v.clear();
   while(p->opt){
    if(p->next){float x=expf(p->mass)*gen()*2.3283064e-10f;while(p->next&&x>p->prob)x-=p->prob,p=p->next;}
    const Phrase&q=*p->opt->p;
    for(int j=q.len-1;j>=0;j--)v.push_back(q.words[j]);
    p=p->prev;
   }
   reverse(v.begin(),v.end());add(v,1,1);
  }
 }
 void prepare(const Decoder&d,const vector<Path>&paths){
  for(auto&p:paths)add(p.words,0,expf((p.score-paths[0].score)/1.6f));
  samples(d,256,3.2f,d.n*731);
 }
 void score(Path&p){
  const float scale[]={1,.21,.30,.49};
  visit(p.words,[&](int i,int j,int q){
   auto &g=grams[q];float sub=j?.33f:.5f;
   p.f[j?KBH:KB1]+=(g.mass[0]/sum[0]-sub)*scale[j];
   p.f[j?SLH:SL1]+=(g.mass[1]/sum[1]-sub)*scale[j];
  });
 }
};
