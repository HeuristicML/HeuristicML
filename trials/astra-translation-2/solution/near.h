#pragma once
#include "decoder.h"
// Local estimates from corpus neighbours sharing lexical and class ngrams.
// All retrieval is over the training bitext only.
namespace Memory {
struct Knn {
 struct Term {VI docs;int kind=0;float w=0;};
 vector<Term>terms;Dict<int>ids;
 Dict<int>fd;
 VF len;
 int k=256;
 template<class F>void keys(const VI&v,const VI&c,F op)const{
  int n=v.size();
  for(int i=0;i<n;i++){
   u64 h=0,g=0;
   for(int j=i;j<min(i+3,n);j++){
    h=step(h,v[j]);g=step(g,c[v[j]]);
    op(h,j-i);
    if(j==i+2)op(step(g,9),3);
   }
  }
 }
 template<class F>void tykeys(const VI&v,F op)const{
  for(int i=0;i<v.size();i++){
   u64 h=0,g=0;
   for(int j=i;j<min(i+3,(int)v.size());j++){
    h=step(h,v[j]);g=step(g,ty.c[v[j]]);
    op(h,j-i);
    if(j==i+2)op(step(g,9),3);
   }
  }
 }
 void build(){
  ids.alloc(query.size()*90);fd.alloc(4600000);k=cfg.I("topk",256);
  terms.emplace_back();
  for(auto&p:query)keys(p.x,sx.c,[&](u64 g,int d){int&i=ids[g];if(!i){i=terms.size();terms.emplace_back();terms.back().kind=d;}});
  for(int t=0;t<train.size();t++){
   auto&p=train[t];
   keys(p.x,sx.c,[&](u64 g,int){if(int i=ids.at(g)){auto&v=terms[i].docs;if(v.empty()||v.back()!=t)v.push_back(t);}});
   tykeys(p.y,[&](u64 g,int){fd[g]++;});
   len.push_back(powf(p.x.size()+6,-.44f));
  }
  float w[]={cfg.F("w0",1),cfg.F("w1",.85f),cfg.F("w2",.63f),cfg.F("w3",.70f)};
  for(auto&t:terms)if(t.docs.size()<.15f*train.size())t.w=w[t.kind]*logf((1.f+train.size())/(t.docs.size()+3));
  tick("indexed training ngrams");
 }
 void one(int id,List&v)const{
  auto&x=query[id].x;VF score(train.size());
  keys(x,sx.c,[&](u64 g,int){int i=ids.at(g);auto&z=terms[i];if(z.w)for(int t:z.docs)score[t]+=z.w;});
  vector<pair<float,int>>top;for(int t=0;t<train.size();t++)if(score[t])top.emplace_back(score[t]*len[t],t);
  if(top.size()>k){nth_element(top.begin(),top.begin()+k,top.end(),greater<pair<float,int>>());top.resize(k);}
  if(top.empty())return;
  float mean=0;for(auto[a,b]:top)mean+=a;mean/=top.size();
  Dict<float> dist,links;VF tx(x.size());Dict<int>xidx;for(int j=0;j<x.size();j++)xidx[x[j]]=j+1;
  float mass=0;
  for(auto [z,t]:top){
   float w=z/mean;w=w*w*w;
   auto&p=train[t];mass+=w;
   tykeys(p.y,[&](u64 h,int){dist[h]+=w;});
   for(auto[i,j]:p.a)if(int u=xidx.at(p.x[i])){
    tx[u-1]+=w;links[ij(p.x[i],p.y[j])]+=w;
   }
  }
  Dict<float> pr;Dict<float> prior;
  for(auto&h:v){
   float s[4]={};
   tykeys(h.y,[&](u64 g,int d){
    auto*p=pr.get(g);float a;
    if(!p){float t=dist.at(g);float q=(fd.at(g)+.2f)/train.size();float alpha=d==0?.015f:.006f;
     a=logf((t/mass+alpha)/(q+alpha));pr[g]=a;
    }else a=*p;
    s[d]+=a;
   });
   h.f[Near1]=s[0];h.f[Near2]=s[1];h.f[Near3]=s[2];h.f[NearT]=s[3];
   float r=0,smax=0;
   for(auto[i,j]:h.links){u64 g=ij(x[i],h.y[j]);
    auto*p=prior.get(g);float t;
    if(!p){float l=links.at(g),d=tx[xidx.at(x[i])-1];auto z=lex.counts.at(g);
     float e=z.c/max(1.f,lex.cx[x[i]]-lex.counts.at(ij(x[i],0)).c);
     t=logf((l+2+9*e)/(e*(d+9)+2));prior[g]=t;
    }else t=*p;
    r+=t;smax+=max(0.f,t);
   }
   h.f[NearL]=r;h.f[NearM]=smax;
  }
 }
 void run(vector<List>&r){build();
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<r.size();i++)one(i,r[i]);
  tick("smoothed local estimates");
 }
};
}
