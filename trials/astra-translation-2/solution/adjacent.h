#pragma once
#include "decoder.h"
namespace Adj {
constexpr int N=Orders::P+14;
using Ex=Bag::Sample<N>;
using Row=Bag::Row<N>;
// Predict whether consecutive lexical links in target order have an
// insertion between them. Include sentence boundaries.
struct Model {
 Bag::Forest gap;
 VI tid;
 vector<vector<Orders::WStat>> s;
 float rate;
 auto nominal(){
  array<bool,N>cats={};auto b=Orders::Context::nominal();copy(b.begin(),b.end(),cats.begin());
  for(int i:{60,61,63,64})cats[i]=true;
  return cats;
 }
 void fill(Row&q,const Orders::Context&c,int u,int v,int y,int z)const{
  Orders::Row a;int l=min(u,v)+1,r=max(u,v)+1;
  c.make(a,l,r);copy(a.begin(),a.end(),q.begin());
  q[52]=u<v;q[53]=min(254,120+clamp(v-u,-100,100));
  int mn=255,mx=0,mi=0,ma=0,h=0;float sum=0;
  for(int i=l+1;i<r;i++){
   auto&w=c.v[i+2];mn=min(mn,(int)w[5]);mx=max(mx,(int)w[5]);sum+=w[5];
   mi=max(mi,(int)w[6]);ma=max(ma,(int)w[7]);h=max(h,(int)w[4]);
  }
  q[54]=mn;q[55]=mx;q[56]=mi;q[57]=ma;q[58]=h;q[59]=min(255,int(sum/10));
  int t=60;
  for(int id:{y,z}){q[t++]=tid[id];q[t++]=ty.c[id];q[t++]=int(logf(1+tgt.f[id])*17);}
 }
 void prepare(Orders::Context&c,const VI&x,int d){
  VI words={Bos};words.insert(words.end(),x.begin(),x.end());words.push_back(Eos);c.prepare(words,s[d]);
 }
 void trainone(){
  vector<Ex>pool;pool.reserve(3100000);
  for(int t=0;t<(int)train.size();t++){
   auto&p=train[t];int n=p.x.size(),m=p.y.size();
   Orders::Context ctx;prepare(ctx,p.x,1+t%Orders::Folds);
   VI anchor(m+1,-2);for(auto [i,j]:p.a)if(anchor[j]==-2)anchor[j]=i;
   anchor[m]=n;
   int last=-1,prev=-1;
   for(int j=0;j<=m;j++)if(anchor[j]!=-2){int h=anchor[j];
    {
     pool.emplace_back();auto&e=pool.back();e.label=prev+1!=j;
     fill(e.x,ctx,last,h,prev<0?Bos:p.y[prev],j==m?Eos:p.y[j]);
    }
    last=h;prev=j;
   }
  }
  Bag::Params p;p.ntrees=44;p.sample=400000;p.leaf=26;p.mtry=14;p.depth=22;p.read("g");
  gap.train(pool,p,nominal(),3617);
 }
 void train_models(){
  rate=cfg.F("jrate",.13f);
  Orders::Reorder o;o.priors(train.size(),true);s=move(o.stat);
  VI r(tgt.size());iota(r.begin(),r.end(),0);sort(r.begin()+WBase,r.end(),[](int a,int b){return tgt.f[a]>tgt.f[b];});
  tid.assign(tgt.size(),0);for(int i=0;i<min(tgt.size(),255);i++)tid[r[i]]=i;
  trainone();
 }
 void score(int id,List&v){
  auto&x=query[id].x;int n=x.size();Orders::Context c;prepare(c,x,0);
  Dict<float> gaps;gaps.alloc(v.size()*3+30);
  VI anchor;
  for(auto&h:v){
   int m=h.y.size();anchor.assign(m+1,-2);for(auto e:h.links)if(anchor[e.y]==-2)anchor[e.y]=e.x;anchor[m]=n;
   int u=-1,prev=-1;
   float d=0;
   for(int j=0;j<=m;j++)if(anchor[j]!=-2){
    int w=anchor[j];int y=prev<0?Bos:h.y[prev],z=j==m?Eos:h.y[j];
    int t=(u+1)*(n+2)+w;
    auto&g=gaps[step(ij(y,z),t+1)];
    if(!g){Row r;fill(r,c,u,w,y,z);g=clamp(gap.score(r.data()),.01f,.99f);}
    d+=j==prev+1?logf((1-g)/.82f):logf(g/.18f);
    u=w;prev=j;
   }
   h.f[GapP]=d;
  }
 }
 void run(vector<List>&r){
  train_models();
  #pragma omp parallel for schedule(dynamic,2)
  for(int i=0;i<r.size();i++)score(i,r[i]);
  tick("jump and gap scores");
 }
};
}
