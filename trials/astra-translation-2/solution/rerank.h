#pragma once
#include "tune.h"
#include "ridge.h"
#include "extras.h"
#include "channel.h"
#include "operations.h"
#include "factored.h"
#include "topics.h"
#include "near.h"
#include "adjacent.h"
#include "joint.h"
#include "presence.h"
namespace Rank {
// Posterior estimates of reference n-gram counts. Each additional occurrence
// counts separately, so the resulting match estimates are clipped as in BLEU.
struct Consensus {
 struct Order {int here=0;int pos=-1;};
 struct Count {int n=0;float mass=0;u64 token;int rep;};
 VF posterior;
 vector<Count>counts;
 vector<VI>place;
 Dict<Order> ids;
 void compute(const List&v,Fea w,float temp){
  posterior.resize(v.size());int top=winner(v,w);float best=dot(v[top].f,w);
  double z=0;for(int i=0;i<(int)v.size();i++)z+=(posterior[i]=expf(temp*(dot(v[i].f,w)-best)));
  for(auto&t:posterior)t/=z;
  place.resize(v.size());ids.alloc(v.size()*6+60);
  for(int i=0;i<(int)v.size();i++){
   auto&y=v[i].y;int n=y.size();place[i].reserve(n*4);
   for(int j=0;j<n;j++){
    u64 k=0;
    for(int r=0;r<4&&j+r<n;r++){
     k=step(k,y[j+r]);u64 token=k;int depth=0;
     while(true){
      auto&t=ids[token];
      if(t.here==i+1){token=step(k,++depth+0xC481000u);continue;}
      if(t.pos<0){t.pos=counts.size();counts.push_back({r,0,k,depth});}
      counts[t.pos].mass+=posterior[i];place[i].push_back(t.pos);t.here=i+1;break;
     }
    }
   }
  }
 }
 void score(List&v,float cost){
  const float a[4]={.8f,1.28f,2.f,3.f};
  for(int i=0;i<(int)v.size();i++){
   float b=0;for(int j:place[i]){auto&c=counts[j];b+=c.mass*a[c.n];}
   v[i].f[Mbr]=b-cost*v[i].y.size();
  }
 }
};
// Expensive scores need only be calculated for translations on the
// extracted lists. All scoring features are independent of references.
void run(vector<List> r){
 for(int i=0;i<NF;i++)W[i]=cfg.F(string("f_")+names[i],W[i]);
 Extra::run(r);
 if(cfg.I("adv"))Factor::Test().run(r);
 Ops::run(r);
 if(cfg.I("topicmodel"))Topics::Model().run(r);
 if(cfg.I("near"))Memory::Knn().run(r);
 if(cfg.I("channel"))Channel::Model().run(r);
 if(cfg.I("adj"))Adj::Model().run(r);
 Joint::run(r);
 if(cfg.I("present"))Presence::Task().run(r);
 if(cfg.I("cons",1)){
  float temp=cfg.F("temp",.48f),cost=cfg.F("cost",3.4f);Fea w=W;w[Mbr]=0;
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<r.size();i++){Consensus agg;agg.compute(r[i],w,temp);agg.score(r[i],cost);}
  tick("consensus scores");
 }
 // Optional, development-only calibration on dev references. The shell
 // entry point uses fixed hyperparameters and does not read those labels.
 if(ntune){
  vector<List> a; for(int i=0;i<ntune;i++)a.push_back(move(r[i]));
  assess(a,"tuning before");prior=W;
  if(cfg.I("ridge")){
   Ridge::Fit fit;fit.measure(a,W);W=fit.estimate(W,cfg.F("rr",100));print_weights(W);assess(a,"ridge");
  }
  Tune::Mert m;m.extend(a);W=m.run(W,cfg.I("lines",14));
  assess(a,"tuning after");r.erase(r.begin(),r.begin()+ntune);
 }
 if(nval)assess(r,"eval");
 if(cfg.I("test"))output(r);
}
}
