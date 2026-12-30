#pragma once
#include "lexchoice.h"
#include "bleu.h"

// N-best joint lexical scoring. Binary trees are shared by all occurrences
// of a conditioning type. Target windows exclude the prediction site.
namespace Joint {
using Bag::Val;
constexpr int N=52;
using Row=Bag::Row<N>;
using Ex=Bag::Sample<N>;
struct Entry {int i,y;};
struct Pool {vector<Ex> e;VI y;};
struct Test {int label,id;};
struct ContextModel {
 vector<Orders::WStat> tx,ty0;
 // The target-side type statistics use the same estimator with the sides
 // exchanged, always trained on parallel training data alone.
 void stats(){
  if(Orders::order.stat.empty())Orders::order.priors(train.size(),false);
  tx=Orders::order.stat[0];
  auto change=[](){swap(src,tgt);swap(sx,ty);for(auto&p:train){swap(p.x,p.y);for(auto&z:p.a)swap(z.first,z.second);}};
  change();Orders::Reorder t;t.priors(train.size(),false);change();ty0=move(t.stat[0]);
 }
 bool target,both;int minf;float minratio;Bag::Params pars;
 void window(Row&r,int offset,const vector<Orders::WStat>&w,const VI&x,int a,bool hole)const{
  int n=x.size();int k=offset;
  for(int d=1;d<=3;d++)for(int b:{a-d,a+d-int(hole)}){
   auto&v=w[b<0?Bos:b>=n?Eos:x[b]];
   int m=8-d*2;for(int j=0;j<m;j++)r[k++]=v[j];
  }
 }
 template<class T,class Fn>void each(const VI&x,const VI&y,const T&a,Fn visit)const{
  const VI&c=target?y:x;const VI&b=target?x:y;
  auto&f=target?tgt.f:src.f;int n=c.size();
  VI linked(n,-1);
  for(auto[i,j]:a){int u=target?j:i,z=target?i:j;
   if(linked[u]>=0)continue;
   linked[u]=z;
  }
  for(int k=0;k<n;k++){
   int id=c[k];if(f[id]<minf)continue;
   int z=linked[k];bool hole=z<0;
   int label=hole?0:b[z];
   if(hole&&both){ // nearest source position with a word alignment gives a context boundary
    for(int d=1;d<=n;d++){
     if(k>=d&&linked[k-d]>=0){z=linked[k-d]+1;break;}
     if(k+d<n&&linked[k+d]>=0){z=linked[k+d];break;}
    }
    if(z<0)z=0;
   }
   auto row=[&](Row&r){
    window(r,0,target?ty0:tx,c,k,false);
    if(both)window(r,24,target?tx:ty0,b,z,hole);
    else{
     int t=24;auto&w=target?ty0:tx;
     for(int d:{-1,1}){
      int u=0,v=0,dc=0;
      for(int h=1;h<=7;h++){
       int l=k+d*h;if(l<0||l>=n)break;int z=c[l];
       if(w[z][4]>w[u][4])u=z;
       if(w[z][d<0?9:8]>w[v][d<0?9:8])v=z;
       if(z==id&&!dc)dc=h;
      }
      for(int j:{u,v})for(int i=0;i<6;i++)r[t++]=w[j][i];
      (void)dc;
     }
    }
    r[48]=min(80,k);r[49]=min(80,n-k-1);r[50]=min(180,n);
    r[51]=both?min(180,(int)b.size()):0;
   };
   visit(id,k,z,hole,label,row);
  }
 }
 array<bool,N> nominal()const{
  array<bool,N> c={};for(int o:{0,24})for(int i=0;i<24;i++){
   c[o+i]=(o==24&&!both)?i%6<4:i<12?i%6<4:i<20?i%4<3:true;
  }
  return c;
 }
 vector<Pool>pool;
 void train_data(){
  int nv=target?tgt.size():src.size();pool.resize(nv);
  for(auto&p:train)each(p.x,p.y,p.a,[&](int id,int,int,bool,int y,auto make){
   auto&g=pool[id];g.e.emplace_back();g.y.push_back(y);make(g.e.back().x);
  });
 }
 struct Case {Row r;int idx,label;};
 vector<vector<Case>>te;
 vector<vector<VI>> uses;
 VF value;
 void queries(const vector<List>&v){
  te.resize(pool.size());uses.resize(v.size());value.push_back(0);
  for(int i=0;i<v.size();i++){
   Dict<int>map;map.alloc(v[i].size()*5+100);auto&uu=uses[i];uu.resize(v[i].size());
   for(int j=0;j<v[i].size();j++){
    auto&h=v[i][j];uu[j].reserve(h.y.size());
    each(query[i].x,h.y,h.links,[&](int id,int a,int b,bool hole,int y,auto make){
     if(pool[id].e.size()<minf)return;
     int c=target?a:b;
     u64 k=ij(id,y)+1;
     for(int d=1;d<=3;d++)for(int z:{c-d,c+d-int(hole&&!target)})k=step(k,z<0?Bos:z>=h.y.size()?Eos:h.y[z]);
     if(both)k=step(k,(target?b:a)+1);
     int&code=map[k];if(!code){code=value.size();value.emplace_back(0);te[id].emplace_back();auto&t=te[id].back();t.idx=code;t.label=y;make(t.r);}
     uu[j].push_back(code);
    });
   }
  }
  fprintf(stderr,"[%.2f] joint classifier: %zu unique contexts\n",now(),value.size());
 }
 void work(int id){
  auto&q=pool[id];int n=q.e.size();auto&ev=te[id];if(ev.empty()||n<minf)return;
  unordered_map<int,int>hist;for(int y:q.y)++hist[y];
  vector<pair<int,int>>freq;for(auto&[y,c]:hist)freq.emplace_back(c,y);sort(freq.rbegin(),freq.rend());
  auto cat=nominal();mt19937 g(3618+id*357);
  for(int j=0;j<min(10,(int)freq.size())&&!ev.empty();j++){
   auto[c,y]=freq[j];int m=q.e.size();if(c<10||c<n*minratio||m-c<10)break;
   for(int i=0;i<m;i++)q.e[i].label=q.y[i]==y;
   float prior=float(c)/m;
   Bag::Params p=pars;p.sample=min(p.sample,m);p.leaf=min(p.leaf,5+m/750);
   VF pr(ev.size());
   for(int t=0;t<p.ntrees;t++){
    Bag::Tree tree;Bag::Builder<N> b(tree,p,cat,g());b.train(q.e);
    for(int i=0;i<ev.size();i++)pr[i]+=tree.get(ev[i].r.data());
   }
   float alpha=min(.5f,.026f+3.f/sqrtf(float(m)));
   int r=0;
   for(int i=0;i<ev.size();i++){
    auto&e=ev[i];float prob=alpha*prior+(1-alpha)*pr[i]/p.ntrees;
    bool positive=e.label==y;
    value[e.idx]+=logf(positive?prob/prior:(1-prob)/(1-prior));
    if(!positive)ev[r++]=e;
   }
   ev.resize(r);r=0;for(int i=0;i<m;i++)if(q.y[i]!=y){q.e[r]=q.e[i];q.y[r]=q.y[i];r++;}
   q.y.resize(r);q.e.resize(r);
  }
 }
 void fit(vector<List>&v,int mode){
  stats();target=mode!=JY;both=mode!=RSel;
  minf=cfg.I("jmin",200);minratio=cfg.F("jratio",.012f);
  pars.ntrees=26;pars.sample=80000;pars.mtry=10;pars.depth=18;pars.leaf=11;pars.smooth=7;pars.read("j");
  train_data();queries(v);
  VI ids;for(int i=0;i<te.size();i++)if(!te[i].empty())ids.push_back(i);
  sort(ids.begin(),ids.end(),[&](int a,int b){return pool[a].e.size()>pool[b].e.size();});
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<ids.size();i++)work(ids[i]);
  for(int i=0;i<v.size();i++)for(int j=0;j<v[i].size();j++){
   float s=0;for(int e:uses[i][j])s+=value[e];v[i][j].f[mode]=s;
  }
  tick(names[mode]);
 }
};
void run(vector<List>&v){
 int c=cfg.I("joint");
 if(c&1)ContextModel().fit(v,RSel);
 if(c&2)ContextModel().fit(v,JY);
 if(c&4)ContextModel().fit(v,JX);
}
}
