#pragma once
#include "order.h"
// A forest of conditional lexical selection models. For each conditioning
// word, decompose the categorical lexical distribution into a sequence of
// two-way choices: top label vs remainder, next vs remainder, etc.
namespace Choice {
using Bag::Val;
constexpr int K=10, D=83;
struct Scores {
 int k=0;
 int word[K];
 float value[K],other=0;
 float lookup(int w)const{for(int i=0;i<k;i++)if(word[i]==w)return value[i];return other;}
};
struct Loc {int idx,pos,y;};
#include "selectx.h"
struct Predictor {
 bool plus;
 using Example=Bag::Sample<D>;
 using Row=Bag::Row<D>;
 static void context(Row&q,const VI&x,int a){
  const auto&s=Orders::order.stat[0];int n=x.size();int j=0;
  auto id=[&](int i){return i<0?Bos:i>=n?Eos:x[i];};
  for(int r=1;r<=4;r++)for(int u:{a-r,a+r}){
   auto&w=s[id(u)];
   if(r==1){for(int h=0;h<10;h++)q[j++]=w[h];}
   if(r==2){for(int h=0;h<6;h++)q[j++]=w[h];}
   if(r>2){q[j++]=w[0];q[j++]=w[1];q[j++]=w[4];}
  }
  q[j++]=min(160,n);q[j++]=min(127,a);q[j++]=min(127,n-a-1);
  q[j++]=s[id(0)][0];q[j++]=s[id(n-1)][0];
  for(int d:{-1,1}){
   int u=0,v=0,seen=0;
   for(int r=1;r<=10;r++){
    int z=id(a+d*r);
    if(z==Bos||z==Eos)break;
    if(!seen&&z==x[a])seen=r;
    if(s[z][4]>s[u][4])u=z;
    if(!v||s[z][d<0?9:8]>s[v][d<0?9:8])v=z;
   }
   q[j++]=seen;q[j++]=s[u][0];q[j++]=s[u][1];q[j++]=s[u][4];
   q[j++]=s[v][0];q[j++]=s[v][1];q[j++]=s[v][d<0?9:8];
  }
 }
 static array<bool,D> nominal(){
  array<bool,D>b={};for(int i:{0,10,20,26})for(int k=0;k<4;k++)b[i+k]=true;
  for(int i:{32,35,38,41,47,50,53,57,60})b[i]=b[i+1]=true;
  b[63]=b[64]=true;return b;
 }
 // Internal conditioning labels are discovered solely from links.
 vector<vector<Loc>>tr,te;
 vector<vector<Scores>> result;
 Bag::Params pars;
 int minf,maxlabels;float minratio;
 void data(int end){
  te.resize(src.size());tr.resize(src.size());
  result.resize(query.size());
  for(int i=0;i<(int)query.size();i++){
   auto&x=query[i].x;result[i].resize(x.size());
   for(int a=0;a<x.size();a++)if(src.f[x[a]]>=minf)te[x[a]].push_back({i,a,0});
  }
  for(int t=0;t<end;t++){
   auto&p=train[t];VI mult(p.x.size());
   for(auto[i,j]:p.a){int u=p.x[i];mult[i]++;if(!te[u].empty())tr[u].push_back({t,i,p.y[j]});}
   for(int i=0;i<p.x.size();i++)if(!mult[i]&&!te[p.x[i]].empty())tr[p.x[i]].push_back({t,i,0});
  }
 }
 int run(int x){
  auto&v=tr[x];int n=v.size();if(n<minf||te[x].empty())return 0;
  // Conditional word id codes for frequent collocations
  unordered_map<int,int>wc[2];unordered_map<int,int>ct;
  for(auto[t,i,y]:v){
   auto&words=train[t].x;ct[y]++;
   if(i)wc[0][words[i-1]]++;
   if(i+1<words.size())wc[1][words[i+1]]++;
  }
  for(auto&d:wc){vector<pair<int,int>>s;for(auto&[w,f]:d)s.emplace_back(f,w);
   sort(s.rbegin(),s.rend());d.clear();
   for(int i=0;i<min(250,(int)s.size())&&s[i].first>1;i++)d[s[i].second]=i+WBase;
  }
  vector<pair<int,int>>cnt;for(auto&[w,f]:ct)cnt.emplace_back(f,w);
  sort(cnt.rbegin(),cnt.rend());
  if(cnt.size()<=1||cnt[0].first>n-10)return 0;
  auto prep=[&](Row&q,const VI&words,int i){context(q,words,i);
   q[63]=i?wc[0][words[i-1]]:Bos;
   q[64]=i+1<words.size()?wc[1][words[i+1]]:Eos;
  };
  vector<Example>pool(n);VI yid(n),indices(n);iota(indices.begin(),indices.end(),0);
  for(int j=0;j<n;j++){auto[t,i,y]=v[j];prep(pool[j].x,train[t].x,i);yid[j]=y;}
  int nt=te[x].size();vector<Row>rows(nt);vector<Scores*>out(nt);
  for(int j=0;j<nt;j++){auto[t,i,y]=te[x][j];prep(rows[j],query[t].x,i);out[j]=&result[t][i];}
  auto cat=nominal();mt19937 g(39611+x*19);
  int cost=0;
  for(int rank=0;rank<min((int)cnt.size(),maxlabels);rank++){
   auto [m,y]=cnt[rank];int nn=pool.size();if(m<10||m<minratio*n||nn-m<10)break;
   for(int j=0;j<nn;j++)pool[j].label=yid[j]==y;
   if(plus){
    Evidence ev;ev.build(v,indices,y);
    for(int j=0;j<nn;j++){auto&z=v[indices[j]];ev.fill(pool[j].x,train[z.idx].x,z.pos,1+z.idx%Evidence::N);}
    for(int j=0;j<nt;j++){auto&z=te[x][j];ev.fill(rows[j],query[z.idx].x,z.pos,0);}
   }
   Bag::Params bp=pars;bp.sample=min(nn,pars.sample);bp.leaf=min(pars.leaf,4+nn/600);
   float prior=float(m)/nn;
   VF pr(nt);
   for(int it=0;it<bp.ntrees;it++){
    Bag::Tree t;Bag::Builder<D> builder(t,bp,cat,g());builder.train(pool);
    for(int j=0;j<nt;j++)pr[j]+=t.get(rows[j].data());
   }
   float alpha=min(.5f,.032f+3.f/sqrtf(float(nn)));
   for(int j=0;j<nt;j++){
    auto&s=*out[j];float p=alpha*prior+(1-alpha)*pr[j]/bp.ntrees;
    s.word[rank]=y;s.value[rank]=s.other+logf(p/prior);s.k=rank+1;
    s.other+=logf((1-p)/(1-prior));
   }
   cost+=bp.sample;
   int k=0;for(int j=0;j<nn;j++)if(!pool[j].label){pool[k]=pool[j];yid[k]=yid[j];indices[k]=indices[j];k++;}
   pool.resize(k);indices.resize(k);
  }
  return cost;
 }
 void init(){
  plus=cfg.I("lplus");
  minf=cfg.I("lmin",120);minratio=cfg.F("lratio",.012f);maxlabels=cfg.I("labels",8);
  pars.ntrees=32;pars.sample=80000;pars.mtry=9;pars.depth=18;pars.leaf=12;pars.smooth=7;
  pars.read("l");
  data(train.size());VI ids;
  for(int i=0;i<src.size();i++)if(tr[i].size())ids.push_back(i);
  sort(ids.begin(),ids.end(),[&](int i,int j){return tr[i].size()>tr[j].size();});
  fprintf(stderr,"[%.2f] %zu conditional models\n",now(),ids.size());
  long cost=0;
  #pragma omp parallel for schedule(dynamic) reduction(+:cost)
  for(int j=0;j<ids.size();j++)cost+=run(ids[j]);
  fprintf(stderr,"[%.2f] choice fit (%ld samples)\n",now(),cost*pars.ntrees);
  tr.clear();te.clear();

 }
 // Average over links for each conditioned source word. A NULL label
 // specifically models the unaligned case, independent of phrase extent.
 float score(int id,int i,int j,const Opt&o)const{
  auto*s=result[id].data();float v=0;
  for(int k=i;k<j;k++)if(s[k].k){
   int n=0;float z=0;
   for(auto[u,w]:o.a)if(i+u==k){++n;z+=s[k].lookup(o.y[w]);}
   v+=n?z/n:s[k].lookup(0);
  }
  return v;
 }
};
Predictor pred;
}
