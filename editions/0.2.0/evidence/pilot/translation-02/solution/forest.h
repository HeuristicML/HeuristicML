#pragma once
#include "base.h"
// Histogram CART with randomized subspaces, bagging, ordered splits
// of categorical variables and smoothed leaf posteriors.
namespace forest {
using byte_t=unsigned char;
constexpr int MAXF=104;
struct Row{byte_t x[MAXF];byte_t y;};
struct Branch{
 array<u64,4> mask;
 int left,right;
 float mean;
 int f;
 bool take(byte_t v)const{return mask[v/64]>>(v%64)&1;}
};
struct Tree{
 vector<Branch> nodes;
 float predict(const byte_t*row)const{
  int i=0;
  while(true){auto&a=nodes[i];if(a.f<0)return a.mean;
   i=a.take(row[a.f])?a.left:a.right;
  }
 }
};
struct Counts{int w=0,p=0;};
struct Grow{
 Tree&t;
 const vector<Row>&data;
 const VI&cats;
 mt19937 rng;
 VI ids,ord;
 vector<float> logn;
 int maxdepth=18,tryfeat=14,minleaf=28;
 float impurity(int n,int y)const{return logn[y]+logn[n-y]-logn[n];}
 Grow(Tree&t,const vector<Row>&data,const VI&cats,int seed):t(t),data(data),cats(cats),rng(seed){
  ord.resize(cats.size());iota(ord.begin(),ord.end(),0);
 }
 void run(int nr){
  ids.resize(data.size());iota(ids.begin(),ids.end(),0);shuffle(ids.begin(),ids.end(),rng);
  ids.resize(min(nr,(int)ids.size()));
  // Keep reads in increasing address order within nodes
  sort(ids.begin(),ids.end());
  logn.resize(16001);for(int i=1;i<(int)logn.size();i++)logn[i]=i*log(i);
  train(0,ids.size(),0,.5f);
 }
 int train(int l,int r,int dep,float prior){
  int at=t.nodes.size();t.nodes.push_back({});
  int n=r-l;
  int stride=max(1,(n+15999)/16000);int start=l+(stride>1?rng()%stride:0);
  int m=0,y=0;
  const int k=min(tryfeat,(int)cats.size());
  Counts hist[24][256];
  for(int a=0;a<k;a++)swap(ord[a],ord[a+rng()%(ord.size()-a)]);
  bool last=dep>=maxdepth||n<minleaf*2;
  for(int i=start;i<r;i+=stride){
   auto&s=data[ids[i]];m++;y+=s.y;
   if(!last)for(int j=0;j<k;j++){
    auto&z=hist[j][s.x[ord[j]]];z.w++;z.p+=s.y;
   }
  }
  float p=(y+prior*8)/(m+8);
  t.nodes[at].f=-1;t.nodes[at].mean=p;
  if(last||min(y,m-y)<4)return at;
  float best=2.1;int f=-1;
  float base=impurity(m,y);
  array<u64,4> mask{};
  for(int j=0;j<k;j++){
   int g=ord[j];bool cat=cats[g];auto*z=hist[j];
   struct Bin{float v;int i;};Bin bins[256];int b=0;
   for(int i=0;i<256;i++)if(z[i].w)bins[b++]={cat?(z[i].p+14*p)/(z[i].w+14):float(i),i};
   if(b<=1)continue;
   if(cat)sort(bins,bins+b,[](Bin a,Bin b){return a.v<b.v;});
   int split=-1,a=0,c=0;float bestval=best;
   int th=max(4,minleaf/stride);
   float cost=base+(cat?.36f*(b-2):0);
   for(int s=1;s<b;s++){
    auto u=z[bins[s-1].i];a+=u.w;c+=u.p;
    if(a<th||m-a<th)continue;
    if(bins[s-1].v==bins[s].v)continue;
    float val=impurity(a,c)+impurity(m-a,y-c)-cost;
    if(val>bestval)bestval=val,split=s;
   }
   if(split<0)continue;
   best=bestval;f=g;float mid=(bins[split-1].v+bins[split].v)*.5f;
   mask={};
   for(int i=0;i<256;i++)if((cat?(z[i].p+14*p)/(z[i].w+14):float(i))<=mid)mask[i/64]|=1ULL<<(i%64);
  }
  if(f>=0){
   auto&node=t.nodes[at];node.f=f;node.mask=mask;
   int mid=stable_partition(ids.begin()+l,ids.begin()+r,[&](int i){return node.take(data[i].x[f]);})-ids.begin();
   if(min(mid-l,r-mid)<5){node.f=-1;return at;}
   int a=train(l,mid,dep+1,p),b=train(mid,r,dep+1,p);
   t.nodes[at].left=a;t.nodes[at].right=b;
  }
  return at;
 }
};
struct Forest{
 vector<Tree> v;
 void fit(const vector<Row>&data,VI cats,int seed,int count,int nr,int k=14){
  assert(count<=200 && nr>=10000);
  v.resize(count);
  #pragma omp parallel for schedule(dynamic)
  for(int j=0;j<count;j++){
   Grow g(v[j],data,cats,seed+231*j);
   g.tryfeat=k;g.run(nr);
  }
  int tot=0;for(auto&t:v)tot+=t.nodes.size();
  msg("forest",data.size(),cats.size(),count,tot);
 }
 float predict(const Row&r)const{float s=0;for(auto&t:v)s+=t.predict(r.x);return s/v.size();}
};
}
