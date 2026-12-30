#pragma once
#include "common.h"

// Bagged binary classification trees with random feature subsets. Each tree
// greedily splits training subsets by impurity reduction. Ordered and nominal
// predictors use histograms; for nominal splits we group values with similar
// label proportions. No residual fits or boosting.
namespace Bag {
using Val=uint8_t;
struct Counts {
 int p=0,n=0;
 int size()const{return p+n;}
 void add(int z){p+=z;n+=1-z;}
 void operator+=(Counts b){p+=b.p;n+=b.n;}
};
struct Node {
 int left=0,mask=-1;
 float prob=0;
 uint16_t var=0,th=0;
};
struct Tree {
 using Bits=array<u64,4>;
 vector<Node> v;
 vector<Bits> bits;
 bool go(const Node&n,int a)const{return n.mask<0?a>=n.th:(bits[n.mask][a>>6]>>(a&63))&1;}
 float get(const Val*x)const{
  int i=0;while(v[i].left){auto&n=v[i];int a=x[n.var];i=n.left+int(go(n,a));}
  return v[i].prob;
 }
};
struct Params {
 int ntrees=64,sample=220000,mtry=10,depth=22,leaf=24;
 float nominal=.52f,smooth=6;
 void read(const string&pre){
  ntrees=cfg.I(pre+"trees",ntrees);sample=cfg.I(pre+"samples",sample);
  mtry=cfg.I(pre+"mtry",mtry);depth=cfg.I(pre+"depth",depth);leaf=cfg.I(pre+"leaf",leaf);
  nominal=cfg.F(pre+"nom",nominal);smooth=cfg.F(pre+"smooth",smooth);
 }
};
template<size_t N> using Row=array<Val,N>;
template<size_t N>struct Sample {Row<N>x;Val label;};
template<size_t N>
struct Builder {
 using S=Sample<N>;
 Tree&tree;
 const Params&p;
 array<bool,N>cat;
 VI perm;
 mt19937 g;
 vector<S> examples;
 VI ids;
 struct Hist {Counts a[256];};
 vector<Hist>hist;
 Builder(Tree&t,const Params&p,array<bool,N>cat,unsigned seed):tree(t),p(p),cat(cat),perm(N),g(seed),hist(p.mtry){
  iota(perm.begin(),perm.end(),0);
 }
 static constexpr int B=48;
 int divide(int k,int begin,int end,Counts counts, Counts&cl){
  int tries=min(p.mtry,int(N));
  for(int i=0;i<tries;i++)swap(perm[i],perm[i+g()%(N-i)]);
  fill(hist.begin(),hist.end(),Hist{});
  for(int j=begin;j<end;j++){
   auto&e=examples[ids[j]];
   for(int r=0;r<tries;r++)hist[r].a[e.x[perm[r]]].add(e.label);
  }
  int size=counts.size();float prior=float(counts.p)/size,var=prior*(1-prior);
  float best=.32f*var;Node&node=tree.v[k];int bestvar=-1;
  Tree::Bits bits;
  for(int r=0;r<tries;r++){
   int feat=perm[r];auto a=hist[r].a;
   bool nominal=cat[feat];float penalty=0;
   Val code[256];Counts groups[B+1]={};
   if(nominal){
    float df=0;
    for(int x=0;x<256;x++)if(int n=a[x].size()){
     int t=int((a[x].p+3.f*prior)*(B-1)/(n+3.f)+.5f);
     code[x]=t;groups[t]+=a[x];df+=min(1.f,n*.33f);
    }
    if(df<1.1f)continue;
    penalty=var*p.nominal*max(.0f,df-2);
   }
   Counts l;
   auto b=nominal?groups:a;int z=nominal?B:256;
   int threshold=0,larger=0;
   for(int x=0;x+1<z;x++){
    if(!b[x].size())continue;
    l+=b[x];int lsize=l.size(),rsize=size-lsize;
    if(lsize<p.leaf)continue;
    if(rsize<p.leaf)break;
    float dif=l.p-prior*lsize;
    float gain=dif*dif*(float(size)/(float(lsize)*rsize))-penalty;
    if(gain>best){best=gain;bestvar=feat;threshold=x+1;cl=l;larger=lsize<rsize;}
   }
   if(threshold){
    node.th=threshold;
    if(nominal){bits={};
     for(int x=0;x<256;x++)if(a[x].size()?code[x]>=threshold:larger)bits[x>>6]|=1ULL<<(x&63);
    }
   }
  }
  if(bestvar<0)return begin;
  node.var=bestvar;
  if(cat[bestvar]){node.mask=tree.bits.size();tree.bits.push_back(bits);}
  int mid=partition(ids.begin()+begin,ids.begin()+end,[&](int i){return !tree.go(node,examples[i].x[bestvar]);})-ids.begin();
  return mid;
 }
 void build(int k,int begin,int end,int depth,float parent,Counts counts){
  float estimate=(counts.p+parent*p.smooth)/(end-begin+p.smooth);
  tree.v[k].prob=estimate;
  if(depth>=p.depth||end-begin<2*p.leaf||min(counts.p,counts.n)<3)return;
  Counts cl;int mid=divide(k,begin,end,counts,cl);
  if(mid<=begin||mid>=end)return;
  int left=tree.v.size();tree.v[k].left=left;tree.v.resize(left+2);
  build(left,begin,mid,depth+1,estimate,cl);
  build(left+1,mid,end,depth+1,estimate,{counts.p-cl.p,counts.n-cl.n});
 }
 void train(const vector<S>&pool){
  int n=p.sample;examples.resize(n);ids.resize(n);iota(ids.begin(),ids.end(),0);
  Counts c;
  for(int i=0;i<n;i++){
   examples[i]=pool[g()%pool.size()];c.add(examples[i].label);
  }
  tree.v.emplace_back();build(0,0,n,0,.5f,c);
 }
};
struct Forest {
 vector<Tree>trees;
 float score(const Val*x)const{
  float s=0;for(auto&t:trees)s+=t.get(x);return s/trees.size();
 }
 template<size_t N> void train(const vector<Sample<N>>&pool,const Params&params,array<bool,N>cat,int seed){
  trees.resize(params.ntrees);long nodes=0,positives=0;
  for(auto&e:pool)positives+=e.label;
  fprintf(stderr,"[%.2f] fitting %d trees, %d per tree, %zu features, %ld/%zu positive\n",now(),params.ntrees,params.sample,N,positives,pool.size());
  #pragma omp parallel for schedule(dynamic) reduction(+:nodes)
  for(int t=0;t<(int)trees.size();t++){
   Builder<N> builder(trees[t],params,cat,seed+7291*t);builder.train(pool);nodes+=trees[t].v.size();
  }
  fprintf(stderr,"[%.2f] fit %ld nodes\n",now(),nodes);
 }
};
}
