#pragma once
#include "common.h"
#include "classes.h"
#include "forest.h"

// Predict inversions between a pair of source positions using the symmetric
// training alignments. Word statistics used in tree predictors are cross-fit.
namespace Orders {
using Bag::Val;
constexpr int Dmax=14;
constexpr int Folds=5;
// Word id (frequent words), induced bigram class, projected target class,
// ending id, log count, alignment rate, inversion rates to left/right.
using WStat=array<Val,10>;
struct WordPrior {
 int pos=0,den=0;
 int flip[4]={},all[4]={};
 void count(int d,bool f){int i=2*(abs(d)>1)+(d>0);flip[i]+=f;all[i]++;}
};
struct Proj {
 VI l,r;
 void set(const Pair&p){
  int n=p.x.size();l.assign(n,INT_MAX);r.assign(n,-1);
  for(auto[i,j]:p.a){l[i]=min(l[i],j);r[i]=max(r[i],j);}
 }
 int label(int i,int j)const{
  if(r[i]<0||r[j]<0)return -1;
  if(r[i]<l[j])return 0;
  if(r[j]<l[i])return 1;
  return -1;
 }
};
constexpr int P=52;
using Row=Bag::Row<P>;
struct Context {
 vector<WStat> v;
 int n;
 void prepare(const VI&x,const vector<WStat>&stat){
  n=x.size();v.resize(n+4);v[0]=v[1]=stat[Bos];
  for(int i=0;i<n;i++)v[i+2]=stat[x[i]];
  v[n+2]=v[n+3]=stat[Eos];
 }
 void make(Row&q,int a,int b)const{
  int j=0;
  for(int i:{a+2,b+2}){
   for(int k=0;k<10;k++)q[j++]=v[i][k];
   for(int d:{-1,1}){
    auto&r=v[i+d];q[j++]=r[0];q[j++]=r[1];q[j++]=r[6];q[j++]=r[7];
    q[j++]=v[i+2*d][1];q[j++]=v[i+2*d][0];
   }
  }
  q[j++]=b-a;q[j++]=min(100,a);q[j++]=min(100,n-b-1);
  int k=a+2;int m=-1,mi=0,ma=0;
  for(int i=a+3;i<b+2;i++){
   if(v[i][4]>m){m=v[i][4];k=i;}
   mi=max<int>(mi,v[i][8]);ma=max<int>(ma,v[i][9]);
  }
  q[j++]=v[k][0];q[j++]=v[k][1];q[j++]=v[k][4];q[j++]=mi;q[j++]=ma;
 }
 static array<bool,P> nominal(){
  array<bool,P> cat={};
  for(int i=0;i<2;i++)for(int j:{0,1,2,3,10,11,14,15,16,17,20,21})cat[22*i+j]=true;
  cat[47]=cat[48]=true;return cat;
 }
};

#include "orderx.h"
struct Reorder {
 Bag::Forest model;
 vector<vector<WStat>> stat;
 float rate=.20f;
 int size;
 void priors(int end,bool needfold){
  int folds=needfold?Folds:0;
  stat.assign(folds+1,vector<WStat>(src.size()));
  vector<vector<WordPrior>> prior(folds+1,vector<WordPrior>(src.size()));
  VI rank(src.size());iota(rank.begin(),rank.end(),0);
  sort(rank.begin()+WBase,rank.end(),[](int x,int y){return src.f[x]>src.f[y];});
  auto base=stat[0];
  for(int i=0;i<min(255,src.size());i++)base[rank[i]][0]=i;
  unordered_map<string,int>suffix;
  for(int i=WBase;i<src.size();i++)if(src.f[i]&&src.s[i].size()>=4)suffix[src.s[i].substr(src.s[i].size()-3)]++;
  vector<pair<int,string>>freq;for(auto&[s,n]:suffix)freq.emplace_back(n,s);
  sort(freq.begin(),freq.end(),greater<pair<int,string>>());suffix.clear();
  for(int i=0;i<min(255,(int)freq.size());i++)suffix[freq[i].second]=i+1;
  for(int i=0;i<src.size();i++){
   auto&w=base[i];w[1]=sx.c[i];
   auto&s=src.s[i];w[3]=s.size()>=4?suffix[s.substr(s.size()-3)]:0;
   w[4]=min(254,int(7*log2(src.f[i]+1.5)));
  }
  vector<VI> tc(src.size(),VI(ty.k));
  Proj pr;
  for(int t=0;t<end;t++){
   auto&p=train[t];pr.set(p);
   for(auto[i,j]:p.a)tc[p.x[i]][ty.c[p.y[j]]]++;
   for(int i=0;i<p.x.size();i++){
    int x=p.x[i];auto update=[&](WordPrior&s){s.den++;s.pos+=(pr.r[i]>=0);
     if(pr.r[i]<0)return;
     for(int j=max(0,i-5);j<=min((int)p.x.size()-1,i+5);j++)if(i!=j){int z=pr.label(min(i,j),max(i,j));if(z>=0)s.count(j-i,z);}
    };
    update(prior[0][x]);if(folds)update(prior[1+t%folds][x]);
   }
  }
  for(int x=WBase;x<src.size();x++){
   int f=prior[0][x].den;
   if(f>=8)base[x][2]=max_element(tc[x].begin(),tc[x].end())-tc[x].begin();
  }
  for(int i=0;i<=folds;i++)for(int x=0;x<src.size();x++){
   auto&w=stat[i][x];w=base[x];auto&a=prior[0][x];WordPrior b;if(i)b=prior[i][x];
   w[5]=int(100*(a.pos-b.pos+8.5)/(a.den-b.den+10));
   for(int k=0;k<4;k++)w[6+k]=min(254,(int)(170*sqrt((a.flip[k]-b.flip[k]+(k<2?1.:1.7))/(a.all[k]-b.all[k]+(k<2?8:25)))));
  }
 }
 template<class R>float prob(const R&q)const{
  float s=model.score(q.data());return (s*rate)/(1.f-s+s*rate);
 }
 void init(){
  int valid=cfg.I("rval");int end=train.size()-valid;
  rate=cfg.F("rrate",.2f);
  priors(end,true);
  extended.build(end);
  {
   vector<Bag::Sample<Q>> pool;pool.reserve(5500000);mt19937 mt(11);
   FullContext ctx;Proj pr;unsigned threshold=mt.max()*double(rate);
   for(int t=0;t<end;t++){
    auto&p=train[t];pr.set(p);ctx.setup(p.x,stat[1+t%Folds],1+t%Folds);int n=p.x.size();
    for(int i=0;i<n;i++)for(int j=i+1;j<=min(n-1,i+Dmax);j++){
     int z=pr.label(i,j);if(z<0||(!z&&mt()>threshold))continue;
     pool.emplace_back();auto&e=pool.back();e.label=z;ctx.full(e.x,i,j);
    }
   }
   Bag::Params bp;bp.read("r");model.train(pool,bp,ctx.cats(),918273);
  }
  stat.resize(1);
  if(valid){
   double ll=0,acc=0,sum=0,k=0,m=0;
   #pragma omp parallel for reduction(+:ll,acc,sum,k,m)
   for(int t=end;t<(int)train.size();t++){
    auto&p=train[t];Proj pr;pr.set(p);FullContext ctx;ctx.setup(p.x,stat[0],0);int n=p.x.size();
    for(int i=0;i<n;i++)for(int j=i+1;j<=min(n-1,i+7);j++){
     int z=pr.label(i,j);if(z<0)continue;Qrow q;ctx.full(q,i,j);float u=prob(q);
     ll-=logf(1.e-9f+(z?u:1-u));acc+=((u>.5f)==z);sum+=u;k+=z;m++;
    }
   }
   fprintf(stderr,"[%.2f] inversion loss %.5f err %.5f (chance %.5f) expected %.5f\n",now(),ll/m,1-acc/m,k/m,sum/m);
  }
 }
};
Reorder order;
}
#include "features.h"
namespace Orders {
struct Costs {
 struct Edge {float x=0,b=0;};
 vector<array<Edge,Dmax+1>>val;
 void fill(const VI&x,float power){
  FullContext ctx;ctx.setup(x,order.stat[0],0);int n=x.size();val.resize(n);
  for(int i=0;i<n;i++)for(int j=i+1;j<=min(n-1,i+Dmax);j++){
   Qrow q;ctx.full(q,i,j);float p=order.prob(q);
   float s=logf((p+.009f)/(1.009f-p));
   float b=powf(j-i,-power);
   val[i][j-i]={s*b,b};
  }
 }
 Edge cross(int i,int j,int left,u32 old)const{
  Edge z;
  for(int u=left;u<i;u++)if(!(old&(1u<<(u-left)))){
   for(int v=i;v<j&&v-u<=Dmax;v++){auto t=val[u][v-u];z.x+=t.x;z.b+=t.b;}
  }
  return z;
 }
 float within(int i,const Opt&o)const{
  float s=0;
  for(auto[a,b]:o.a)for(auto[c,d]:o.a)if(c>a&&b>d){auto t=val[i+a][c-a];s+=t.x+t.b;}
  return s;
 }
};
vector<Costs> cost;
void prepare(){
 cost.resize(query.size());float p=cfg.F("dpower",.5f);
 #pragma omp parallel for schedule(dynamic,4)
 for(int i=0;i<(int)query.size();i++)cost[i].fill(query[i].x,p);
 tick("order probabilities decoded");
}
}
