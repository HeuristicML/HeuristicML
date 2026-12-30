#pragma once
#include "decoder.h"

// Discriminative word lexicon: estimate presence of target words (and
// repetitions) from the whole source sentence. Evidence for each prediction
// includes cross-fit counts on German lexical and class ngrams and link rates.
namespace Presence {
constexpr int Folds=5, Ngrams=5, D=85;
using Bag::Val;
using Row=Bag::Row<D>;
using Ex=Bag::Sample<D>;
using Keys=array<int,Ngrams>;
struct SplitCounts {
 int v[Folds+1]={};
 void add(int fold){v[0]++;v[fold]++;}
 int get(int fold)const{return v[0]-(fold?v[fold]:0);}
};
struct Estimate {
 float p=0,p2=0,b=0,b2=0;
};
struct Occ {int s,y;};
struct Task {
 vector<SplitCounts>total;
 vector<vector<Keys>>index;
 vector<vector<Occ>> pos;
 VI labels;
 vector<Orders::WStat>w;
 vector<vector<Estimate>>predict;
 Bag::Params params;
 int M;
 void index_all(){
  vector<u64>gram;VI freq;
  Dict<int> id;id.alloc(2600000);int k=0;
  int tt=train.size();index.resize(tt+query.size());
  for(int t=0;t<index.size();t++){
   auto&x=t<tt?train[t].x:query[t-tt].x;
   auto&u=index[t];int n=x.size();u.resize(n);
   for(int i=0;i<n;i++){
    int a=i?x[i-1]:Bos,b=x[i],c=i+1<n?x[i+1]:Eos;
    u64 z[]={ij(b,0),ij(b,c),ij(b,1000000+sx.c[a]),ij(b,2000000+sx.c[c]),ij(-1,(sx.c[a]*256+sx.c[b])*256+sx.c[c])};
    for(int h=0;h<Ngrams;h++){
     int&p=id[z[h]];if(!p){p=++k;freq.push_back(0);}u[i][h]=p;if(t<tt)freq[p-1]++;
    }
   }
  }
  VI ids(k+1);int n=0;for(int i=0;i<k;i++)if(freq[i]>=12)ids[i+1]=++n;
  total.resize(n+1);
  for(int t=0;t<(int)index.size();t++)for(auto&u:index[t])for(auto&e:u){e=ids[e];if(t<tt&&e)total[e].add(1+t%Folds);}
  pos.resize(tgt.size());
  for(int t=0;t<tt;t++)for(int i=0;i<train[t].y.size();i++)pos[train[t].y[i]].push_back({t,i});
  fprintf(stderr,"[%.2f] %d source triggers\n",now(),n);
  VI words(tgt.size());iota(words.begin(),words.end(),0);
  sort(words.begin(),words.end(),[](int a,int b){return tgt.f[a]>tgt.f[b];});words.resize(M);labels=move(words);
  w=Orders::order.stat[0];
 }
 struct Evidence {SplitCounts label,linked;};
 static array<bool,D> nominal(){
  array<bool,D>b={};// 4 anchors x (4 nominal, 4 numerical)
  for(int i=0;i<4;i++)for(int j=0;j<4;j++)b[i*8+j]=true;
  for(int i=32;i<54;i++)b[i]=true;
  return b;
 }
 Estimate context(Row&row,int t,int fold,const vector<Evidence>&stat,float prior)const{
  const auto&x=t<train.size()?train[t].x:query[t-train.size()].x;
  auto&seq=index[t];int n=x.size();
  if(!n)return {};
  int here[4]={};float top[4]={};int nn[4]={};
  float uneg=1,pneg=1,us=0;float s=0,h=0,twop=0,onep=0;
  float grams[Ngrams]={};
  for(int i=0;i<n;i++){
   auto keys=seq[i];float p=0,pa=0;int support=0;
   for(int j=0;j<Ngrams;j++){
    int e=keys[j];if(!e)continue;
    int k=total[e].get(fold),z=stat[e].label.get(fold);
    float a=(z+10*prior)/(k+10);
    grams[j]=max(grams[j],a);
    if(j==0){
     pa=stat[e].linked.get(fold)/(k+3.f);
     us+=a;uneg=min(uneg,a);
    }
    if(a>p){p=a;support=k;}
    pneg=min(pneg,a);
   }
   if(pa>top[0]){top[1]=top[0];here[1]=here[0];nn[1]=nn[0];top[0]=pa;here[0]=i;nn[0]=total[keys[0]].get(fold);}
   else if(pa>top[1]){top[1]=pa;here[1]=i;nn[1]=total[keys[0]].get(fold);}
   if(p>top[2]){top[3]=top[2];here[3]=here[2];nn[3]=nn[2];top[2]=p;here[2]=i;nn[2]=support;}
   else if(p>top[3]){top[3]=p;here[3]=i;nn[3]=support;}
   s+=pa;h+=p;
   twop+=(onep-twop)*pa;onep+=(1-onep)*pa;
  }
  int j=0;
  auto put=[&](int v){row[j++]=clamp(v,0,255);};
  auto pp=[&](float v){put(int(254*sqrtf(max(v,0.f))+.5f));};
  for(int z=0;z<4;z++){
   auto&a=w[x[here[z]]];for(int q=0;q<4;q++)put(a[q]);
   put(a[4]);put(here[z]);pp(top[z]);put(int(logf(1+nn[z])*16));
  }
  auto sample=[&](int a){auto&e=w[a<0?Bos:a>=n?Eos:x[a]];put(e[0]);put(e[1]);};
  for(int z:{0,2})for(int d:{-2,-1,1,2})sample(here[z]+d);
  sample(0);sample(1);sample(n-1);
  put(n);pp(onep);pp(twop);put(int(s*80));pp(uneg);pp(pneg);pp(us/n);pp(h/n);
  for(float v:grams)pp(v);
  for(int z=0;z<4;z++)for(int k=z+1;k<4;k++)put(abs(here[z]-here[k]));
  put(here[2]==0);put(here[2]==n-1);put(here[0]==0);put(here[0]==n-1);
  put(n-here[0]);put(n-here[2]);put(int((top[0]-top[1])*255));put(int((top[2]-top[3])*255));
  for(int z:{0,2}){int occ=0;for(int u:x)occ+=x[here[z]]==u;put(occ);}
  put(0);put(0);
  return {0,0,onep,twop};
 }
 void one(int q){
  int y=labels[q];vector<Evidence>stat(total.size());VI count(train.size());
  float n=0;
  for(auto[t,i]:pos[y]){
   int fold=1+t%Folds;
   if(count[t]++==0){n++;
    for(auto&keys:index[t])for(auto e:keys)if(e)stat[e].label.add(fold);
   }
   for(auto[a,b]:train[t].a)if(i==b){int e=index[t][a][0];if(e)stat[e].linked.add(fold);}
  }
  float prior=n/train.size();
  vector<Ex>pool;vector<int>loc;
  mt19937 g(17+y*641);
  float rate=min(.999999f,max(.08f,8*prior));unsigned threshold=g.max()*double(rate);
  for(int t=0;t<train.size();t++)if(count[t]||g()<=threshold){
   pool.emplace_back();auto&e=pool.back();loc.push_back(t);e.label=count[t]>0;
   context(e.x,t,1+t%Folds,stat,prior);
  }
  int nt=query.size();vector<Row>rows(nt);auto&out=predict[q];out.resize(nt);
  for(int t=0;t<nt;t++)out[t]=context(rows[t],train.size()+t,0,stat,prior);
  auto cat=nominal();
  for(int r=0;r<2;r++){
   float p=0;for(auto&e:pool)p+=e.label;
   if(r==1&&p<100){float a=p/pool.size();for(auto&e:out)e.p2=e.p*a;break;}
   if(r)rate=1;
   p/=pool.size();Bag::Params pars=params;
   pars.sample=min(pars.sample,(int)pool.size());
   VF sum(nt);
   for(int it=0;it<pars.ntrees;it++){
    Bag::Tree tree;Bag::Builder<D> build(tree,pars,cat,g());build.train(pool);
    for(int t=0;t<nt;t++)sum[t]+=tree.get(rows[t].data());
   }
   for(int t=0;t<nt;t++){
    float s=.992f*sum[t]/pars.ntrees+.008f*p;
    if(!r)out[t].p=s*rate/(1-s+s*rate);
    else out[t].p2=out[t].p*s;
   }
   if(r==0){int a=0;
    for(int i=0;i<(int)pool.size();i++)if(pool[i].label){pool[i].label=count[loc[i]]>1;pool[a++]=pool[i];}
    pool.resize(a);
   }
  }
 }
 static float odds(float p){return logf((p+.012f)/(1.012f-p));}
 void run(vector<List>&r){
  M=cfg.I("present");predict.resize(M);
  {
   if(Orders::order.stat.empty())Orders::order.priors(train.size(),false);
   params.ntrees=24;params.sample=65000;params.mtry=12;params.leaf=16;params.smooth=6;params.read("p");
   index_all();
   #pragma omp parallel for schedule(dynamic)
   for(int q=0;q<M;q++)one(q);

  }
  VI ids(tgt.size(),-1);for(int i=0;i<(int)labels.size();i++)ids[labels[i]]=i;
  #pragma omp parallel for schedule(dynamic,8)
  for(int t=0;t<r.size();t++){
   VF p(M),p2(M),b(M),b2(M);
   for(int q=0;q<M;q++){
    auto&e=predict[q][t];p[q]=odds(e.p);p2[q]=odds(e.p2);b[q]=odds(e.b);b2[q]=odds(e.b2);
   }
   for(auto&h:r[t]){
    VI c(M);float s=0,z=0,n=0;
    for(int y:h.y)if(ids[y]>=0){int q=ids[y];s+=c[q]?p2[q]:p[q];z+=c[q]?b2[q]:b[q];c[q]++;n++;}
    h.f[Pres]=s;h.f[Pbase]=z;h.f[Pcount]=n;
   }
  }
  tick("word presence scores");
 }
};
}
