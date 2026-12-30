#include "context.h"
namespace {
// A separate randomized classification forest for each frequent source
// word. The classes are translations (including null) observed in alignments.
#include "forest.h"
struct Pos {U l,i,y;};
#include "trig.h"
}
void Context::fit(const Corpus& c,const Bitext& a,const Str& cls){
 U V=c.str.size();
 int minfreq=100,T=40;
 vector<vector<Pos>> train(V),queries(V);
 Str all(V),word(V);iota(all.begin(),all.end(),0);
 sort(all.begin(),all.end(),[&](U x,U y){return c.fc[x]>c.fc[y];});
 word[BOS]=BOS;word[EOS]=EOS;
 for(U i=0;i<NC-4;i++)word[all[i]]=i+4;
 for(U l=0;l<a.size();l++)for(auto [i,j]:a[l])if(i>=0){
  U s=c.src[l][i];
  train[s].push_back({l,U(i),j<0?0:c.tgt[l][j]});
 }
 score.resize(c.test.size());
 for(U l=0;l<c.test.size();l++){
  score[l].resize(c.test[l].size());
  for(U i=0;i<c.test[l].size();i++)queries[c.test[l][i]].push_back({U(l+a.size()),i,0});
 }
 vector<Prob> prior(V);id.init(1<<16);
 Str tasks;
 for(U w:all){
  auto& rows=train[w];
  if((int)rows.size()<minfreq||queries[w].empty())continue;
  map<U,int> d;for(auto& r:rows)d[r.y]++;
  vector<pair<int,U>> cnt;for(auto [y,n]:d)cnt.emplace_back(n,y);
  sort(cnt.rbegin(),cnt.rend());
  if(cnt.size()<=1||cnt[0].first+6>=(int)rows.size())continue;
  for(int k=1;k<=min(K-1,(int)cnt.size());k++){
   auto [n,y]=cnt[k-1];
   if(n<3)break;
   id[pairKey(w,y)]=k;
  }
  for(auto& r:rows){r.y=id.get(pairKey(w,r.y));prior[w][r.y]++;}
  for(auto& p:prior[w])p/=rows.size();
  tasks.push_back(w);
 }
 msg()<<"context: "<<tasks.size()<<" forests x "<<T<<"\n";
 auto example=[&](Pos r){
  auto& s=r.l<a.size()?c.src[r.l]:c.test[r.l-a.size()];
  Rec v;v.label=r.y;
  int n=s.size(),pos=r.i,k=0;
  for(int sign:{-1,1}){
   U m=NC-1,q=NC-1;
   for(int j=1;j<=8;j++){
    int u=pos+j*sign;
    U x=u<0?BOS:u>=n?EOS:s[u];
    if(j<=R){v.x[k++]=word[x];v.x[k++]=cls[x];}
    if(word[x]>3){if(word[x]<m)q=m,m=word[x];else q=min(q,word[x]);}
   }
   v.x[k++]=m;v.x[k++]=q;
  }
  v.x[k++]=min(pos,20);v.x[k++]=min(n-1-pos,20);
  return v;
 };
 #pragma omp parallel for schedule(dynamic,1)
 for(U j=0;j<tasks.size();j++){
  U w=tasks[j];
  vector<Rec> rows,test;
  for(auto r:train[w])rows.push_back(example(r));
  for(auto r:queries[w])test.push_back(example(r));
  Learner learner;learner.rng.seed(U(mix(w+13)));
  vector<Prob> out;
  auto& p=prior[w];learner.run(rows,test,out,p,T);
  Triggers trigger(c,cls,p);trigger.fit(train[w]);
  for(U i=0;i<out.size();i++){
   auto [l,pos,y]=queries[w][i];auto& q=out[i];
   for(int k=0;k<K;k++)q[k]=.92*q[k]+.08*p[k];
   // A correction to the unconditional lexical model; mix a small
   // amount of the relative probability from smoothed n-gram counts.
   Prob t=trigger.eval(queries[w][i]);
   auto& s=score[l-a.size()][pos];
   for(int k=0;k<K;k++)if(p[k]>0)s[k]=.92f*logf(q[k]/p[k])+.08f*t[k];
  }
 }
}
