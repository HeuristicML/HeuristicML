#pragma once
#include "decoder.h"

// Minimum error rate tuning by discrete search. In a given direction we
// enumerate the intervals of constant translations (upper envelope of a
// finite set of lines), evaluating actual corpus BLEU on the intervals.
namespace Tune {
struct Item {Fea f;Counts c;};
struct Group {
 vector<Item> v;unordered_set<u64> keys;
 void extend(const List&l){for(auto&h:l){u64 k=h.key;for(float f:h.f)k=step(k,lroundf(f*1000));if(keys.insert(k).second)v.push_back({h.f,h.c});}}
};
struct Trial {float objective;Fea w;double score;};
struct Mert {
 vector<Group> data;
 float reg=cfg.F("reg",.025f);
 mt19937 mt{98679};
 uint64_t trials=0;
 void extend(const vector<List>&r){
  data.resize(r.size());for(int i=0;i<(int)r.size();i++)data[i].extend(r[i]);
 }
 float penalty(const Fea&w)const{
  float v=0;
  for(int i=1;i<NF;i++)if(scale[i]){float t=(w[i]-prior[i])/scale[i];v+=t*t;}
  return reg*v;
 }
 Trial test(Fea w)const{
  Counts c;
  for(auto&g:data){int i=0;float val=-1e30f;
   for(int j=0;j<(int)g.v.size();j++){float z=dot(w,g.v[j].f);if(z>val){val=z;i=j;}}
   c.add(g.v[i].c);
  }
  double b=c.bleu();return {float(b-penalty(w)),w,b};
 }
 Trial intervals(const Fea&start,const Fea&dir)const{
  double left=-100,right=100;
  for(int i=0;i<NF;i++)if(abs(dir[i])>1e-8){
   double a=(lo[i]-start[i])/dir[i],b=(hi[i]-start[i])/dir[i];
   left=max(left,min(a,b));right=min(right,max(a,b));
  }
  struct Event {double t;Counts delta;};
  struct Line {double a,b;};
  vector<Line>lines;vector<Event>events;Counts cur;
  float pa=0,pb=0,pc=0;
  for(int i=0;i<NF;i++)if(scale[i]){
   float t=dir[i]/scale[i],u=(start[i]-prior[i])/scale[i];
   pa+=reg*t*t;pb+=reg*2*t*u;pc+=reg*u*u;
  }
  for(auto&g:data){
   if(g.v.size()==1){cur.add(g.v[0].c);continue;}
   double y=-1e99;int old=0;int n=g.v.size();lines.resize(n);
   for(int j=0;j<n;j++){
    double a=dot(g.v[j].f,dir),b=dot(g.v[j].f,start);
    lines[j]={a,b};double val=left*a+b;
    if(val>y){y=val;old=j;}
   }
   cur.add(g.v[old].c);
   for(;;){
    auto p=lines[old];double t=right;int after=-1;
    for(int j=0;j<n;j++){
     auto q=lines[j];
     if(q.a>p.a&&p.b-q.b<t*(q.a-p.a)){
      after=j;t=(p.b-q.b)/(q.a-p.a);
     }
    }
    if(after<0||t>=right)break;
    Counts d=g.v[after].c;d.add(g.v[old].c,-1);events.push_back({t,d});old=after;
   }
  }
  sort(events.begin(),events.end(),[](const Event&a,const Event&b){return a.t<b.t;});
  double mx=-1e99,score=0,best=0;
  auto offer=[&](double end){if(end-left<=1.e-6)return;
   double b=cur.bleu();double t=(left+end)*.5;
   double s=b-((pa*t+pb)*t+pc);
   if(s>mx){mx=s;best=t;score=b;}
  };
  for(auto&ev:events){offer(ev.t);cur.add(ev.delta);left=ev.t;}
  offer(right);
  Fea w=start;addto(w,dir,best);return {float(mx),w,score};
 }
 Fea run(Fea initial,int rounds){
  auto cur=test(initial);
  fprintf(stderr,"[%.2f] discrete search starting %.3f/%.3f\n",now(),cur.score,cur.objective);
  int nr=cfg.I("random",8);
  for(int it=0;it<rounds;it++){
   vector<Fea>dirs;
   for(int k=1;k<NF;k++)if(scale[k]){Fea d={};d[k]=1;dirs.push_back(d);}
   normal_distribution<float>normal;
   for(int r=0;r<nr;r++){Fea d={};for(int k=0;k<NF;k++)if(r%2||mt()%3==0)d[k]=normal(mt)*scale[k];dirs.push_back(d);}
   vector<Trial>res(dirs.size());
   #pragma omp parallel for schedule(dynamic)
   for(int j=0;j<(int)dirs.size();j++)res[j]=intervals(cur.w,dirs[j]);
   Trial best=cur;
   for(auto&r:res)if(r.objective>best.objective)best=r;
   if(best.objective<=cur.objective+.0001)break;
   auto actual=test(best.w);
   if(actual.objective<=cur.objective)break;
   cur=actual;
  }
  fprintf(stderr,"[%.2f] best %.4f (reg %.4f)\n",now(),cur.score,cur.objective);print_weights(cur.w);
  return cur.w;
 }
};
}
