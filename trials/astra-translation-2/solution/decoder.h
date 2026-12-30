#pragma once
#include "lm.h"
#include "order.h"
#include "lexchoice.h"
#include "phrase.h"
#include "bleu.h"

namespace Decode {
struct Params {
 int width,limit,kbest,kmax,pool,merge;
 float delta,early;
 void init(){width=cfg.I("beam",100);limit=cfg.I("d",7);kbest=cfg.I("nb",1);kmax=cfg.I("kx",8);
  pool=cfg.I("pool",3);merge=cfg.I("merge",8);delta=cfg.F("delta",18);early=cfg.F("early",.15f);}
};
// A small memo of LM transitions, since many expansions within an input
// segment share a word and a language model context.
struct Cache {
 struct Entry {u64 key;LM::Res v;};
 Entry v[32768]={};
 inline float advance(int&s,int x,const LM &model=lm){
  u64 h=ij(s,x);auto&t=v[((s*18181u)^x)*2841631191u>>17];
  if(t.key!=h){t.key=h;t.v=model.next(s,x);}s=t.v.state;return t.v.l;
 }
};
thread_local Cache cache,ccache;
struct Node;
struct Arc {
 const Node *prev;
 const Opt *o;
 int i,j; // previous span
 int lmstate,clstate;
 int pos; // first uncovered source word
 u32 bits; // covered positions, relative to pos
 float score,est;
};
struct Node {
 vector<Arc> in;
 u64 key=0;
 const Arc&best()const{return in[0];}
};
struct Pile {
 vector<Arc> candidates;
 vector<Node> nodes;
 vector<float>best;
 float bound=-1e30f;
 // Tighten a threshold online using a small heap, allowing for recombination.
 void push(const Arc&a,const Params&p){
  if(a.est<bound)return;
  candidates.push_back(a);
  int pool=p.width*p.pool;
  if(best.size()<(size_t)pool){best.push_back(a.est);push_heap(best.begin(),best.end(),greater<float>());}
  else{
   pop_heap(best.begin(),best.end(),greater<float>());best.back()=a.est;
   push_heap(best.begin(),best.end(),greater<float>());bound=best.front();
  }
  bound=max(bound,a.est-p.delta);
 }
 void prune(const Params&p,bool last){
  candidates.erase(remove_if(candidates.begin(),candidates.end(),[&](const Arc&a){return a.est<bound;}),candidates.end());
  sort(candidates.begin(),candidates.end(),[](const Arc&a,const Arc&b){return a.est>b.est;});
  nodes.reserve(p.width);
  Dict<int> ids;ids.alloc(2*p.width);
  for(auto&a:candidates){
   u64 key=last?1:step(ij(a.bits,a.j),a.lmstate+1);
   auto i=ids.get(key);
   if(!i){
    if(nodes.size()>=p.width)continue;
    ids[key]=nodes.size();nodes.push_back({{a},key});
   }else if(p.kbest>1&&(last||nodes[*i].in.size()<p.merge))nodes[*i].in.push_back(a);
   if(p.kbest==1&&(last||nodes.size()>=p.width))break;
  }
  vector<Arc>().swap(candidates);
 }
};
struct Candidate {
 const Opt*o;
 float add;
};
struct Cell {
 vector<Candidate> opts;
 float fut=0;
};
struct Decoder {
 Params params;
 int id;
 const VI &x;
 int n;
 vector<Pile> stacks;
 vector<Cell> cells;
 const Orders::Costs *invs=nullptr;
 Decoder(int id,Params p):params(p),id(id),x(query[id].x),n(x.size()),stacks(n+1),cells((n+1)*(n+1)){if(!Orders::cost.empty())invs=&Orders::cost[id];}
 Cell&cell(int i,int j){return cells[i*(n+1)+j];}
 void prepare(){
  for(int i=n-1;i>=0;--i){
   u64 h=0;
   for(int j=i+1;j<=min(n,i+table.maxx);++j){
    h=step(h,x[j-1]);int t=table.xids.at(h);if(t)for(auto*o:table.tr[t].order){
     float extra=invs&&W[ICross]?W[ICross]*invs->within(i,*o):0;
     if(W[Sel])extra+=W[Sel]*Choice::pred.score(id,i,j,*o);
     cell(i,j).opts.push_back({o,extra});
    }
   }
   for(int j=i+1;j<=n;j++){
    auto&c=cell(i,j);c.fut=-1.e27f;
    for(auto&opt:c.opts)c.fut=max(c.fut,opt.o->est+opt.add);
    for(int k=i+1;k<j&&k<=i+table.maxx;k++)c.fut=max(c.fut,cell(i,k).fut+cell(k,j).fut);
   }
  }
 }
 inline float future(int pos,u32 bits){
  float val=0;
  while(bits){
   int b=countr_zero(bits);val+=cell(pos,pos+b).fut;pos+=b;bits>>=b;
   b=countr_one(bits);pos+=b;bits>>=b;
  }
  return val+cell(pos,n).fut;
 }
 void expand(const Node*node,int covered){
  auto &a=node->best();int left=a.pos,p=a.i,q=a.j,dl=params.limit;
  u32 old=a.bits;
  for(int i=left;i<=min({n-1,left+dl-1,q+dl});i++){
   int d=i-left;
   if((old>>d)&1)continue;
   int maxlen=min({n-i,table.maxx,countr_zero(old>>d)});
   if(d)maxlen=min(maxlen,dl-d);
   for(int len=1;len<=maxlen;len++){
    int j=i+len;auto&opts=cell(i,j).opts;if(opts.empty())continue;
    int t=covered+len;bool end=t==n;auto&pile=stacks[t];
    u32 bits=old|(((1u<<len)-1)<<d);int skip=countr_one(bits);int pos=left+skip;bits>>=skip;
    int orient=q==i?0:(p==j?1:2);
    // Minimum remaining absolute jump distance includes a return to the
    // leftmost untranslated word, and a final jump to the right boundary.
    float f=future(pos,bits)-W[Dist]*(abs(j-pos)+t-pos);
    float base=a.score-W[Dist]*(abs(i-q)+(end?n-j:0));
    if(a.o)base+=W[Of]*a.o->d[orient];
    if(invs&&i>left){auto c=invs->cross(i,j,left,old);base+=W[Cross]*c.x+W[CBias]*c.b;}
    for(auto&opt:opts){
     auto*o=opt.o;
     float score=base+opt.add+o->pre+W[Ob]*o->b[orient];
     if(end)score+=W[Of]*o->d[j==n?0:2];
     float heur=f+(end?0:.75f*W[Of]*o->d[0]);
     if(score+heur+params.early*W[Lm]*o->isolated<pile.bound)continue;
     float l=0;int ls=a.lmstate,cs=a.clstate;
     for(int w:o->y)l+=cache.advance(ls,w);
     if(end)l+=cache.advance(ls,Eos);
     score+=W[Lm]*l;
     if(W[CLm]){
      if(score+heur<pile.bound)continue;
      float lc=0;
      for(int w:o->y)lc+=ccache.advance(cs,ty.c[w],clm);
      if(end)lc+=ccache.advance(cs,Eos,clm);
      score+=W[CLm]*lc;
     }
     float est=score+heur;
     if(est>=pile.bound)pile.push(Arc{node,o,i,j,ls,cs,pos,bits,score,est},params);
    }
   }
  }
 }
 const Node* search(){
  if(!n)return nullptr;
  prepare();
  stacks[0].nodes.push_back({{{nullptr,nullptr,0,0,lm.begin(),ty.k?clm.begin():0,0,0,0,0}}});
  for(int l=0;l<n;l++){
   if(l)stacks[l].prune(params,false);
   for(auto &node:stacks[l].nodes)expand(&node,l);
  }
  stacks[n].prune(params,true);
  return stacks[n].nodes.empty()?nullptr:&stacks[n].nodes[0];
 }
 void extract(Hypo&h,const vector<const Arc*>&path){
  auto&f=h.f;int p=0,q=0,s=lm.begin();const Opt*prev=nullptr;
  for(auto a:path){
   auto o=a->o;int i=a->i,j=a->j;
   int b=h.plan.empty()?0:h.plan.back().end;
   h.plan.push_back({(uint16_t)i,(uint16_t)j,(uint16_t)b,(uint16_t)(b+o->y.size()),o->count});
   for(auto[u,v]:o->a)h.links.push_back({(uint16_t)(i+u),(uint16_t)(b+v)});
   addto(f,o->f);
   if(!Choice::pred.result.empty())f[Sel]+=Choice::pred.score(id,i,j,*o);
   if(invs){auto&prevstep=a->prev->best();auto c=invs->cross(i,j,prevstep.pos,prevstep.bits);
    f[Cross]+=c.x;f[CBias]+=c.b;f[ICross]+=invs->within(i,*o);
   }
   int orient=i==q?0:(j==p?1:2);
   f[Dist]-=abs(i-q);f[Ob]+=o->b[orient];if(prev)f[Of]+=prev->d[orient];
   p=i;q=j;prev=o;
  }
  f[Dist]-=n-q;f[Of]+=prev->d[q==n?0:2];
  for(int w:h.y)f[Lm]+=cache.advance(s,w);
  f[Lm]+=cache.advance(s,Eos);
  if(ty.k){
   int cs=clm.begin();for(int w:h.y)f[CLm]+=ccache.advance(cs,ty.c[w],clm);
   f[CLm]+=ccache.advance(cs,Eos,clm);
  }
 }
 List run(){
  auto finish=search();if(!finish){Hypo h;for(int w:x)h.y.push_back(copy_id[w]);if(!h.y.size())h.y.push_back(WBase);return {h};}
  // Lazily enumerate paths through the recombination DAG by deviations.
  struct Q {const Node*v;int rank,succ;float score;
   bool operator<(const Q&r)const{return score<r.score;}};
  struct Tail {const Arc*a;int succ;};
  int nb=params.kbest;vector<Tail>trail;priority_queue<Q>pq;List out;Dict<char>seen;
  pq.push({finish,0,-1,finish->best().score});
  vector<const Arc*>path;
  int visits=0;
  while(!pq.empty()&&out.size()<nb&&visits++<nb*params.kmax){
   auto [v,rank,succ,sc]=pq.top();pq.pop();
   while(true){
    auto&a=v->in[rank];if(!a.prev)break;
    if(nb>1&&rank+1<v->in.size())pq.push({v,rank+1,succ,sc-a.score+v->in[rank+1].score});
    trail.push_back({&a,succ});succ=trail.size()-1;
    v=a.prev;rank=0;
   }
   path.clear();u64 key=0;
   for(int i=succ;i>=0;i=trail[i].succ){auto a=trail[i].a;path.push_back(a);for(int y:a->o->y)key=step(key,y);}
   if(!key||seen.get(key))continue;
   seen[key]=1;
   Hypo h;h.key=key;
   for(auto a:path)for(int y:a->o->y)h.y.push_back(y);
   extract(h,path);out.push_back(move(h));
  }
  if(out.empty()){Hypo h;for(int i:x)h.y.push_back(copy_id[i]);out.push_back(move(h));}
  return out;
 }
};
}

vector<List> decode(int start,int end,Decode::Params params, bool labels){
 vector<List> r(end-start);long total=0;
 #pragma omp parallel for schedule(dynamic,2) reduction(+:total)
 for(int i=start;i<end;i++){
  auto&p=query[i];Decode::Decoder dec(i,params);
  auto&v=r[i-start];v=dec.run();total+=v.size();
  if(labels){Metric metric(p.y);for(auto&h:v)h.c=metric.score(h.y);}
 }
 fprintf(stderr,"[%.2f] beam %d, %d sentences, mean nbest %.1f\n",now(),params.width,end-start,total/double(end-start));
 return r;
}

Counts assess(const vector<List>&r,const char*label,Fea w=W){
 Counts c;Fea avg={};for(auto&v:r){auto&h=v[winner(v,w)];c.add(h.c);addto(avg,h.f,1.f/r.size());}
 c.show(label);return c;
}
void output(const vector<List>&r){
 ofstream f("/output/predictions.en");
 for(auto&v:r){auto&h=v[winner(v,W)];bool more=false;for(int y:h.y){if(more)f<<' ';f<<tgt.s[y];more=true;}f<<'\n';}
}
