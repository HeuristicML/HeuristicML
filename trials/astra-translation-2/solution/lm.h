#pragma once
#include "common.h"
// Modified interpolated Kneser-Ney LM. The history state is a suffix node;
// a successful edge lookup supplies the new state as well as ln probability.
struct LM {
 struct Res {int state=0;float l=0;};
 struct State {int back=0;float bow=0;};
 vector<Res> first;
 vector<State> states;
 Dict<Res> edges;
 int order;
 int begin()const{return first[Bos].state;}
 inline Res next(int s,int x)const{
  float bow=0;
  while(s){
   auto r=edges.get(ij(s,x));if(r)return {r->state,r->l+bow};
   auto q=states[s];s=q.back;bow+=q.bow;
  }
  Res q=first[x];q.l+=bow;return q;
 }
 float advance(int &s,int x)const{Res r=next(s,x);s=r.state;return r.l;}
 void build(int o,const vector<int>*cl=nullptr,const vector<VI>*seqs=nullptr,int vocab=0){
  order=o;int nv=vocab?vocab:tgt.size();if(cl)nv=*max_element(cl->begin(),cl->end())+1;
  // allocate a lower-order context state for every observed proper history
  struct Node {int parent=0,suf=0,raw=0,left=0;bool start=false;float p=0;};
  vector<Node>nodes(1);vector<VI>levels(o+1);VI one(nv);
  size_t guess=(size_t)(cl?.7e6:2.25e6)*max(o-1,1);nodes.reserve(guess);edges.alloc(guess);
  VI prev(o+1),cur(o+1);
  for(int h=0;h<(int)train.size();h++){
   const VI&seq=seqs?(*seqs)[h]:train[h].y;
   int n=seq.size();
   for(int k=-1;k<=n;k++){
    int x=k<0?Bos:(k<n?(cl?(*cl)[seq[k]]:seq[k]):Eos);
    for(int l=1;l<=min(o,k+2);l++){
     int pa=prev[l-1];int &ix=pa?edges[ij(pa,x)].state:one[x];
     if(!ix){ix=nodes.size();int su=cur[l-1];nodes.push_back({pa,su,0,0,x==Bos||nodes[pa].start});
      ++nodes[su].left;levels[l].push_back(ix);
     }
     ++nodes[ix].raw;cur[l]=ix;
    }
    cur.swap(prev);
   }
  }
  vector<float>cnt(nodes.size()),child(nodes.size()),miss(nodes.size());
  states.resize(nodes.size());
  nodes[0].p=0;float unk=1;
  for(int l=1;l<=o;l++){
   double n[5]={};
   for(int id:levels[l]){
    Node&a=nodes[id];int c=id==one[Bos]?1:(l==o||a.start?a.raw:a.left);
    cnt[id]=c;child[a.parent]+=c;
    if(c<5)n[c]++;
   }
   float D[4]={};double y=n[1]/max(1.,n[1]+2*n[2]);
   for(int j=1;j<=3;j++)D[j]=l==1?0:clamp(j-(j+1)*y*n[j+1]/max(n[j],1.),0.1,j-.05);
   if(cfg.I("verbose")&&l>1)fprintf(stderr,"LM %d items %zu, disc %.2f %.2f %.2f\n",l,levels[l].size(),D[1],D[2],D[3]);
   if(l==1){child[0]+=1;unk=1/child[0];}
   for(int id:levels[l])miss[nodes[id].parent]+=D[min(3,(int)cnt[id])];
   for(int id:levels[l]){
    auto&a=nodes[id];int c=cnt[id];
    a.p=(c-D[min(3,c)]+miss[a.parent]*nodes[a.suf].p)/child[a.parent];
    states[id].back=a.suf;
   }
  }
  for(int i=1;i<(int)nodes.size();i++)if(child[i])states[i].bow=logf(miss[i]/child[i]);
  first.resize(nv);
  for(int i=0;i<nv;i++){int t=one[i];first[i]={t,logf(t?nodes[t].p:unk)};}
  for(auto&it:edges.tab)if(it.k){int i=it.v.state;it.v={child[i]?i:nodes[i].suf,logf(nodes[i].p)};}
  fprintf(stderr,"[%.2f] LM order %d nodes %zu (edges %lu)\n",now(),order,nodes.size(),edges.n);
 }
};
LM lm;
#include "classes.h"
LM clm;
float class_mix;
VF loguni;
void make_lms(){
 lm.build(cfg.I("lmorder",5));
 class_mix=cfg.F("classmix",1);
 if(ty.k)clm.build(cfg.I("clorder",5),&ty.c);
 loguni.resize(tgt.size());float u=logf(accumulate(tgt.f.begin(),tgt.f.end(),0.f));
 for(int i=0;i<tgt.size();i++)loguni[i]=logf(max(1,tgt.f[i]))-u;
}
