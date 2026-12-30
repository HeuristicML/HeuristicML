#pragma once
#include "lm.h"
// Generalized backoff n-gram estimates. Each level refines the previous
// conditioning information with a word id or a class id at some distance.
namespace Factor {
constexpr int H=4;
struct Event { int y;array<int,H> prev; };
inline Event make(const VI&v,int j){
 Event e;e.y=(j<v.size()?v[j]:Eos);
 for(int k=0;k<H;k++)e.prev[k]=k<j?v[j-1-k]:k==j?Bos:0;
 return e;
}
struct Spec {
 // Negative numbers represent class contexts. Positive are lexical.
 VI order; bool isclass;
};
struct Model {
 struct Edge {int raw=0,cont=0;u32 parent=0;float p=0;};
 struct State {float total=0,back=0;};
 const Classes&c;Spec type;
 vector<State>state;
 vector<Edge>e;
 // Maps (parent,conditioning value) to a context id. Code symbols used
 // at each level are fixed throughout this model.
 Dict<int>ctx;
 Dict<int>edge;
 VI one;
 Model(const Classes&c,Spec spec):c(c),type(spec){}
 inline int code(const Event&a,int i)const{
  int v=type.order[i];int w=a.prev[abs(v)-1];return v<0?c.c[w]:w;
 }
 void fit(){
  int k=type.order.size();int nl=type.isclass?c.k:tgt.size();
  one.resize(nl);state.reserve(4000000);state.resize(2);e.reserve(9500000);e.emplace_back();
  ctx.alloc(3000000);edge.alloc(7800000);
  vector<VI>levels(k+1);
  for(auto&p:train){
   int n=p.y.size();
   for(int j=0;j<=n;j++){
    auto a=make(p.y,j);int y=type.isclass?c.c[a.y]:a.y;
    int prev=0,t=1;
    for(int l=0;l<=k;l++){
     if(l){int z=code(a,l-1);if(!z)break;
      int&u=ctx[ij(t,z)];if(!u){u=state.size();state.emplace_back();}t=u;
     }
     int&b=l?edge[ij(t,y)]:one[y];
     if(!b){b=e.size();e.push_back({0,0,(u32)t,0});e[prev].cont++;levels[l].push_back(b);}
     e[b].raw++;prev=b;
    }
   }
  }
  for(int l=0;l<=k;l++){
   double n[5]={};
   for(int b:levels[l]){
    auto&v=e[b];int a=l<k&&v.cont?v.cont:v.raw;v.p=a;state[v.parent].total+=a;
    if(a<5)n[a]++;
   }
   float d[4]={};double y=n[1]/max(1.,n[1]+2*n[2]);
   if(l)for(int j=1;j<=3;j++)d[j]=clamp(j-(j+1)*y*n[j+1]/max(n[j],1.),0.1,j-.05);
   for(int b:levels[l]){
    auto&v=e[b];float t=d[min(3,int(v.p))];auto&r=state[v.parent];r.back+=t;v.p=(v.p-t)/r.total;
   }
  }
  for(auto&s:state)if(s.total)s.back/=s.total;
  e[0].p=0;
  fprintf(stderr,"[%.2f] contexts %zu transitions %zu\n",now(),ctx.n,edge.n);
 }
 float prob(const Event&a)const{
  int y=type.isclass?c.c[a.y]:a.y,u=one[y];
  if(!u)return 1e-8f;
  float p=e[u].p;int s=1;
  for(int l=0;l<type.order.size();l++){
   int z=code(a,l);if(!z)break;
   s=ctx.at(ij(s,z));if(!s)break;
   p=state[s].back*p+e[edge.at(ij(s,y))].p;
  }
  if(type.isclass)p*=expf(c.word[a.y]);
  return p;
 }
};
const vector<Spec> specs={
 {{1,2,3,4},false},{{-1,-2,-3,-4},true},
 {{-1,1,-2,2,-3,3,4},false},{{-1,1,-2,-3,-4},false},
 {{-1,-2,-3,-4},false},{{-1,-2,1,-3},false},
 {{1,-2,-3,-4},false},{{-1,2,1,-3},false},
 {{-1,1,-2,-3,-4},true},{{-1,-2,1,-3},true},
 {{2,1,-3,3},false},{{-1,-2,-3,1},true}
};
}
#include "decoder.h"
namespace Factor {
struct Test {
 vector<Event>evt;
 VF p,q,s,t,r;
 vector<vector<VI>>idx;
 void build(const vector<List>&v){
  idx.resize(v.size());
  for(int i=0;i<v.size();i++){
   Dict<int>mp;idx[i].resize(v[i].size());
   for(int j=0;j<v[i].size();j++){
    auto&y=v[i][j].y;auto&u=idx[i][j];u.reserve(y.size()+1);
    for(int z=0;z<=y.size();z++){
     Event e=make(y,z);u64 g=e.y;for(int h:e.prev)g=step(g,h);int&id=mp[g];
     if(!id){evt.push_back(e);id=evt.size();}u.push_back(id-1);
    }
   }
  }
 }
 void lmread(VF&out,const LM&model,const Classes*cl){
  out.resize(evt.size());
  #pragma omp parallel for
  for(int i=0;i<evt.size();i++){
   auto&a=evt[i];int state=0;
   for(int j=H-1;j>=0;j--)if(a.prev[j])model.advance(state,cl?cl->c[a.prev[j]]:a.prev[j]);
   out[i]=expf(model.advance(state,cl?cl->c[a.y]:a.y)+(cl?cl->word[a.y]:0.f));
  }
 }
 void add(VF&v,float frac,int mode,const Classes&c){
  Model mod(c,specs[mode]);mod.fit();
  #pragma omp parallel for
  for(int i=0;i<evt.size();i++)v[i]+=frac*(mod.prob(evt[i])+1.e-11f);
 }
 void run(vector<List>&v){
  if(lm.states.empty())make_lms();
  build(v);
  lmread(p,lm,nullptr);lmread(q,clm,&ty);
  fprintf(stderr,"[%.2f] %zu unique lm queries\n",now(),p.size());
  s.assign(p.size(),0);t.assign(p.size(),0);r.assign(p.size(),0);
  int bits=cfg.I("adv");
  if(bits&1){add(s,.68,2,ty);add(s,.24,7,ty);add(s,.08,4,ty);}
  if(bits&2){add(t,.50,9,ty);add(t,.50,11,ty);}
  if(bits&4){
   for(int k:{56,214,310}){
    Classes alt;alt.fit(false,k);LM c;c.build(5,&alt.c);VF palt;lmread(palt,c,&alt);
    for(int i=0;i<p.size();i++)r[i]+=palt[i]/3;
   }
  }
  for(int i=0;i<v.size();i++)for(int j=0;j<v[i].size();j++){
   auto&h=v[i][j];float mix=0,a=0,b=0,c=0;
   for(int z:idx[i][j]){
    float pw=p[z],pc=q[z];mix+=logf(.68f*pw+.32f*pc);
    if(bits&1)a+=logf(.8f*s[z]+.2f*pw);
    if(bits&2)b+=logf(.8f*t[z]+.2f*pc);
    if(bits&4)c+=logf(.8f*r[z]+.2f*pc);
   }
   h.f[LinMix]=mix-.68f*h.f[Lm]-.32f*h.f[CLm];
   if(bits&1)h.f[Fact]=a-h.f[Lm];
   if(bits&2)h.f[CNext]=b-h.f[CLm];
   if(bits&4)h.f[EnCl]=c-h.f[CLm];
  }
  tick("factored lm");
 }
};
}
