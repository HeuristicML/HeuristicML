#pragma once
#include "base.h"
// Interpolated modified Kneser-Ney. A history state has backoff and
// outgoing arcs. Matching a word yields log score and new history state.
struct Result{float lm;int state;};
struct LM{
 struct State{int b,e,back;float bo;};
 struct Arc{int w,next;float score;};
 vector<State> states;
 vector<Arc> edges;
 int vocab;
 static constexpr int begin=2;
 inline Result step(int s,int w)const{
  float v=0;
  while(s){
   const State&u=states[s];int l=u.b,r=u.e;
   while(r-l>9){int m=(l+r)/2;if(edges[m].w<w)l=m+1;else r=m+1;}
   for(;l<r;l++)if(edges[l].w==w){const Arc&a=edges[l];return {v+a.score,a.next};}
   v+=u.bo;s=u.back;
  }
  if(w>=vocab)w=0;
  return {v+edges[w+1].score,w+1};
 }
 void train(const VV&texts,int W,int K,bool verbose=false){
  vocab=W;
  struct Node{int par,w,suf,raw,cont;};
  struct Link{int par,w,suf,pos;bool operator<(const Link&o)const{return par==o.par?w<o.w:par<o.par;}};
  vector<Node>a(W+1); VI tok,h;int total=0;
  for(auto&s:texts)total+=2+s.size();
  a.reserve(total*(K-1));tok.reserve(total+K); h.reserve(total+K);
  for(int j=0;j<W;j++)a[j+1].w=j;
  auto add=[&](int w){tok.push_back(w);h.push_back(w+1);a[w+1].raw++;};
  for(auto&s:texts){add(1);for(int w:s)add(w);add(2);}
  VI start={0,1,W+1};vector<Link>ls;ls.reserve(total);
  for(int k=2;k<=K;k++){
   ls.clear();
   for(int i=0;i<=total-k;i++)if(h[i] && tok[i+k-1]!=1 && h[i+1])ls.push_back({h[i],tok[i+k-1],h[i+1],i});
   sort(ls.begin(),ls.end());
   int last=-1,word=-1;fill(h.begin(),h.end(),0);
   for(auto &x:ls){
    if(x.par!=last||x.w!=word){last=x.par;word=x.w;a.push_back({last,word,x.suf,0,0});a[x.suf].cont++;}
    a.back().raw++;h[x.pos]=a.size()-1;
   }
   start.push_back(a.size());
  }
  vector<Link>().swap(ls);
  states.resize(start[K]);edges.resize(a.size());
  for(int i=1;i<start[K];i++)states[i].back=a[i].suf;
  int sum=1;for(int j=1;j<=W;j++)sum+=a[j].cont;
  for(int j=1;j<=W;j++)edges[j]={j-1,j,logf((a[j].cont+(j==1?1.f:.0001f))/sum)};
  for(int k=2;k<=K;k++){
   int c[5]{};
   for(int i=start[k];i<start[k+1];i++){
    if(!a[i].cont)a[i].cont=a[i].raw;
    if(a[i].cont<=4)c[a[i].cont]++;
   }
   float D[4]{};float y=c[1]*1.f/(c[1]+2*c[2]);
   for(int i=1;i<=3;i++)D[i]=min(i*.99f,max(.05f,i-(i+1)*y*c[i+1]/max(1,c[i])));
   if(verbose)msg("lm",k,start[k+1]-start[k],D[1],D[2],D[3]);
   for(int l=start[k],r;l<start[k+1];l=r){
    int p=a[l].par,n=0;double bo=0;r=l;
    while(r<start[k+1]&&a[r].par==p){int t=a[r].cont;n+=t;bo+=D[min(3,t)];r++;}
    float lambda=bo/n;
    states[p]={l,r,a[p].suf,logf(lambda)};
    for(int i=l;i<r;i++){
     auto&x=a[i];float prob=(x.cont-D[min(3,x.cont)])/n+lambda*expf(edges[x.suf].score);
     edges[i]={x.w,k==K?x.suf:i,logf(prob)};
    }
   }
  }
  // Histories that are not prefixes need no state of their own
  for(int i=1;i<(int)edges.size();i++){
   int&nx=edges[i].next;if(nx&&(states[nx].b==states[nx].e))nx=states[nx].back;
  }
 }
 void eval(VV const&z){
  double p=0;int n=0,oov=0;
  for(auto &s:z){int h=begin;
   for(int w:s){auto r=step(h,w);h=r.state;p+=r.lm;n++;oov+=w>=vocab;}
   p+=step(h,2).lm;n++;
  }
  msg("LM ppl",exp(-p/n),n,oov);
 }
};
struct LMCache{
 struct Entry{uint64_t key=0;Result val;};
 vector<Entry> arr;
 int mask;
 const LM *model;
 LMCache(const LM&lm,int order=16):arr(1<<order),mask(arr.size()-1),model(&lm){}
 inline Result get(int st,int w){
  u64 k=(u64(st)<<32)+w+1;
  Entry &e=arr[(st*0x9e3779b9U+w*0xaaf83e63U)&mask];
  if(e.key!=k){e.key=k;e.val=model->step(st,w);}
  return e.val;
 }
};
