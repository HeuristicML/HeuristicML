#pragma once
#include "phrases.h"
#include "extra.h"
struct Option{
 const Phrase*p;
 int a,b;
 Feats f;
 float stat,prior,future,sortkey;int first,last;
};
struct Cell{
 vector<Option> v;
};
using Row=array<Cell,P>;
struct Node{
 const Option*opt;
 const Node*prev;
 Node*next;
 int st,cl,sb,sc;
 int first; u32 bits;
 float lm,cm,bl,bcl;
 float score,est;
 mutable float mass,prob;
 u64 key()const{
  u64 h=mix(keypair(st,cl));
  return h^mix(keypair(sb,sc)+34985)^mix(keypair(opt->a*65536+opt->b*128+opt->last,bits)); // stack index and bits imply first
 }
};
struct Stack{
 vector<Node> nodes;
 vector<Node*> keep;
 float cutoff=-1e30,best=-1e30;
 static bool better(Node const&a,Node const&b){return a.est>b.est;}
 void reset(){nodes.clear();keep.clear();cutoff=best=-1e30;}
 void push(const Node&x,int cap){
  nodes.push_back(x);best=max(best,x.est);cutoff=max(cutoff,best-23);
  if((int)nodes.size()>=2*cap){
   nth_element(nodes.begin(),nodes.begin()+cap,nodes.end(),better);
   cutoff=max(cutoff,nodes[cap].est);nodes.resize(cap);
  }
 }
 void finish(int beam,bool multi){
  sort(nodes.begin(),nodes.end(),better);
  int M=32;while(M<beam*4)M*=2;
  struct Group{u64 key=0;Node*end=nullptr;int cnt=0;};
  vector<Group> ht(M);
  for(auto&u:nodes){
   if(u.est<cutoff-.001)break;
   u64 k=u.key();int pos=k&(M-1);while(ht[pos].end&&ht[pos].key!=k)pos=(pos+1)&(M-1);
   auto &e=ht[pos];
   if(!e.end){
    if((int)keep.size()>=beam)continue;
    keep.push_back(&u);e={k,&u,1};if(!multi&&(int)keep.size()>=beam)break;
   }else if(multi&&e.cnt<12){e.end->next=&u;e.end=&u;e.cnt++;}
  }
 }
};
struct Path{
 vector<const Node*> steps;
 VI words;Feats f{};float score;
};
struct Config{
 int beam=72,limit=24,dist=8,nbest=1;
 bool debug=false;
 float early=8;
};
struct Decoder{
 const Corpus&z;const PhraseTable &pt;
 LMCache wlm,clm,bilm,bic;
 Config cfg;Feats w;
 int n;
 vector<Row> cells;
 vector<Stack> stacks;
 vector<vector<float>> dp;
 long trials=0,full=0,survive=0;
 Decoder(const Corpus&z,const PhraseTable&p,Config c,const Feats&w):z(z),pt(p),wlm(z.wl),clm(z.cl),bilm(p.aux.bi),bic(p.aux.bic),cfg(c),w(w){}
 const RoScores* ro;
 vector<float> arcf,invf;
 float arc(int i,int j)const{return arcf[(i+1)*(n+1)+j];}
 float inv(int i,int j)const{return invf[(i+1)*(n+1)+j];}
 void addperm(Option&t){
  int l=t.b-t.a;
  if(l==1){t.first=t.last=t.a;return;}
  vector<Span>pos(l);
  for(int j=0;j<l;j++)for(int k=0;k<t.p->len;k++)if(t.p->link[j]&(1<<k))pos[j].add(k);
  VI q=project(pos);for(int&a:q)a+=t.a;
  t.first=q[0];t.last=q.back();
  for(int j=1;j<l;j++){
   ro->addarc(t.f,q[j-1],q[j]);
   for(int k=0;k<j;k++)if(q[k]>q[j])ro->addinv(t.f,q[j],q[k]);
  }
 }
 vector<pair<int,float>> support;
 int tag=0;
 const Presence* presence;
 vector<float> logp;
 void global(const VI&x,const Ctx&ctx,const Phrase&p,int m,Feats&f){
  int mask=0;for(int i=0;i<m;i++)mask|=p.link[i];
  auto&cnt=pt.count;
  for(int i=0;i<p.len;i++){
   int u=p.words[i];auto&val=support[u];
   if(val.first!=tag){
    val.first=tag;
    logp[u]=logf(.005f+probOf(*presence,u,z.esize));
    if(u>=z.esize)val.second=4;
    else{
     float total=2.f*cnt.pairs.get(keypair(0,u))/cnt.cd[0];
     for(int k=0;k<n;k++){
      int dx=x[k];int c=cnt.pairs.get(keypair(dx,u));
      if(c)total+=c*expf(ctx[k](u)*.80f)/cnt.cd[dx];
     }
     val.second=clamp(logf((total+.00001f)*3275730.f/((z.en.cnt[u]+1)*(n+2))),-6.f,9.f);
    }
   }
   if(mask&(1<<i))f[GLOB]+=val.second,f[PRES]+=logp[u]+.75f;
   else f[GINS]+=val.second,f[PNUL]+=logp[u]+1.7f;
  }
 }
 void prepare(const VI&x){
  support.resize(z.en.n());logp.resize(z.en.n());tag++;presence=&glx.at(seqkey(x));
  n=x.size();ro=&rodata.at(seqkey(x));
  const auto&ctx=comp.at(seqkey(x));
  arcf.resize((n+1)*(n+1));invf.resize(arcf.size());
  for(int i=-1;i<n;i++)for(int j=0;j<=n;j++){
   int h=(i+1)*(n+1)+j;
   arcf[h]=i+1==j?0:w[BRK]*ro->arc(i,i+1)+w[JMP]+w[ARC]*(ro->arc(i,j)+1.45f);
   invf[h]=w[ICNT]+w[INV]*ro->inv(i,j);
  }
  n=x.size();if((int)cells.size()<n)cells.resize(n);
  if((int)stacks.size()<=n)stacks.resize(n+1);
  if((int)dp.size()<=n)dp.assign(n+1,vector<float>(n+1));
  for(int i=0;i<=n;i++)stacks[i].reset();
  for(int i=0;i<n;i++){
   u64 h=0;
   for(int j=i;j<min(n,i+P);j++){
    auto&opts=cells[i][j-i].v;opts.clear();
    h=fold(h,x[j]);int id=pt.source.get(h);
    if(!id)continue;
    auto cond=pt.condition(z,id,x,i,j+1);
    for(const Phrase&p:pt.trans[id]){
     Option t{&p,i,j+1,p.f};
     addperm(t);addctx(t.f,i,j+1,p,ctx);pt.boundary(t.f,p,id,cond);global(x,ctx,p,j+1-i,t.f);t.stat=dot(w,t.f);
     float prior=0;int st=0,cl=0,sb=0,sc=0;
     for(int r=0;r<p.len;r++){
      int u=p.words[r];auto a=wlm.get(st,u);auto b=clm.get(cl,z.ec[u]);
      st=a.state;cl=b.state;prior+=a.lm*(w[LMW]-w[BI])+b.lm*(w[LMC]-w[BIC]);
      auto g=bilm.get(sb,p.pairs[r]);auto h=bic.get(sc,p.group[r]);sb=g.state;sc=h.state;prior+=w[BI]*g.lm+w[BIC]*h.lm;
     }
     t.prior=prior;
     t.future=t.stat+prior+w[OR_B]*p.back[0]+w[OR_F]*p.fwd[0];
     t.sortkey=t.future;
     opts.push_back(t);
    }
    if(!opts.empty()){
     auto cmp=[](const Option&a,const Option&b){return a.sortkey>b.sortkey;};
     int num=min(cfg.limit,(int)opts.size());
     partial_sort(opts.begin(),opts.begin()+num,opts.end(),cmp);
     opts.resize(num);
    }
   }
  }
  for(int i=n-1;i>=0;i--)for(int j=i+1;j<=n;j++){
   float val=-1e30;
   for(int k=0;k<min(P,j-i);k++){
    auto&opts=cells[i][k].v;
    if(!opts.empty())val=max(val,opts[0].future+dp[i+k+1][j]);
   }
   dp[i][j]=val;
  }
 }
 float future(int left,u32 mask,int end){
  int d=abs(left-end)+__builtin_popcount(mask);
  float s=-.92f*w[DIST]*d;
  while(mask){
   int l=__builtin_ctz(mask);s+=dp[left][left+l];left+=l;mask>>=l;
   int r=__builtin_ctz(~mask);left+=r;mask>>=r;
  }
  return s+dp[left][n];
 }
 static int orient(const Node&h,int a,int b){
  if(!h.opt)return a==0?0:2;
  return h.opt->b==a?0:(h.opt->a==b?1:h.opt->b<a?2:3);
 }
 void expand(int size,const Node&h){
  int e=h.opt?h.opt->b:0,lastword=h.opt?h.opt->last:-1;
  int cap=cfg.beam*(cfg.nbest>1?5:3);
  for(int a=h.first;a<=min(n-1,h.first+cfg.dist);a++){
   int jump=a-h.first;
   if(h.bits&(1u<<jump))continue;
   float base=h.score-w[DIST]*abs(a-e);u32 mask=h.bits;
   for(int b=a+1;b<=min(n,a+P);b++){
    u32 bit=1u<<(b-1-h.first);if(mask&bit)break;mask|=bit;
    u32 skipped=(~h.bits)&((1u<<jump)-1);
    while(skipped){int k=__builtin_ctz(skipped);base+=inv(h.first+k,b-1);skipped&=skipped-1;}
    auto&opts=cells[a][b-a-1].v;if(opts.empty())continue;
    int t=__builtin_ctz(~mask),left=h.first+t;
    u32 bits=mask>>t;
    Stack&dst=stacks[size+b-a];
    int o=orient(h,a,b);
    float cut=dst.cutoff;
    float cost=base+(h.opt?w[OR_F]*h.opt->p->fwd[o]:0);
    bool last=left==n;
    float fut=future(left,bits,b);
    trials+=opts.size();
    if(cost+opts[0].future+fut<cut-cfg.early*1.5f)continue;
    for(auto&op:opts){
     const Phrase&p=*op.p;
     float val=cost+op.stat+w[OR_B]*p.back[o]+arc(lastword,op.first);
     float rem=fut+w[OR_F]*p.fwd[0];
     if(val+rem+op.prior<cut-cfg.early)continue;
     full++;
     int st=h.st,cl=h.cl,sb=h.sb,sc=h.sc;float lm=0,cm=0,bl=0,bcl=0;
     for(int r=0;r<p.len;r++){
      int u=p.words[r];auto i=wlm.get(st,u);auto j=clm.get(cl,z.ec[u]);
      st=i.state;cl=j.state;lm+=i.lm;cm+=j.lm;
      auto g=bilm.get(sb,p.pairs[r]);auto k=bic.get(sc,p.group[r]);sb=g.state;sc=k.state;bl+=g.lm;bcl+=k.lm;
     }
     if(last){
      lm+=wlm.get(st,2).lm;cm+=clm.get(cl,2).lm;bl+=bilm.get(sb,2).lm;bcl+=bic.get(sc,2).lm;
      val+=w[OR_F]*p.fwd[b==n?0:2]-w[DIST]*(n-b)+arc(op.last,n);rem=0;
     }
     val+=lm*w[LMW]+cm*w[LMC]+(bl-lm)*w[BI]+(bcl-cm)*w[BIC];
     if(val+rem>cut){
      dst.push({&op,&h,nullptr,st,cl,sb,sc,left,bits,lm,cm,bl,bcl,val,val+rem},cap);
      cut=dst.cutoff;survive++;
     }
    }
   }
  }
 }
 void search(const VI&x){
  prepare(x);
  Node zero{};zero.st=zero.cl=zero.sb=zero.sc=LM::begin;
  stacks[0].nodes.push_back(zero);stacks[0].keep.push_back(stacks[0].nodes.data());
  for(int sz=0;sz<n;sz++){
   if(sz)stacks[sz].finish(cfg.beam,cfg.nbest>1);
   for(auto*p:stacks[sz].keep)expand(sz,*p);
  }
  stacks[n].finish(cfg.beam,cfg.nbest>1);
  if(stacks[n].keep.empty())throw runtime_error("No valid path");
 }
 void score(Path&v){
  v.f={};v.words.clear();
  for(const Node*p:v.steps){
   const Option&t=*p->opt;const Option*prev=p->prev->opt;
   ro->addarc(v.f,prev?prev->last:-1,t.first);
   for(int i=p->prev->first;i<t.a;i++)if(!(p->prev->bits&(1u<<(i-p->prev->first))))for(int j=t.a;j<t.b;j++)ro->addinv(v.f,i,j);
   addf(v.f,t.f);v.f[LMW]+=p->lm;v.f[LMC]+=p->cm;v.f[BI]+=p->bl-p->lm;v.f[BIC]+=p->bcl-p->cm;
   v.f[DIST]-=abs(t.a-(prev?prev->b:0));
   int o=orient(*p->prev,t.a,t.b);
   v.f[OR_B]+=t.p->back[o];if(prev)v.f[OR_F]+=prev->p->fwd[o];
   for(int r=0;r<t.p->len;r++)v.words.push_back(t.p->words[r]);
  }
  if(!v.steps.empty()){
   auto&last=*v.steps.back()->opt;ro->addarc(v.f,last.last,n);v.f[DIST]-=n-last.b;v.f[OR_F]+=last.p->fwd[last.b==n?0:2];
  }
  v.score=dot(v.f,w);
 }
 void trace(const VI&x,Path&v){
  for(int a:x)cerr<<z.de.word[a]<<' ';cerr<<"\n";
  for(auto*p:v.steps){
   auto&t=*p->opt;
   for(int i=t.a;i<t.b;i++)cerr<<z.de.word[x[i]]<<' ';
   cerr<<"|";for(int j=0;j<t.p->len;j++)cerr<<' '<<z.en.word[t.p->words[j]];
   cerr<<" ("<<t.p->count<<")  ";
  }
  cerr<<"\n"<<v.score<<" features:";for(float f:v.f)cerr<<' '<<f;cerr<<endl;
 }
 // Traverse the packed decoding graph in descending score (sidetracks).
 void kbest(vector<Path>&out){
  out.clear();
  struct Part{
   const Node*p;float score;int suffix;
   bool operator<(const Part&x)const{return score<x.score;}
  };
  priority_queue<Part> heap;
  vector<Part> parts;
  unordered_set<u64> seen;
  for(auto*u:stacks[n].keep)for(auto*v=u;v;v=v->next)heap.push({v,v->score,-1});
  Path v;
  int count=0;
  while(!heap.empty()&&count++<cfg.nbest*12){
   Part t=heap.top();heap.pop();
   while(t.p->opt){
    const Node*p=t.p->prev;
    int at=parts.size();parts.push_back(t);
    for(const Node*u=p->next;u;u=u->next)heap.push({u,t.score+(u->score-p->score),at});
    t={p,t.score,at};
   }
   v.steps.clear();u64 h=0;
   for(int i=t.suffix;i>=0;i=parts[i].suffix){
    auto*p=parts[i].p;v.steps.push_back(p);auto&opt=*p->opt->p;
    for(int j=0;j<opt.len;j++)h=fold(h,opt.words[j]);
   }
   if(!seen.insert(h).second)continue;
   score(v);out.push_back(v);
   if((int)out.size()>=cfg.nbest)break;
  }
  sort(out.begin(),out.end(),[](auto&a,auto&b){return a.score>b.score;});
 }
 VI best(const VI&x,bool verbose=false){
  search(x);
  auto p=stacks[n].keep.front();Path v;
  while(p->opt){v.steps.push_back(p);p=const_cast<Node*>(p->prev);}
  reverse(v.steps.begin(),v.steps.end());score(v);if(verbose)trace(x,v);
  return v.words;
 }
};
