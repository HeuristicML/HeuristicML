#include "joint.h"
namespace {
// left is the leftmost as-yet untranslated word. Bits to the right
// indicate words that were covered out of order.
struct Cover {
 L mask;
 int left;
 Cover add(int i,int k)const{
  L x=mask|(((1ULL<<(k-i))-1)<<(i-left));
  int d=__builtin_ctzll(~x);
  return {x>>d,left+d};
 }
};
// Extra, delayed models. The first-stage costs contain context-free
// estimates on the last phrase, corrected before each stack is pruned.
struct Operation { U w,c; int i;float bias; };
struct Rich {
 vector<Operation> seq;
 float est=0;
};
struct History {U a=0,b=0,cl=0;int cursor=0;};
thread_local LMCache jointword,jointclass,auxlm;
struct Cell;
struct Edge {
 Cell *prev;
 const Option *opt;
 float score,lm;
};
struct Cand {
 Edge edge;
 Cover cover;
 int i,k;
 U state,cs;
 float total;
 const Rich* r=nullptr;History hist={};
 bool operator<(const Cand& x)const{return total>x.total;}
 // Recombination is approximate: e.g., ignore the auxiliary class state.
 L key()const{
  L h=extend(extend(extend(cover.mask,i),k),state);
  return extend(extend(extend(extend(h,cover.left),cs),hist.a),hist.b);
 }
};
struct Cell {
 Cand best={};
 vector<Edge> alt;
 int cache=-1;
};
// Lazy list of k-best distinct prefixes at each state in the beam lattice.
struct Path {
 float score;
 const Edge *edge;
 int index;
 L hash;
 bool operator<(const Path& y)const{return score<y.score;}
};
struct Paths {
 priority_queue<Path> todo;
 vector<Path> done;
 unordered_set<L,Hash> seen;
};
struct KBest {
 deque<Paths> data;
 const Path* kth(Cell* q,int k){
  if(q->cache<0){
   q->cache=data.size();data.emplace_back();
   Paths& p=data.back();
   if(q->best.edge.prev){
    p.todo.push({q->best.edge.score,&q->best.edge,0,0});
    for(auto& a:q->alt)p.todo.push({a.score,&a,0,0});
   }else p.done.push_back({0,nullptr,0,0});
  }
  Paths& p=data[q->cache];
  while((int)p.done.size()<=k){
   if(p.todo.empty())return nullptr;
   auto h=p.todo.top();auto e=h.edge;
   // defer neighbor generation until another path is requested
   if(h.hash){
    p.todo.pop();
    if(auto next=kth(e->prev,h.index+1))p.todo.push({next->score+e->score-e->prev->best.edge.score,e,h.index+1,0});
    continue;
   }
   auto back=kth(e->prev,h.index);
   L code=back->hash;
   if(auto o=e->opt)for(U i=0;i<o->len;i++)code=extend(code,o->t[i]);
   p.todo.pop();h.hash=code?code:1;
   p.todo.push(h);
   if(p.seen.insert(h.hash).second)p.done.push_back(h);
  }
  return &p.done[k];
 }
};
struct Scored {
 const Option* p;
 float base,b[3],f[3];
 float heur;Rich r;
 bool operator<(const Scored& x)const{return heur>x.heur;}
};
struct Span {
 vector<Scored> items;
 float best()const{return items.empty()?BAD:items.front().heur;}
};
struct Stack {
 vector<Cand> pending;
 vector<Cell> beam;
 float cut=BAD;
 int next=0;
 void trim(int width){
  // provisional pruning during hypothesis generation
  int target=width*8;
  if((int)pending.size()>=next){
   if((int)pending.size()>target*2){
    nth_element(pending.begin(),pending.begin()+target,pending.end());
    cut=max(cut,pending[target].total);
    pending.resize(target);
   }
   next=target*2;
  }
 }
 void prune(const Settings& set,bool final){
  auto& a=pending;
  if(a.empty())return;
  int B=set.beam;
  Flat<U> map(B);
  beam.reserve(B);
  int n=min<int>(a.size(),set.k>1?6*B:3*B);
  if(n<(int)a.size())nth_element(a.begin(),a.begin()+n,a.end());
  sort(a.begin(),a.begin()+n);
  float threshold=a[0].total-set.band;
  for(int j=0;j<n&&a[j].total>=threshold;j++){
   auto& x=a[j];
   L h=x.key();
   auto p=map.find(h);
   if(!p){
    if((int)beam.size()>=B)continue;
    map[h]=beam.size();beam.push_back({x,{}});
    if(set.k==1&&(final||(int)beam.size()>=B))break;
   }else if(set.k>1){
    auto& dest=beam[*p].alt;
    if((int)dest.size()<set.arcs)dest.push_back(x.edge);
   }
  }
  a.clear();
 }
};
inline int orient(int i,int k,int l,int r){return k==l?0:i==r?1:2;}
thread_local LMCache lcache,ccache;
struct Search {
 const Decoder& model;
 const Str& src;
 const Scores& w;
 const Settings& set;
 int n,id;
 vector<Span> spans;
 vector<float> fut;
 struct Cross {float z,b,score;};
 vector<Cross> pinv;
 float ctx(int i,int k,const Option& p)const{
  const auto& c=model.t.ctx;
  if(c.empty())return 0;
  float z=0;
  for(int u=i;u<k;u++){
   U mask=(p.ali>>(8*(u-i)))&255;
   if(!mask)z+=c.get(id,u,src[u],0);
   else{
    float a=0;int m=__builtin_popcount(mask);
    while(mask){a+=c.get(id,u,src[u],p.t[__builtin_ctz(mask)]);mask&=mask-1;}
    z+=a/m;
   }
  }
  return z;
 }
 void order(int id){
  this->id=id;
  if(model.t.ord.empty())return;
  auto& p=model.t.ord[id];pinv.resize(n*n);
  float expnt=.64f;
  for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   float v=clamp(p[n*i+j],.01f,.99f);
   float b=powf(float(j-i),-expnt), z=log(v/(1-v))*b;
   pinv[n*i+j]={z,b,z*w[INV]+b*w[BIAS]};
  }
 }
 // Charge an inversion when jumping over an as-yet-uncovered source
 // position, using distance-tempered log odds from the order forest.
 float crosses(Cover c,int i,int k,Scores* feat=nullptr)const{
  float z=0;
  if(!pinv.empty())for(int j=c.left;j<i;j++)if(!((c.mask>>(j-c.left))&1)){
   for(int q=i;q<k;q++){
    auto& a=pinv[j*n+q];z+=a.score;
    if(feat){(*feat)[INV]+=a.z;(*feat)[BIAS]+=a.b;}
   }
  }
  return z;
 }
 Span& span(int i,int k){return spans[i*MAXPH+(k-i-1)];}
 float& at(int i,int k){return fut[i*(n+1)+k];}
 Search(const Decoder& m,const Str& s,const Scores& w,const Settings& set):model(m),src(s),w(w),set(set),n(s.size()),spans(n*MAXPH),fut((n+1)*(n+1)){}
 Operation codes[4];
 Operation code(U x,U y,int i)const{
  auto& a=model.joint[0];auto& b=model.joint[1];
  U j=a.id.get(a.key(x,y),UNK),k=b.id.get(b.key(x,y),UNK);
  float s=(w[JWU]-w[JWT])*a.lm.uni[j].score+(w[JCU]-w[JCL])*b.lm.uni[k].score;
  s+=(x==1?3.f:7.5f)*(w[JWU]+w[JCU])+(x==1?-w[MOVE]:w[EVT]);
  return {j,k,i,s};
 }
 // Fast incremental approximation to the full operation sequence (the
 // order of deletions is only resolved within the phrase here).
 void opseq(Rich& r,int i,int k,const Option& p){
  bool used[MAXPH]={};
  auto add=[&](int x,U y){
   r.seq.push_back(code(src[x],y,used[x-i]?-1:x));used[x-i]=true;
  };
  for(U j=0;j<p.len;j++){
   bool emitted=false;
   for(int u=i;u<k;u++)if((p.ali>>((u-i)*8+j))&1){
    emitted=true;
    int q=u;
    while(q>i&&!used[q-1-i]&&!((p.ali>>((q-i-1)*8))&255))--q;
    while(q<u)add(q++,0);
    add(u,p.t[j]);
   }
   if(!emitted)r.seq.push_back(code(0,p.t[j],-1));
  }
  for(int q=i;q<k;q++)if(!used[q-i])add(q,0);
 }
 float adjust(History& hs,int last,const Rich& r,const Option& p,bool done)const{
  float extra=0;
  if(model.aux){
   auto& aux=*model.aux;float z=0;
   for(U j=0;j<p.len;j++){
    U a=p.t[j];z+=auxlm.step(aux.lm,hs.cl,aux.id[a])+aux.emit[a];
   }
   if(done)z+=auxlm.step(aux.lm,hs.cl,EOS);
   extra+=z*w[CL3];
  }
  if(model.joint){
   auto eval=[&](const Operation& e){
    extra+=e.bias+w[JWT]*jointword.step(model.joint[0].lm,hs.a,e.w)+w[JCL]*jointclass.step(model.joint[1].lm,hs.b,e.c);
   };
   for(auto& x:r.seq){
    if(x.i>=0&&model.joint[0].ops){
     if(x.i>hs.cursor){
      if(hs.cursor<last){eval(codes[1]);hs.cursor=last;}
      if(x.i>hs.cursor)eval(codes[2]);
     }
     if(x.i<hs.cursor)eval(codes[3]);
     hs.cursor=x.i+1;last=max(last,hs.cursor);
    }
    eval(x);
   }
   if(done){
    extra+=w[JWT]*jointword.step(model.joint[0].lm,hs.a,EOS)+w[JCL]*jointclass.step(model.joint[1].lm,hs.b,EOS);
   }
  }
  return extra;
 }
 void late(Stack& stack,bool final){
  auto& v=stack.pending;
  int k=set.beam*7;
  if(int(v.size())>k){nth_element(v.begin(),v.begin()+k,v.end());v.resize(k);}
  for(auto& x:v){
   auto& h=x.edge.prev->best;
   auto& c=h.cover;
   x.hist=h.hist;
   int last=c.left+(c.mask?64-__builtin_clzll(c.mask):0);
   float diff=adjust(x.hist,last,*x.r,*x.edge.opt,final)-x.r->est;
   x.total+=diff;x.edge.score+=diff;
  }
 }
 void prepare(){
  if(model.joint)for(U u=1;u<=3;u++)codes[u]=code(1,u,-1);
  for(int i=n-1;i>=0;i--){
   L h=0;
   for(int k=i+1;k<=min(i+MAXPH,n);k++){
    h=extend(h,src[k-1]);U a=model.t.idx.get(h);auto& opts=model.t.dict[a];
    auto& v=span(i,k).items;
    if(opts.empty())continue;
    auto& ranks=model.ranked[a];v.reserve(ranks.size());
    for(auto [h,z]:ranks){
     auto& p=opts[z];
     Scored o; o.p=&p;float add=w[CTX]*ctx(i,k,p);o.base=w.dot(p.base)+add;
     for(int z=0;z<3;z++){o.b[z]=w[BM+z]*p.b[z];o.f[z]=w[FM+z]*p.f[z];}
     o.heur=add-h;
     if(w[UNI]){
      float d=0;for(U u=0;u<p.len;u++)d+=model.lm.uni[p.t[u]].score;
      o.heur+=d*w[UNI];o.base+=d*w[UNI];
     }
     if(model.aux||model.joint){
      if(model.joint)opseq(o.r,i,k,p);
      History hs;hs.cursor=i;
      o.r.est=adjust(hs,i,o.r,p,false);
      o.base+=o.r.est;o.heur+=o.r.est;
     }
     v.push_back(move(o));
    }
    if((int)v.size()>set.limit){nth_element(v.begin(),v.begin()+set.limit,v.end());v.resize(set.limit);}
    if(!model.t.ctx.empty())sort(v.begin(),v.end());
   }
   for(int k=i+1;k<=n;k++){
    float best=BAD;
    for(int j=i+1;j<=min(i+MAXPH,k);j++)best=max(best,span(i,j).best()+at(j,k));
    at(i,k)=best;
   }
  }
 }
 // Maximize separately in each remaining gap using the monotone
 // segmentation DP, with an estimate of the remaining jumps.
 inline float future(Cover c,int end,int cnt){
  int i=c.left;L m=c.mask;
  float z=-w[DIST]*(abs(i-end)+cnt-i);
  while(m){
   int gap=__builtin_ctzll(m);z+=at(i,i+gap);
   m>>=gap;i+=gap;
   int done=__builtin_ctzll(~m);m>>=done;i+=done;
  }
  return z+at(i,n);
 }
 void expand(Cell& prev,int cnt,Stack* stacks){
  auto& old=prev.best;Cover c=old.cover;
  const Option* q=old.edge.opt;
  int imax=min(n-1,c.left+set.dist);
  for(int i=c.left;i<=imax;i++){
   L mask=c.mask>>(i-c.left);
   if(mask&1)continue;
   int dist=abs(i-old.k);
   int kmax=min(n,i+MAXPH);
   if(mask)kmax=min(kmax,i+__builtin_ctzll(mask));
   for(int k=i+1;k<=kmax;k++){
    auto& opts=span(i,k).items;if(opts.empty())continue;
    int covered=cnt+k-i;
    auto& st=stacks[covered];
    int ori=orient(old.i,old.k,i,k);
    Cover next=c.add(i,k);
    float base=old.edge.score+crosses(c,i,k)-w[DIST]*dist+(q?w[FM+ori]*q->f[ori]:0);
    bool final=covered==n;
    float fu=final?0:future(next,k,covered);
    if(final)base-=w[DIST]*(n-k);
    for(auto& o:opts){
     int endori=final&&k!=n?2:0;
     float local=base+o.base+o.b[ori];
     float optimistic=local+fu+o.f[endori];
     if(optimistic<st.cut)continue;
     U s=old.state;float lm=0;
     const Option& p=*o.p;
     for(U j=0;j<p.len;j++)lm+=lcache.step(model.lm,s,p.t[j]);
     if(final)lm+=lcache.step(model.lm,s,EOS);
     float total=optimistic+lm*w[LMW];
     if(total<st.cut)continue;
     U cs=old.cs;float clm=0;
     if(w[CLM]){
      auto& cl=model.clm;
      for(U j=0;j<p.len;j++){U a=p.t[j];clm+=ccache.step(cl.lm,cs,cl.id[a])+cl.emit[a];}
      if(final)clm+=ccache.step(cl.lm,cs,EOS);
      total+=w[CLM]*clm;
     }
     if(total<st.cut)continue;
     float score=final?total:local+lm*w[LMW]+clm*w[CLM];
     st.pending.push_back({{&prev,&p,score,lm},next,i,k,s,cs,total,&o.r});
     st.cut=max(st.cut,total-set.band);
    }
    st.trim(set.beam);
   }
  }
 }
 Result trace(const vector<pair<Cell*,const Edge*>>& path)const{
  Result r;r.features={};auto& f=r.features;
  int i=0,k=0;const Option* p=nullptr;
  for(int j=int(path.size())-1;j>=0;j--){
   auto [cell,e]=path[j];auto& x=cell->best;
   auto q=e->opt;
   int ori=orient(i,k,x.i,x.k);
   f+=q->base;f[LMW]+=e->lm;
   f[CTX]+=ctx(x.i,x.k,*q);
   f[DIST]-=abs(x.i-k);
   crosses(e->prev->best.cover,x.i,x.k,&f);
   f[BM+ori]+=q->b[ori];
   if(p)f[FM+ori]+=p->f[ori];
   i=x.i;k=x.k;p=q;
   r.pieces.push_back({p->ali,uint16_t(i),uint16_t(k),uint16_t(r.out.size()),uint16_t(r.out.size()+p->len)});
   r.out.insert(r.out.end(),p->t,p->t+p->len);
  }
  f[DIST]-=n-k;
  if(p)f[k==n?FM:FD]+=p->f[k==n?0:2];
  if(!model.clm.id.empty())f[CLM]=model.clm.cost(r.out);
  if(model.aux)f[CL3]=model.aux->cost(r.out);
  for(U w:r.out)f[UNI]+=model.lm.uni[w].score;
  return r;
 }
 List go(){
  prepare();
  vector<Stack> stacks(n+1);
  stacks[0].beam.emplace_back();stacks[0].beam.back().best.state=model.lm.start;stacks[0].beam.back().best.cs=BOS;
  stacks[0].beam[0].best.hist={BOS,BOS,BOS,0};
  for(int u=0;u<n;u++){
   for(auto& prev:stacks[u].beam)expand(prev,u,stacks.data());
   if(model.aux||model.joint)late(stacks[u+1],u+1==n);
   stacks[u+1].prune(set,u+1==n);
   vector<Cand>().swap(stacks[u+1].pending);
  }
  auto& end=stacks[n].beam;
  List out;
  if(end.empty()){out.push_back({src,{},{}});return out;}
  vector<pair<Cell*,const Edge*>> tracebuf;
  if(set.k==1){
   for(Cell* x=&end[0];x->best.edge.prev;x=x->best.edge.prev)tracebuf.emplace_back(x,&x->best.edge);
   out.push_back(trace(tracebuf));return out;
  }
  Cell root{};
  for(U i=0;i<end.size();i++){
   Edge e={&end[i],nullptr,end[i].best.edge.score,0};
   if(i==0)root.best.edge=e;else root.alt.push_back(e);
  }
  KBest paths;
  for(int i=0;i<set.k;i++){
   const Path* p=paths.kth(&root,i);if(!p)break;
   tracebuf.clear();
   while(p->edge){
    auto cell=p->edge->prev;
    p=paths.kth(cell,p->index);
    if(p->edge)tracebuf.emplace_back(cell,p->edge);
   }
   out.push_back(trace(tracebuf));
  }
  return out;
 }
};
}
List Decoder::run(int id,const Scores& w,const Settings& set )const{
 Search search(*this,c.test[id],w,set);
 search.order(id);
 auto results=search.go();
 results.erase(remove_if(results.begin(),results.end(),[](auto& r){return r.out.empty();}),results.end());
 if(results.empty())results.push_back({c.test[id],{},{}});
 return results;
}

void Decoder::select(const Scores& w,int limit){
 if(!t.ctx.empty())limit*=joint?3:2;
 ranked.resize(t.dict.size());
 #pragma omp parallel for schedule(dynamic,64)
 for(U i=1;i<t.dict.size();i++){
  auto& d=t.dict[i];if(d.empty())continue;
  auto& r=ranked[i];r.clear();r.reserve(d.size());
  for(U j=0;j<d.size();j++){
   auto& p=d[j];
   float h=w.dot(p.base)+w[BM]*p.b[0]+w[FM]*p.f[0]+w[LMW]*p.lm+w[CLM]*p.clm;
   r.emplace_back(-h,j);
  }
  if((int)r.size()>limit){nth_element(r.begin(),r.begin()+limit,r.end());r.resize(limit);}
  sort(r.begin(),r.end());
 }
}

// Caches are local to a particular run direction as well as thread.
void Decoder::start_thread(){
 lcache=LMCache{};
 ccache=LMCache{};
 jointword=LMCache{};
 jointclass=LMCache{};
 auxlm=LMCache{};
}
