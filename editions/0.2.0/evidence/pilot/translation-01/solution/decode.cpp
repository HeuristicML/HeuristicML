#include "pool.h"
using Mask=unsigned;
struct Node;
struct Arc{Node*prev;const Action*act;float sum;};
struct KState;
const int MAXIN=7;
struct Node {
  U id,h;
  int q,r,pos,jq,jr;
  Mask mask;
  float est;
  KState* kk;
  double z=-1,bins[MAXIN];
  int count;
  Arc arc[MAXIN];
  float score()const{return arc[0].sum;}
  const Action* last()const{return arc[0].act;}
  int end()const{return last()?last()->end:0;}
  int beg()const{return last()?last()->start:0;}
  void add(Arc a,float e,U hash){
    if(h==hash||!count){if(!count||a.sum>score()){est=e;arc[0]=a;h=hash;if(!count)count++;}return;}
    if(a.sum<score()-10)return;
    int i=min(count,MAXIN-1);
    if(count==MAXIN&&a.sum<=arc[i].sum)return;
    while(i>0&&a.sum>arc[i-1].sum){arc[i]=arc[i-1];i--;}
    arc[i]=a;if(!i){h=hash;est=e;}
    if(count<MAXIN)count++;
  }
};
U extend(U h,const Action* act){return !act?h:h*act->scale+act->h;}
struct Bin {
  int size=0,cap,beam,mask;
  vector<Node> states;
  V table;
  float low=-1e20,best=-1e20;
  void init(int b){
    beam=b;cap=b*4+50;int k=1;while(k<2*cap)k*=2;table.resize(k,-1);mask=k-1;
    states.resize(cap);
  }
  void prune(bool final){
    int b=final?beam:beam+beam/3;
    auto cmp=[](const Node&a,const Node&b){return a.est>b.est;};
    if(size>b){
      nth_element(states.begin(),states.begin()+b,states.begin()+size,cmp);
      size=b;low=max(low,states[b].est);
    }
    if(final){sort(states.begin(),states.begin()+size,cmp);while(size>1&&states[size-1].est<low)size--;}
    else {
      fill(table.begin(),table.end(),-1);for(int i=0;i<size;i++){
        int k=states[i].id&mask;while(table[k]!=-1)k=(k+1)&mask;table[k]=i;
      }
    }
  }
  inline void put(Arc a,float estimate,int q,int r,int jq,int jr,int p,Mask m){
    if(estimate<low)return;
    if(estimate>best){best=estimate;low=max(low,best-14);}
    U id=mix((pairid(q,r)*0xa0761d6478bd642full)^pairid((p<<10)+a.act->end,m));
    int k=id&mask;while(table[k]!=-1&&states[table[k]].id!=id)k=(k+1)&mask;
    U hash=extend(a.prev->h,a.act);
    if(table[k]<0){
      table[k]=size;auto&v=states[size++];v.id=id;v.count=0;v.q=q;v.r=r;v.jq=jq;v.jr=jr;v.pos=p;v.mask=m;v.add(a,estimate,hash);
      if(size==cap)prune(false);
    }else {auto&v=states[table[k]];if(a.sum>v.score()){v.jq=jq;v.jr=jr;}v.add(a,estimate,hash);}
  }
};
// Lazy k-best from a phrase lattice. Distinct histories are memoized at recombination points.
struct Path {Node* prev;const Action*act;Path* p;U h;float value;};
struct KState {
  struct Item {Arc a;int rank;float value;bool operator<(const Item&x)const{return value<x.value;}};
  priority_queue<Item> heap; deque<Path> paths;unordered_set<U,Hasher> seen;
};
struct Lattice {
 deque<KState> pool;
 Path* find(Node* v,int rank){
   if(!v->kk){
     v->kk=&pool.emplace_back();
     if(!v->last())v->kk->paths.push_back({nullptr,nullptr,nullptr,0,0});
     else for(int i=0;i<v->count;i++)v->kk->heap.push({v->arc[i],0,v->arc[i].sum});
   }
   auto& st=*v->kk;auto& paths=st.paths;
   while(rank>=paths.size()&&!st.heap.empty()){
     auto i=st.heap.top();st.heap.pop();auto a=i.a;
     Path* p=find(a.prev,i.rank);
     U h=extend(p->h,a.act);
     if(st.seen.insert(h).second)paths.push_back({a.prev,a.act,p,h,i.value});
     if(Path* t=find(a.prev,i.rank+1))st.heap.push({a,i.rank+1,a.sum+(t->value-a.prev->score())});
   }
   return rank<paths.size()?&paths[rank]:nullptr;
 }
};
int sample_count=0;
float temperature=.52f;

int beam=50,kbest=1,dist=7,limit=16;
float early=7;
struct Decoder {
 const V&srcw;int n;
 Context&ctx;
 vector<Bin> bins;
 struct Span {vector<Action> opts;};
 vector<array<Span,L>> actions;
 vector<F> future;
 deque<PairEntry> unk;
 long long tried=0,passed=0;
 Decoder(Context&c,const V& v):srcw(v),n(v.size()),ctx(c),bins(n+1),actions(n),future(n+1,F(n+1)){}
 Reorder::Predictions order;
 void setup(){
  order.init(srcw,&srcw-&model.text[0]);
  for(int i=0;i<n;i++){
   U key=0;
   for(int d=0;d<L&&i+d<n;d++){
     key=append(key,srcw[i+d]);auto it=model.rows.find(key);
     if(it==model.rows.end()&&d)continue;
     auto&a=actions[i][d].opts;
     auto add=[&](const PairEntry&p){
       auto&x=a.emplace_back();x.prepare(i,i+d+1,&p);auto cost=order.internal(i,i+d+1,&p);x.f.x[OrderIn]=cost.odds;x.joint(srcw);x.setcontext(LexCtx::result[&srcw-&model.text[0]]);x.estimate(ctx);
     };
     if(it!=model.rows.end())for(auto&p:it->second){
       if(!p.len&&src.freq[srcw[i]]<30)continue;
       add(p);a.back().rank=&p-it->second.data();
     }
     if(!d){
       int w=srcw[i],t=model.copy[w];
       if(a.empty()||src.freq[w]<=2&&tgt.freq[t]){
         auto&p=unk.emplace_back();p.len=1;p.p[0]=t;p.count=1;p.dir=p.inv=p.ld=p.li=-.72;p.links=1;
         for(int k=0;k<6;k++)p.ori[k]=k%3==0?-.21:k%3==1?-2.6:-2;
         add(p);
       }
     }
     sort(a.begin(),a.end(),[](auto&x,auto&y){return x.est>y.est;});
     if(a.size()>limit)a.resize(limit);
     while(a.size()>1&&a.back().est<a[0].est-10)a.pop_back();
   }
  }
  for(int i=n-1;i>=0;i--)for(int j=i+1;j<=n;j++){
    float v=-1e20;
    for(int d=0;d<min(j-i,L);d++)if(!actions[i][d].opts.empty()){
      auto&x=actions[i][d].opts[0];float est=x.est+(x.len?1.66f:-.48f);v=max(v,est+future[i+1+d][j]);
    }
    future[i][j]=v;
  }
  for(int i=0;i<=n;i++)bins[i].init(beam);
  auto&r=bins[0].states[0];r.jq=Joint::db.lex.start();r.jr=Joint::db.tag.start();r.q=model.lm.start();r.r=model.clm.start();r.count=1;r.est=future[0][n];bins[0].size=1;
 }
 inline float rest(int p,Mask m){
    float r=0;
    while(m){int z=__builtin_ctz(m);r+=future[p][p+z];int a=__builtin_ctz(~(m>>z))+z;m>>=a;p+=a;}
    return r+future[p][n];
 }
 Fea dynamics(Node&v,const Action&a,bool done){
   Fea f;
   int z=a.start==v.end()?0:(a.end==v.beg()?1:2);
   auto c=order.external(a.start,a.end,v.pos,v.mask);f.x[OrderEx]=c.odds;f.x[Cross]=c.unit;
   f.x[Jump]=-2*max(0,a.start-v.end());
   f.x[Prev]=a.entry->ori[z];f.x[Next]=v.last()?v.last()->entry->ori[3+z]:0;
   if(done){f.x[Next]+=a.entry->ori[a.end==n?3:5];f.x[Jump]-=2*(n-a.end);}
   int q=v.q,r=v.r;a.lm(q,r,ctx,f.x[LMw],f.x[LMc],done);q=v.jq;r=v.jr;a.bilingual(q,r,ctx,f.x[Jlex],f.x[Jtag],done);return f;
 }
 inline void expand(int layer,Node&v){
    int p=v.pos,pe=v.end(),pb=v.beg();Mask m=v.mask;
    for(int s=p;s<=min(n-1,p+dist);s++){
      int shift=s-p;Mask block=m>>shift;
      if(block&1)continue;
      int mx=min(n-s,L);if(block)mx=min(mx,__builtin_ctz(block));
      for(int len=1;len<=mx;len++){
        const auto &a=actions[s][len-1].opts;if(a.empty())continue;
        int e=s+len;Mask nm=m|(((1u<<len)-1)<<shift);
        int z=__builtin_ctz(~nm);int np=p+z;nm>>=z;
        int count=layer+len;Bin& bin=bins[count];bool done=count==n;
        int ori=s==pe?0:e==pb?1:2;
        float base=v.score()-(2*max(0,s-pe)+(done?2*(n-e):0))*W.x[Jump];
        auto co=order.external(s,e,p,m);base+=co.odds*W.x[OrderEx]+co.unit*W.x[Cross];
        if(v.last())base+=W.x[Next]*v.last()->entry->ori[3+ori];
        float fut=done?0:rest(np,nm)-2*(count-min(np,e))*W.x[Jump];
        int fori=e==n?3:5;
        for(auto&x:a){
          tried++;
          if(x.est+base+fut+early<bin.low)break;
          float val=base+x.base+x.entry->ori[ori]*W.x[Prev];
          if(done)val+=W.x[Next]*x.entry->ori[fori];
          int q=v.q,r=v.r;float l,c;x.lm(q,r,ctx,l,c,done);
          float score=val+l*W.x[LMw]+c*W.x[LMc];
          int jq=v.jq,jr=v.jr;x.bilingual(jq,jr,ctx,l,c,done);score+=W.x[Jlex]*l+W.x[Jtag]*c;
          bin.put({&v,&x,score},score+fut,q,r,jq,jr,np,nm);
          passed++;
        }
      }
    }
 }
 Hyp recover(Path*p){
   Hyp h;h.score=p->value;
   bool last=true;while(p->act){auto&a=*p->act;
     for(int j=a.len-1;j>=0;j--)h.text.push_back(a.entry->p[j]);
     h.trace.push_back({(uint16_t)a.start,(uint8_t)(a.end-a.start),(uint8_t)a.rank});h.f+=a.f;h.f+=dynamics(*p->prev,a,last);last=false;
     p=p->p;
   }
   reverse(h.trace.begin(),h.trace.end());reverse(h.text.begin(),h.text.end());return h;
 }
 // Monte Carlo posteriors over complete translation paths through the search graph
 double logmass(Node&v){
    if(!v.last())return 0;
    if(v.z<0){
      double s=0,m=-1e100,vv[MAXIN];
      for(int i=0;i<v.count;i++){
        auto&a=v.arc[i];double x=logmass(*a.prev)+temperature*(a.sum-v.score());
        vv[i]=x;m=max(m,x);
      }
      for(int i=0;i<v.count;i++){s+=exp(vv[i]-m);v.bins[i]=s;}
      v.z=log(s)+m;
    }
    return v.z;
 }
 void draw(Candidate&out){
    auto&b=bins[n];vector<double> cdf;
    double sum=0;
    for(int i=0;i<b.size;i++){auto&v=b.states[i];sum+=exp(logmass(v)+temperature*(v.score()-b.states[0].score()));cdf.push_back(sum);}
    U seed=0;for(int w:srcw)seed=append(seed,w);mt19937 rng((uint32_t)mix(seed));auto pick=[&](double z){return z*((rng()+.5)*(1./4294967296.));};
    for(int i=0;i<sample_count;i++){
      int k=lower_bound(cdf.begin(),cdf.end(),pick(sum))-cdf.begin();Node*v=&b.states[min(k,b.size-1)];V t;t.reserve(n+10);
      while(v->last()){
        int j=0;if(v->count>1){double x=pick(v->bins[v->count-1]);while(j+1<v->count&&x>v->bins[j])j++;}
        auto&a=v->arc[j];auto p=a.act->entry;for(int u=p->len-1;u>=0;u--)t.push_back(p->p[u]);v=a.prev;
      }
      reverse(t.begin(),t.end());out.samples.push_back(move(t));
    }
 }
 Candidate run(){
   setup();
   for(int i=0;i<n;i++){
     auto&b=bins[i];b.prune(true);for(int k=0;k<b.size;k++)expand(i,b.states[k]);
   }
   auto&b=bins[n];b.prune(true);
   Lattice lat;Candidate res;auto&nbest=res.hyps;
   struct Item {float v;int i,j;Path*p;bool operator<(const Item&x)const{return v<x.v;}};
   priority_queue<Item> heap;
   auto push=[&](int i,int j){Path*p=lat.find(&b.states[i],j);if(p)heap.push({p->value,i,j,p});};
   for(int i=0;i<b.size;i++)push(i,0);
   unordered_set<U,Hasher> seen;
   while(nbest.size()<kbest&&!heap.empty()){
     auto u=heap.top();heap.pop();
     if(seen.insert(u.p->h).second&&u.p->h)nbest.push_back(recover(u.p));
     if(nbest.size()<kbest)push(u.i,u.j+1);
   }
   if(nbest.empty()){Hyp h{};for(int w:srcw)h.text.push_back(model.copy[w]);if(h.text.empty())h.text.push_back(UNK);nbest.push_back(h);}
   if(sample_count)draw(res);return res;
 }
};
string fmt(const V& t){string r;for(int w:t){if(!r.empty())r+=" ";r+=tgt.names[w];}return r;}
int main(int argc,char**argv){
 if(argc<10){cerr<<"arguments: dir first count beam kbest dist limit weights out [early]\n";return 1;}
 omp_set_num_threads(4);int start=atoi(argv[2]),size=atoi(argv[3]);beam=atoi(argv[4]);kbest=atoi(argv[5]);dist=atoi(argv[6]);limit=atoi(argv[7]);setwts(argv[8]);string out=argv[9];if(argc>10)early=atof(argv[10]);
 if(argc>11)sample_count=atoi(argv[11]);if(argc>12)temperature=atof(argv[12]);
 Tags::file();model.init(argv[1]);
 if(!size)size=model.text.size()-start;
 Context c[4];for(auto&x:c)x.init();
 long long nwords=0,tried=0,passed=0,nhyp=0;
 FILE* g=sample_count?fopen((out+".pool").c_str(),"wb"):nullptr;
 ofstream top(out);FILE*f=kbest>1&&!sample_count?fopen((out+".nb").c_str(),"wb"):nullptr;
 for(int j=start;j<start+size;j+=500){
   int b=min(start+size-j,500);vector<Candidate> res(b);
   #pragma omp parallel for schedule(dynamic) reduction(+:nwords,tried,passed,nhyp)
   for(int i=0;i<b;i++){
     Decoder d(c[omp_get_thread_num()],model.text[j+i]);res[i]=d.run();tried+=d.tried;passed+=d.passed;nwords+=d.n;nhyp+=res[i].hyps.size();
   }
   for(auto&v:res){if(g)v.write(g);auto&z=v.hyps;top<<fmt(z[0].text)<<'\n';if(f){dump(f,int(z.size()));for(auto&h:z){dump(f,h.f);dump(f,h.text);}}}
   top.flush();if(f)fflush(f);tick("done "+to_string(j+b-start));
 }
 if(g)fclose(g);if(f)fclose(f);cerr<<nwords<<" words "<<nhyp<<" hyps "<<tried<<" tries "<<passed<<" scored\n";
}
