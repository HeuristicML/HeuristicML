#include "order.h"
namespace Reorder {
// Bagging categorical trees with smoothed rate-based subset splits.
bool alt=false;
struct Fit {
  mt19937 gen;
  Tree& tree;
  int total;
  Fit(Tree&t,int i):gen(i*5303+184),tree(t){}
  static double entropy(int n,int p){return (n+1)*log(n+1.)-(p+.5)*log(p+.5)-(n-p+.5)*log(n-p+.5);}
  void grow(int id,Instance*ex,int n,int pos,int depth,float prior){
    float base=(pos+3.f*prior+.035f)/(n+3.10f);
    Node current;current.prob=base;
    if(depth>=23||n<64||pos<7||n-pos<7){tree.nodes[id]=current;return;}
    double best=entropy(n,pos)-2.;int nl=0,pl=0;
    bool used[FT]={};int ntest=alt?(depth<7?11:9):(depth<7?14:11);
    for(int r=0;r<ntest;r++){
      int f=gen()%(alt?52:FT);if(used[f]){r--;continue;}used[f]=1;
      struct Count{int n,p;};Count ct[256]={};
      for(int k=0;k<n;k++){auto&z=ct[ex[k].x[f]];z.n++;z.p+=ex[k].y;}
      Count bins[25]={};Byte grp[256];int nc=0;
      // map empirical conditional probabilities to bins on both sides of the parent rate
      float smooth=4+gen()%14;
      for(int i=0;i<256;i++){
        auto z=ct[i];if(!z.n){grp[i]=12;continue;}
        float diff=(z.p-z.n*base)/(z.n+smooth);
        int t=clamp(12+int(diff*12.f/(diff>0?min(1-base,.43f):min(base,.43f))),0,24);
        grp[i]=t;bins[t].n+=z.n;bins[t].p+=z.p;nc++;
      }
      if(nc<=1)continue;
      int a=0,b=0;float penalty=.60f*sqrtf(nc)+.436f*nc;
      for(int g=0;g<24;g++)if(bins[g].n){
        a+=bins[g].n;b+=bins[g].p;
        if(a<21||n-a<21)continue;
        double val=entropy(a,b)+entropy(n-a,pos-b)+penalty;
        if(val<best){
          best=val;current.ft=f;nl=a;pl=b;
          for(int m=0;m<4;m++){U v=0;for(int z=0;z<64;z++)if(grp[64*m+z]>g)v|=1ull<<z;current.bits[m]=v;}
        }
      }
    }
    if(!nl){tree.nodes[id]=current;return;}
    auto e=partition(ex,ex+n,[&](const Instance&i){return !current.side(i.x[current.ft]);});assert(e-ex==nl);
    current.ch=tree.nodes.size();tree.nodes.resize(current.ch+2);tree.nodes[id]=current;
    grow(current.ch,ex,nl,pl,depth+1,base);grow(current.ch+1,ex+nl,n-nl,pos-pl,depth+1,base);
  }
  void fit(const vector<Instance>& set,int count){
    vector<Instance> samp(count);int pos=0;for(auto&z:samp){z=set[gen()%set.size()];pos+=z.y;}
    tree.nodes.reserve(45000);tree.nodes.resize(1);grow(0,samp.data(),count,pos,0,.12f);
  }
};
struct Cts {
 int n[5]={},p[5]={};
 void add(int k,bool b){n[k]++;p[k]+=b;}
};
void calc(vector<Sent>&all){
 int n=src.size();vector<Cts> wstat(n),cstat(256);forest.vocab.resize(n);
 for(auto&q:all)for(int i=0;i<q.n;i++){
   int x=q.s[i];auto a=q.a[i];wstat[x].add(4,!a);cstat[dc[x]].add(4,!a);if(!a)continue;
   for(int j=i+1;j<=min(q.n-1,i+8);j++)if(q.a[j]){
     auto b=q.a[j];if(a.lo<=b.hi&&a.hi>=b.lo)continue;
     int y=q.s[j],d=j-i>1?2:0;bool inv=a.lo>b.hi;
     wstat[y].add(d,inv);wstat[x].add(d+1,inv);cstat[dc[y]].add(d,inv);cstat[dc[x]].add(d+1,inv);
   }
 }
 V order(n);iota(order.begin(),order.end(),0);sort(order.begin(),order.end(),[](int x,int y){return src.freq[x]>src.freq[y];});
 for(int j=0;j<240;j++)forest.vocab[order[j]].word=j+4;
 Dict suf;V suf_id(n);
 for(int j=4;j<n;j++){auto&s=src.names[j];suf_id[j]=suf.add(s.substr(s.size()-min<int>(s.size(),2)),1);}
 V so(suf.size()),rank(suf.size());iota(so.begin(),so.end(),0);sort(so.begin(),so.end(),[&](int x,int y){return suf.freq[x]>suf.freq[y];});for(int j=0;j<245;j++)rank[so[j]]=j+1;
 for(int i=0;i<n;i++){
   Token&t=forest.vocab[i];t.cat=i<4||src.freq[i]>=3?dc[i]:3;
   t.suff=rank[suf_id[i]];
   auto&s=src.names[i];t.punc=i>=4&&ispunct((unsigned char)s[0]);
   t.other=min(20,int(log2(1+src.freq[i])));
   auto prop=[&](int k){
     auto&c=cstat[t.cat];auto&w=wstat[i];float reg=k>=2&&k<4?43.f:14.f;
     float rate=(c.p[k]+10.f)/(c.n[k]+100.f);
     float p=(w.p[k]+reg*rate)/(w.n[k]+reg);
     return Byte(roundf(22*sqrtf(p)));
   };
   t.left=prop(0);t.right=prop(1);t.across=prop(2);t.beyond=prop(3);t.unalign=prop(4);
 }
}
void train(int trees,int size){
 alt=getenv("SECONDARY");readtrain();readclasses();Tags::file();auto all=aligned();tick("aligned");calc(all);
 vector<Instance> set,test;set.reserve(17000000);
 mt19937 g(1874);
 for(auto&q:all){
   bool held=g()%80==0;Sequence seq(q.s,forest.vocab,&q-all.data());
   for(int i=0;i<q.n;i++)if(q.a[i])for(int j=i+1;j<=min(q.n-1,i+O_DIST);j++)if(q.a[j]){
     if(j-i>6&&g()%3)continue;
     auto a=q.a[i],b=q.a[j];if(a.lo<=b.hi&&a.hi>=b.lo)continue;
     auto x=seq.get(i,j);x.y=a.lo>b.hi;(held?test:set).push_back(x);
   }
 }
 all.clear();tick("examples "+to_string(set.size()));forest.trees.resize(trees);
 #pragma omp parallel for schedule(dynamic)
 for(int k=0;k<trees;k++)Fit(forest.trees[k],k).fit(set,size);
 tick("trees");forest.save();
 double logs[5]={},wrong[5]={};int n[5]={};float p[5]={};int cal[10]={},counts[10]={};
 for(auto&x:test){float z=forest.prob(x);int group=min(int(x.x[38])-1,4);n[group]++;p[group]+=x.y;wrong[group]+=(x.y!=(z>.5));logs[group]-=log(x.y?z:1-z);counts[int(z*10)]++;cal[int(z*10)]+=x.y;}
 for(int i=0;i<5;i++)cerr<<i<<" rate "<<p[i]/n[i]<<" err "<<wrong[i]/n[i]<<" logloss "<<logs[i]/n[i]<<endl;
 for(int i=0;i<10;i++)cerr<<i<<": "<<cal[i]<<"/"<<counts[i]<<"="<<cal[i]*1./max(1,counts[i])<<endl;
 tick("order saved");
}
}
int main(int argc,char**argv){omp_set_num_threads(4);Reorder::train(argc>1?atoi(argv[1]):36,argc>2?atoi(argv[2]):900000);}
