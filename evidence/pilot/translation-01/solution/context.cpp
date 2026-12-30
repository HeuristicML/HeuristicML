#include "order.h"
#include "ctx.h"
namespace LexCtx {
using Reorder::Byte;
using Reorder::Sequence;
using Reorder::forest;
const int D=65,K=16,M=48;
struct Window {
 Byte a[D];
 int idx,i;
 int tgtword,label;
};
Window describe(Sequence&q,int id,int pos){
 Window r{};r.idx=id;r.i=pos;auto p=r.a;
 int k=pos+2,m=q.n+4;
 auto get=[&](int n){return q.w[clamp(n,0,m-1)].v;};
 for(int i:{-1,1,-2,2,-3,3}){
   auto x=get(i+k);*p++=x.word;*p++=x.cat;
   if(abs(i)<=2){*p++=x.suff;*p++=x.left;*p++=x.right;}
   if(abs(i)==1){*p++=x.across;*p++=x.beyond;*p++=x.unalign;}
 }
 auto&y=q.w[k];int l=y.begin,b=y.end;
 for(int j:{l-1,l,l+1,b-1,b,b+1}){auto x=get(j);*p++=x.cat;*p++=x.word;}
 *p++=min(8,k-l);*p++=min(8,b-k);*p++=min(10,pos);*p++=min(10,q.n-pos-1);
 for(int j:{-4,4})*p++=get(k+j).cat;
 *p++=get(2).word;*p++=get(q.n+1).word;
 *p++=get(max(2,l-2)).cat;*p++=get(min(b+2,q.n+1)).cat;
 for(int j:{k-3,k-2,k-1,k,k+1,k+2,k+3,l-1,l,l+1,b,b-1,b+1})*p++=get(j).tag;
 assert(p==r.a+D);return r;
}
// Multinomial bagged trees: use random one-vs-rest projections to propose categorical splits.
struct Prob {
 float val[K]={};
 void add(const Prob&p){for(int k=0;k<K;k++)val[k]+=p.val[k];}
};
bool alt=false;
struct Fit {
 mt19937 gen;
 vector<Prob> total;
 vector<Window>&train,&query;
 Fit(int seed,vector<Window>&x,vector<Window>&q):gen(seed),total(q.size()),train(x),query(q){}
 void grow(Window*ex,int n,int*queries,int m,int depth,const Prob&prior){
   if(!m)return;
   Prob dist;int hist[K]={},lmax=0;
   for(int i=0;i<n;i++)hist[ex[i].label]++;
   float reg=14.f;
   for(int k=0;k<K;k++){dist.val[k]=(hist[k]+reg*prior.val[k])/(n+reg);lmax=max(lmax,hist[k]);}
   auto stop=[&](){for(int j=0;j<m;j++)total[queries[j]].add(dist);};
   if(n<42||depth>=14||n-lmax<6)return stop();
   int ff=-1;float best=2.55f;Byte split[256];
   for(int t=0;t<(alt?11:14);t++){
     int f=t>=(alt?8:11)?2*(gen()%2)*4+(gen()%2):gen()%(alt?52:D);
     int c=ex[gen()%n].label;
     if(hist[c]<4||hist[c]==n)continue;
     float rate=float(hist[c])/n;
     struct Count{int n,y;};Count h[256]={};
     for(int i=0;i<n;i++){auto&z=h[ex[i].a[f]];z.n++;z.y+=ex[i].label==c;}
     Count b[25]={};Byte g[256];int nc=0;
     float a=gen()%9+4;
     for(int j=0;j<256;j++){
       auto z=h[j];if(!z.n){g[j]=12;continue;}nc++;
       float adj=(z.y-rate*z.n)/(z.n+a);
       int k=clamp(12+int(13*adj/(adj>0?min(1-rate,.40f):min(rate,.40f))),0,24);
       b[k].n+=z.n;b[k].y+=z.y;g[j]=k;
     }
     float x=0,y=0;
     for(int j=0;j<24;j++)if(b[j].n){
       x+=b[j].n;y+=b[j].y;
       if(x<12||x>n-12)continue;
       float delta=y-x*rate;
       float score=delta*delta*n/(x*(n-x)*(rate*(1-rate)+.025f))-1.02f*nc;
       if(score>best){best=score;ff=f;for(int z=0;z<256;z++)split[z]=g[z]<=j;}
     }
   }
   if(ff<0)return stop();
   int x=partition(ex,ex+n,[&](const Window&w){return split[w.a[ff]];})-ex;
   int u=partition(queries,queries+m,[&](int id){return split[query[id].a[ff]];})-queries;
   grow(ex,x,queries,u,depth+1,dist);grow(ex+x,n-x,queries+u,m-u,depth+1,dist);
 }
 void run(Prob&prior,int ntree){
   vector<Window>s(train.size());V order(query.size());iota(order.begin(),order.end(),0);
   for(int i=0;i<ntree;i++){
     for(auto&w:s)w=train[gen()%s.size()];grow(s.data(),s.size(),order.data(),order.size(),0,prior);
   }
 }
};
struct Cnt {
 int n=0;array<int,M> freq{};
};
vector<V> text;
// exact collocations, class collocations, and skip contexts
template<class Func> void context(const V&s,int i,Func collect){
   int n=s.size(),x[9],z[9];int* w=x+4,*c=z+4;
   for(int j=-4;j<=4;j++){
     int e=w[j]=i+j<0?BOS:i+j>=n?EOS:s[i+j];c[j]=dc[e];
   }
   int k=0;
   auto uni=[&](int a,float weight){collect(U(++k)<<48|a,weight,0);};
   auto bi=[&](int a,int b,float weight){collect(U(++k)<<48|U(a)<<24|b,weight,0);};
   for(int j:{-1,1}){
     uni(w[j],.84f);uni(c[j],.38f);uni(w[2*j],.38f);uni(c[2*j],.24f);uni(w[3*j],.21f);
     bi(w[j],w[2*j],.53f);bi(c[j],c[2*j],.37f);
   }
   bi(w[-1],w[1],.77f);bi(c[-1],c[1],.62f);
   bi(w[-1],c[1],.41f);bi(c[-1],w[1],.41f);
   uni(s.back(),.14f);uni(s.front(),.10f);
   for(int j=0;j<n;j++)if(i!=j){
     int x=s[j];if(src.freq[x]<3)continue;
     collect(U(24)<<48|x,1.f,1);
     if(abs(j-i)>1&&abs(j-i)<8)collect(U((j>i?25:26))<<48|x,1.f,2);
   }
}
void predict(int w,vector<Window>&train,vector<Window>&query,int ntree){
 if(query.empty()||train.size()<3)return;
 unordered_map<int,int> words;
 for(auto&t:train)words[t.tgtword]++;
 float pnull=(words[0]+.3f)/(train.size()+1);
 for(auto&t:query)result[t.idx][t.i].pnull=pnull;
 if(words.size()<2||train.size()<10)return;
 vector<pair<int,int>> pairs;
 for(auto [t,c]:words)if(c)pairs.emplace_back(-c,t);
 sort(pairs.begin(),pairs.end());
 if(pairs[0].first+int(train.size())<=1)return;
 int m=0;float probs[M]={};Prob prior;
 while(m<pairs.size()&&m<M&&pairs[m].first<=-2){
    probs[m]=-float(pairs[m].first)/train.size();if(m<K-1)prior.val[m]=probs[m];m++;
 }
 if(!m)return;
 for(auto [t,c]:pairs)words[c]=M;
 for(int j=0;j<m;j++)words[pairs[j].second]=j;
 prior.val[K-1]=1-accumulate(prior.val,prior.val+K-1,0.f);
 for(auto&t:train)t.label=min(K-1,words[t.tgtword]);
 Fit fit(w+883,train,query);bool trees=train.size()>=100&&m>=1;
 if(trees)fit.run(prior,ntree);
 // Fill only bins requested by the input.
 unordered_map<U,int,Hasher> table;vector<Cnt> cnt;
 table.reserve(query.size()*50+100);
 for(auto&t:query)context(text[t.idx],t.i,[&](U id,float weight,int type){table.emplace(id,table.size());});
 cnt.resize(table.size());
 for(auto&t:train){
   int label=words[t.tgtword];
   context(de[t.idx],t.i,[&](U id,float weight,int type){
     auto it=table.find(id);if(it==table.end())return;
     auto&z=cnt[it->second];z.n++;if(label<m)z.freq[label]++;
   });
 }
 for(int j=0;j<query.size();j++){
    auto&t=query[j];auto&r=result[t.idx][t.i];
    Sc logits[M];float sum=0;
    context(text[t.idx],t.i,[&](U id,float weight,int type){
      auto&z=cnt[table.at(id)];if(!z.n)return;
      if(!type)sum+=weight*z.n/(z.n+7.f);
      for(int l=0;l<m;l++){
        float p=probs[l],a=(type?11.f:4.f)*p+(type?.56f:.19f);
        float v=logf((z.freq[l]+a)/(z.n*p+a));
        if(!type)logits[l].near+=v*weight;
        else logits[l].far+=clamp(v,-1.2f,1.8f)*(type==1?.46f:.70f);
      }
    });
    for(int l=0;l<m;l++){
      auto&z=logits[l];float p=probs[l];
      if(trees&&l<K-1)z.forest=clamp(logf((fit.total[j].val[l]/ntree+.005f)/(p+.005f)),-2.25f,2.25f);
      z.near=clamp(z.near/(1.95f+.20f*sum),-2.5f,3.2f);
      z.far=clamp(z.far,-2.2f,2.7f);
      r.vals.push_back({pairs[l].second,z});
    }
 }
}
void mainctx(string path,int trees){
 alt=getenv("SECONDARY");readtrain();readin(text,path);readclasses();Tags::file();forest.read();auto all=aligned();tick("training lexical context");
 vector<vector<Window>> train(src.size()),query(src.size());allocate(text);
 for(int i=0;i<text.size();i++){
   Sequence seq(text[i],forest.vocab,-1-i);
   for(int j=0;j<seq.n;j++)query[text[i][j]].push_back(describe(seq,i,j));
 }
 for(int i=0;i<de.size();i++){
   Sequence seq(de[i],forest.vocab,i);auto&sent=all[i];
   for(auto [x,y]:sent.links){int s=de[i][x];if(query[s].empty())continue;auto r=describe(seq,i,x);r.tgtword=en[i][y];train[s].push_back(r);}
   for(int x=0;x<seq.n;x++)if(!sent.a[x]){int s=de[i][x];if(!query[s].empty())train[s].push_back(describe(seq,i,x));}
 }
 all.clear();
 V order(src.size());iota(order.begin(),order.end(),0);sort(order.begin(),order.end(),[&](int a,int b){return train[a].size()>train[b].size();});
 #pragma omp parallel for schedule(dynamic)
 for(int j=0;j<src.size();j++){int i=order[j];predict(i,train[i],query[i],trees);}
 process(true);tick("context scores saved");
}
}
int main(int argc,char**argv){omp_set_num_threads(4);LexCtx::mainctx(argv[1],argc>2?atoi(argv[2]):44);}
