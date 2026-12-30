#include "defs.h"
#include "forest.h"
// Lexical compatibility. Estimate a density ratio by distinguishing true
// aligned events from events with the English side permuted within each
// German type. For training the association counts are out-of-fold.
namespace cx {
using forest::Row;
constexpr int NFOLD=5;
struct Instance{int s,i,y,fold;};
struct Query{int s,i;};
using Results=vector<vector<vector<pair<int,float>>>>;
struct Cnt{
 int all=0;
 int block[NFOLD]{};
 void add(int k){all++;block[k]++;}
 int get(int b)const{return b<0?all:all-block[b];}
};
struct Tab{
 Map map;
 vector<Cnt> vals;
 Tab(int n):map(n*14),vals(1){vals.reserve(n*6+1);}
 void add(u64 key,int b){int&v=map[key];if(!v){v=vals.size();vals.emplace_back();}vals[v].add(b);}
 int get(u64 key,int b)const{return vals[map.get(key)].get(b);}
};
struct Pattern{
 int n;
 u64 v[40];
 static constexpr int numlocal=20;
 void make(const Corpus&z,const VI&x,int i){
  int m=x.size();
  auto w=[&](int j){return i+j<0?1:i+j>=m?2:x[i+j];};
  auto c=[&](int j){return z.dc[w(j)];};
  auto pair=[&](int a,int b){return keypair(a,b);};
  n=0;
  auto add=[&](u64 h){v[n]=fold(h,n+1);n++;};
  add(w(-1));add(w(1));add(c(-1));add(c(1));
  add(pair(w(-1),w(1)));add(pair(c(-1),c(1)));
  add(pair(c(-2),c(-1)));add(pair(c(1),c(2)));
  add(w(-2));add(w(2));add(c(-2));add(c(2));
  add(w(-3));add(w(3));add(c(-3));add(c(3));
  auto punct=[&](int dir){
   int a=dir;
   while(abs(a)<=8){int id=w(a);if(id==1||id==2||ispunct((unsigned char)z.de.word[id][0]))return id; a+=dir;}
   return 0;
  };
  add(punct(-1));add(punct(1));add(min(i,6));add(min(m-1-i,6));
  for(int j=max(-8,-i);j<=min(8,m-i-1);j++)if(j)v[n++]=fold(w(j),21+(j>0));
 }
};
struct Model{
 const Corpus&z;
 vector<vector<Instance>>occ;
 vector<vector<Query>>query;
 VI tagd,tage;
 float logs[250000];
 vector<Row> data;
 forest::Forest rf;
 VI cats;
 struct Counts{
  Tab ctx,byy;
  Cnt total;
  vector<Cnt> ys;
  Map index;
  Counts(int n):ctx(n),byy(n),ys(1),index(256){}
  void build(Model const&m,const vector<Instance>&v){
   for(auto&o:v){
    Pattern p;p.make(m.z,m.z.tx[o.s],o.i);
    total.add(o.fold);int&j=index[o.y+1];if(!j){j=ys.size();ys.emplace_back();}ys[j].add(o.fold);
    auto mask=mix(o.y+53);
    for(int k=0;k<p.n;k++){
     ctx.add(p.v[k],o.fold);byy.add(p.v[k]^mask,o.fold);
    }
   }
  }
  int gety(int y)const{return index.get(y+1);}
 };
 VI tag(Vocab const&voc,VI const&cl,int num){
  VI a(voc.n());iota(a.begin(),a.end(),0);
  sort(a.begin(),a.end(),[&](int x,int y){return voc.cnt[x]>voc.cnt[y];});
  VI ret(voc.n());for(int i=0;i<(int)ret.size();i++)ret[i]=num+cl[i];
  ret[0]=0;ret[1]=1;ret[2]=2;
  for(int j=0;j<num-3;j++)ret[a[j]]=j+3;
  return ret;
 }
 Model(const Corpus&z):z(z),occ(z.de.n()),query(z.de.n()){
  tagd=tag(z.de,z.dc,155);tage=tag(z.en,z.ec,138);
  for(int i=0;i<250000;i++)logs[i]=min(255.f,18*log1pf(i));
  mt19937 gen(828721);
  for(int s=0;s<(int)z.tx.size();s++){
   auto&x=z.tx[s];auto&y=z.ty[s];int n=x.size(),b=gen()%NFOLD;
   VI seen(n);
   for(auto [i,j]:z.al[s]){if(z.de.cnt[x[i]]>=12)occ[x[i]].push_back({s,i,y[j],b});seen[i]++;}
   for(int i=0;i<n;i++)if(!seen[i]&&z.de.cnt[x[i]]>=12)occ[x[i]].push_back({s,i,0,b});
  }
 }
 template<bool record=false> void features(const VI&x,int i,int y,Counts const&cnt,int b,Pattern const&pat,Row&r){
  int k=0;
  auto num=[&](int v){if(record)cats.push_back(0);r.x[k++]=clamp(v,0,255);};
  auto cat=[&](int v){if(record)cats.push_back(1);r.x[k++]=v;};
  auto logn=[&](int n){return int(logs[min(n,249999)]);};
  int q=x[i],n=cnt.total.get(b),s=cnt.ys[cnt.gety(y)].get(b);
  float p=(s+.25f)/(n+.5f);
  cat(tagd[q]);cat(tage[y]);cat(z.dc[q]);cat(z.ec[y]);num(y==0);num(q==x[0]);
  num(logn(n));num(logn(s));num(int(255*p));num(logn(z.en.cnt[y]));num(min(i,20));num(min((int)x.size()-i,20));
  for(int j=-2;j<=2;j++)if(j){int a=(i+j<0?1:i+j>=(int)x.size()?2:x[i+j]);cat(tagd[a]);cat(z.dc[a]);}
  float high=-10,low=10,total=0,bestout=0,worstout=0,outsum=0;
  auto mask=mix(y+53);
  auto enc=[&](float a){return 128+(int)roundf(a*35);};
  for(int j=0;j<pat.n;j++){
   int m=cnt.ctx.get(pat.v[j],b),t=cnt.byy.get(pat.v[j]^mask,b);
   float lift=logf((t/p+6)/(m+6));
   if(j<Pattern::numlocal){
    num(logn(m));num(logn(t));num(enc(lift));
    if(j<4)num(enc(logf((t/p+.75f)/(m+.75f))));
    high=max(high,lift);low=min(low,lift);total+=lift;
   }else{
    bestout=max(bestout,lift);worstout=min(worstout,lift);outsum+=lift;
   }
  }
  num(enc(high));num(enc(low));num(enc(total/5));num(enc(bestout));num(enc(worstout));num(enc(outsum/4));
  if(record)assert(k<=forest::MAXF);
 }
 void train(int trees,int nr){
  data.reserve(6200000);
  for(auto&v:occ)if(v.size()){
   Counts cnt(v.size());cnt.build(*this,v);if(cnt.ys.size()<=2)continue;
   mt19937 gen(v.size()*729+v[0].s);VI group[NFOLD];
   for(auto&e:v)group[e.fold].push_back(e.y);
   for(auto&g:group)shuffle(g.begin(),g.end(),gen);
   for(auto&e:v){
    int neg=group[e.fold].back();group[e.fold].pop_back();
    if(cnt.total.block[e.fold]<2)continue;
    Pattern p;auto&x=z.tx[e.s];p.make(z,x,e.i);
    data.emplace_back();auto&r=data.back();r.y=1;
    if(cats.empty())features<true>(x,e.i,e.y,cnt,e.fold,p,r);else features(x,e.i,e.y,cnt,e.fold,p,r);
    if(neg==e.y)data.push_back(r);else{data.emplace_back();features(x,e.i,neg,cnt,e.fold,p,data.back());}
    data.back().y=0;
   }
  }
  msg("lex context",data.size(),cats.size());rf.fit(data,cats,59439,trees,nr,18);vector<Row>().swap(data);
 }
 void predict(const VV&x,string file){
  Results res(x.size());for(auto&v:query)v.clear();
  for(int s=0;s<(int)x.size();s++){
   res[s].resize(x[s].size());for(int i=0;i<(int)x[s].size();i++)query[x[s][i]].push_back({s,i});
  }
  long n=0;double sum=0,sqr=0;
  #pragma omp parallel for schedule(dynamic,3) reduction(+:n,sum,sqr)
  for(int w=0;w<(int)query.size();w++)if(query[w].size()&&occ[w].size()){
   Counts cnt(occ[w].size());cnt.build(*this,occ[w]);if(cnt.ys.size()<=2)continue;
   vector<pair<int,int>> lab;
   for(int i=0;i<cnt.index.m;i++)if(cnt.index.keys[i]){
    int y=cnt.index.keys[i]-1;
    int c=cnt.ys[cnt.index.values[i]].all;
    if(c>=max(2,cnt.total.all/1300))lab.emplace_back(-c,y);
   }
   sort(lab.begin(),lab.end());if(lab.size()>42)lab.resize(42);
   for(auto o:query[w]){
    Pattern p;p.make(z,x[o.s],o.i);auto&dest=res[o.s][o.i];
    for(auto [t,y]:lab){
     Row r;features(x[o.s],o.i,y,cnt,-1,p,r);float u=rf.predict(r);
     float score=logf((u+.01f)/(1.01f-u));
     if(abs(score)>.015f)dest.emplace_back(y,score);
     n++;sum+=score;sqr+=score*score;
    }
   }
  }
  ofstream out(file,ios::binary);
  for(auto&s:res)for(auto&v:s){int n=v.size();out.write((char*)&n,4);for(auto&p:v)out.write((char*)&p,8);}
  msg(file,n,sum/n,sqrt(sqr/n));
 }
};
}
int main(int argc,char**argv){
 Corpus z;z.load();cx::Model m(z);m.train(argc>1?atoi(argv[1]):20,argc>2?atoi(argv[2]):1250000);
 m.predict(z.dev,"dev.ctx");m.predict(z.test,"test.ctx");
}
