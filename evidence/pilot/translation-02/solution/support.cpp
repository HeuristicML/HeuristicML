#include "defs.h"
#include "forest.h"
// Global lexical model. Predict English word presence in a translation
// from out-of-sample cooccurrence, alignment and collocation statistics.
namespace glx {
using forest::Row;
struct Summary{
 float hi=-1e5,second=-1e5,lo=1e5,lift=0,positive=0,wsum=0,raw=0,best=0;
 int count=0,n=0,k=0;
 void add(int N,int C,float p,float inv){
  float pr=(C+p*5)/(N+5);
  float r=logf(pr*inv);
  float q=r*min(.999f,C*.30f+.35f);
  if(q>hi){second=hi;hi=q;n=N;k=C;best=pr;}else second=max(second,q);
  lo=min(lo,r);count++;lift+=r;positive+=max(r,0.f);wsum+=C;raw+=pr;
 }
};
struct Predictors{
 struct Pat{int g,f,n;};
 vector<Pat> pats;
 void clear(){pats.clear();}
};
struct Statistics{
 const Corpus&z;int wn,ns=0;
 Map pairs,keys,links;
 VI occ,fy,fx,ly,lx,caty,catx,tran;
 vector<VI> candidates;
 VI common;
 vector<float> logN;
 Statistics(const Corpus&z):z(z),wn(z.en.n()),pairs(1<<28),keys(1<<24),links(1<<21),fy(wn),fx(z.de.n()),ly(wn),lx(z.de.n()),caty(wn),catx(z.de.n()),tran(z.de.n()),candidates(z.de.n()){
  occ.push_back(0);logN.resize(300001);for(int i=0;i<(int)logN.size();i++)logN[i]=log1pf(i);
  for(int i=3;i<z.de.n();i++){
   auto p=z.en.ids.find(z.de.word[i]);if(p!=z.en.ids.end())tran[i]=p->second;
  }
 }
 template<class Fn>void patterns(const VI&x,Fn fn)const{
  int n=x.size();
  auto w=[&](int j){return j<0?1:j>=n?2:x[j];};
  auto c=[&](int j){return z.dc[w(j)];};
  for(int j=-1;j<n;j++){
   if(j>=0)fn(0,fold(0,w(j)));
   u64 h=fold(0,w(j));for(int k=j+1;k<=min(n,j+3);k++){h=fold(h,w(k));fn(1,h);}
   if(j>=0){
    for(int k=j+2;k<=min(n-1,j+4);k++)fn(2,fold(0xb13ce903^w(j),w(k)));
    fn(3,fold(0x11300000+c(j-1),w(j)));fn(3,fold(0xac554000+c(j+1),w(j)));
    fn(4,fold(0xb174a9c,((c(j-1)*100+c(j))*100+c(j+1))));
   }
  }
 }
 void build(const VI&data){
  ns=data.size();
  for(int s:data){
   auto&x=z.tx[s];auto&y=z.ty[s];
   for(int a:x)fx[a]++;
   patterns(x,[&](int j,u64 h){int&i=keys[h];if(!i)i=occ.size(),occ.push_back(0);occ[i]++;});
   VI seen(y.size());
   for(auto [i,j]:z.al[s]){links[keypair(x[i],y[j])]++;lx[x[i]]++;ly[y[j]]++;seen[j]++;}
   for(int j=0;j<(int)y.size();j++)if(!seen[j]){links[y[j]]++;lx[0]++;ly[y[j]]++;}
  }
  msg("patterns",occ.size());
  for(int s:data){
   auto&x=z.tx[s];VI y=z.ty[s];sort(y.begin(),y.end());y.erase(unique(y.begin(),y.end()),y.end());
   for(int a:y)fy[a]++;
   patterns(x,[&](int j,u64 h){
    int i=keys.get(h);if(j&&occ[i]<4)return;
    for(int a:y)pairs[keypair(i,a)]++;
   });
  }
  msg("coocc",pairs.n,links.n);
  VI order(wn);iota(order.begin(),order.end(),0);sort(order.begin(),order.end(),[&](int a,int b){return fy[a]>fy[b];});
  common=VI(order.begin(),order.begin()+142);
  for(int j=0;j<220;j++)caty[order[j]]=j+1;
  order.resize(fx.size());iota(order.begin(),order.end(),0);sort(order.begin(),order.end(),[&](int a,int b){return fx[a]>fx[b];});
  for(int j=0;j<220;j++)catx[order[j]]=j+1;
  for(int i=0;i<links.m;i++)if(links.keys[i]){
   int a=links.keys[i]>>32,b=(u32)links.keys[i];if(!a)continue;
   if(links.values[i]*600>fx[a])candidates[a].push_back(b);
  }
  for(int a=0;a<(int)fx.size();a++){
   auto&v=candidates[a];if(v.size()>48){
    sort(v.begin(),v.end(),[&](int b,int c){return links.get(keypair(a,b))>links.get(keypair(a,c));});v.resize(48);
   }
   if(tran[a])v.push_back(tran[a]);
  }
 }
 VI sample(const VI&x,Predictors&p)const{
  VI out=common;for(int w:x)out.insert(out.end(),candidates[w].begin(),candidates[w].end());
  sort(out.begin(),out.end());out.erase(unique(out.begin(),out.end()),out.end());
  p.clear();patterns(x,[&](int g,u64 h){int a=keys.get(h);int n=occ[a];if(n>=1&&(!g||n>=4))p.pats.push_back({g,a,n});});return out;
 }
 void row(const VI&x,const Predictors&pat,int y,Row&r,VI*schema=nullptr)const{
  int k=0;
  auto num=[&](float f){r.x[k++]=clamp(int(f+.5f),0,255);if(schema)schema->push_back(0);};
  auto cat=[&](int c){r.x[k++]=c;if(schema)schema->push_back(1);};
  auto count=[&](int n){num(logN[min(n,300000)]*19);};
  auto logp=[&](float p){num(-20*logf(p+.000006f));};
  auto encode=[&](float v){num(103+v*18);};
  int n=x.size(),f=fy[y];float p=(f+.3f)/(ns+1.f),inv=1.f/p;
  num(n);count(f);count(ly[y]);cat(caty[y]);cat(z.ec[y]);
  int nu=links.get(y);count(nu);logp(float(nu)/max(1,ly[y]));
  float m=0,best=0,b2=0,back=0,rr=0,total=0,notpr=1;
  int jmax=-1,c=0,hit=0,copy=0;
  for(int j=0;j<n;j++){
   int a=x[j];int t=links.get(keypair(a,y));
   if(tran[a]==y)copy++;
   if(!t)continue;
   hit++;float q=float(t)/lx[a];float h=float(t)/ly[y];
   if(q>best)jmax=j,b2=best,best=q,c=t;else b2=max(q,b2);
   back=max(back,h);rr+=h;total+=q;notpr*=1-q;
  }
  num(hit);num(copy);count(c);logp(best);logp(b2);logp(back);logp(total);logp(rr);num(total*120);num(notpr*255);
  float g=total+2.f*nu/lx[0];encode(logf((g+.000002f)*inv));logp(g);
  int a=jmax<0?0:x[jmax];cat(z.dc[a]);cat(catx[a]);count(fx[a]);num(jmax+1);num(jmax<0?0:n-jmax);
  auto w=[&](int j){return j<0?1:j>=n?2:x[j];};
  cat(z.dc[w(jmax-1)]);cat(z.dc[w(jmax+1)]);cat(catx[w(jmax-1)]);cat(catx[w(jmax+1)]);
  Summary sums[5];
  for(auto pat:pat.pats){int t=pairs.get(keypair(pat.f,y));sums[pat.g].add(pat.n,t,p,inv);}
  for(auto&q:sums){
   num(q.count);encode(q.hi);encode(q.second);encode(q.lo);count(q.n);count(q.k);
   logp(q.best);num(q.best*255);encode(q.lift*.1f);encode(q.positive*.22f);encode(q.lift/max(1,q.count)*2);
   count(q.wsum);logp(q.raw/max(1,q.count));
  }
  if(schema)assert(k<=forest::MAXF);
 }
};
struct Global{
 const Corpus&z;forest::Forest rf;
 Global(const Corpus&z):z(z){}
 void train(int nr,int trees){
  VI order(z.tx.size());iota(order.begin(),order.end(),0);mt19937 gen(33157);shuffle(order.begin(),order.end(),gen);
  Statistics m(z);m.build(VI(order.begin()+nr,order.end()));
  vector<vector<Row>> rows(nr);VI cats;
  #pragma omp parallel for schedule(dynamic,16)
  for(int i=0;i<nr;i++){
   int s=order[i];auto&x=z.tx[s];auto&y=z.ty[s];Predictors p;VI ys=m.sample(x,p);auto&v=rows[i];v.reserve(ys.size());
   for(int a:ys){v.emplace_back();m.row(x,p,a,v.back(),i==0&&v.size()==1?&cats:nullptr);v.back().y=find(y.begin(),y.end(),a)!=y.end();}
  }
  vector<Row>data;int tot=0;for(auto&v:rows)tot+=v.size();data.reserve(tot);for(auto&v:rows){data.insert(data.end(),v.begin(),v.end());vector<Row>().swap(v);}
  msg("global",data.size(),cats.size());rf.fit(data,cats,7189,trees,1250000,18);
 }
 void predict(const Statistics&m,const VV&data,string file){
  vector<vector<pair<int,float>>> out(data.size());double avg=0;
  #pragma omp parallel for schedule(dynamic,8) reduction(+:avg)
  for(int i=0;i<(int)data.size();i++){
   auto&x=data[i];Predictors p;auto cand=m.sample(x,p);Row r;
   for(int y:cand){m.row(x,p,y,r);float pr=rf.predict(r);out[i].emplace_back(y,pr);avg+=pr;}
  }
  ofstream f(file,ios::binary);for(auto&v:out){int n=v.size();f.write((char*)&n,4);f.write((char*)v.data(),8*n);}
  msg(file,avg/data.size());
 }
 void run(){
  Statistics m(z);VI idx(z.tx.size());iota(idx.begin(),idx.end(),0);m.build(idx);predict(m,z.dev,"dev.mass");predict(m,z.test,"test.mass");
 }
};
}
int main(int argc,char**argv){Corpus z;z.load();glx::Global model(z);model.train(argc>1?atoi(argv[1]):18000,argc>2?atoi(argv[2]):22);model.run();}
