#pragma once
#include <bits/stdc++.h>
#include <omp.h>
#include <fftw3.h>
using namespace std;
using vi=vector<int>; using vf=vector<float>;
const float pi=M_PI;
struct Rng {
 uint64_t s;
 Rng(uint64_t seed=123):s(seed*19374019+486193) {for(int i=0;i<5;i++)gen();}
 uint32_t gen(){ s^=s<<13; s^=s>>7; s^=s<<17; return s>>16; }
 int operator()(int n){return uint64_t(gen())*n>>32;}
 float fr(){return float(gen()>>8)*(1.f/16777216);}
};
template<class T> inline T sq(T v){return v*v;}
inline float cl(float x,float a=0,float b=1){return max(a,min(b,x));}
inline float lg(float x){return logf(x+1.e-12f);}
inline float l2(float x){return log2f(x+1.e-12f);}
double now0=omp_get_wtime(),last=now0;
void timeit(string name){double t=omp_get_wtime(); cerr<<fixed<<setprecision(2)<<name<<" ("<<(t-last)<<" s, total "<<(t-now0)<<" s)"<<endl;last=t;}
struct Metric{
 double x=0,y=0,xx=0,w=0;
 void add(double v,double wt=1){w+=wt;x+=v*wt;xx+=v*v*wt;}
 double avg(){return x/(w+1e-12);}
 double sd(){return sqrt(max(0.,xx/(w+1e-12)-sq(avg())));}
};
struct Stats {
 map<string,Metric> val;
 void add(const string& key,double v,double wt=1){val[key].add(v,wt);}
 void merge(const Stats &st){ for(auto &p:st.val){auto &a=val[p.first];a.x+=p.second.x;a.xx+=p.second.xx;a.w+=p.second.w;} }
 void print(){ for(auto &p:val){auto &a=p.second;cerr<<p.first<<": "<<fixed<<setprecision(4)<<a.avg()<<" +- "<<a.sd()<<" (w "<<setprecision(0)<<a.w<<")  ";} cerr<<"\n"; }
};
// homogeneous examples with variable numbers of features
struct Feat {
 float v[768]; int n=0;
 void add(float a){v[n++]=a;}
 template<class...Args> void add(float a, Args... next){v[n++]=a;add(next...);}
};
struct Data {
 vf X,Y,W;
 int size() const{return (int)Y.size();}
 int dim() const{return X.size()/max(1,size());}
 void add(const Feat &f,float y,float w=1){
  assert(f.n<=768&&(size()==0||dim()==f.n));X.insert(X.end(),f.v,f.v+f.n);Y.push_back(y);W.push_back(w);
 }
 void append(const Data& d){X.insert(X.end(),d.X.begin(),d.X.end());Y.insert(Y.end(),d.Y.begin(),d.Y.end());W.insert(W.end(),d.W.begin(),d.W.end());}
 void clear(){*this=Data();}
};
// Randomized regression forest with quantile-binned feature histograms
struct Node {
 int off=0; unsigned short feature=0; unsigned short aux=0; float cut,val;
};
struct BinData {
 const Data &d;
 int m,n;vector<unsigned char>X;
 vf cuts;
 static const int B=128;
 BinData(const Data &d):d(d),m(d.dim()),n(d.size()),X(size_t(m)*n),cuts(B*m){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<m;i++){
   Rng r(i+888);vf vs(4096);for(float &v:vs)v=d.X[size_t(r(n))*m+i];sort(vs.begin(),vs.end());
   for(int j=0;j<B-1;j++){int k=32*(j+1);cuts[i*B+j]=.5f*(vs[k-1]+vs[k]);}
   cuts[i*B+B-1]=1e25f;
  }
  #pragma omp parallel for schedule(static)
  for(int i=0;i<n;i++)for(int j=0;j<m;j++){
   float v=d.X[size_t(i)*m+j];auto c=cuts.data()+B*j;
   int a=0; for(int b=B/2;b;b/=2) a+= (c[a+b-1]<v)*b;
   X[size_t(i)*m+j]=a;
  }
 }
};
struct TrainOpt{int trees=24, perTree=150000, mtry=14, depth=18, leaf=22, maxscan=1400;float minvar=0.00002f;};
struct Grow {
 const BinData &D; const TrainOpt &p;
 Rng r;vector<Node>& nodes;
 vf gain;
 struct Row {int i;float yw,w;};
 vector<Row> rows,tmp;
 vi ind;
 Grow(const BinData &D,const TrainOpt&p,Rng r,vector<Node>&nodes):D(D),p(p),r(r),nodes(nodes),gain(D.m),ind(D.m){iota(ind.begin(),ind.end(),0);}
 void fit(){
  int n=min(p.perTree,D.n); rows.resize(n);tmp.resize(p.maxscan);
  vi ix(D.n);iota(ix.begin(),ix.end(),0);
  for(int i=0;i<n;i++){
   int u=r(D.n-i)+i;int a=ix[u];ix[u]=ix[i];
   float w=D.d.W[a];rows[i]={a,D.d.Y[a]*w,w};
  }
  nodes.reserve(min(n*3/p.leaf,100000));nodes.resize(1);split(0,0,n,0);
 }
 void split(int k,int start,int end,int depth){
  auto rows0=rows.data()+start;int n=end-start;
  double sw=0,sy=0,syy=0;
  for(int j=0;j<n;j++){auto a=rows0[j];sw+=a.w;sy+=a.yw;syy+=a.yw*D.d.Y[a.i];}
  nodes[k].val=sy/(sw+1.e-12);
  if(depth>=p.depth||n<2*p.leaf||syy-sy*sy/(sw+1e-12)<p.minvar*sw)return;
  Row *sample=rows0;
  int ns=min(n,p.maxscan);
  float total=sw,sum=sy;
  if(ns<n){sample=tmp.data();total=sum=0;for(int j=0;j<ns;j++){
   Row a=rows0[r(n)];total+=a.w;sum+=a.yw;sample[j]=a;
  }}
  float best=0;int bi=-1,bc=-1,m=D.m;
  int minc=max(2,p.leaf*ns/n);
  float mean=sum/(total+1.e-12f);
  constexpr int B=BinData::B;
  for(int h=0;h<min(m,p.mtry);h++){
   int uh=r(m-h)+h;int feat=ind[uh];swap(ind[h],ind[uh]);
   float wt[B]={},yt[B]={};int count[B]={};
   int lo=B,hi=0;
   auto X=D.X.data()+feat;
   for(int j=0;j<ns;j++){
    Row a=sample[j];int val=X[size_t(a.i)*m];
    wt[val]+=a.w;yt[val]+=a.yw;count[val]++;
    lo=min(lo,val);hi=max(hi,val);
   }
   float y=0,w=0; int c=0;
   for(int b=lo;b<hi;b++)if(count[b]){
    c+=count[b];w+=wt[b];y+=yt[b];
    if(c<minc||c>ns-minc||w>=total||w<=0)continue;
    float g=sq(y-mean*w)/(w*(total-w));
    if(g>best){bi=feat;bc=b;best=g;}
   }
  }
  if(bi<0||best<=p.minvar*0.01f)return;
  auto X=D.X.data()+bi;
  int left=0,right=n-1;
  while(left<=right){
   if(X[size_t(rows0[left].i)*m]<=bc)left++;
   else swap(rows0[left],rows0[right--]);
  }
  if(left<=1||left>=n-1)return;
  gain[bi]+=best*sw;
  int off=nodes.size();nodes[k].off=off;nodes[k].feature=bi;nodes[k].cut=D.cuts[bi*B+bc];
  nodes.resize(off+2);split(off,start,start+left,depth+1);split(off+1,start+left,end,depth+1);
 }
};
struct Forest {
 vector<vector<Node>> trees; int m=0;
 void fit(Data &d,TrainOpt p,unsigned seed=1){
  m=d.dim();cerr<<"fit "<<d.size()<<" x "<<m<<", "<<p.trees<<" trees\n";
  BinData D(d);vf().swap(d.X);
  trees.resize(p.trees);vf gain(m);
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<p.trees;i++){
   trees[i].clear();Grow g(D,p,Rng(seed*4721+i*123),trees[i]);g.fit();
   #pragma omp critical
   for(int j=0;j<m;j++)gain[j]+=g.gain[j];
  }
  d.clear();vi idx(m);iota(idx.begin(),idx.end(),0);sort(idx.begin(),idx.end(),[&](int i,int j){return gain[i]>gain[j];});
  float s=accumulate(gain.begin(),gain.end(),0.f);
  cerr<<"nodes "<<trees[0].size()<<", features ";for(int j=0;j<min(m,14);j++)cerr<<idx[j]<<":"<<round(1000*gain[idx[j]]/s)<<" ";cerr<<"\n";
 }
 float operator()(const Feat &x) const{
  assert(x.n==m);float res=0;
  for(auto &t:trees){auto q=t.data(),z=q;while(z->off)z=q+z->off+int(x.v[z->feature]>z->cut);res+=z->val;}
  return res/trees.size();
 }
};
