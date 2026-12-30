// Multi-response, histogram-based random forest.
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <random>
#include <numeric>
#include <cassert>
#include <omp.h>
namespace forest {
using std::min;using std::max;using std::vector;
using byte=unsigned char;
constexpr int K=8;
struct Row {
 int i;
 int cls; // class interval
 int y;
};
struct Hist {
 int h[K]; // 7 classes and sum
 inline void add(Row s){h[s.cls]++;h[K-1]+=s.y;}
};
struct Node {
 int feature,split,offset; // first child index, if no children=-(leaf+1)
};
struct Targets{ float v[K]; };
struct Tree {
 vector<Node> nodes;
 vector<Targets> leaves;
 int start;
};
struct Fit {
 int n,f,mtry,minleaf,maxdepth,nrandom; // 0 for optimal splits
 float varwt[7];
 std::mt19937 rng;
 vector<byte> cols; // subsample X, transposed
 vector<Row> rows,tmp;
 vector<int> features;
 vector<double> imp;
 Tree tr;
 int f_always=-1;
 Fit(int M,int F,int ntry,int leaf,int depth,int rnd,const float* weights,unsigned seed):n(M),f(F),mtry(ntry),minleaf(leaf),maxdepth(depth),nrandom(rnd),rng(seed),cols((size_t)M*F),rows(M),tmp(M),features(F),imp(F,0.){
  for(int j=0;j<7;j++)varwt[j]=weights[j];
  std::iota(features.begin(),features.end(),0);
 }
 // samples iid rows from a row-major array with label in last column
 void sample(const byte* db,int size){
  std::uniform_int_distribution<int> pick(0,size-1);
  byte classes[256]; for(int i=0;i<256;i++)classes[i]=(i>=16)+(i>=74)+(i>=133)+(i>=160)+(i>=181)+(i>=219);
  vector<byte> buf(f*256);int w=f+1;
  for(int k=0;k<n;k+=256){
   int len=min(n-k,256);
   for(int j=0;j<len;j++){
    int id=pick(rng);
    const byte* r=db+(size_t)id*w;
    std::copy(r,r+f,buf.data()+j*f);
    int y=r[f]; rows[k+j]={k+j,classes[y],y};
   }
   for(int l=0;l<f;l+=32){
    for(int j=0;j<len;j++){
     for(int i=l;i<min(f,l+32);i++) cols[(size_t)i*n+(k+j)]=buf[j*f+i];
    }
   }
  }
 }
 // relative reduction of sum of conditional variances, on 6 thresholds and the intensity
 void grow(int node,int lo,int hi,int depth,const Hist &total){
  int N=hi-lo;
  int cnt=0;float mean[7];bool pure=true;
  for(int i=0;i<6;i++){
    cnt+=total.h[i];mean[i]=float(N-cnt)/N;
    if(cnt>0&&cnt<N)pure=false;
  }
  mean[6]=float(total.h[7])/N;
  float best=0.f;int ib=-1,split=-1,nleft=0;Hist bleft;
  if(N>=2*minleaf && depth<maxdepth && !pure){
   for(int a=0;a<min(mtry,f)+(f_always>=0);a++){
    int col;
    if(a>=min(mtry,f))col=f_always;
    else{
     auto v=std::uniform_int_distribution<int>(a,f-1)(rng);std::swap(features[a],features[v]);col=features[a];
    }
    const byte* x=cols.data()+(size_t)col*n;
    Hist bins[256]={};
    for(int j=lo;j<hi;j++){ Row r=rows[j];bins[x[r.i]].add(r);}
    Hist left={};int prev=0;
    int cut=0,step=0;
    if(nrandom>0){step=max(1,(N-2*minleaf+1)/nrandom);cut=minleaf+rng()%step;}
    for(int j=0;j<255;j++){
     if(bins[j].h[7]==0&&bins[j].h[0]==0)continue;
     for(int k=0;k<K;k++)left.h[k]+=bins[j].h[k];
     int nl=0;for(int k=0;k<7;k++)nl+=left.h[k];
     if(nl>N-minleaf)break;
     if(nl<minleaf)continue;
     if(nrandom>0){if(nl<cut)continue;cut=nl+1+rng()%(step*2);}
     float obj=0.f;int run=nl;
     for(int k=0;k<6;k++){
      run-=left.h[k];float d=run-mean[k]*nl;obj+=varwt[k]*d*d;
     }
     float d=left.h[7]-mean[6]*nl;obj+=varwt[6]*d*d;
     float val=obj/(float(nl)*(N-nl));
     if(val>best)best=val,ib=col,split=j,nleft=nl,bleft=left;
    }
   }
  }
  if(ib<0){
   tr.nodes[node]={0,0,-(int)tr.leaves.size()-1};
   Targets out;
   for(int k=0;k<7;k++)out.v[k]=mean[k];out.v[7]=1.f;
   tr.leaves.push_back(out);return;
  }
  imp[ib]+=best*N;
  int child=tr.nodes.size();tr.nodes[node]={ib,split,child};tr.nodes.resize(child+2);
  const byte* x=cols.data()+(size_t)ib*n;
  int a=lo,b=lo+nleft;
  for(int j=lo;j<hi;j++){
   Row r=rows[j];if(x[r.i]<=split)rows[a++]=r;else tmp[b++]=r;
  }
  std::copy(tmp.begin()+lo+nleft,tmp.begin()+hi,rows.begin()+lo+nleft);
  Hist right;
  for(int k=0;k<K;k++)right.h[k]=total.h[k]-bleft.h[k];
  grow(child,lo,lo+nleft,depth+1,bleft); grow(child+1,lo+nleft,hi,depth+1,right);
 }
 void run(const byte* db,int size){
  sample(db,size);
  Hist all={};for(auto r:rows)all.add(r);
  tr.nodes.resize(1);grow(0,0,n,0,all);
 }
};
vector<Tree> trees;
}
extern "C" void fit(const unsigned char* db,int size,int f,int nt,int M,int ntry,int leaf,int depth,int nrandom,const float *weights,int seed,int threads,int always,double *importance){
 using namespace forest;
 trees.clear();trees.resize(nt);
 #pragma omp parallel for num_threads(threads) schedule(dynamic)
 for(int i=0;i<nt;i++){
   Fit model(M,f,ntry,leaf,depth,nrandom,weights,seed+i*13787);
   model.f_always=always;
   model.run(db,size);
   trees[i]=std::move(model.tr);
   std::copy(model.imp.begin(),model.imp.end(),importance+(size_t)i*f);
 }
}
extern "C" void pf(const unsigned char* X,int n,int f,float *dst,int trees_max){
 using namespace forest;
 int nt=trees.size();if(trees_max>0)nt=min(trees_max,nt);
 for(int a=0;a<n;a+=8192){
  int end=min(a+8192,n);
  std::fill(dst+a*K,dst+end*K,0.f);
  for(int t=0;t<nt;t++){
   auto node=trees[t].nodes.data();auto leaf=trees[t].leaves.data();
   for(int i=a;i<end;i++){
    auto x=X+(size_t)i*f;
    auto q=node;
    while(q->offset>0){ q=node+(q->offset+(x[q->feature]>q->split)); }
    auto v=leaf[-q->offset-1];
    for(int k=0;k<K;k++)dst[i*K+k]+=v.v[k];
   }
  }
  float scale=1.f/nt;for(int k=a*K;k<end*K;k++)dst[k]*=scale;
 }
}
