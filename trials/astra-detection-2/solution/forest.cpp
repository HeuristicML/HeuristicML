#include "util.h"
#include <omp.h>
namespace rf {
using U=unsigned char;
// Histogram random forest. Sample training groups (images) and downsample background.
struct Data {
 int n,d;const U *x;const float *y;const int *group;int groups;
};
struct Config {
 int mtry,depth,leaf;
 float subsample,bg,weight,center,width;
 int bins;
};
struct Row {
 const U *x;
 int y;
};
struct Node {
 int col=-1,t=0,other=0;
 float pred=0;
};
struct Tree {
 vector<Node> nodes;
 vector<U> oob;
 mt19937 rng;
 float random(){return float(rng()>>8)*(1.f/(1<<24));}
 int rand(int n){return int((uint64_t(rng())*n)>>32);}
 vector<int> features;
 Config cfg;
 float bg,wt;
 void grow(Row *p,int n,int m,int depth){
   int id=nodes.size();nodes.emplace_back();
   nodes[id].pred=(m+.25f)*bg/(m*bg+(n-m)+2.f*bg);
   int leaf=cfg.leaf;
   if(depth>=cfg.depth || n<leaf*2 || m<=1 || n-m<=1)return;
   // weighted Gini split, randomized subset of columns
   int fc=-1,cut=-1;
   float best=(m*wt)*(n-m)/(m*wt+n-m);
   int d=features.size();
   EACH(k,min(d,cfg.mtry)){
    int j=k+rand(d-k);swap(features[k],features[j]);
    int col=features[k];
    int hist[256][2]={};
    EACH(i,n){hist[p[i].x[col]][p[i].y]++;}
    int lm=0,l=0;
    int every=cfg.bins>0?max(1,256/cfg.bins):1;
    for(int t=0;t<255;t++){
     int u=hist[t][0],v=hist[t][1];l+=u+v;lm+=v;
     if(l<leaf || !(u+v))continue;
     if(n-l<leaf)break;
     if(every>1 && (rand(every)!=0))continue;
     int rm=m-lm,r=n-l;
     float z=(lm*wt)*(l-lm)/((wt-1)*lm+l)+(rm*wt)*(r-rm)/((wt-1)*rm+r);
     if(z<best){best=z;fc=col;cut=t;}
    }
   }
   if(fc<0)return;
   int l=0,lm=0;
   for(int i=0;i<n;i++)if(p[i].x[fc]<=cut){lm+=p[i].y;swap(p[l++],p[i]);}
   nodes[id].col=fc;nodes[id].t=cut;
   grow(p,l,lm,depth+1);
   nodes[id].other=nodes.size();
   grow(p+l,n-l,m-lm,depth+1);
 }
 void fit(const Data &d,const Config &c,int seed){
   rng.seed(seed);cfg=c;
   features.resize(d.d);iota(features.begin(),features.end(),0);
   float thr=c.center+c.width*(random()-.5f);
   oob.resize(d.groups);for(auto &u:oob)u=random()>=c.subsample;
   bg=c.bg;wt=c.weight;
   vector<Row> rows;int m=0;
   rows.reserve(d.n/4);
   EACH(i,d.n){
     if(oob[d.group[i]] || d.y[i]<0)continue;
     int y=d.y[i]>=thr;
     if(y || random()<bg){rows.push_back({d.x+size_t(i)*d.d,y});m+=y;}
   }
   grow(rows.data(),rows.size(),m,0);
 }
 inline float predict(const U *p) const{
   int i=0;
   while(nodes[i].col>=0){const Node &q=nodes[i];i=p[q.col]<=q.t?i+1:q.other;}
   return nodes[i].pred;
 }
};
struct Forest {
 vector<Tree> ts;
 Forest(int k):ts(k){}
};
}
extern "C" void rfbin(int n,int d,const float *x,const float *cuts,rf::U *out){
 #pragma omp parallel for num_threads(4)
 for(int i=0;i<n;i++){
  EACH(j,d){
   const float *a=cuts+j*255;float v=x[size_t(i)*d+j];
   int z=0;
   for(int k=128;k>0;k/=2)z+=k*(a[z+k-1]<v);
   out[size_t(i)*d+j]=z;
  }
 }
}
extern "C" void *rffit(int n,int d,const rf::U *x,const float *y,int ng,const int *g,int k,int seed,int depth,int leaf,int mtry,float sample,float bg,float wt,float center,float width,int bins){
 rf::Config c{mtry,depth,leaf,sample,bg,wt,center,width,bins};
 rf::Data data{n,d,x,y,g,ng};
 auto *model=new rf::Forest(k);
 #pragma omp parallel for num_threads(4) schedule(dynamic,1)
 for(int i=0;i<k;i++)model->ts[i].fit(data,c,seed+i*3751);
 return model;
}
extern "C" void rfpred(const rf::Forest *model,int n,int d,const rf::U *x,const int *g,float *out){
 const int bs=2048;
 #pragma omp parallel for num_threads(4) schedule(dynamic,1)
 for(int start=0;start<n;start+=bs){
  int m=min(bs,n-start);float a[bs]={};int den[bs]={};
  for(auto &tree:model->ts){
   EACH(i,m)if(!g || tree.oob[g[i+start]]){
    a[i]+=tree.predict(x+size_t(start+i)*d);den[i]++;
   }
  }
  EACH(i,m)out[start+i]=a[i]/max(1,den[i]);
 }
}
extern "C" void rffree(rf::Forest *f){delete f;}
