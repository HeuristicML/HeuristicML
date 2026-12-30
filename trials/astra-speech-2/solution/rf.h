#pragma once
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using RNG=mt19937;
static inline float sq(float a){return a*a;}
static inline float clip(float a,float l=0,float r=1){return max(l,min(a,r));}
static inline int ir(float a){return int(a+0.5f);}
static inline float uni(RNG&r){return r()*2.32830643654e-10f;}
static string env(string name,string def){const char* e=getenv(name.c_str());return e?string(e):def;}
static double opt(string name,double def){const char* e=getenv(name.c_str());return e?atof(e):def;}
const double time0=omp_get_wtime();
static inline double sec(){return omp_get_wtime()-time0;}

constexpr int NB=64,MAXF=320;
constexpr int NLIN=16;
using Reg=array<float,NLIN>;
static Reg lm_estimate(const vector<Reg>&z,const vector<float>&y,const int*idx,int n,float ridge){
 // Regression tree leaf: local multiple regression by a direct ridge solve
 double g[NLIN][NLIN+1]={};
 for(int i=0;i<n;i++){
  auto &a=z[idx[i]];
  for(int j=0;j<NLIN;j++){
   for(int k=0;k<NLIN;k++)g[j][k]+=a[j]*a[k];
   g[j][NLIN]+=a[j]*y[idx[i]];
  }
 }
 for(int j=0;j<NLIN;j++)g[j][j]+=(j==0?.001:1.)*ridge;
 Reg a;
 for(int j=0;j<NLIN;j++){
  double h=g[j][j];
  for(int i=j+1;i<NLIN;i++){
   double z=g[i][j]/h;for(int k=j+1;k<=NLIN;k++)g[i][k]-=z*g[j][k];
  }
 }
 for(int j=NLIN-1;j>=0;j--){double v=g[j][NLIN];for(int k=j+1;k<NLIN;k++)v-=a[k]*g[j][k];a[j]=v/g[j][j];}
 return a;
}
static inline float lmpred(const Reg&r,const Reg&z){float y=0;for(int j=0;j<NLIN;j++)y+=r[j]*z[j];return y;}
struct Feat {
 int n=0; uint8_t x[MAXF];
 inline void add(float a,float l=0,float r=1){x[n++]=int(clip((a-l)*(NB/(r-l)),0,NB-1));}
 // Roughly linear at low values, logarithmic for bigger values
 inline void pos(float a,float c){add(a/(c+a));}
 inline void sym(float a,float c){add(a/(c+fabs(a)),-1,1);}
};
struct Data {
 vector<Reg> z,zi;float ridge=1.5;
 vector<unsigned char> X; vector<float> y; int nf=0;
 void add(const Feat &f,float t){
  assert(f.n<=MAXF && (nf==0||nf==f.n)); nf=f.n;
  X.insert(X.end(),f.x,f.x+nf); y.push_back(t);
 }
 int size()const{return y.size();}
 void append(const Data &d){if(d.nf)nf=d.nf; X.insert(X.end(),d.X.begin(),d.X.end()); y.insert(y.end(),d.y.begin(),d.y.end());z.insert(z.end(),d.z.begin(),d.z.end());zi.insert(zi.end(),d.zi.begin(),d.zi.end());}
};
struct Node {uint16_t fid; uint8_t thr,leaf; union {int left;float value;};};
// CART with continuous targets, histogrammed features. At each internal
// node pick a subset of the inputs, exhaustively maximizing the reduction
// in within-node sum of squares over all legal thresholds for each one.
// Terminal estimators are means, or direct linear models for complex masks.
struct Tree {
 vector<Node> nodes;vector<Reg> beta;
 void setleaf(const Data&d,const vector<int>&idx,int b,int e,int ni,float val){
  nodes[ni].leaf=1;nodes[ni].value=val;
  if(!d.z.empty()){
   nodes[ni].fid=beta.size();beta.push_back(lm_estimate(d.z,d.y,idx.data()+b,e-b,d.ridge));
  }
 }
 void build(const Data& d,vector<int>& idx,int b,int e,int ni,int m,int leaf,int depth,RNG& rng,vector<double>& importance){
  int len=e-b;
  if(len<2*leaf||depth<=0){double sum=0; for(int j=b;j<e;j++)sum+=d.y[idx[j]];setleaf(d,idx,b,e,ni,sum/len);return;}
  int vars[MAXF];
  int hist[MAXF][NB]; float sums[MAXF][NB];
  bool use[MAXF]={};
  for(int k=0;k<m;k++){
   int u;do u=rng()%d.nf;while(use[u]);use[u]=1; vars[k]=u;
   memset(hist[k],0,sizeof(hist[k]));memset(sums[k],0,sizeof(sums[k]));
  }
  double total=0;
  for(int j=b;j<e;j++){
   int i=idx[j];const unsigned char *p=&d.X[(size_t)i*d.nf];float y=d.y[i];total+=y;
   if(j+16<e)__builtin_prefetch(&d.X[(size_t)idx[j+16]*d.nf]);
   for(int k=0;k<m;k++){int val=p[vars[k]]; hist[k][val]++; sums[k][val]+=y;}
  }
  int where=-1,bin=-1; double gain=1.e-8;
  for(int k=0;k<m;k++){
   int l=0;double ly=0;
   for(int r=0;r<NB-1;r++){
    l+=hist[k][r]; ly+=sums[k][r];
    if(l<leaf || l>len-leaf)continue;
    double diff=ly-total*(l*1./len);
    double g=diff*diff*len/(l*(double)(len-l));
    if(g>gain){where=vars[k];bin=r;gain=g;}
   }
  }
  if(where<0){setleaf(d,idx,b,e,ni,total/len);return;}
  importance[where]+=gain;
  int ch=nodes.size(); nodes[ni]={(uint16_t)where,(uint8_t)bin,0,ch};nodes.resize(ch+2);
  int mid=partition(idx.begin()+b,idx.begin()+e,[&](int i){return d.X[(size_t)i*d.nf+where]<=bin;})-idx.begin();
  build(d,idx,b,mid,ch,m,leaf,depth-1,rng,importance);
  build(d,idx,mid,e,ch+1,m,leaf,depth-1,rng,importance);
 }
};
struct RF {
 int nf=0;vector<Tree> trees;
 void fit(const Data &data,int nt,int subsample,int mtry,int leaf,int depth=18){
  nf=data.nf;int n=data.size();
  if(!n||!nt)abort();
  fprintf(stderr,"%.1f fitting on %d x %d, nt %d sub %d m %d leaf %d\n",sec(),n,nf,nt,subsample,mtry,leaf);
  trees.resize(nt);vector<double> imp(nf);
  #pragma omp parallel for schedule(dynamic,1)
  for(int k=0;k<nt;k++){
   vector<int> idx(n);iota(idx.begin(),idx.end(),0);RNG rng(20260217+k*4127);
   int cnt=min(int(.86*n),subsample);
   for(int i=0;i<cnt;i++){swap(idx[i],idx[i+rng()%(n-i)]);}idx.resize(cnt);
   sort(idx.begin(),idx.end());vector<double> ti(nf);
   auto &tree=trees[k];tree.nodes.resize(1);tree.build(data,idx,0,cnt,0,min(nf,mtry),leaf,depth,rng,ti);
   #pragma omp critical
   for(int f=0;f<nf;f++)imp[f]+=ti[f];
  }
  double total=accumulate(imp.begin(),imp.end(),0.0); int nn=0;for(auto&t:trees)nn+=t.nodes.size();
  fprintf(stderr,"%.1f nodes %d, top features: ",sec(),nn);
  for(int i=0;i<min(nf,18);i++){int j=max_element(imp.begin(),imp.end())-imp.begin();fprintf(stderr,"%d:%.1f ",j,100*imp[j]/total);imp[j]=-1;}
  fprintf(stderr,"\n");
 }
 inline float pred(const Feat &f,const Reg*z=nullptr)const{
  assert(f.n==nf);float s=0;
  int i=0;int n=trees.size();
#if UNROLL>0
  for(;i+UNROLL<=n;i+=UNROLL){
   const Node* root[UNROLL]; const Node*p[UNROLL];
   for(int k=0;k<UNROLL;k++)p[k]=root[k]=trees[i+k].nodes.data();
   int done;
   do{
    done=1;
    #pragma GCC unroll 8
    for(int k=0;k<UNROLL;k++){
     auto q=p[k];
     if(!q->leaf){p[k]=root[k]+q->left+(f.x[q->fid]>q->thr);done=0;}
    }
   }while(!done);
   if(z){for(int k=0;k<UNROLL;k++)s+=lmpred(trees[i+k].beta[p[k]->fid],*z);}
   else for(auto q:p)s+=q->value;
  }
#endif
  for(;i<n;i++){
   auto t=trees[i].nodes.data();auto p=t;while(!p->leaf)p=t+p->left+(f.x[p->fid]>p->thr);
   s+=z?lmpred(trees[i].beta[p->fid],*z):p->value;
  }
  return s/trees.size();
 }
 void save(const string&path)const{
  ofstream fp(path,ios::binary);int nt=trees.size();fp.write((char*)&nf,4).write((char*)&nt,4);
  for(auto &t:trees){int n=t.nodes.size();fp.write((char*)&n,4).write((char*)t.nodes.data(),n*sizeof(Node));}
  if(!trees[0].beta.empty())for(auto&t:trees){int n=t.beta.size();fp.write((char*)&n,4).write((char*)t.beta.data(),n*sizeof(Reg));}
  if(!fp)abort();
 }
 void load(const string&path){
  ifstream fp(path,ios::binary);if(!fp){cerr<<"cannot read "<<path<<endl;abort();}
  int nt;fp.read((char*)&nf,4).read((char*)&nt,4);trees.resize(nt);
  for(auto&t:trees){int n;fp.read((char*)&n,4); t.nodes.resize(n);fp.read((char*)t.nodes.data(),n*sizeof(Node));}if(!fp)abort();
  if(fp.peek()!=EOF)for(auto&t:trees){int n;fp.read((char*)&n,4);t.beta.resize(n);fp.read((char*)t.beta.data(),n*sizeof(Reg));if(!fp)abort();}
 }
};
