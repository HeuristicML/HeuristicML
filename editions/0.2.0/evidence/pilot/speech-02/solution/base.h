#pragma once
#include <bits/stdc++.h>
#include <omp.h>
#include <immintrin.h>
#include <fftw3.h>
using namespace std;
namespace fs=std::filesystem;
using U=uint32_t; using UL=uint64_t; using UC=uint8_t; using VF=vector<float>; using VI=vector<int>;
using Z=complex<float>;
const float pi=3.14159265358979323846f, twopi=pi*2;
template<class T> inline T sq(T x){return x*x;}
inline float clip(float x,float lo=0,float hi=1){return min(hi,max(lo,x));}
inline float pos(float x){return max(x,0.f);}
inline float mn(float a,float b){return min(a,b)/(1e-8f+max(a,b));}
inline float db(float x){return logf(x+1.e-12f)*(10.f/logf(10.f));}
inline float sigm(float x){return 1/(1+expf(-x));}
inline float logit(float x){return logf((x+1.e-5f)/(1.00001f-x));}
inline float unit(float x){return x;}
inline Z unit(Z z){return z/sqrtf(norm(z)+1.e-20f);}
inline Z cis(float x){return {cosf(x),sinf(x)};}
inline int env(const char* k,int d){const char *v=getenv(k);return v?atoi(v):d;}
inline float envf(const char* k,float d){const char *v=getenv(k);return v?atof(v):d;}
const int NTH=4;
struct Rng {
 UL x; Rng(UL seed=1234567):x(seed+159757001ULL){gen();gen();}
 inline U gen(){x^=x<<13; x^=x>>7; x^=x<<17;return x>>32;}
 inline U rn(U n){return (UL(gen())*n)>>32;}
 inline float unif(){return int(gen()>>8)*(1.f/(1<<24));}
 inline bool prob(float f){return unif()<f;}
};
const double baseTime=omp_get_wtime();
double clk(){return omp_get_wtime()-baseTime;}
string fmt(const char *f,...){va_list ap;va_start(ap,f);char buf[2048];vsnprintf(buf,2048,f,ap);va_end(ap);return buf;}
void pr(const char *f,...){va_list ap;va_start(ap,f);fprintf(stderr,"[%7.2f] ",clk());vfprintf(stderr,f,ap);fprintf(stderr,"\n");va_end(ap);}
string testroot=getenv("TEST_DIR")?getenv("TEST_DIR"):"/data/test";
struct File {
 string root,id;int index=0;
 string path(string s)const{return root+"/"+s+"/"+id;}
};
vector<File> files(string root,int seed=0){
 vector<File> v;
 if(seed>=0){
  ifstream in(root+"/ids.csv"); string s;getline(in,s);
  while(getline(in,s)){
   istringstream ss(s); File f{root}; getline(ss,f.id,',');if(f.id.empty())continue;
    v.push_back(f);
  }
  if(seed)shuffle(v.begin(),v.end(),mt19937(seed));
 }else{
  for(auto &p:fs::directory_iterator(root+"/input"))if(p.path().extension()==".wav")v.push_back({root,p.path().filename().string()});
 }
 if(seed>=0)for(int i=0;i<(int)v.size();i++) v[i].index=i;
 return v;
}
VF readwav(const string& path){
 FILE *fp=fopen(path.c_str(),"rb");if(!fp)throw runtime_error(path);
 // standard 8k mono PCM16
 fseek(fp,12,SEEK_SET); U h[2];
 while(fread(h,4,2,fp)==2){if(h[0]==0x61746164)break;fseek(fp,(h[1]+1)&~1,SEEK_CUR);}
 vector<int16_t> q(h[1]/2); auto n=fread(q.data(),2,q.size(),fp);fclose(fp);
 VF x(q.begin(),q.begin()+n);for(float &f:x)f*=1.f/32768;return x;
}
struct Wave {
 File file;VF x,r[2];int len;float scale;
 Wave(const File& f,bool ref):file(f){x=readwav(f.path("input"));len=x.size();
 double v=1.e-14;for(float e:x)v+=e*e;scale=sqrt(len/v);for(float&e:x)e*=scale;
 if(ref)for(int j=0;j<2;j++){r[j]=readwav(f.path(j?"s2":"s1"));for(float&e:r[j])e*=scale;}}
 void save(VF& a){
  for(int i=0;i<len;i++){uint32_t b;memcpy(&b,&a[i],4);if((b&0x7f800000)==0x7f800000)a[i]=.5f*x[i];}
  FILE *fp=fopen(("/output/"+fs::path(file.id).stem().string()+".f32").c_str(),"wb");
 if(!fp)throw runtime_error("output file");
 for(int j=0;j<2;j++){VF y(len);for(int i=0;i<len;i++)y[i]=(j?x[i]-a[i]:a[i])/scale;fwrite(y.data(),4,len,fp);}fclose(fp);}
};
// Data and randomized regression forests
const int DMAX=2048;
struct Feat {
 int n=0;float v[DMAX];
 template<class ...F> inline void operator()(F...x){((v[n++]=float(x)),...);}
 void put(int m,const float* p){memcpy(v+n,p,4*m);n+=m;}
};
struct Rows {
 int d=0; VF y,y2; vector<unique_ptr<float[]>> X;
 static const int SHIFT=10, SZ=1<<SHIFT;
 int size()const{return y.size();}
 void add(const Feat &x,float t){
  if(!d)d=x.n;assert(d==x.n&&d<=DMAX);
  if(!(size()&(SZ-1)))X.emplace_back(new float[SZ*d]);
  memcpy(X.back().get()+d*(size()&(SZ-1)),x.v,d*4);
  y.push_back(t);
 }
 float *operator[](int i){return X[i>>SHIFT].get()+d*(i&(SZ-1));}
 void clear(){X.clear();y.clear();d=0;}
};
struct Trainset {
 vector<Rows> rows;Trainset():rows(NTH){}
 void add(const Feat& x,float t){rows[omp_get_thread_num()].add(x,t);}
};
struct Matrix {
 int n=0,d=0;VF y,y2;vector<UC> Q;VF th;
 UC* col(int j){return Q.data()+UL(n)*j;}
 Matrix(Trainset &s){
  for(auto &r:s.rows){n+=r.size();d=max(d,r.d);y.insert(y.end(),r.y.begin(),r.y.end());y2.insert(y2.end(),r.y2.begin(),r.y2.end());}
  pr("Quantize %d x %d (target mean %.4f)",n,d,accumulate(y.begin(),y.end(),0.)/n);
  assert(n>0);Q.resize(UL(n)*d);th.resize(d*256);
  vector<float*> ptr(n);int k=0;for(auto&r:s.rows)for(int i=0;i<r.size();i++)ptr[k++]=r[i];
  #pragma omp parallel for schedule(dynamic)
  for(int j=0;j<d;j++){
   float *t=th.data()+256*j;
   int l=min(n,4096);VF v(l);Rng g(j+234);for(float &f:v)f=ptr[g.rn(n)][j];
   sort(v.begin(),v.end());
   // quantile thresholds with short and long tails, also handle ties
   VF w;float last=-1.e38f;
   for(int z=1;z<l;z++)if(v[z]>v[z-1] && (w.size()==0||z==l-1||z%(max(1,l/512))==0||v[z-1]==v[max(0,z-3)]||v[z]==v[min(l-1,z+2)])){
    float r=(v[z]+v[z-1])*.5f;if(r>=v[z])r=v[z-1];if(r>last){w.push_back(r);last=r;}
   }
   if(w.empty())w.push_back(v[0]);
   for(int q=0;q<255;q++)t[q]=w[(q*(w.size()-1)+127)/254];t[255]=1.e35f;
   UC *out=col(j);
   for(int i=0;i<n;i++){
    int q=0;float f=ptr[i][j];
    for(int b=128;b;b>>=1)q+=(f>t[q+b-1])*b;
    out[i]=q;
   }
  }
  for(auto&r:s.rows)r.clear();
 }
};
struct Node{int feat,idx; float cut,val;};
struct Grow {
 Matrix &m; Rng g;int dep,nt,leaf;vector<Node>&tree;
 struct Point{int id;float y;};vector<Point>a,tmp;
 vector<int> feat;vector<double> gain;
 Grow(Matrix &mm,int seed,int size,int h,int tries,int minleaf,vector<Node>&t):m(mm),g(seed),dep(h),nt(min(tries,m.d)),leaf(minleaf),tree(t){
  size=min(size,m.n);a.reserve(size);tmp.resize(size);VI p(m.n);iota(p.begin(),p.end(),0);
  for(int i=0;i<size;i++){int k=i+g.rn(m.n-i),j=p[k];p[k]=p[i];a.push_back({j,m.y[j]});}
  feat.resize(m.d);iota(feat.begin(),feat.end(),0);gain.resize(m.d);
  tree.reserve(size/leaf);tree.resize(1);grow(0,0,size,dep);
 }
 void grow(int u,int L,int R,int d){
  int n=R-L;Point*b=&a[L];float sum=0,ss=0;
  for(int i=0;i<n;i++){sum+=b[i].y;ss+=sq(b[i].y);}
  tree[u]={0,-1,0,sum/n}; if(!d||n<leaf*2||ss-sum*sum/n<1.e-5*n)return;
  int ns=n;
  if(n>3000)ns=min(n,2000+n/8);
  float mu=0;if(ns<n){for(int i=0;i<ns;i++)mu+=b[i].y;}else mu=sum;mu/=ns;
  int bf=-1,bc=0;float best=0;
  // histogram CART, random subset of features per node
  for(int it=0;it<nt;it++){
   int k=it+g.rn(m.d-it),f=feat[k];swap(feat[k],feat[it]);const UC *x=m.col(f);
   int c[256]={};float s[256]={};int shift=ns<120?3:(ns<400?2:(ns<900?1:0));
   for(int i=0;i<ns;i++){int v=x[b[i].id]>>shift;c[v]++;s[v]+=b[i].y;}
   int nc=0;float sm=0;
   for(int j=0;j<(255>>shift);j++)if(c[j]){
    nc+=c[j];sm+=s[j];if(ns-nc<leaf)break;if(nc<leaf)continue;
    float v=sq(sm-nc*mu)/(float(nc)*(ns-nc));
    if(v>best){best=v;bf=f;bc=((j+1)<<shift)-1;}
   }
  }
  if(bf<0)return;
  const UC*x=m.col(bf);int mid=0,r=n;
  for(int i=0;i<n;i++){int id=b[i].id;tmp[x[id]<=bc?mid++:--r]=b[i];}
  memcpy(b,tmp.data(),sizeof(Point)*n);
  int ch=tree.size();tree[u].feat=bf;tree[u].cut=m.th[bf*256+bc];tree[u].idx=ch;
  gain[bf]+=best*double(n);tree.resize(ch+2);
  grow(ch,L,L+mid,d-1);grow(ch+1,L+mid,R,d-1);
 }
};
struct RF {
 int d=0;vector<Node> t;VI roots;
 bool ok()const{return !roots.empty();}
 void train(Matrix&m,int B,int size,int dep,int nt,int leaf){
  d=m.d;
  pr("Growing %d trees, %d samples %dD %d vars leaf %d",B,size,dep,nt,leaf);
  vector<vector<Node>> forest(B);vector<double>g(d,0);
  #pragma omp parallel for schedule(dynamic)
  for(int b=0;b<B;b++){
   Grow a(m,39473+b*21377,size,dep,nt,leaf,forest[b]);
   #pragma omp critical
   {for(int i=0;i<d;i++)g[i]+=a.gain[i];}
  }
  t.clear();roots.clear();int ns=0;for(auto&v:forest)ns+=v.size();t.reserve(ns);
  for(auto &v:forest){int s=t.size();roots.push_back(s); for(auto n:v){if(n.idx>=0)n.idx+=s;t.push_back(n);} }
  VI ord(d);iota(ord.begin(),ord.end(),0);sort(ord.begin(),ord.end(),[&](int i,int j){return g[i]>g[j];});
  double sum=accumulate(g.begin(),g.end(),0.);string line;for(int i=0;i<min(d,16);i++)line+=fmt(" %d:%.2f",ord[i],g[ord[i]]*100/(sum+1.e-10));
  pr("Nodes %d. Gain %%:%s",ns,line.c_str());
 }
 struct Packed{int code;float field;};
 vector<Packed> z;
 void compact(){
#ifdef __AVX512F__
  if(t.size()>3900000||d>1023)return;
  // Place the upper levels of each tree close together.
  z.assign(t.size(),{});int b=0;
  for(int root:roots){
   vector<int> q{root};
   for(int i=0;i<(int)q.size();i++){
    auto &p=t[q[i]];
    if(p.idx<0)z[root+i]={0,p.val};
    else{
     z[root+i]={int(((root+q.size())<<10)|p.feat),p.cut};
     q.push_back(p.idx);q.push_back(p.idx+1);
    }
   }
   b+=q.size();
  }
  assert(b==t.size());
#endif
 }
#ifdef __AVX512F__
 inline float vector_pred(const float *x,int n)const{
  float s=0;int i=0;
  const void *A=&z[0].code,*B=&z[0].field;
  const __m512i low=_mm512_set1_epi32(1023);
  alignas(64) float w[16];
  for(;i<n;i+=16){
   __mmask16 mask=(1u<<min(n-i,16))-1;
   __m512i j=_mm512_maskz_loadu_epi32(mask,roots.data()+i);
   __m512 cuts;
   while(1){
    __m512i h=_mm512_i32gather_epi32(j,A,8);
    cuts=_mm512_i32gather_ps(j,B,8);
    mask=_mm512_cmpneq_epi32_mask(h,_mm512_setzero_si512());
    if(!mask)break;
    __m512 v=_mm512_i32gather_ps(_mm512_and_si512(h,low),x,4);
    __mmask16 cmp=_mm512_cmp_ps_mask(v,cuts,_CMP_GT_OQ);
    __m512i nxt=_mm512_srli_epi32(h,10);
    j=_mm512_mask_mov_epi32(j,mask,_mm512_mask_add_epi32(nxt,cmp,nxt,_mm512_set1_epi32(1)));
   }
   _mm512_store_ps(w,cuts);
   for(int r=0;r<min(n-i,16);r++)s+=w[r];
  }
  return s/n;
 }
#endif
 float pred(const Feat &a,int B=9999)const{
  int n=min(B,(int)roots.size());if(a.n!=d){fprintf(stderr,"size error: %d vs %d\n",a.n,d);abort();}
#ifdef __AVX512F__
  if(!z.empty())return vector_pred(a.v,n);
#endif
  const float*x=a.v;float s=0;const Node*y=t.data();
  // interleaved traversal
  int b=0;
  for(;b+7<n;b+=8){
   int v[8];memcpy(v,&roots[b],32);int more=1;while(more){more=0;
    #pragma GCC unroll 8
    for(int i=0;i<8;i++){const Node &p=y[v[i]];int w=p.idx+(x[p.feat]>p.cut);more|=p.idx+1;v[i]=p.idx<0?v[i]:w;}
   }
   for(int i=0;i<8;i++)s+=y[v[i]].val;
  }
  for(;b<n;b++){int k=roots[b];while(y[k].idx>=0)k=y[k].idx+int(x[y[k].feat]>y[k].cut);s+=y[k].val;}
  return s/n;
 }
};
