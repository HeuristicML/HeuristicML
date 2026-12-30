#include "base.h"
#include "morph.h"
namespace {
// Pre-index the sparse translation table once. A sentence stores a grid of offsets.
struct Pairs {
 vector<Str> idx;
 vector<U> head,val;
 size_t size()const{return val.size();}
 Pairs(const Text &a,const Text &b,size_t V){
  vector<Str> nbr(V);
  for(U l=0;l<a.size();l++) {
   auto& t=b[l];
   auto grow=[&](U w){auto& v=nbr[w];v.insert(v.end(),t.begin(),t.end());};
   grow(0);for(U w:a[l])grow(w);
  }
  head.resize(V+1);
  #pragma omp parallel for schedule(dynamic,32)
  for(U i=0;i<V;i++){
   auto& v=nbr[i];v.push_back(0);sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());
  }
  for(U i=0;i<V;i++)head[i+1]=head[i]+nbr[i].size();
  val.reserve(head.back());
  for(auto& v:nbr)val.insert(val.end(),v.begin(),v.end());
  nbr.clear();
  idx.resize(a.size());
  // compute offsets using inverted index by source type
  struct Row{U l,offset;};
  vector<vector<Row>> rows(V);size_t nn=0;
  for(U l=0;l<a.size();l++){
   U step=b[l].size()+1;
   idx[l].resize((a[l].size()+1)*step);nn+=idx[l].size();
   rows[0].push_back({l,0});
   for(U i=0;i<a[l].size();i++)rows[a[l][i]].push_back({l,(i+1)*step});
  }
  #pragma omp parallel
  {
   Str lookup(V);
   #pragma omp for schedule(dynamic,32)
   for(U i=0;i<V;i++){
    for(U z=head[i];z<head[i+1];z++)lookup[val[z]]=z;
    for(auto [l,k]:rows[i]){
     U* p=idx[l].data()+k;
     *p++=head[i];
     for(U j:b[l])*p++=lookup[j];
    }
   }
  }
  msg()<<"cooccurrences: "<<nn<<", types "<<val.size()<<"\n";
 }
};
#include "fert.h"
struct Jump {
 static constexpr int R=12;
 double jump[2*R+1]={},first[R+1]={},last[R+1]={};
 void setup(){
  for(int i=-R;i<=R;i++)jump[R+i]=.18*exp(-abs(i-1)*.62)+.65*(i==1);
  for(int i=0;i<=R;i++)first[i]=last[i]=exp(-.46*i);
 }
 int bucket(int d)const{return R+max(-R,min(d,R));}
 void update(const vector<Jump>& j){
  *this=Jump();
  for(auto& x:j){
   for(int i=0;i<=2*R;i++)jump[i]+=x.jump[i];
   for(int i=0;i<=R;i++)first[i]+=x.first[i],last[i]+=x.last[i];
  }
  auto norm=[](double* p,int n,int start){
   double z=accumulate(p,p+n,0.0);
   for(int i=0;i<n;i++)p[i]=(p[i]+1)/z;
   p[n-1]/=8;
   if(start)p[0]/=8;
  };
  norm(jump,2*R+1,1);norm(first,R+1,0);norm(last,R+1,0);
 }
 void fill(vector<float>& a,vector<float>& end,int n)const{
  a.resize((n+1)*(n+1)); end.resize(n+1);
  double z=0;
  end[0]=.02/n;
  for(int i=1;i<=n;i++)z+=(end[i]=last[min(n-i,R)]);
  for(int i=1;i<=n;i++)end[i]=.80*end[i]/z+.20/n;
  for(int i=0;i<=n;i++){
   float* p=a.data()+i*(n+1);p[0]=0;
   double sum=0;
   for(int k=1;k<=n;k++)sum+=(p[k]=i?jump[bucket(k-i)]:first[min(k-1,R)]);
   for(int k=1;k<=n;k++)p[k]=.92*p[k]/sum+.08/n;
  }
 }
};
// Forward-backward for HMM with jump from the last non-null position.
// The null emission leaves the state where it was.
struct Inference {
 vector<float> a,end,em,fwd,dp,b,v,tmp,posterior;
 void alloc(int n,int m){
  em.resize(n*m);fwd.resize(n*m);b.resize(n);v.resize(n);dp.resize(n);tmp.resize(n*n);posterior.resize(n*m);
 }
 void ibm(int n,int m,float p0,double tension){
  for(int j=1;j<m;j++){
   float* dst=posterior.data()+n*j;
   float z=dst[0]=em[n*j]*p0/(1-p0)*(n-1);
   float y=(j-.5f)/(m-1);
   for(int i=1;i<n;i++){
    float x=(i-.5f)/(n-1);
    z+=dst[i]=em[n*j+i]*(.04f+expf(-tension*abs(x-y)));
   }
   for(int i=0;i<n;i++)dst[i]/=z;
  }
 }
 void run(const Jump& par,Jump& counts,int n,int m,float p0){
  par.fill(a,end,n-1);
  fill(fwd.begin(),fwd.begin()+n,0);fwd[0]=1;
  for(int j=1;j<m;j++){
   const float* old=fwd.data()+(j-1)*n;
   const float* e=em.data()+j*n;
   float* now=fwd.data()+j*n;
   fill(now,now+n,0);
   for(int i=0;i<n;i++){
    const float* __restrict t=a.data()+i*n;
    float d=old[i];
    #pragma omp simd
    for(int k=0;k<n;k++)now[k]+=d*t[k];
   }
   float z=0;
   for(int i=0;i<n;i++)z+=now[i]=now[i]*e[i]+old[i]*e[0]*p0/(1-p0);
   for(int i=0;i<n;i++)now[i]/=z;
  }
  double z=0;
  for(int i=0;i<n;i++){
   b[i]=end[i];z+=end[i]*fwd[(m-1)*n+i];
  }
  for(int i=1;i<n;i++)counts.last[min(n-1-i,Jump::R)]+=b[i]*fwd[(m-1)*n+i]/z;
  fill(tmp.begin(),tmp.end(),0);
  for(int j=m-1;j>=1;j--){
   const float* old=fwd.data()+(j-1)*n;
   const float* e=em.data()+j*n;
   for(int k=0;k<n;k++)v[k]=e[k]*b[k];
   float null=e[0]*p0/(1-p0);
   float* post=posterior.data()+j*n;
   fill(post,post+n,0);
   // scale previous messages so sum_i old[i]*bprev[i] == 1
   float norm=0,pnull=0;
   for(int i=0;i<n;i++){
    const float* t=a.data()+i*n;
    float d=0;
    #pragma omp simd reduction(+:d)
    for(int k=0;k<n;k++)d+=t[k]*v[k];
    pnull+=old[i]*b[i]*null;
    norm+=old[i]*(dp[i]=d+b[i]*null);
   }
   float r=1.f/norm;
   for(int i=0;i<n;i++){
    const float* __restrict t=a.data()+i*n;
    float* __restrict u=tmp.data()+i*n;
    float d=old[i]*r;
    #pragma omp simd
    for(int k=0;k<n;k++){
     float x=t[k]*v[k]*d;
     u[k]+=x;post[k]+=x;
    }
    b[i]=dp[i]*r;
   }
   post[0]=pnull*r;
  }
  for(int k=1;k<n;k++)counts.first[min(k-1,Jump::R)]+=tmp[k];
  for(int i=1;i<n;i++)for(int k=1;k<n;k++)counts.jump[counts.bucket(k-i)]+=tmp[i*n+k];
 }
};
void direction(const Corpus& c,const Pairs& pairs,bool rev,Posts& out){
 int I=4,H=5;
 float pn=.09f;
 int V=pairs.head.size()-1;
 int T=omp_get_max_threads();
 vector<vector<float>> part(T,vector<float>(pairs.size()));
 vector<float> lex(pairs.size(),1.f);
 vector<Jump> stats(T);
 Jump param;param.setup();
 for(int i=1;i<V;i++){
  for(U z=pairs.head[i];z<pairs.head[i+1];z++)if((U)i==pairs.val[z])lex[z]=15;
 }
 for(int it=0;it<I+H;it++){
  bool last=(it==I+H-1);
  double sb=0,sn=0,s0=0;
  #pragma omp parallel reduction(+:sb,sn,s0)
  {
   int t=omp_get_thread_num();auto& ct=part[t];fill(ct.begin(),ct.end(),0);stats[t]=Jump();
   Inference q;
   #pragma omp for schedule(static)
   for(U l=0;l<c.src.size();l++){
    int nx=c.src[l].size()+1,ny=c.tgt[l].size()+1;
    int n=rev?ny:nx,m=rev?nx:ny;
    if(n<=1||m<=1)continue;
    auto& mat=pairs.idx[l];
    q.alloc(n,m);
    for(int i=0;i<n;i++)for(int j=1;j<m;j++)q.em[j*n+i]=lex[mat[rev?j*ny+i:i*ny+j]];
    if(it<I)q.ibm(n,m,.030f,it==0?5.f:3.8f);
    else q.run(param,stats[t],n,m,pn);
    for(int j=1;j<m;j++){
     float best=0;
     const float* row=q.posterior.data()+j*n;
     for(int i=0;i<n;i++){
      int z=rev?j*ny+i:i*ny+j;
      if(!last)ct[mat[z]]+=row[i];
      else (rev?out[l][z].f:out[l][z].e)=row[i];
      best=max(best,row[i]);
     }
     sb+=best;s0+=row[0];sn++;
    }
   }
  }
  if(it>=I)param.update(stats);
  if(it==0||it==I-1||last)msg()<<"align "<<rev<<":"<<it<<" peak "<<sb/sn<<" null "<<s0/sn<<" jump+1 "<<param.jump[Jump::R+1]<<"\n";
  if(last)break;
  // Discount uncertain events; Dirichlet-like regularization for rare words
  vector<double> norm(V);
  #pragma omp parallel for
  for(int i=0;i<V;i++){
   double sum=0;
   for(U z=pairs.head[i];z<pairs.head[i+1];z++){
    float x=0;for(int t=0;t<T;t++)x+=part[t][z];
    if(!rev)sum+=x;
    float d=it==0?.045f:.23f;
    lex[z]=x*(x+.01f)/(x+d)+.00003f;
    part[0][z]=x;
   }
   if(!rev)norm[i]=sum;
  }
  if(rev)for(U z=0;z<pairs.size();z++)norm[pairs.val[z]]+=part[0][z];
  for(double& d:norm)d=1./(d+.20);
  #pragma omp parallel for
  for(int i=0;i<V;i++)for(U z=pairs.head[i];z<pairs.head[i+1];z++)
   lex[z]*=norm[rev?pairs.val[z]:i];
 }
}
}
Posts hmm(const Corpus& c){
 Posts p(c.src.size());
 for(U l=0;l<p.size();l++)p[l].resize((c.src[l].size()+1)*(c.tgt[l].size()+1));
 Pairs pairs(c.src,c.tgt,c.str.size());
 for(int rev=0;rev<2;rev++)direction(c,pairs,rev,p);
 return p;
}
Bitext symmetrize(const Corpus& c,const Posts& p){
 Bitext a(c.src.size());
 L n=0,nf=0,ne=0;
 #pragma omp parallel for reduction(+:n,nf,ne)
 for(U l=0;l<a.size();l++){
  const auto& m=p[l];
  int X=c.src[l].size()+1,Y=c.tgt[l].size()+1;
  vector<int> f(X),e(Y);vector<bool> af(X),ae(Y);
  auto& dest=a[l];
  for(int i=1;i<X;i++)for(int j=1;j<Y;j++){
   if(m[i*Y+j].f>m[i*Y+f[i]].f)f[i]=j;
   if(m[i*Y+j].e>m[e[j]*Y+j].e)e[j]=i;
  }
  auto add=[&](int i,int j){dest.push_back({i-1,j-1});af[i]=ae[j]=true;};
  for(int i=1;i<X;i++)for(int j=1;j<Y;j++){
   if((f[i]==j&&e[j]==i))add(i,j);
  }
  {
   // grow-diag-final-and
   for(size_t k=0;k<dest.size();k++){
    auto [x,y]=dest[k];
    for(int i=max(1,x);i<=min(X-1,x+2);i++)for(int j=max(1,y);j<=min(Y-1,y+2);j++){
     if(!(af[i]&&ae[j])&&(f[i]==j||e[j]==i))add(i,j);
    }
   }
   for(int i=1;i<X;i++)if(f[i]&&!af[i]&&!ae[f[i]])add(i,f[i]);
   for(int j=1;j<Y;j++)if(e[j]&&!ae[j]&&!af[e[j]])add(e[j],j);
  }
  n+=dest.size();
  for(int i=1;i<X;i++)if(!af[i]){nf++;dest.push_back({i-1,-1});}
  for(int j=1;j<Y;j++)if(!ae[j]){ne++;dest.push_back({-1,j-1});}
 }
 msg()<<"links "<<n<<" + null "<<nf<<","<<ne<<"\n";
 return a;
}
void refine(const Corpus& c,const Morph& morph,const Str& cf,const Str& ce,Posts& p,bool alt){
 int iters=alt?16:12;
 Pairs pairs(c.src,c.tgt,c.str.size());
 Prior pr(c,pairs,p,morph,alt);
 msg()<<"initializing samplers\n";
 int start=iters/3,C=2;
 vector<vector<unsigned char>> results(2*C);
 #pragma omp parallel for schedule(static)
 for(int k=0;k<C*2;k++){
  Sampler s(c,pairs,pr,p,k&1,k&1?ce:cf,U(mix(k+19)),alt);
  s.run(iters,start,alt);results[k]=move(s.votes);
 }
 float old=alt?.07f:.15f;
 size_t j=0;
 for(auto& m:p)for(auto& v:m){
  int f=0,e=0;
  for(int k=0;k<C;k++)e+=results[2*k][j],f+=results[2*k+1][j];
  float a=(1-old)/(C*(iters-start));
  v.f=v.f*old+f*a;v.e=v.e*old+e*a;j++;
 }
}
