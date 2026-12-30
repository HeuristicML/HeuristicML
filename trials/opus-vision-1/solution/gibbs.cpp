// Metropolis sampling of balanced caption->image assignments (exactly r captions per image).
// log p(assignment) = sum_j S[i_j][j] + sum_{pairs j<k in one image} T[j][k]
#include <cmath>
#include <vector>
#include <thread>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cstring>
struct Rng{uint64_t s;Rng(uint64_t x):s(x*0x9E3779B97F4A7C15ULL+0x1234567){for(int i=0;i<8;i++)next();}
 inline uint64_t next(){s^=s>>12;s^=s<<25;s^=s>>27;return s*2685821657736338717ULL;}
 inline double u(){return (next()>>11)*(1.0/9007199254740992.0);} inline uint32_t k(uint32_t n){return (uint32_t)(((next()>>32)*(uint64_t)n)>>32);}};
static void alias(const float* p,int n,float* pr,int* al){ // p sums to 1
  std::vector<int> a,b;std::vector<double> q(n);for(int i=0;i<n;i++){q[i]=(double)p[i]*n;(q[i]<1?a:b).push_back(i);}
  while(!a.empty()&&!b.empty()){int s=a.back();a.pop_back();int l=b.back();pr[s]=(float)q[s];al[s]=l;q[l]-=1-q[s];if(q[l]<1){b.pop_back();a.push_back(l);}}
  for(int i:a){pr[i]=1;al[i]=i;}for(int i:b){pr[i]=1;al[i]=i;}
}
extern "C" {
// S: nI x nC, T: nC x nC symmetric. init: starting assignment. out: rec*chains x nC int16 samples ; returns through acc the acceptance rate
void sample_assign(const float* S,const float* T,int nI,int nC,const int* init,int chains,int burn,int rec,int gap,float t0,float qs,int nn,int nt,int64_t seed,int16_t* out,double* acc){
  const int r=nC/nI; std::vector<float> St((size_t)nC*nI),Q((size_t)nC*nI),Qp((size_t)nC*nI);std::vector<int> Qa((size_t)nC*nI);
  std::vector<float> Np((size_t)nC*nn),thr(nC),Z(nC);std::vector<int> Na((size_t)nC*nn),Ni((size_t)nC*nn);
  auto prep=[&](int t){std::vector<int> id(nC);std::vector<float> w(nn);for(int j=(long long)nC*t/nt;j<(long long)nC*(t+1)/nt;j++){
    float*s=&St[(size_t)j*nI],*q=&Q[(size_t)j*nI];float m=-1e30f;for(int i=0;i<nI;i++){s[i]=S[(size_t)i*nC+j];m=std::max(m,s[i]);}
    double z=0;for(int i=0;i<nI;i++){q[i]=expf(qs*(s[i]-m));z+=q[i];}for(int i=0;i<nI;i++)q[i]=0.95f*q[i]/(float)z+0.05f/nI; alias(q,nI,&Qp[(size_t)j*nI],&Qa[(size_t)j*nI]);
    const float*tj=T+(size_t)j*nC;std::iota(id.begin(),id.end(),0);std::nth_element(id.begin(),id.begin()+nn,id.end(),[&](int a,int b){return (a==j?-1e30f:tj[a])>(b==j?-1e30f:tj[b]);});
    float mn=1e30f,mx=-1e30f;for(int a=0;a<nn;a++){mn=std::min(mn,tj[id[a]]);mx=std::max(mx,tj[id[a]]);} thr[j]=mn;double zz=0;for(int a=0;a<nn;a++){w[a]=expf(tj[id[a]]);zz+=w[a];}
    Z[j]=(float)(1/zz);for(int a=0;a<nn;a++){w[a]/=(float)zz;Ni[(size_t)j*nn+a]=id[a];} alias(w.data(),nn,&Np[(size_t)j*nn],&Na[(size_t)j*nn]);
  }};
  {std::vector<std::thread> th;for(int t=0;t<nt;t++)th.emplace_back(prep,t);for(auto&x:th)x.join();}
  std::vector<double> A(nt,0),B(nt,0);
  auto work=[&](int t){for(int c=t;c<chains;c+=nt){ Rng g(seed*7919+c*104729+1);
    std::vector<int> at(init,init+nC),slot(nC),mem((size_t)nI*r),cnt(nI,0);for(int j=0;j<nC;j++){slot[j]=cnt[at[j]];mem[(size_t)at[j]*r+cnt[at[j]]++]=j;}
    int total=burn+rec*gap; for(int sw=0;sw<total;sw++){
      float temp=sw<burn?t0+(1-t0)*sw/(float)burn:1.0f; float be=1/temp;
      for(int q=0;q<nC;q++){
        int j=g.k(nC),i=at[j],i2;
        if(g.next()>>63){int a=g.k(nI);size_t o=(size_t)j*nI+a;i2=g.u()<Qp[o]?a:Qa[o];}
        else{int a=g.k(nn);size_t o=(size_t)j*nn+a;a=g.u()<Np[o]?a:Na[o];i2=at[Ni[(size_t)j*nn+a]];}
        if(i2==i)continue; int sl=g.k(r);int k=mem[(size_t)i2*r+sl];
        const float*Tj=T+(size_t)j*nC,*Tk=T+(size_t)k*nC;const int*m1=&mem[(size_t)i*r],*m2=&mem[(size_t)i2*r];
        float d=St[(size_t)j*nI+i2]+St[(size_t)k*nI+i]-St[(size_t)j*nI+i]-St[(size_t)k*nI+i2];
        float nj2=0,nk1=0,nj1=0,nk2=0; // neighbour proposal masses
        for(int a=0;a<r;a++){int x=m1[a];if(x!=j){float u=Tj[x],v=Tk[x];d+=v-u;if(u>=thr[j])nj1+=expf(u);if(v>=thr[k])nk1+=expf(v);}
                             int y=m2[a];if(y!=k){float u=Tj[y],v=Tk[y];d+=u-v;if(u>=thr[j])nj2+=expf(u);if(v>=thr[k])nk2+=expf(v);}}
        float jk=Tj[k];float ej=jk>=thr[j]?expf(jk):0,ek=jk>=thr[k]?expf(jk):0;
        // forward: j targets i2 (members m2 incl. k) or k targets i (members m1 incl. j); reverse symmetric after the swap
        float fw=Q[(size_t)j*nI+i2]+Q[(size_t)k*nI+i]+(nj2+ej)*Z[j]+(nk1+ek)*Z[k];
        float bw=Q[(size_t)j*nI+i]+Q[(size_t)k*nI+i2]+(nj1+ej)*Z[j]+(nk2+ek)*Z[k];
        B[t]+=1; float la=d*be; if(la>=0&&bw>=fw?true:g.u()<expf(std::min(la,30.0f))*bw/fw){A[t]+=1;at[j]=i2;at[k]=i;mem[(size_t)i2*r+sl]=j;mem[(size_t)i*r+slot[j]]=k;slot[k]=slot[j];slot[j]=sl;}
      }
      if(sw>=burn&&(sw-burn)%gap==gap-1){int16_t*o=out+((size_t)c*rec+(sw-burn)/gap)*nC;for(int j=0;j<nC;j++)o[j]=(int16_t)at[j];}
    }}};
  {std::vector<std::thread> th;for(int t=0;t<nt;t++)th.emplace_back(work,t);for(auto&x:th)x.join();}
  *acc=std::accumulate(A.begin(),A.end(),0.0)/std::max(1.0,std::accumulate(B.begin(),B.end(),0.0));
}
// marginal counts and conditional insertion probabilities averaged over samples
void marginals(const int16_t* smp,int R,int nI,int nC,float* P){for(int r=0;r<R;r++)for(int j=0;j<nC;j++)P[(size_t)smp[(size_t)r*nC+j]*nC+j]+=1.0f/R;}
}
