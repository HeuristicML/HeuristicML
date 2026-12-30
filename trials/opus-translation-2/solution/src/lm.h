#pragma once
#include "common.h"
// interpolated modified Kneser-Ney n-gram model, hashed, with minimised states
const int MAXO=7;
struct LMState{ u32 len; u32 w[MAXO-1]; float bo[MAXO-1]; };
struct LM{
  struct En{ u64 k; float p,b; };
  int N=0; size_t cap=0; u64 mask=0; En*T=nullptr; float unkp=-20;
  static u64 h1(u32 w){ return hc(0x51ED270B,w)|1; }
  static u64 hx(u64 h,u32 w){ return hc(h,w)|1; }
  static En* alloc(size_t c){ size_t b=(c*sizeof(En)+(1<<21)-1)&~((size_t)(1<<21)-1); void*p=aligned_alloc(1<<21,b); madvise(p,b,MADV_HUGEPAGE); memset(p,0,b); return (En*)p; }
  inline const En* find(u64 k)const{ size_t i=(k>>8)&mask; while(T[i].k){ if(T[i].k==k) return T+i; i=(i+1)&mask; } return nullptr; }
  size_t slot(u64 k){ size_t i=(k>>8)&mask; while(T[i].k&&T[i].k!=k) i=(i+1)&mask; return i; }
  void build(const vector<vector<u32>>&data,int order,const vector<float>*wt=nullptr){
    N=order; vector<u32> tok; vector<u32> st; // st: distance from sentence start
    for(auto&s:data){ tok.push_back(1); st.push_back(0); u32 k=1; for(u32 x:s){ tok.push_back(x); st.push_back(k++);} tok.push_back(2); st.push_back(k); }
    size_t M=tok.size(); vector<vector<u64>> H(N+1); H[1].resize(M); for(size_t p=0;p<M;p++) H[1][p]=h1(tok[p]);
    for(int n=2;n<=N;n++){ H[n].resize(M); for(size_t p=0;p<M;p++) if((int)st[p]>=n-1) H[n][p]=hx(H[n-1][p],tok[p-n+1]); }
    struct U{u64 h; u32 pos; u32 c;}; vector<vector<U>> Us(N+1);
    size_t tot=0;
    for(int n=1;n<=N;n++){ vector<pair<u64,u32>> r; r.reserve(M); for(size_t p=0;p<M;p++) if((int)st[p]>=n-1) r.push_back({H[n][p],(u32)p}); sort(r.begin(),r.end());
      auto&u=Us[n]; for(size_t i=0;i<r.size();){ size_t j=i; while(j<r.size()&&r[j].first==r[i].first) j++; u.push_back({r[i].first,r[i].second,(u32)(j-i)}); i=j; } tot+=u.size(); }
    cap=1024; while(cap*0.62<tot) cap*=2; mask=cap-1; T=alloc(cap);
    vector<u32> rawtop;
    // adjusted counts
    for(int n=N-1;n>=1;n--){ vector<u64> sf; sf.reserve(Us[n+1].size()); for(auto&x:Us[n+1]) sf.push_back(H[n][x.pos]); sort(sf.begin(),sf.end()); size_t j=0; for(auto&x:Us[n]){ while(j<sf.size()&&sf[j]<x.h) j++; u32 c=0; while(j<sf.size()&&sf[j]==x.h){c++;j++;} if((int)st[x.pos]!=n-1) x.c=max(c,1u); } }
    vector<float> S(cap,0.f),G(cap,0.f);
    for(int n=1;n<=N;n++){
      double cc[5]={0}; for(auto&x:Us[n]){ if(n==1&&tok[x.pos]==1) continue; if(x.c<=4) cc[x.c]++; }
      double D[4]={0,0.5,0.8,1.2}; if(cc[1]>0&&cc[2]>0&&cc[3]>0&&cc[4]>0){ double Y=cc[1]/(cc[1]+2*cc[2]); D[1]=1-2*Y*cc[2]/cc[1]; D[2]=2-3*Y*cc[3]/cc[2]; D[3]=3-4*Y*cc[4]/cc[3]; for(int k=1;k<4;k++) D[k]=min(max(D[k],0.05),k-0.05); }
      if(n==1){ double s=0,g=0; size_t V=1; for(auto&x:Us[1]){ if(tok[x.pos]==1) continue; s+=x.c; g+=D[min(x.c,3u)]; V++; }
        double u=g/s/V; unkp=log(u);
        for(auto&x:Us[1]){ size_t i=slot(x.h); T[i].k=x.h; T[i].b=0; T[i].p= tok[x.pos]==1? -99.f : (float)((x.c-D[min(x.c,3u)])/s+u); if(tok[x.pos]==1) T[i].p=1e-30f; }
      } else {
        for(auto&x:Us[n]){ size_t i=slot(H[n-1][x.pos-1]); S[i]+=x.c; G[i]+=D[min(x.c,3u)]; }
        for(auto&x:Us[n]){ size_t c=slot(H[n-1][x.pos-1]); size_t l=slot(H[n-1][x.pos]); float p=(x.c-D[min(x.c,3u)])/S[c]+G[c]/S[c]*T[l].p; size_t i=slot(x.h); T[i].k=x.h; T[i].p=p; T[i].b=0; }
        for(auto&x:Us[n-1]){ size_t i=slot(x.h); if(S[i]>0) { T[i].b=log(G[i]/S[i]); if(T[i].b==0) T[i].b=-1e-6f; } }
      }
    }
    for(size_t i=0;i<cap;i++) if(T[i].k) T[i].p=log(T[i].p);
  }
  void save(const string&p){ FILE*f=fopen(p.c_str(),"wb"); fwrite(&N,4,1,f); fwrite(&cap,8,1,f); fwrite(&unkp,4,1,f); fwrite(T,sizeof(En),cap,f); fclose(f); }
  void load(const string&p){ FILE*f=fopen(p.c_str(),"rb"); if(!f){cerr<<"no lm "<<p<<"\n"; exit(1);} size_t r=fread(&N,4,1,f); r+=fread(&cap,8,1,f); r+=fread(&unkp,4,1,f); mask=cap-1; T=alloc(cap); r+=fread(T,sizeof(En),cap,f); fclose(f); }
  void init(LMState&s)const{ s.len=1; s.w[0]=1; const En*e=find(h1(1)); s.bo[0]=e?e->b:0; }
  static void empty(LMState&s){ s.len=0; }
  inline float score(const LMState&in,u32 w,LMState&out)const{
    u64 h=h1(w); const En*e=find(h); float p; u32 k=0;
    if(!e){ p=unkp; for(u32 j=0;j<in.len;j++) p+=in.bo[j]; out.len=0; return p; }
    p=e->p; u32 tw[MAXO-1]; float tb[MAXO-1]; tw[0]=w; tb[0]=e->b; u32 ol=1;
    for(;k<in.len&&(int)k<N-1;k++){ h=hx(h,in.w[k]); e=find(h); if(!e) break; p=e->p; if((int)k+1<N-1){ tw[k+1]=in.w[k]; tb[k+1]=e->b; ol=k+2; } }
    for(u32 j=k;j<in.len;j++) p+=in.bo[j];
    while(ol>0&&tb[ol-1]==0) ol--;
    out.len=ol; for(u32 j=0;j<ol;j++){ out.w[j]=tw[j]; out.bo[j]=tb[j]; }
    return p;
  }
};
