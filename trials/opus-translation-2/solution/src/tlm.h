#pragma once
#include "lm.h"
// Kneser-Ney style interpolated model over event tuples (outcome, ctx1, ctx2, ...), contexts ordered by importance
struct TLM{ int N=0; size_t cap=0; u64 mask=0; LM::En*T=nullptr; float unkp=-20; static const u64 C0=0x7777123;
  inline const LM::En* find(u64 k)const{ size_t i=(k>>8)&mask; while(T[i].k){ if(T[i].k==k) return T+i; i=(i+1)&mask; } return nullptr; }
  size_t slot(u64 k){ size_t i=(k>>8)&mask; while(T[i].k&&T[i].k!=k) i=(i+1)&mask; return i; }
  void build(const vector<u32>&ev,int n_,bool kn=true){ N=n_; size_t M=ev.size()/N; vector<vector<u64>> H(N+1,vector<u64>(M)),Cx(N+1,vector<u64>(M)); for(size_t e=0;e<M;e++){ u64 h=LM::h1(ev[e*N]),c=C0; H[1][e]=h; Cx[1][e]=c|1; for(int k=2;k<=N;k++){ h=LM::hx(h,ev[e*N+k-1]); c=LM::hx(c,ev[e*N+k-1]); H[k][e]=h; Cx[k][e]=c; } }
    struct U{u64 h; u32 pos,c;}; vector<vector<U>> Us(N+1); size_t tot=0; for(int n=1;n<=N;n++){ vector<pair<u64,u32>> r(M); for(size_t e=0;e<M;e++) r[e]={H[n][e],(u32)e}; sort(r.begin(),r.end()); auto&u=Us[n]; for(size_t i=0;i<M;){ size_t j=i; while(j<M&&r[j].first==r[i].first) j++; u.push_back({r[i].first,r[i].second,(u32)(j-i)}); i=j; } tot+=u.size()*2; }
    cap=1024; while(cap*0.7<tot) cap*=2; mask=cap-1; T=LM::alloc(cap); vector<vector<U>> A=Us; if(kn) for(int n=N-1;n>=1;n--){ vector<u64> sf; sf.reserve(Us[n+1].size()); for(auto&x:Us[n+1]) sf.push_back(H[n][x.pos]); sort(sf.begin(),sf.end()); size_t j=0; for(auto&x:A[n]){ while(j<sf.size()&&sf[j]<x.h) j++; u32 c=0; while(j<sf.size()&&sf[j]==x.h){c++;j++;} x.c=max(c,1u); } }
    vector<float> S(cap,0.f),G(cap,0.f); for(int n=1;n<=N;n++){ double cc[5]={0}; for(auto&x:A[n]) if(x.c<=4) cc[x.c]++; double D[4]={0,0.5,0.8,1.2}; if(cc[1]>0&&cc[2]>0&&cc[3]>0&&cc[4]>0){ double Y=cc[1]/(cc[1]+2*cc[2]); D[1]=1-2*Y*cc[2]/cc[1]; D[2]=2-3*Y*cc[3]/cc[2]; D[3]=3-4*Y*cc[4]/cc[3]; for(int k=1;k<4;k++) D[k]=min(max(D[k],0.05),k-0.05); }
      if(n==1){ double s=0,g=0; for(auto&x:A[1]){ s+=x.c; g+=D[min(x.c,3u)]; } double u=g/s/(A[1].size()+1); unkp=log(u); for(auto&x:A[1]){ size_t i=slot(x.h); T[i].k=x.h; T[i].p=(x.c-D[min(x.c,3u)])/s+u; } }
      else { for(auto&x:A[n]){ u64 c=Cx[n][x.pos]; size_t i=slot(c); T[i].k=c; S[i]+=x.c; G[i]+=D[min(x.c,3u)]; } for(auto&x:A[n]){ size_t c=slot(Cx[n][x.pos]),l=slot(H[n-1][x.pos]); float p=(x.c-D[min(x.c,3u)])/S[c]+G[c]/S[c]*T[l].p; size_t i=slot(x.h); T[i].k=x.h; T[i].p=p; } } }
    for(size_t i=0;i<cap;i++) if(T[i].k){ if(S[i]>0){ T[i].b=log(G[i]/S[i]); T[i].p=0; } else T[i].p=log(T[i].p); } }
  float score(const u32*e)const{ u64 h=LM::h1(e[0]),c=C0; const LM::En*x=find(h); float p; int k=1; if(!x) p=unkp; else { p=x->p; for(;k<N;k++){ h=LM::hx(h,e[k]); x=find(h); if(!x) break; p=x->p; } } for(int j=1;j<N;j++){ c=LM::hx(c,e[j]); if(j<k) continue; x=find(c); if(!x) break; p+=x->b; } return p; }
  void save(const string&p){ FILE*f=fopen(p.c_str(),"wb"); fwrite(&N,4,1,f); fwrite(&cap,8,1,f); fwrite(&unkp,4,1,f); fwrite(T,sizeof(LM::En),cap,f); fclose(f); }
  void load(const string&p){ FILE*f=fopen(p.c_str(),"rb"); if(!f){cerr<<"no tlm "<<p<<"\n"; exit(1);} size_t r=fread(&N,4,1,f); r+=fread(&cap,8,1,f); r+=fread(&unkp,4,1,f); mask=cap-1; T=LM::alloc(cap); r+=fread(T,sizeof(LM::En),cap,f); fclose(f); }
};
