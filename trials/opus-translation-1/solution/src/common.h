// Shared utilities: corpus IO, parallel loops, hashing and a modified Kneser-Ney n-gram model.
#pragma once
#include <bits/stdc++.h>
#include <thread>
#include <atomic>
#include <mutex>
using namespace std;
typedef uint64_t u64; typedef uint32_t u32;
static inline u64 mix64(u64 h){ h^=h>>33; h*=0xff51afd7ed558ccdULL; h^=h>>33; h*=0xc4ceb9fe1a85ec53ULL; h^=h>>33; return h; }
static inline u64 hcomb(u64 h,u64 x){ return mix64(h*0x9E3779B97F4A7C15ULL + x + 0x1234567ULL); }
static inline double nowsec(){ return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static int NT = 4;

struct Vocab {
  unordered_map<string,int> m; vector<string> w;
  int add(const string&s){ auto it=m.find(s); if(it!=m.end()) return it->second; int id=w.size(); m.emplace(s,id); w.push_back(s); return id; }
  int get(const string&s) const { auto it=m.find(s); return it==m.end()?-1:it->second; }
  int size() const { return (int)w.size(); }
};
typedef vector<string> SVec;
static vector<SVec> readCorpus(const string&path){
  ifstream in(path); if(!in){ fprintf(stderr,"cannot open %s\n",path.c_str()); exit(1); }
  vector<SVec> r; string l;
  while(getline(in,l)){ SVec v; size_t i=0,n=l.size(); while(i<n){ while(i<n&&(l[i]==' '||l[i]=='\t'||l[i]=='\r'))i++; size_t j=i; while(j<n&&l[j]!=' '&&l[j]!='\t'&&l[j]!='\r')j++; if(j>i) v.push_back(l.substr(i,j-i)); i=j; } r.push_back(move(v)); }
  return r;
}
template<class F> static void parfor(int n,int nt,F f,int chunk=16){
  if(nt<=1){ for(int i=0;i<n;i++) f(i,0); return; }
  atomic<int> nx(0); vector<thread> th;
  for(int t=0;t<nt;t++) th.emplace_back([&,t]{ for(;;){ int b=nx.fetch_add(chunk); if(b>=n) break; int e=min(n,b+chunk); for(int i=b;i<e;i++) f(i,t);} });
  for(auto&x:th) x.join();
}

// ---------------------------------------------------------------- Kneser-Ney LM
const u32 W_UNK=0xFFFFFFF0u, W_BOS=0xFFFFFFF1u, W_EOS=0xFFFFFFF2u;
const int MAXO=9;
struct LMState { int len; u32 w[MAXO-1]; float b[MAXO-1];
  bool operator==(const LMState&o) const { if(len!=o.len) return false; for(int i=0;i<len;i++) if(w[i]!=o.w[i]) return false; return true; }
  u64 hash() const { u64 h=len; for(int i=0;i<len;i++) h=hcomb(h,w[i]); return h; }
};
#include <sys/mman.h>
template<class T> struct HugeAlloc { typedef T value_type; HugeAlloc(){} template<class U> HugeAlloc(const HugeAlloc<U>&){} T*allocate(size_t n){ size_t b=(n*sizeof(T)+(2u<<20)-1)&~(size_t)((2u<<20)-1); void*p=aligned_alloc(2u<<20,b); if(!p) throw bad_alloc(); madvise(p,b,MADV_HUGEPAGE); return (T*)p; } void deallocate(T*p,size_t){ free(p); } template<class U> bool operator==(const HugeAlloc<U>&) const { return true; } template<class U> bool operator!=(const HugeAlloc<U>&) const { return false; } };
struct NGramLM {
  int N=0; struct E{ u64 k; float p,b; }; vector<E,HugeAlloc<E>> tab; u64 mask=0; float unkp=-20; size_t n_entries=0;
  static inline u64 h1(u32 w){ return mix64(w*0x9E3779B97F4A7C15ULL+77); }
  inline const E* find(u64 h) const { u64 i=h&mask; for(;;){ const E&e=tab[i]; if(e.k==h) return &e; if(!e.k) return nullptr; i=(i+1)&mask; } }
  struct B{ u64 k; u32 c; u32 pos; u32 tot; u32 n1,n2,n3; float p; unsigned char n; };
  void build(const vector<vector<u32>>&sents,int order){
    N=order; vector<u32> tk; vector<unsigned char> di; size_t T=0; for(auto&s:sents) T+=s.size()+2; tk.reserve(T); di.reserve(T);
    for(auto&s:sents){ int d=0; auto put=[&](u32 w){ tk.push_back(w); di.push_back(min(d,250)); d++; }; put(W_BOS); for(u32 w:s) put(w); put(W_EOS); }
    size_t cap=1<<16; while(cap < T*(size_t)N*0.95) cap<<=1; vector<B,HugeAlloc<B>> bt(cap); u64 m=cap-1; size_t used=0;
    auto fnd=[&](u64 h)->B&{ u64 i=h&m; for(;;){ B&e=bt[i]; if(e.k==h||!e.k) return e; i=(i+1)&m; } };
    u64 H[MAXO+1];
    for(size_t pos=0;pos<tk.size();pos++){
      int d=di[pos]; int mo=min(N,d+1); u64 h=0; for(int n=1;n<=mo;n++){ h = n==1?h1(tk[pos]):hcomb(h,tk[pos-n+1]); H[n]=h; }
      for(int n=mo;n>=1;n--){ B&e=fnd(H[n]); bool isnew=!e.k; if(isnew){ e.k=H[n]; e.pos=pos; e.n=n; e.c=0; used++; } e.c++; if(!isnew) break; }
    }
    // discounts
    vector<array<double,5>> cc(N+1); for(auto&a:cc) a.fill(0);
    vector<vector<u32>> byn(N+1);
    for(size_t i=0;i<cap;i++) if(bt[i].k){ B&e=bt[i]; byn[e.n].push_back(i); if(e.n==1&&tk[e.pos]==W_BOS) continue; if(e.c<=4) cc[e.n][e.c]++; }
    vector<array<double,4>> D(N+1);
    for(int n=1;n<=N;n++){ double n1=cc[n][1],n2=cc[n][2],n3=cc[n][3],n4=cc[n][4]; double Y=n1/max(1.0,n1+2*n2);
      D[n]={0,1-2*Y*n2/max(1.0,n1),2-3*Y*n3/max(1.0,n2),3-4*Y*n4/max(1.0,n3)};
      for(int k=1;k<=3;k++) if(!(D[n][k]>0.05&&D[n][k]<k)) D[n][k]=k==1?0.6:k==2?1.0:1.4; }
    B root; memset(&root,0,sizeof root);
    auto ctx=[&](B&e)->B&{ if(e.n==1) return root; u32 p=e.pos-1; u64 h=h1(tk[p]); for(int k=1;k<e.n-1;k++) h=hcomb(h,tk[p-k]); return fnd(h); };
    for(int n=1;n<=N;n++) for(u32 i:byn[n]){ B&e=bt[i]; if(n==1&&tk[e.pos]==W_BOS) continue; B&c=ctx(e); c.tot+=e.c; if(e.c==1)c.n1++; else if(e.c==2)c.n2++; else c.n3++; }
    size_t fc=1<<16; while(fc<used*1.5) fc<<=1; tab.assign(fc,E{0,0,0}); mask=fc-1; n_entries=used;
    double V=byn[1].size()+1; double g0=(D[1][1]*root.n1+D[1][2]*root.n2+D[1][3]*root.n3)/root.tot; unkp=log(g0/V);
    for(int n=1;n<=N;n++) for(u32 i:byn[n]){ B&e=bt[i]; if(n==1&&tk[e.pos]==W_BOS){ e.p=1e-10; continue; }
      B&c=ctx(e); double g=(D[n][1]*c.n1+D[n][2]*c.n2+D[n][3]*c.n3)/c.tot; double lower;
      if(n==1) lower=1/V; else { u64 h=h1(tk[e.pos]); for(int k=1;k<n-1;k++) h=hcomb(h,tk[e.pos-k]); lower=fnd(h).p; }
      e.p=(e.c-D[n][min(3u,e.c)])/c.tot+g*lower; }
    for(int n=1;n<=N;n++) for(u32 i:byn[n]){ B&e=bt[i]; E x; x.k=e.k; x.p=log(e.p); x.b=0; if(n<N&&e.tot>0){ x.b=log((D[n+1][1]*e.n1+D[n+1][2]*e.n2+D[n+1][3]*e.n3)/e.tot); if(x.b==0) x.b=-1e-7; }
      u64 j=x.k&mask; while(tab[j].k) j=(j+1)&mask; tab[j]=x; }
  }
  void init(LMState&s) const { s.len=0; const E*e=find(h1(W_BOS)); if(e){ s.len=1; s.w[0]=W_BOS; s.b[0]=e->b; } }
  inline float score(const LMState&in,u32 w,LMState&out) const {
    u64 h=h1(w); const E*e=find(h); float p; int m=0; int ol=0;
    if(!e){ p=unkp; out.len=0; for(int k=0;k<in.len;k++) p+=in.b[k]; return p; }
    p=e->p; out.w[0]=w; out.b[0]=e->b; if(e->b!=0) ol=1; const int L=in.len;
    for(int k=0;k<L;k++){ h=hcomb(h,in.w[k]); e=find(h); if(!e) break; p=e->p; m=k+1; if(k+1<N-1){ out.w[k+1]=in.w[k]; out.b[k+1]=e->b; if(e->b!=0) ol=k+2; } }
    for(int k=m;k<L;k++) p+=in.b[k];
    out.len=ol; return p;
  }
};
