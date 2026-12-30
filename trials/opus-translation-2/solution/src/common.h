#pragma once
#include <bits/stdc++.h>
#include <thread>
#include <atomic>
#include <mutex>
#include <sys/mman.h>
using namespace std;
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
static int NT=4;
static inline u64 mix64(u64 x){ x^=x>>32; x*=0xd6e8feb86659fd93ULL; x^=x>>32; x*=0xd6e8feb86659fd93ULL; x^=x>>32; return x; }
static inline u64 hc(u64 h,u64 v){ return mix64(h*0x9E3779B97F4A7C15ULL+v+0x632BE59BD9B4E019ULL); }
template<class F> void parfor(long n,long chunk,F f){
  atomic<long> nx(0); vector<thread> th;
  for(int t=0;t<NT;t++) th.emplace_back([&,t]{ for(;;){ long b=nx.fetch_add(chunk); if(b>=n) break; long e=min(n,b+chunk); for(long i=b;i<e;i++) f(i,t);} });
  for(auto&x:th) x.join();
}
struct Vocab{ // 0=null/unk 1=<s> 2=</s>
  unordered_map<string,int> m; vector<string> w;
  Vocab(){ w={"<null>","<s>","</s>"}; m[w[0]]=0; m[w[1]]=1; m[w[2]]=2; }
  int add(const string&s){ auto it=m.find(s); if(it!=m.end()) return it->second; int i=w.size(); m[s]=i; w.push_back(s); return i; }
  int get(const string&s)const{ auto it=m.find(s); return it==m.end()?0:it->second; }
  int size()const{return w.size();}
  void load(const string&p){ ifstream f(p); if(!f){cerr<<"cannot open "<<p<<"\n"; exit(1);} string l; while(getline(f,l)) add(l); }
};
typedef vector<vector<int>> Corpus;
static vector<string> splitws(const string&l){ vector<string> r; size_t i=0,n=l.size(); while(i<n){ while(i<n&&(l[i]==' '||l[i]=='\r'||l[i]=='\n'))i++; size_t j=i; while(j<n&&l[j]!=' '&&l[j]!='\r'&&l[j]!='\n')j++; if(j>i) r.push_back(l.substr(i,j-i)); i=j; } return r; }
static Corpus readCorpus(const string&p,Vocab&v,bool add){ ifstream f(p); if(!f){cerr<<"cannot open "<<p<<"\n"; exit(1);} Corpus c; string l; while(getline(f,l)){ vector<int> s; for(auto&x:splitws(l)) s.push_back(add?v.add(x):v.get(x)); c.push_back(s);} return c; }
typedef vector<vector<pair<u8,u8>>> AlignT; // (src,tgt)
static vector<vector<pair<short,short>>> readAlign(const string&p){ ifstream f(p); if(!f){cerr<<"cannot open "<<p<<"\n"; exit(1);} vector<vector<pair<short,short>>> r; string l; while(getline(f,l)){ vector<pair<short,short>> a; const char*c=l.c_str(); while(*c){ char*e; long x=strtol(c,&e,10); if(e==c)break; c=e+1; long y=strtol(c,&e,10); c=e; while(*c==' ')c++; a.push_back({(short)x,(short)y}); } r.push_back(a);} return r; }
static double nowsec(){ static auto t0=chrono::steady_clock::now(); return chrono::duration<double>(chrono::steady_clock::now()-t0).count(); }
static vector<string> splitby(const string&s,char d){ vector<string> r; string c; for(char x:s){ if(x==d){r.push_back(c);c.clear();} else c+=x;} r.push_back(c); return r; }
