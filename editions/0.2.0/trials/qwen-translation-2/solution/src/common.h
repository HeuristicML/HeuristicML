#pragma once
#include <bits/stdc++.h>
using namespace std;

static inline vector<string> split_ws(const string& s){
    vector<string> out; size_t i=0,n=s.size();
    while(i<n){ while(i<n && (s[i]==' '||s[i]=='\t'||s[i]=='\r'||s[i]=='\n')) i++;
        size_t j=i; while(j<n && s[j]!=' '&&s[j]!='\t'&&s[j]!='\r'&&s[j]!='\n') j++;
        if(j>i) out.emplace_back(s.substr(i,j-i)); i=j; }
    return out;
}
static inline vector<string> read_lines(const string& fn){
    ifstream f(fn); if(!f) { fprintf(stderr,"cannot open %s\n",fn.c_str()); exit(1);}
    vector<string> out; string line;
    while(getline(f,line)){ if(!line.empty()&&line.back()=='\r') line.pop_back(); out.push_back(line);} return out;
}
// fast flat hash: uint64 key -> uint32 value, sentinel UINT32_MAX = empty
struct FlatHash {
    vector<uint64_t> keys; vector<uint32_t> vals; size_t mask, sz;
    FlatHash():mask(0),sz(0){}
    void init(size_t cap){ size_t n=1; while(n<cap*2) n<<=1; keys.assign(n,0); vals.assign(n,UINT32_MAX); mask=n-1; sz=0;}
    static inline uint64_t hsh(uint64_t x){ x^=x>>33; x*=0xff51afd7ed558ccdULL; x^=x>>33; x*=0xc4ceb9fe1a85ec53ULL; x^=x>>33; return x;}
    inline uint32_t* slot(uint64_t k){ size_t p=hsh(k)&mask; while(vals[p]!=UINT32_MAX && keys[p]!=k) p=(p+1)&mask; return &vals[p];}
    inline uint32_t get(uint64_t k) const { size_t p=hsh(k)&mask; while(vals[p]!=UINT32_MAX){ if(keys[p]==k) return vals[p]; p=(p+1)&mask;} return UINT32_MAX;}
    inline void set(uint64_t k,uint32_t v){ size_t p=hsh(k)&mask; while(vals[p]!=UINT32_MAX && keys[p]!=k) p=(p+1)&mask; if(vals[p]==UINT32_MAX){keys[p]=k; sz++;} vals[p]=v;}
    inline void add(uint64_t k,uint32_t v){ size_t p=hsh(k)&mask; while(vals[p]!=UINT32_MAX && keys[p]!=k) p=(p+1)&mask; if(vals[p]==UINT32_MAX){keys[p]=k; vals[p]=v; sz++;} else vals[p]+=v;}
};
static inline uint64_t seq_hash(const uint32_t* ids,int n){
    uint64_t h=0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    for(int i=0;i<n;i++){ uint64_t x=ids[i]+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2); h^=x; h=h*0xff51afd7ed558ccdULL+0x9e3779b97f4a7c15ULL; h^=h>>31;}
    return h?h:1;
}
struct Vocab {
    vector<string> words; unordered_map<string,uint32_t> map;
    uint32_t id(const string& w){ auto it=map.find(w); if(it!=map.end()) return it->second; uint32_t i=words.size(); words.push_back(w); map[w]=i; return i;}
    void save(const string& fn) const { FILE* f=fopen(fn.c_str(),"w"); for(auto&w:words) fprintf(f,"%s\n",w.c_str()); fclose(f);}
    void load(const string& fn){ auto ls=read_lines(fn); words=ls; map.reserve(ls.size()*2); for(size_t i=0;i<ls.size();i++) map[ls[i]]=(uint32_t)i;}
};
