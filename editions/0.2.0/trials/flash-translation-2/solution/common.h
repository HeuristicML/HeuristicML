#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <utility>
#include <stdexcept>
#include <sys/stat.h>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t splitmix(uint64_t x){ return mix64(x); }

template <typename V>
struct FlatMap {
    static constexpr uint64_t EMPTY = ~0ULL;
    vector<uint64_t> keys;
    vector<V> vals;
    size_t cap=0, mask=0, sz=0;
    FlatMap() {}
    static size_t next_pow2(size_t x){ size_t c=1; while(c<x) c<<=1; return c; }
    void init(size_t c){
        cap = next_pow2(max<size_t>(c, 16));
        keys.assign(cap, EMPTY);
        vals.resize(cap);
        mask = cap-1; sz=0;
    }
    void clear_keep(){ fill(keys.begin(), keys.end(), EMPTY); sz=0; }
    void reserve(size_t expected, double load=0.65){
        size_t need = (size_t)(expected / load) + 16;
        if (need > cap) rehash(next_pow2(need));
        else if (cap==0) init(need);
    }
    inline size_t find_slot(uint64_t key) const {
        size_t idx = (size_t)(mix64(key) & mask);
        while (true) {
            uint64_t k = keys[idx];
            if (k == EMPTY || k == key) return idx;
            idx = (idx + 1) & mask;
        }
    }
    inline V* find(uint64_t key) {
        size_t idx = find_slot(key);
        if (keys[idx] == EMPTY) return nullptr;
        return &vals[idx];
    }
    inline const V* find(uint64_t key) const {
        size_t idx = find_slot(key);
        if (keys[idx] == EMPTY) return nullptr;
        return &vals[idx];
    }
    inline V& get_or_insert(uint64_t key, V def, bool &inserted) {
        if (cap == 0) init(1024);
        if ((sz+1)*10 >= cap*7) rehash(cap*2);
        size_t idx = find_slot(key);
        if (keys[idx] == key) { inserted=false; return vals[idx]; }
        keys[idx] = key;
        vals[idx] = def;
        sz++;
        inserted = true;
        return vals[idx];
    }
    inline V& operator[](uint64_t key) { bool ins; return get_or_insert(key, V(), ins); }
    void rehash(size_t nc){
        nc = next_pow2(nc);
        vector<uint64_t> ok = std::move(keys);
        vector<V> ov = std::move(vals);
        size_t oc = cap;
        init(nc);
        for (size_t i=0;i<oc;i++){
            if (ok[i] != EMPTY) {
                size_t idx = find_slot(ok[i]);
                keys[idx] = ok[i];
                vals[idx] = std::move(ov[i]);
                sz++;
            }
        }
    }
};

struct IdData {
    uint32_t N=0;
    vector<uint32_t> off; // size N+1
    vector<uint32_t> tok;
};
static inline IdData load_ids(const char* path){
    FILE* f=fopen(path,"rb");
    if(!f){ fprintf(stderr,"cannot open %s\n",path); exit(1);}
    IdData d;
    if(fread(&d.N,4,1,f)!=1){ fprintf(stderr,"read N fail\n"); exit(1);}
    d.off.resize(d.N+1);
    d.off[0]=0;
    d.tok.clear();
    for(uint32_t s=0;s<d.N;s++){
        uint32_t len;
        if(fread(&len,4,1,f)!=1){ fprintf(stderr,"read len fail\n"); exit(1);}
        d.off[s+1]=d.off[s]+len;
        size_t old=d.tok.size();
        d.tok.resize(old+len);
        if(len && fread(&d.tok[old],4,len,f)!=len){ fprintf(stderr,"read tok fail\n"); exit(1);}
    }
    fclose(f);
    return d;
}
// Our prep.py writes interleaved len+ids, so load_ids above works. (The initial lens read was a mistake but we rewind; fine.)

static inline FILE* open_w(const char* path){ FILE* f=fopen(path,"wb"); if(!f){fprintf(stderr,"cannot write %s\n",path); exit(1);} return f; }
static inline FILE* open_r(const char* path){ FILE* f=fopen(path,"rb"); if(!f){fprintf(stderr,"cannot read %s\n",path); exit(1);} return f; }
static inline void write_u32(FILE* f, uint32_t v){ fwrite(&v,4,1,f); }
static inline void write_u64(FILE* f, uint64_t v){ fwrite(&v,8,1,f); }
static inline void write_f32(FILE* f, float v){ fwrite(&v,4,1,f); }
static inline uint32_t read_u32(FILE* f){ uint32_t v; if(fread(&v,4,1,f)!=1){fprintf(stderr,"read_u32 eof\n"); exit(1);} return v; }
static inline uint64_t read_u64(FILE* f){ uint64_t v; if(fread(&v,8,1,f)!=1){fprintf(stderr,"read_u64 eof\n"); exit(1);} return v; }
static inline float read_f32(FILE* f){ float v; if(fread(&v,4,1,f)!=1){fprintf(stderr,"read_f32 eof\n"); exit(1);} return v; }

static inline uint64_t hash_phrase(const uint32_t* toks, int len) {
    uint64_t h = 0x243f6a8885a308d3ULL ^ (uint64_t)(len * 0x9e3779b97f4a7c15ULL);
    for (int i=0;i<len;i++) {
        h ^= (uint64_t)toks[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    h = mix64(h);
    if (h == ~0ULL) h = 0;
    return h;
}
static inline uint64_t combine_hashes(uint64_t a, uint64_t b) {
    uint64_t h = mix64(a ^ (mix64(b + 0x9e3779b97f4a7c15ULL)));
    if (h == ~0ULL) h = 0;
    return h;
}
