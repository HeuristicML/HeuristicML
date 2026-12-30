#include <omp.h>
#include <bits/stdc++.h>
using namespace std;
using u8=uint8_t; using u16=uint16_t; using u32=uint32_t; using u64=uint64_t;
using i32=int32_t; using i64=int64_t; using u128=__uint128_t;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float bits_to_float(u32 b){ float f; memcpy(&f,&b,4); return f; }
static inline u32 float_to_bits(float f){ u32 b; memcpy(&b,&f,4); return b; }
static inline size_t next_pow2(size_t x){ size_t p=16; while(p<x) p<<=1; return p; }

struct FlatMap64 {
    vector<u64> keys;
    vector<u32> vals;
    size_t sz=0, mask=0;
    FlatMap64(){}
    FlatMap64(size_t cap){ init(cap); }
    void init(size_t cap){
        cap = next_pow2(max<size_t>(16,cap));
        keys.assign(cap, 0); vals.assign(cap, 0); mask=cap-1; sz=0;
    }
    inline size_t locate(u64 key) const {
        size_t i = splitmix64(key) & mask;
        while(true){
            u64 k = keys[i];
            if(k==0 || k==key) return i;
            i = (i+1) & mask;
        }
    }
    inline bool get(u64 key, u32 &out) const {
        if(keys.empty()) return false;
        size_t i = splitmix64(key) & mask;
        while(true){
            u64 k = keys[i];
            if(k==0) return false;
            if(k==key){ out=vals[i]; return true; }
            i = (i+1) & mask;
        }
    }
    inline u32 get_or_zero(u64 key) const {
        u32 v=0; get(key,v); return v;
    }
    void rehash(size_t newcap){
        newcap = next_pow2(max<size_t>(newcap, sz*2+16));
        vector<u64> nk(newcap,0); vector<u32> nv(newcap,0);
        size_t nmask=newcap-1;
        for(size_t j=0;j<keys.size();++j){
            if(keys[j]!=0){
                u64 key=keys[j]; size_t i=splitmix64(key)&nmask;
                while(nk[i]!=0) i=(i+1)&nmask;
                nk[i]=key; nv[i]=vals[j];
            }
        }
        keys.swap(nk); vals.swap(nv); mask=nmask;
    }
    inline void add(u64 key, u32 delta=1){
        if(sz*10 >= keys.size()*7) rehash(keys.size()*2);
        size_t i=splitmix64(key)&mask;
        while(true){
            if(keys[i]==0){ keys[i]=key; vals[i]=delta; ++sz; return; }
            if(keys[i]==key){ vals[i]+=delta; return; }
            i=(i+1)&mask;
        }
    }
    inline void set(u64 key, u32 val){
        if(sz*10 >= keys.size()*7) rehash(keys.size()*2);
        size_t i=splitmix64(key)&mask;
        while(true){
            if(keys[i]==0){ keys[i]=key; vals[i]=val; ++sz; return; }
            if(keys[i]==key){ vals[i]=val; return; }
            i=(i+1)&mask;
        }
    }
    void reserve(size_t n){
        size_t need = n*10/7 + 16;
        if(need > keys.size()) rehash(next_pow2(need));
    }
};

struct CtxStats { u32 denom=0, n1=0, n2=0, n3p=0; };
struct FlatMapStats {
    vector<u64> keys;
    vector<CtxStats> vals;
    size_t sz=0, mask=0;
    void init(size_t cap){
        cap=next_pow2(max<size_t>(16,cap));
        keys.assign(cap,0); vals.assign(cap, CtxStats()); mask=cap-1; sz=0;
    }
    void rehash(size_t newcap){
        newcap=next_pow2(max<size_t>(newcap, sz*2+16));
        vector<u64> nk(newcap,0); vector<CtxStats> nv(newcap);
        size_t nmask=newcap-1;
        for(size_t j=0;j<keys.size();++j) if(keys[j]!=0){
            u64 key=keys[j]; size_t i=splitmix64(key)&nmask;
            while(nk[i]!=0) i=(i+1)&nmask;
            nk[i]=key; nv[i]=vals[j];
        }
        keys.swap(nk); vals.swap(nv); mask=nmask;
    }
    inline void add(u64 key, u32 c){
        if(sz*10 >= keys.size()*7) rehash(keys.size()*2);
        size_t i=splitmix64(key)&mask;
        while(true){
            if(keys[i]==0){
                keys[i]=key; CtxStats s; s.denom=c;
                if(c==1) s.n1=1; else if(c==2) s.n2=1; else s.n3p=1;
                vals[i]=s; ++sz; return;
            }
            if(keys[i]==key){
                CtxStats &s=vals[i]; s.denom+=c;
                if(c==1) s.n1++; else if(c==2) s.n2++; else s.n3p++;
                return;
            }
            i=(i+1)&mask;
        }
    }
    inline CtxStats* getp(u64 key){
        if(keys.empty()) return nullptr;
        size_t i=splitmix64(key)&mask;
        while(true){
            if(keys[i]==0) return nullptr;
            if(keys[i]==key) return &vals[i];
            i=(i+1)&mask;
        }
    }
    inline bool get_loglam(u64 key, float &out) const {
        if(keys.empty()) return false;
        size_t i=splitmix64(key)&mask;
        while(true){
            if(keys[i]==0) return false;
            if(keys[i]==key){ out=bits_to_float(vals[i].denom); return true; }
            i=(i+1)&mask;
        }
    }
    void reserve(size_t n){
        size_t need=n*10/7+16;
        if(need>keys.size()) rehash(next_pow2(need));
    }
};

struct Discounts { double d1, d2, d3; };
static Discounts compute_discounts(const array<uint64_t,5>& cnt){
    double n1=cnt[1], n2=cnt[2], n3=cnt[3], n4=cnt[4];
    double Y = (n1 + 2*n2 > 0) ? n1/(n1+2*n2) : 0.0;
    double d1 = (n1>0) ? (1.0 - 2.0*Y*n2/n1) : 0.5;
    double d2 = (n2>0) ? (2.0 - 3.0*Y*n3/n2) : 1.0;
    double d3 = (n3>0) ? (3.0 - 4.0*Y*n4/n3) : 1.5;
    if(!(d1>0.05 && d1<0.95)) d1 = 0.65;
    if(!(d2>0.2 && d2<1.95)) d2 = 1.15;
    if(!(d3>0.5 && d3<2.95)) d3 = 1.75;
    return {d1,d2,d3};
}
static inline double disc_for_count(u32 c, const Discounts& d){
    if(c==1) return d.d1; else if(c==2) return d.d2; else return d.d3;
}

// LM data structure
struct LM {
    u32 V=0, BOS=0, EOS=0;
    vector<float> p1; // log prob unigram
    FlatMap64 m4, c4;   // 4-gram logprob, context4 loglambda
    FlatMap64 m3, c3;   // 3-gram logprob, context3 loglambda
    FlatMap64 m2, c2;   // 2-gram logprob, context2 loglambda
    inline static u64 pack2(u16 a, u16 b){ return ((u64)a<<16)|b; }
    inline static u64 pack3(u16 a, u16 b, u16 c){ return ((u64)a<<32)|((u64)b<<16)|c; }
    inline static u64 pack4(u16 a, u16 b, u16 c, u16 d){ return ((u64)a<<48)|((u64)b<<32)|((u64)c<<16)|d; }
    inline float query_raw(u64 h3, u32 w) const {
        u16 ww = (w < V) ? (u16)w : 0;
        u64 key4 = (h3<<16) | ww;
        u32 v;
        if(m4.get(key4, v)) return bits_to_float(v);
        float bow = 0.0f;
        if(c4.get(key4 >> 16, v)) bow = bits_to_float(v);
        u64 h2 = h3 & 0xFFFFFFFFULL;
        u64 key3 = (h2<<16) | ww;
        if(m3.get(key3, v)) return bow + bits_to_float(v);
        if(c3.get(key3 >> 16, v)) bow += bits_to_float(v);
        u64 h1 = h3 & 0xFFFFULL;
        u64 key2 = (h1<<16) | ww;
        if(m2.get(key2, v)) return bow + bits_to_float(v);
        if(c2.get(key2 >> 16, v)) bow += bits_to_float(v);
        return bow + p1[ww];
    }
    struct CacheEntry { u64 key=0; float val=0; };
    struct Query {
        const LM* lm;
        vector<CacheEntry> cache;
        size_t cmask;
        Query(const LM* l, size_t cbits=19): lm(l), cache(1ULL<<cbits), cmask((1ULL<<cbits)-1) {}
        inline float score(u64 h3, u32 w) {
            u64 key = (h3<<16) | ((w < lm->V)?(u16)w:(u16)0);
            if(key==0) return lm->query_raw(h3,w);
            size_t idx = splitmix64(key) & cmask;
            CacheEntry &e = cache[idx];
            if(e.key == key) return e.val;
            float val = lm->query_raw(h3,w);
            e.key=key; e.val=val;
            return val;
        }
    };
    static inline u64 update_hist(u64 h3, u32 w){
        return ((h3<<16) | ((w < 65536)?(u16)w:(u16)0)) & 0xFFFFFFFFFFFFULL;
    }
};

static vector<string> read_vocab(const string &path){
    ifstream in(path);
    if(!in) throw runtime_error("cannot open vocab "+path);
    vector<string> v; string s;
    while(getline(in,s)){
        if(!s.empty() && s.back()=='\r') s.pop_back();
        v.push_back(s);
    }
    return v;
}

static bool read_lm(const string &path, LM &lm){
    ifstream in(path, ios::binary);
    if(!in) return false;
    char magic[4]; in.read(magic,4); in.read((char*)&lm.V,4);
    lm.BOS = lm.V-2; lm.EOS = lm.V-1;
    lm.p1.resize(lm.V); in.read((char*)lm.p1.data(), lm.V*4);
    FlatMap64* maps[6] = {&lm.m4,&lm.c4,&lm.m3,&lm.c3,&lm.m2,&lm.c2};
    for(int mi=0; mi<6; ++mi){
        u64 cnt=0; in.read((char*)&cnt,8);
        size_t cap = next_pow2(max<size_t>(16, (size_t)(cnt*1.45)+16));
        maps[mi]->init(cap);
        for(u64 i=0;i<cnt;i++){
            u64 k; u32 v; in.read((char*)&k,8); in.read((char*)&v,4);
            // direct insertion faster via add; values may be 0 -> use set
            maps[mi]->set(k,v);
        }
    }
    return (bool)in;
}

static void write_lm(const string &path, const LM &lm){
    ofstream out(path, ios::binary);
    out.write("LM4K",4);
    out.write((char*)&lm.V,4);
    out.write((char*)lm.p1.data(), lm.V*4);
    const FlatMap64* maps[6] = {&lm.m4,&lm.c4,&lm.m3,&lm.c3,&lm.m2,&lm.c2};
    for(int mi=0; mi<6; ++mi){
        const auto &mp=*maps[mi];
        u64 cnt=mp.sz;
        out.write((char*)&cnt,8);
        for(size_t i=0;i<mp.keys.size();++i) if(mp.keys[i]!=0){
            out.write((char*)&mp.keys[i],8);
            out.write((char*)&mp.vals[i],4);
        }
    }
}

static int cmd_trainlm(int argc, char** argv){
    // args: trainlm tgt_vocab file1 [file2 ...] out_lm
    if(argc < 5){ cerr<<"usage: trainlm vocab file... out\n"; return 1; }
    string vocab_path=argv[2];
    string out_path=argv[argc-1];
    vector<string> files; for(int i=3;i<argc-1;i++) files.push_back(argv[i]);
    auto tv = read_vocab(vocab_path);
    u32 V = (u32)tv.size() + 2;
    u16 BOS = (u16)(V-2), EOS=(u16)(V-1);
    unordered_map<string,u16> wmap; wmap.reserve(tv.size()*2);
    for(size_t i=0;i<tv.size();++i) wmap.emplace(tv[i], (u16)i);
    // count raw ngrams
    FlatMap64 c4(next_pow2(4000000ULL*2)), c3(next_pow2(4000000ULL)), c2(next_pow2(2000000ULL));
    uint64_t total_tokens=0;
    auto start=chrono::steady_clock::now();
    for(auto &fp: files){
        ifstream in(fp);
        if(!in) { cerr<<"cannot open "<<fp<<"\n"; return 1; }
        string line;
        vector<u16> seq; seq.reserve(128);
        while(getline(in,line)){
            seq.clear(); seq.push_back(BOS); seq.push_back(BOS); seq.push_back(BOS);
            size_t i=0, n=line.size();
            while(i<n){
                while(i<n && isspace((unsigned char)line[i])) ++i;
                if(i>=n) break;
                size_t j=i; while(j<n && !isspace((unsigned char)line[j])) ++j;
                auto it=wmap.find(line.substr(i,j-i));
                seq.push_back(it==wmap.end()?0:it->second);
                i=j;
            }
            seq.push_back(EOS);
            total_tokens += seq.size()-3;
            size_t L=seq.size();
            for(size_t p=0;p+2<L;p++){
                c2.add(LM::pack2(seq[p],seq[p+1]));
                c3.add(LM::pack3(seq[p],seq[p+1],seq[p+2]));
            }
            for(size_t p=0;p+3<L;p++){
                c4.add(LM::pack4(seq[p],seq[p+1],seq[p+2],seq[p+3]));
            }
        }
    }
    auto now=chrono::steady_clock::now();
    cerr<<"counts done: c4 "<<c4.sz<<" c3 "<<c3.sz<<" c2 "<<c2.sz<<" tokens "<<total_tokens<<" time "<<chrono::duration<double>(now-start).count()<<"s\n";
    // build continuation counts
    FlatMap64 cont3; cont3.init(next_pow2(c4.sz*1.4));
    FlatMap64 cont2; cont2.init(next_pow2(c3.sz*1.4));
    vector<u32> cont1(V,0);
    for(size_t i=0;i<c4.keys.size();++i) if(c4.keys[i]){
        cont3.add(c4.keys[i] & 0xFFFFFFFFFFFFULL, 1);
    }
    for(size_t i=0;i<c3.keys.size();++i) if(c3.keys[i]){
        cont2.add(c3.keys[i] & 0xFFFFFFFFULL, 1);
    }
    for(size_t i=0;i<c2.keys.size();++i) if(c2.keys[i]){
        cont1[c2.keys[i] & 0xFFFFULL] += 1;
    }
    // raw c3,c2 no longer needed
    { FlatMap64 empty; c3=std::move(empty); c2=std::move(empty); }
    cerr<<"continuations: c3 "<<cont3.sz<<" c2 "<<cont2.sz<<"\n";
    // build context stats + count-of-counts
    FlatMapStats ctx4, ctx3, ctx2;
    ctx4.init(next_pow2(c4.sz*1.2));
    ctx3.init(next_pow2(cont3.sz*1.2));
    ctx2.init(next_pow2(cont2.sz*1.2));
    array<uint64_t,5> co4{}, co3{}, co2{}, co1{};
    for(size_t i=0;i<c4.keys.size();++i) if(c4.keys[i]){
        u64 k=c4.keys[i]; u32 c=c4.vals[i]; ctx4.add(k>>16, c);
        if(c<=4) co4[c]++;
    }
    for(size_t i=0;i<cont3.keys.size();++i) if(cont3.keys[i]){
        u64 k=cont3.keys[i]; u32 c=cont3.vals[i]; ctx3.add(k>>16, c);
        if(c<=4) co3[c]++;
    }
    for(size_t i=0;i<cont2.keys.size();++i) if(cont2.keys[i]){
        u64 k=cont2.keys[i]; u32 c=cont2.vals[i]; ctx2.add(k>>16, c);
        if(c<=4) co2[c]++;
    }
    uint64_t total_cont1=0;
    for(u32 c: cont1){ total_cont1 += c; if(c>0 && c<=4) co1[c]++; }
    Discounts d1=compute_discounts(co1), d2=compute_discounts(co2), d3=compute_discounts(co3), d4=compute_discounts(co4);
    cerr<<"discounts: o1 "<<d1.d1<<","<<d1.d2<<","<<d1.d3
        <<" o2 "<<d2.d1<<","<<d2.d2<<","<<d2.d3
        <<" o3 "<<d3.d1<<","<<d3.d2<<","<<d3.d3
        <<" o4 "<<d4.d1<<","<<d4.d2<<","<<d4.d3<<"\n";
    // unigram probabilities
    LM lm; lm.V=V; lm.BOS=BOS; lm.EOS=EOS; lm.p1.assign(V,0.0f);
    double disc_mass1 = d1.d1*co1[1] + d1.d2*co1[2] + d1.d3*(total_cont1?0:0); // co1 only tracks <=4
    // compute exact discount mass by scanning cont1
    disc_mass1=0;
    for(u32 c: cont1) if(c>0) disc_mass1 += disc_for_count(c,d1);
    double lam1 = (total_cont1>0)? disc_mass1/(double)total_cont1 : 1.0;
    double floor_p = lam1/(double)V;
    for(u32 w=0; w<V; ++w){
        u32 c=cont1[w];
        double direct = c>0 ? max(0.0, (double)c - disc_for_count(c,d1))/(double)total_cont1 : 0.0;
        double p = direct + floor_p;
        if(p<1e-30) p=1e-30;
        lm.p1[w] = (float)log(p);
    }
    // helper to finalize context stats -> store log lambda in denom bits
    auto finalize_ctx = [](FlatMapStats &ctx, const Discounts &d){
        for(size_t i=0;i<ctx.keys.size();++i) if(ctx.keys[i]){
            CtxStats &s=ctx.vals[i];
            double mass = d.d1*s.n1 + d.d2*s.n2 + d.d3*s.n3p;
            double lam = (s.denom>0)? mass/(double)s.denom : 1.0;
            if(lam<1e-12) lam=1e-12; if(lam>1.0) lam=1.0;
            float fl=(float)log(lam);
            s.denom = float_to_bits(fl); s.n1=s.n2=s.n3p=0;
        }
    };
    // convert cont2 to 2-gram log probs using ctx2 stats
    for(size_t i=0;i<cont2.keys.size();++i) if(cont2.keys[i]){
        u64 k=cont2.keys[i]; u32 c=cont2.vals[i];
        u64 h=k>>16; u32 w=(u32)(k & 0xFFFFULL);
        CtxStats* s=ctx2.getp(h);
        double direct=0, lam=1.0; double denom=0;
        if(s){
            denom=s->denom;
            direct = max(0.0, (double)c - disc_for_count(c,d2))/denom;
            lam = (d2.d1*s->n1 + d2.d2*s->n2 + d2.d3*s->n3p)/denom;
        }
        double p = direct + lam*exp((double)lm.p1[w]);
        if(p<1e-30) p=1e-30;
        cont2.vals[i]=float_to_bits((float)log(p));
    }
    finalize_ctx(ctx2,d2);
    // convert cont3
    for(size_t i=0;i<cont3.keys.size();++i) if(cont3.keys[i]){
        u64 k=cont3.keys[i]; u32 c=cont3.vals[i];
        u64 h=k>>16; u64 lower_key = k & 0xFFFFFFFFULL;
        CtxStats* s=ctx3.getp(h);
        double direct=0, lam=1.0, denom=0;
        if(s){
            denom=s->denom;
            direct = max(0.0, (double)c - disc_for_count(c,d3))/denom;
            lam = (d3.d1*s->n1 + d3.d2*s->n2 + d3.d3*s->n3p)/denom;
        }
        u32 lv=0; double plower=1e-30;
        if(cont2.get(lower_key, lv)) plower=exp((double)bits_to_float(lv));
        double p=direct + lam*plower;
        if(p<1e-30) p=1e-30;
        cont3.vals[i]=float_to_bits((float)log(p));
    }
    finalize_ctx(ctx3,d3);
    // convert c4
    for(size_t i=0;i<c4.keys.size();++i) if(c4.keys[i]){
        u64 k=c4.keys[i]; u32 c=c4.vals[i];
        u64 h=k>>16; u64 lower_key = k & 0xFFFFFFFFFFFFULL;
        CtxStats* s=ctx4.getp(h);
        double direct=0, lam=1.0, denom=0;
        if(s){
            denom=s->denom;
            direct = max(0.0, (double)c - disc_for_count(c,d4))/denom;
            lam = (d4.d1*s->n1 + d4.d2*s->n2 + d4.d3*s->n3p)/denom;
        }
        u32 lv=0; double plower=1e-30;
        if(cont3.get(lower_key, lv)) plower=exp((double)bits_to_float(lv));
        double p=direct + lam*plower;
        if(p<1e-30) p=1e-30;
        c4.vals[i]=float_to_bits((float)log(p));
    }
    finalize_ctx(ctx4,d4);
    lm.m4=std::move(c4);
    // transfer ctx maps into FlatMap64 loglambda maps
    auto transfer_stats = [](FlatMapStats &src, FlatMap64 &dst){
        dst.init(next_pow2(src.keys.size()));
        for(size_t i=0;i<src.keys.size();++i) if(src.keys[i]){
            // stats already has loglambda bits in denom
            dst.set(src.keys[i], src.vals[i].denom);
        }
    };
    transfer_stats(ctx4, lm.c4);
    lm.m3=std::move(cont3); transfer_stats(ctx3, lm.c3);
    lm.m2=std::move(cont2); transfer_stats(ctx2, lm.c2);
    write_lm(out_path, lm);
    cerr<<"wrote LM "<<out_path<<" V "<<V<<" maps "<<lm.m4.sz<<" "<<lm.c4.sz<<" "<<lm.m3.sz<<" "<<lm.c3.sz<<" "<<lm.m2.sz<<" "<<lm.c2.sz<<"\n";
    return 0;
}


static int cmd_lmtest(int argc, char** argv){
    if(argc<6){ cerr<<"usage: lmtest lm vocab file [sumcheck]\n"; return 1; }
    LM lm; if(!read_lm(argv[2],lm)){ cerr<<"cannot load lm\n"; return 1; }
    auto tv=read_vocab(argv[3]); u16 BOS=(u16)(lm.V-2), EOS=(u16)(lm.V-1);
    unordered_map<string,u16> wmap; wmap.reserve(tv.size()*2);
    for(size_t i=0;i<tv.size();++i) wmap.emplace(tv[i],(u16)i);
    ifstream in(argv[4]); string line;
    double ll=0; uint64_t cnt=0;
    LM::Query q(&lm, 18);
    vector<u16> seq;
    while(getline(in,line)){
        seq.assign(3,BOS);
        size_t i=0,n=line.size();
        while(i<n){ while(i<n&&isspace((unsigned char)line[i]))++i; if(i>=n)break; size_t j=i; while(j<n&&!isspace((unsigned char)line[j]))++j;
            auto it=wmap.find(line.substr(i,j-i)); seq.push_back(it==wmap.end()?0:it->second); i=j; }
        seq.push_back(EOS);
        u64 h3=LM::pack3(BOS,BOS,BOS);
        for(size_t k=3;k<seq.size();++k){
            ll += q.score(h3, seq[k]);
            cnt++;
            h3=LM::update_hist(h3, seq[k]);
        }
    }
    cerr<<"tokens "<<cnt<<" avg logprob "<<ll/cnt<<" ppl "<<exp(-ll/cnt)<<"\n";
    if(argc>5 && string(argv[5])=="sumcheck"){
        // Check normalization for a sample of histories from the corpus
        vector<u64> hist; vector<u16> wds;
        // re-read first ~50 sentences and collect histories
        in.clear(); in.seekg(0);
        while(getline(in,line) && hist.size()<200){
            seq.assign(3,BOS);
            size_t i=0,n=line.size();
            while(i<n){ while(i<n&&isspace((unsigned char)line[i]))++i; if(i>=n)break; size_t j=i; while(j<n&&!isspace((unsigned char)line[j]))++j;
                auto it=wmap.find(line.substr(i,j-i)); seq.push_back(it==wmap.end()?0:it->second); i=j; }
            u64 h3=LM::pack3(BOS,BOS,BOS);
            for(size_t k=3;k<seq.size();++k){ hist.push_back(h3); wds.push_back(seq[k]); h3=LM::update_hist(h3,seq[k]); }
        }
        double maxdev=0, avgdev=0;
        for(size_t s=0;s<hist.size();s+=5){
            double sum=0;
            for(u32 w=0;w<lm.V;w++) sum += exp((double)lm.query_raw(hist[s],w));
            double dev=fabs(sum-1.0);
            maxdev=max(maxdev,dev); avgdev+=dev;
        }
        cerr<<"sumcheck n="<<(hist.size()+4)/5<<" avg_dev "<<avgdev/((hist.size()+4)/5)<<" max_dev "<<maxdev<<"\n";
    }
    return 0;
}


struct FlatMap128 {
    vector<u64> lo, hi;
    vector<u32> val;
    size_t sz=0, mask=0;
    FlatMap128(){}
    FlatMap128(size_t cap){ init(cap); }
    void init(size_t cap){
        cap=next_pow2(max<size_t>(16,cap));
        lo.assign(cap,0); hi.assign(cap,0); val.assign(cap,0); mask=cap-1; sz=0;
    }
    static inline size_t slot_hash(u64 l, u64 h, size_t mask){
        return splitmix64(l ^ splitmix64(h + 0x9e3779b97f4a7c15ULL)) & mask;
    }
    void rehash(size_t newcap){
        newcap=next_pow2(max<size_t>(16, sz*2+16));
        vector<u64> nl(newcap,0), nh(newcap,0); vector<u32> nv(newcap,0);
        size_t nmask=newcap-1;
        for(size_t i=0;i<lo.size();++i) if(lo[i]!=0 || hi[i]!=0){
            size_t j=slot_hash(lo[i],hi[i],nmask);
            while(nl[j]!=0 || nh[j]!=0) j=(j+1)&nmask;
            nl[j]=lo[i]; nh[j]=hi[i]; nv[j]=val[i];
        }
        lo.swap(nl); hi.swap(nh); val.swap(nv); mask=nmask;
    }
    inline u32 get_or_insert(u128 key, u32 newval){
        if(sz*10 >= lo.size()*7) rehash(lo.size()*2);
        u64 l=(u64)key, h=(u64)(key>>64);
        size_t i=slot_hash(l,h,mask);
        while(true){
            if(lo[i]==0 && hi[i]==0){ lo[i]=l; hi[i]=h; val[i]=newval; ++sz; return newval; }
            if(lo[i]==l && hi[i]==h) return val[i];
            i=(i+1)&mask;
        }
    }
    inline bool get(u128 key, u32 &out) const {
        if(lo.empty()) return false;
        u64 l=(u64)key, h=(u64)(key>>64);
        size_t i=slot_hash(l,h,mask);
        while(true){
            if(lo[i]==0 && hi[i]==0) return false;
            if(lo[i]==l && hi[i]==h){ out=val[i]; return true; }
            i=(i+1)&mask;
        }
    }
    void reserve(size_t n){
        size_t need=n*10/7+16;
        if(need>lo.size()) rehash(next_pow2(need));
    }
};

template<class T> static vector<T> read_vec_bin(const string &path){
    ifstream in(path, ios::binary | ios::ate);
    if(!in) throw runtime_error("cannot open "+path);
    size_t n = in.tellg() / sizeof(T);
    in.seekg(0);
    vector<T> v(n);
    in.read((char*)v.data(), n*sizeof(T));
    return v;
}

struct LexTable {
    u32 rows=0, K=0;
    vector<i32> ids;
    vector<float> logp;
    vector<float> nullp;
    FlatMap64 pairmap;
    void load(const string &path){
        ifstream in(path, ios::binary);
        if(!in) throw runtime_error("cannot open "+path);
        char magic[4]; u32 rows2,K2; in.read(magic,4); in.read((char*)&rows2,4); in.read((char*)&K2,4);
        rows=rows2; K=K2;
        ids.resize((size_t)rows*K); logp.resize((size_t)rows*K); nullp.resize(rows);
        in.read((char*)ids.data(), (size_t)rows*K*4);
        in.read((char*)logp.data(), (size_t)rows*K*4);
        in.read((char*)nullp.data(), (size_t)rows*4);
        // Build fast hash for topK pairs
        size_t nn=0; for(auto x: ids) if(x>=0) nn++;
        pairmap.init(next_pow2(nn*1.6+16));
        for(u32 r=0;r<rows;r++){
            for(u32 k=0;k<K;k++){
                i32 id=ids[(size_t)r*K+k];
                if(id>=0){
                    u64 key=((u64)r<<32)|(u32)id;
                    pairmap.set(key, float_to_bits(logp[(size_t)r*K+k]));
                }
            }
        }
    }
    inline bool get_logp(u32 r, u32 c, float &out) const {
        u32 v;
        if(!pairmap.get(((u64)r<<32)|c, v)) return false;
        out=bits_to_float(v); return true;
    }
};

#pragma pack(push,1)
struct PairEntry {
    u32 src_id, tgt_id, count;
    float lex_ef_sum, lex_fe_sum;
    u32 oc[3];
    float rank;
};
struct PhraseEntryDisk {
    u16 len;
    u16 ids[8];
    float feat[14];
};
struct PhraseGroupDisk {
    u64 lo, hi;
    u32 offset, count;
};
#pragma pack(pop)

static inline int key_bit_length(u128 x){
    u64 h=(u64)(x>>64);
    if(h==0){ u64 l=(u64)x; return l==0?0:64-__builtin_clzll(l); }
    return 128-__builtin_clzll(h);
}
static inline int src_key_len(u128 x){
    int bits=key_bit_length(x);
    return (bits + 16) / 17;
}
static inline u128 pack_src_key(const vector<u32> &src, int a, int b){
    u128 k=0;
    for(int i=a;i<=b;i++) k=(k<<17)|(u32)src[i];
    return k;
}
static inline u128 pack_tgt_key(const vector<u16> &tgt, int a, int b){
    u128 k=0;
    for(int i=a;i<=b;i++) k=(k<<16)|(u32)tgt[i];
    return k;
}

static int cmd_extract(int argc, char** argv){
    if(argc<4){ cerr<<"usage: extract art_dir out_phrase [max_per_src]\n"; return 1; }
    string ad=argv[2];
    string out_path=argv[3];
    int max_per_src = (argc>4)? atoi(argv[4]) : 20;
    int expand_side = (argc>5)? atoi(argv[5]) : 99;
    int min_src_total = (argc>6)? atoi(argv[6]) : 1;
    int min_pair_count = (argc>7)? atoi(argv[7]) : 1;
    const int MS=7, MT=8;
    auto so = read_vec_bin<i32>(ad+"/src_offsets.bin");
    auto to = read_vec_bin<i32>(ad+"/tgt_offsets.bin");
    auto src_ids = read_vec_bin<i32>(ad+"/src_ids.bin");
    auto tgt_ids = read_vec_bin<u16>(ad+"/tgt_ids.bin");
    auto al_offs = read_vec_bin<i32>(ad+"/align_offsets.bin");
    auto al_pairs = read_vec_bin<u32>(ad+"/align_pairs.bin");
    size_t N = so.size()-1;
    cerr<<"loaded N="<<N<<" src_tokens="<<src_ids.size()<<" tgt_tokens="<<tgt_ids.size()<<" align_pairs="<<al_pairs.size()<<"\n";
    LexTable lex_st, lex_ts;
    lex_st.load(ad+"/lex_src.bin");
    lex_ts.load(ad+"/lex_tgt.bin");
    cerr<<"lex tables rows "<<lex_st.rows<<" "<<lex_ts.rows<<" K "<<lex_st.K<<"\n";

    FlatMap128 src_map, tgt_map;
    src_map.init(1<<22); tgt_map.init(1<<22);
    vector<u128> src_keys; src_keys.reserve(4000000); src_keys.push_back(0); // 1-based
    vector<u128> tgt_keys; tgt_keys.reserve(3000000); tgt_keys.push_back(0);
    FlatMap64 pair_map(next_pow2(4*1024*1024));
    vector<PairEntry> entries; entries.reserve(8000000);

    const int MAXL=256, MAXLINKS=2048;
    static int a2min[MAXL], a2max[MAXL], t2min[MAXL], t2max[MAXL];
    static int deg_s[MAXL], deg_t[MAXL], off_s[MAXL+1], off_t[MAXL+1], cur_s[MAXL], cur_t[MAXL];
    static int vals_s[MAXLINKS], vals_t[MAXLINKS];

    const float UNALIGNED_LOG=-9.787f, UNSEEN_LOG=-9.787f;
    auto start=chrono::steady_clock::now();
    uint64_t total_occ=0, total_valid_span=0;
    for(size_t s=0;s<N;s++){
        int sa=so[s], sb=so[s+1], ta=to[s], tb=to[s+1];
        int I=sb-sa, J=tb-ta;
        if(I>MAXL || J>MAXL){ cerr<<"sentence too long "<<I<<" "<<J<<"\n"; return 1; }
        for(int i=0;i<I;i++){ a2min[i]=J; a2max[i]=-1; deg_s[i]=0; }
        for(int j=0;j<J;j++){ t2min[j]=I; t2max[j]=-1; deg_t[j]=0; }
        int p0=al_offs[s], p1=al_offs[s+1];
        for(int p=p0;p<p1;p++){
            u32 code=al_pairs[p];
            int i=code>>16; int j=code&0xFFFF;
            if(i<I && j<J){
                if(j<a2min[i]) a2min[i]=j; if(j>a2max[i]) a2max[i]=j;
                if(i<t2min[j]) t2min[j]=i; if(i>t2max[j]) t2max[j]=i;
                deg_s[i]++; deg_t[j]++;
            }
        }
        // build CSR
        off_s[0]=0; for(int i=0;i<I;i++){ off_s[i+1]=off_s[i]+deg_s[i]; cur_s[i]=off_s[i]; }
        off_t[0]=0; for(int j=0;j<J;j++){ off_t[j+1]=off_t[j]+deg_t[j]; cur_t[j]=off_t[j]; }
        for(int p=p0;p<p1;p++){
            u32 code=al_pairs[p]; int i=code>>16; int j=code&0xFFFF;
            if(i<I && j<J){ vals_s[cur_s[i]++]=j; vals_t[cur_t[j]++]=i; }
        }
        if(I==0 || J==0) continue;
        const u32 *sids = (const u32*)&src_ids[sa];
        const u16 *tids = &tgt_ids[ta];
        // loop source spans
        for(int i1=0;i1<I;i1++){
            int minj=J, maxj=-1;
            u128 skey=0;
            for(int i2=i1; i2<I && i2<i1+MS; i2++){
                skey = (skey<<17) | (u128)(u32)src_ids[sa+i2];
                if(a2min[i2]<J){ if(a2min[i2]<minj) minj=a2min[i2]; if(a2max[i2]>maxj) maxj=a2max[i2]; }
                if(maxj<0) continue;
                // core consistency
                bool core=false;
                for(int j=minj;j<=maxj;j++){
                    if(t2min[j]<I){ if(t2min[j]>=i1 && t2max[j]<=i2){ core=true; break; } }
                }
                // need ALL aligned target words in core to have sources inside span
                bool ok=true;
                for(int j=minj;j<=maxj;j++) if(t2min[j]<I){
                    if(t2min[j]<i1 || t2max[j]>i2){ ok=false; break; }
                }
                if(!ok) continue;
                // expand boundaries over compatible/unaligned target words
                int left=0;
                while(minj-left-1>=0){
                    int j=minj-left-1;
                    if(t2min[j]<I && (t2min[j]<i1 || t2max[j]>i2)) break;
                    left++;
                }
                int right=0;
                while(maxj+right+1<J){
                    int j=maxj+right+1;
                    if(t2min[j]<I && (t2min[j]<i1 || t2max[j]>i2)) break;
                    right++;
                }
                if(left > expand_side) left=expand_side;
                if(right > expand_side) right=expand_side;
                u32 sid_phrase = src_map.get_or_insert(skey, (u32)src_keys.size());
                if((size_t)sid_phrase == src_keys.size()) src_keys.push_back(skey);
                int j1lo=max(0,minj-left), j1hi=minj;
                int j2hi_all=min(J-1,maxj+right);
                for(int j1=j1lo;j1<=j1hi;j1++){
                    int j2lo=maxj;
                    int j2hi=min(j2hi_all, j1+MT-1);
                    for(int j2=j2lo;j2<=j2hi;j2++){
                        total_valid_span++;
                        u128 tkey=0;
                        for(int j=j1;j<=j2;j++) tkey=(tkey<<16)|(u128)tids[j];
                        u32 tid_phrase = tgt_map.get_or_insert(tkey, (u32)tgt_keys.size());
                        if((size_t)tid_phrase == tgt_keys.size()) tgt_keys.push_back(tkey);
                        u64 pkey=((u64)tid_phrase<<32)|sid_phrase;
                        u32 pv=0;
                        bool found=pair_map.get(pkey, pv);
                        u32 eidx;
                        if(!found){
                            eidx=(u32)entries.size();
                            pair_map.set(pkey, eidx+1);
                            PairEntry e{}; e.src_id=sid_phrase; e.tgt_id=tid_phrase; e.count=0;
                            entries.push_back(e);
                        } else eidx=pv-1;
                        PairEntry &e=entries[eidx];
                        // lexical weights
                        float lex_ef=0.0f;
                        for(int j=j1;j<=j2;j++){
                            int n=deg_t[j];
                            if(n==0){ lex_ef += UNALIGNED_LOG; }
                            else{
                                float sum=0.0f;
                                for(int z=off_t[j]; z<off_t[j+1]; z++){
                                    int i=vals_t[z];
                                    float lp;
                                    if(!lex_st.get_logp((u32)src_ids[sa+i], (u32)tids[j], lp)) lp=UNSEEN_LOG;
                                    if(lp < -12.0f) lp=-12.0f;
                                    sum += lp;
                                }
                                lex_ef += sum/(float)n;
                            }
                        }
                        float lex_fe=0.0f;
                        for(int i=i1;i<=i2;i++){
                            int n=deg_s[i];
                            if(n==0){ lex_fe += UNALIGNED_LOG; }
                            else{
                                float sum=0.0f;
                                for(int z=off_s[i]; z<off_s[i+1]; z++){
                                    int j=vals_s[z];
                                    float lp;
                                    if(!lex_ts.get_logp((u32)tids[j], (u32)src_ids[sa+i], lp)) lp=UNSEEN_LOG;
                                    if(lp < -12.0f) lp=-12.0f;
                                    sum += lp;
                                }
                                lex_fe += sum/(float)n;
                            }
                        }
                        // orientation relative to left source neighbor
                        int oclass=-1;
                        if(i1>0 && deg_s[i1-1]>0){
                            int tj=vals_s[off_s[i1-1]];
                            if(tj<j1) oclass=0;
                            else if(tj>j2) oclass=1;
                            else oclass=2;
                        }
                        e.count++;
                        e.lex_ef_sum += lex_ef;
                        e.lex_fe_sum += lex_fe;
                        if(oclass>=0) e.oc[oclass]++;
                        total_occ++;
                    }
                }
            }
        }
        if((s & 16383)==16383){
            auto now=chrono::steady_clock::now();
            cerr<<"  sent "<<s+1<<" / "<<N<<" entries "<<entries.size()<<" srcphr "<<src_keys.size()-1<<" tgtphr "<<tgt_keys.size()-1<<" occ "<<total_occ<<" time "<<chrono::duration<double>(now-start).count()<<"s\n";
        }
    }
    auto now=chrono::steady_clock::now();
    cerr<<"extract done: pairs "<<entries.size()<<" srcphr "<<src_keys.size()-1<<" tgtphr "<<tgt_keys.size()-1<<" occ "<<total_occ<<" time "<<chrono::duration<double>(now-start).count()<<"s\n";

    // totals
    vector<u32> src_total(src_keys.size(),0), tgt_total(tgt_keys.size(),0);
    for(auto &e: entries){ src_total[e.src_id]+=e.count; tgt_total[e.tgt_id]+=e.count; }
    for(auto &e: entries){
        float lpef=logf((float)e.count/(float)max<u32>(1,src_total[e.src_id]));
        float lpfe=logf((float)e.count/(float)max<u32>(1,tgt_total[e.tgt_id]));
        int sl=max(1,src_key_len(src_keys[e.src_id]));
        int tl=max(1,(key_bit_length(tgt_keys[e.tgt_id])+15)/16);
        float lef=(e.lex_ef_sum/(float)e.count)/(float)tl;
        float lfe=(e.lex_fe_sum/(float)e.count)/(float)sl;
        e.rank = 0.50f*lpef + 0.20f*lpfe + 0.30f*lef + 0.20f*lfe;
    }
    cerr<<"sorting entries...\n";
    sort(entries.begin(), entries.end(), [](const PairEntry &a, const PairEntry &b){
        if(a.src_id != b.src_id) return a.src_id < b.src_id;
        return a.rank > b.rank;
    });
    cerr<<"sorted ("<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<"s)\n";
    // build groups / pruned entries
    vector<PhraseGroupDisk> groups;
    vector<PhraseEntryDisk> out_entries;
    groups.reserve(src_keys.size()); out_entries.reserve(entries.size()/2+1);
    size_t idx=0;
    while(idx<entries.size()){
        u32 sid=entries[idx].src_id;
        size_t end=idx;
        while(end<entries.size() && entries[end].src_id==sid) end++;
        if((int)src_total[sid] < min_src_total){ idx=end; continue; }
        // count entries passing min_pair_count (sorted by rank)
        size_t avail=0;
        for(size_t z=idx; z<end && avail<(size_t)max_per_src; z++) if((int)entries[z].count >= min_pair_count) avail++;
        size_t keep=min<size_t>(end-idx, (size_t)max_per_src);
        u32 off=(u32)out_entries.size();
        size_t emitted=0;
        for(size_t z=idx; z<end && emitted<keep; z++){
            PairEntry &e=entries[z];
            if((int)e.count < min_pair_count) continue;
            PhraseEntryDisk pe{}; memset(&pe,0,sizeof(pe));
            u128 tk=tgt_keys[e.tgt_id];
            int tl=0;
            // decode target key (low 16-bit chunks, reverse)
            u16 tmp[8]; u128 x=tk;
            while(x>0 && tl<8){ tmp[tl++]=(u16)(x & 0xFFFF); x >>= 16; }
            pe.len=(u16)tl;
            for(int q=0;q<tl;q++) pe.ids[q]=tmp[tl-1-q];
            float lpef=logf((float)e.count/(float)max<u32>(1,src_total[sid]));
            float lpfe=logf((float)e.count/(float)max<u32>(1,tgt_total[e.tgt_id]));
            int sl=max(1,src_key_len(src_keys[sid]));
            int tllen=max(1,(int)tl);
            float lef=(e.lex_ef_sum/(float)e.count)/(float)tllen;
            float lfe=(e.lex_fe_sum/(float)e.count)/(float)sl;
            float lef_raw=e.lex_ef_sum/(float)e.count;
            float lfe_raw=e.lex_fe_sum/(float)e.count;
            pe.feat[0]=lpef; pe.feat[1]=lpfe; pe.feat[2]=lef; pe.feat[3]=lfe;
            double tot=e.oc[0]+e.oc[1]+e.oc[2];
            double alpha=0.5;
            for(int o=0;o<3;o++){
                double po=(e.oc[o]+alpha)/(tot+3*alpha);
                pe.feat[4+o]=(float)log(po);
            }
            pe.feat[7]=logf((float)max<u32>(1,e.count));
            pe.feat[8]=logf((float)max<u32>(1,src_total[sid]));
            pe.feat[9]=logf((float)max<u32>(1,tgt_total[e.tgt_id]));
            pe.feat[10]=logf((float)tllen/(float)sl);
            pe.feat[11]=logf((float)sl);
            pe.feat[12]=lef_raw;
            pe.feat[13]=lfe_raw;
            out_entries.push_back(pe);
            emitted++;
        }
        if(emitted==0){ idx=end; continue; }
        u128 sk=src_keys[sid];
        groups.push_back({(u64)sk, (u64)(sk>>64), off, (u32)emitted});
        idx=end;
    }
    cerr<<"pruned: groups "<<groups.size()<<" entries "<<out_entries.size()<<"\n";
    // write
    {
        ofstream out(out_path, ios::binary);
        out.write("PHT1",4);
        u32 ng=groups.size(), ne=out_entries.size(), ms=MS, mt=MT, nf=14;
        out.write((char*)&ng,4); out.write((char*)&ne,4); out.write((char*)&ms,4); out.write((char*)&mt,4); out.write((char*)&nf,4);
        out.write((char*)groups.data(), groups.size()*sizeof(PhraseGroupDisk));
        out.write((char*)out_entries.data(), out_entries.size()*sizeof(PhraseEntryDisk));
    }
    cerr<<"wrote "<<out_path<<" ("<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<"s)\n";
    return 0;
}


struct DecodeParams {
    float w_lm=0.5f, w_ef=0.2f, w_fe=0.2f, w_lexef=0.2f, w_lexfe=0.2f, w_orient_m=0.2f, w_orient_s=0.2f, w_orient_d=0.2f;
    float w_dist=-0.05f, w_word=0.0f, w_phrase=0.0f;
    float w_fallback=-1.0f, w_copy=-2.0f, w_delete=-5.0f, w_oov=-4.0f;
    float w_count=0.0f, w_srccount=0.0f, w_tgtcount=0.0f, w_lratio=0.0f, w_srclen=0.0f;
    float w_lexef_raw=0.0f, w_lexfe_raw=0.0f;
    int beam=60, dist_limit=10, max_opts=8, nlex=6;
    static bool parse(const string &s, DecodeParams &p){
        auto eq=s.find('='); if(eq==string::npos) return false;
        string k=s.substr(0,eq), v=s.substr(eq+1);
        try{
            double dv=stod(v);
            if(k=="lm") p.w_lm=dv; else if(k=="ef") p.w_ef=dv; else if(k=="fe") p.w_fe=dv;
            else if(k=="lexef") p.w_lexef=dv; else if(k=="lexfe") p.w_lexfe=dv;
            else if(k=="orient"){ p.w_orient_m=dv; p.w_orient_s=dv; p.w_orient_d=dv; } else if(k=="orientm") p.w_orient_m=dv; else if(k=="orients") p.w_orient_s=dv; else if(k=="orientd") p.w_orient_d=dv; else if(k=="dist") p.w_dist=dv;
            else if(k=="word") p.w_word=dv; else if(k=="phrase") p.w_phrase=dv;
            else if(k=="fallback") p.w_fallback=dv; else if(k=="copy") p.w_copy=dv;
            else if(k=="delete") p.w_delete=dv; else if(k=="oov") p.w_oov=dv; else if(k=="count") p.w_count=dv; else if(k=="srccount") p.w_srccount=dv; else if(k=="tgtcount") p.w_tgtcount=dv; else if(k=="lratio") p.w_lratio=dv; else if(k=="srclen") p.w_srclen=dv; else if(k=="lexefraw") p.w_lexef_raw=dv; else if(k=="lexferaw") p.w_lexfe_raw=dv;
            else if(k=="beam") p.beam=(int)dv; else if(k=="dist_limit") p.dist_limit=(int)dv;
            else if(k=="max_opts") p.max_opts=(int)dv; else if(k=="nlex") p.nlex=(int)dv;
            else return false;
        }catch(...){ return false; }
        return true;
    }
};
static ostream& operator<<(ostream& os, const DecodeParams& p){
    os<<"beam="<<p.beam<<" dist_limit="<<p.dist_limit<<" max_opts="<<p.max_opts<<" nlex="<<p.nlex
      <<" lm="<<p.w_lm<<" ef="<<p.w_ef<<" fe="<<p.w_fe<<" lexef="<<p.w_lexef<<" lexfe="<<p.w_lexfe
      <<" orientm="<<p.w_orient_m<<" orients="<<p.w_orient_s<<" orientd="<<p.w_orient_d<<" dist="<<p.w_dist<<" word="<<p.w_word<<" phrase="<<p.w_phrase
      <<" fallback="<<p.w_fallback<<" copy="<<p.w_copy<<" delete="<<p.w_delete<<" oov="<<p.w_oov
      <<" count="<<p.w_count<<" srccount="<<p.w_srccount<<" tgtcount="<<p.w_tgtcount<<" lratio="<<p.w_lratio<<" srclen="<<p.w_srclen<<" lexefraw="<<p.w_lexef_raw<<" lexferaw="<<p.w_lexfe_raw;
    return os;
}

struct MemEntry {
    u16 ids[8];
    u8 len;
    u8 pad[3];
    float base;
    float orient[3];
}; // 36 bytes

struct PhraseTable {
    vector<MemEntry> entries;
    vector<u32> group_off, group_cnt;
    FlatMap128 map; // key -> group idx + 1
    void load(const string &path, const DecodeParams &P){
        ifstream in(path, ios::binary);
        if(!in) throw runtime_error("cannot open phrase table");
        char magic[4]; u32 ng,ne,ms,mt,nf; in.read(magic,4);
        in.read((char*)&ng,4); in.read((char*)&ne,4); in.read((char*)&ms,4); in.read((char*)&mt,4); in.read((char*)&nf,4);
        if(nf!=14) throw runtime_error("bad phrase feature count");
        vector<PhraseGroupDisk> gd(ng);
        in.read((char*)gd.data(), (size_t)ng*sizeof(PhraseGroupDisk));
        group_off.resize(ng); group_cnt.resize(ng);
        map.init(next_pow2((size_t)ng*1.5+16));
        for(u32 i=0;i<ng;i++){
            group_off[i]=gd[i].offset; group_cnt[i]=gd[i].count;
            u128 k=((u128)gd[i].hi<<64)|(u128)gd[i].lo;
            map.get_or_insert(k, i+1);
        }
        vector<PhraseEntryDisk> disk(ne);
        in.read((char*)disk.data(), (size_t)ne*sizeof(PhraseEntryDisk));
        entries.resize(ne);
        for(u32 i=0;i<ne;i++){
            MemEntry &m=entries[i]; memset(&m,0,sizeof(m));
            m.len=disk[i].len;
            for(int k=0;k<8;k++) m.ids[k]=disk[i].ids[k];
            float base = P.w_ef*disk[i].feat[0] + P.w_fe*disk[i].feat[1]
                       + P.w_lexef*disk[i].feat[2] + P.w_lexfe*disk[i].feat[3]
                       + P.w_count*disk[i].feat[7] + P.w_srccount*disk[i].feat[8]
                       + P.w_tgtcount*disk[i].feat[9] + P.w_lratio*disk[i].feat[10]
                       + P.w_srclen*disk[i].feat[11]
                       + P.w_lexef_raw*disk[i].feat[12] + P.w_lexfe_raw*disk[i].feat[13]
                       + P.w_word*(float)m.len + P.w_phrase;
            m.base=base;
            m.orient[0]=P.w_orient_m*disk[i].feat[4]; m.orient[1]=P.w_orient_s*disk[i].feat[5]; m.orient[2]=P.w_orient_d*disk[i].feat[6];
        }
        // Group entries are in extraction rank order. If max_opts is smaller than group size,
        // retain only the first max_opts entries in rank order; otherwise all are considered.
        cerr<<"phrase table loaded groups "<<ng<<" entries "<<ne<<"\n";
    }
};

struct LexArrays {
    u32 rows=0,K=0;
    vector<i32> ids;
    vector<float> logp;
    vector<float> nullp;
    void load(const string &path){
        ifstream in(path, ios::binary);
        if(!in) throw runtime_error("cannot open lex");
        char magic[4]; in.read(magic,4);
        in.read((char*)&rows,4); in.read((char*)&K,4);
        ids.resize((size_t)rows*K); logp.resize((size_t)rows*K); nullp.resize(rows);
        in.read((char*)ids.data(), (size_t)rows*K*4);
        in.read((char*)logp.data(), (size_t)rows*K*4);
        in.read((char*)nullp.data(), (size_t)rows*4);
    }
    inline bool get_pair(u32 r,u32 c,float &out) const {
        if(r>=rows) return false;
        const i32* row=&ids[(size_t)r*K];
        const float* lp=&logp[(size_t)r*K];
        for(u32 k=0;k<K;k++){
            if(row[k]==(i32)c){ out=lp[k]; return true; }
            if(row[k]<0) return false;
        }
        return false;
    }
};

struct StateKey { u64 a,b,c; };
static inline bool operator==(const StateKey&x,const StateKey&y){ return x.a==y.a && x.b==y.b && x.c==y.c; }
static inline u64 key_hash(const StateKey&k){ return splitmix64(k.a ^ splitmix64(k.b + splitmix64(k.c+0x123456789abcdefULL))); }

struct Candidate {
    float score;
    float fc_cov;
    float rank_score;
    StateKey key;
    i32 parent;      // index in kept_states, -1 for start
    u8 opt_type;     // 0 phrase entry, 1 single token, 2 delete, 3 start
    u32 opt_ref;
    u16 span_start, span_end;
};

struct SeenSet {
    vector<StateKey> keys;
    vector<u32> gen;
    u32 cur=0;
    size_t mask=0;
    void init(size_t cap){
        cap=next_pow2(max<size_t>(64,cap));
        keys.assign(cap, StateKey{0,0,0}); gen.assign(cap,0); mask=cap-1; cur=0;
    }
    void clear(){ cur++; if(cur==0){ fill(gen.begin(),gen.end(),0); cur=1; } }
    inline bool insert(const StateKey &k){
        size_t i=key_hash(k)&mask;
        while(gen[i]==cur){
            if(keys[i]==k) return false;
            i=(i+1)&mask;
        }
        gen[i]=cur; keys[i]=k; return true;
    }
};

static void prune_stack(vector<Candidate> &v, size_t keep, SeenSet &seen){
    if(v.empty()) return;
    if(v.size() > keep*6){
        size_t topn=min(v.size(), keep*4);
        nth_element(v.begin(), v.begin()+topn, v.end(), [](const Candidate&a,const Candidate&b){ return a.score>b.score; });
        v.resize(topn);
    }
    sort(v.begin(), v.end(), [](const Candidate&a,const Candidate&b){ return a.score>b.score; });
    seen.clear();
    size_t out=0;
    for(size_t i=0;i<v.size() && out<keep;i++){
        if(seen.insert(v[i].key)){
            if(out!=i) v[out]=v[i];
            out++;
        }
    }
    v.resize(out);
}

struct FallbackOpt {
    u8 len; // 0 delete, 1 token
    u32 tok;
    float base;
};

struct DecodeWorkspace {
    long long trM=0,trS=0,trD=0,nphr=0,ntok=0;
    vector<vector<Candidate>> stacks;
    vector<Candidate> kept_states;
    vector<int> span_group; // I*MS
    vector<u64> span_m0, span_m1;
    vector<vector<FallbackOpt>> fallbacks;
    vector<float> word_fc, span_fc;
    float total_fc=0.0f;
    vector<string> dyn_strings;
    SeenSet seen;
    LM::Query lmq;
    DecodeWorkspace(const LM* lm, int beam): lmq(lm, 19) { seen.init(next_pow2((size_t)max(64, beam*8))); }
};

static vector<string> split_ws(const string &line){
    vector<string> toks; size_t i=0,n=line.size();
    while(i<n){ while(i<n && isspace((unsigned char)line[i])) ++i; if(i>=n)break; size_t j=i; while(j<n && !isspace((unsigned char)line[j])) ++j; toks.push_back(line.substr(i,j-i)); i=j; }
    return toks;
}

static inline int first_uncovered_pos(u64 m0, u64 m1, int I){
    u64 inv=~m0;
    if(inv){ int b=__builtin_ctzll(inv); if(b<I) return b; }
    if(I>64){ u64 inv1=~m1; if(inv1){ int b=64+__builtin_ctzll(inv1); if(b<I) return b; } }
    return I;
}
static string decode_chunk(const vector<string> &toks,
                           const PhraseTable &pt, const LM &lm,
                           const LexArrays &lex_src, const LexArrays &lex_tgt,
                           const unordered_map<string,u32> &src_map,
                           const unordered_map<string,u32> &tgt_map,
                           const vector<i32> &copy_target,
                           const vector<string> &tgt_vocab,
                           const DecodeParams &P,
                           DecodeWorkspace &ws)
{
    int I=(int)toks.size();
    const int MS=7;
    ws.stacks.assign(I+1, {});
    ws.kept_states.clear();
    ws.span_group.assign((size_t)I*MS, -1);
    ws.span_m0.assign((size_t)I*MS, 0);
    ws.span_m1.assign((size_t)I*MS, 0);
    ws.fallbacks.assign(I, {});
    ws.dyn_strings.clear();
    vector<u32> src_ids(I,0);
    for(int i=0;i<I;i++){
        auto it=src_map.find(toks[i]);
        src_ids[i] = (it==src_map.end())?0:it->second;
    }
    // span masks and phrase lookups
    for(int i=0;i<I;i++){
        u128 key=0;
        for(int l=1; l<=MS && i+l<=I; l++){
            u32 sid=src_ids[i+l-1];
            // masks
            u64 m0=0,m1=0;
            for(int z=i; z<i+l; z++){
                if(z<64) m0 |= (1ULL<<z); else m1 |= (1ULL<<(z-64));
            }
            int idx=i*MS+(l-1);
            ws.span_m0[idx]=m0; ws.span_m1[idx]=m1;
            if(sid==0){ break; } // any span containing OOV cannot match phrase table
            key = (key<<17) | (u128)sid;
            u32 gv=0;
            if(pt.map.get(key,gv)) ws.span_group[idx]=(int)(gv-1);
        }
    }
    const float REV_FLOOR=-10.0f;
    // precompute fallbacks for each position (only used when no phrase group)
    auto dyn_token = [&](const string &s)->u32{
        for(size_t k=0;k<ws.dyn_strings.size();k++) if(ws.dyn_strings[k]==s) return 1000000u+(u32)k;
        ws.dyn_strings.push_back(s);
        return 1000000u+(u32)(ws.dyn_strings.size()-1);
    };
    for(int i=0;i<I;i++){
        u32 sid=src_ids[i];
        auto &fb=ws.fallbacks[i];
        // lexical options from lex_src
        if(sid>0 && sid<lex_src.rows){
            const i32* row=&lex_src.ids[(size_t)sid*lex_src.K];
            const float* lp=&lex_src.logp[(size_t)sid*lex_src.K];
            int added=0;
            for(u32 k=0;k<lex_src.K && added<P.nlex;k++){
                if(row[k]<0) break;
                u32 tid=(u32)row[k];
                float lpef=lp[k];
                float lpfe;
                if(!lex_tgt.get_pair(tid,sid,lpfe)) lpfe=REV_FLOOR;
                float base=(P.w_ef+P.w_lexef)*lpef + (P.w_fe+P.w_lexfe)*lpfe + P.w_word + P.w_fallback;
                fb.push_back({1,tid,base});
                added++;
            }
        }
        // copy if token exists in target vocab
        i32 ct=-1;
        if(sid>0 && sid<(u32)copy_target.size()) ct=copy_target[sid];
        else {
            auto it=tgt_map.find(toks[i]);
            if(it!=tgt_map.end()) ct=(i32)it->second;
        }
        if(ct>=0){
            float base=P.w_copy + P.w_word;
            fb.push_back({1,(u32)ct,base});
        } else if(sid==0 || (sid>0 && sid<lex_src.rows && lex_src.ids[(size_t)sid*lex_src.K]<0)){
            // unknown/no useful lexicon: allow copying original token as dynamic output
            u32 dt=dyn_token(toks[i]);
            float base=P.w_oov + P.w_word;
            fb.push_back({1,dt,base});
        }
        // delete option
        fb.push_back({0,0,P.w_delete});
        // sort fallback options by base desc, cap
        sort(fb.begin(), fb.end(), [](const FallbackOpt&a,const FallbackOpt&b){ return a.base>b.base; });
        if((int)fb.size() > P.max_opts+2) fb.resize(P.max_opts+2);
    }
    // future cost per source position (best achievable score density)
    ws.word_fc.assign(I, -1e30f);
    const float AVG_LM_WORD = -2.5f;
    for(int i=0;i<I;i++){
        for(int l=1; l<=MS && i+l<=I; l++){
            int idx=i*MS+(l-1);
            int group=ws.span_group[idx];
            float val=-1e30f;
            if(group>=0){
                u32 goff=pt.group_off[group];
                const MemEntry &e=pt.entries[goff];
                val=(e.base + P.w_lm*(float)e.len*AVG_LM_WORD)/(float)l;
            }
            if(l==1 && group<0){
                for(const auto &fo: ws.fallbacks[i]){
                    float v=fo.base + (fo.len? P.w_lm*AVG_LM_WORD:0.0f);
                    if(v>val) val=v;
                }
            }
            if(val>-1e20f){
                for(int z=i; z<i+l; z++) if(val>ws.word_fc[z]) ws.word_fc[z]=val;
            }
        }
    }
    for(int i=0;i<I;i++) if(ws.word_fc[i]<-1e20f) ws.word_fc[i]=-20.0f;
    ws.total_fc=0.0f;
    for(int i=0;i<I;i++) ws.total_fc += ws.word_fc[i];
    ws.span_fc.assign((size_t)I*MS, 0.0f);
    for(int i=0;i<I;i++){
        float ssum=0.0f;
        for(int l=1; l<=MS && i+l<=I; l++){
            ssum += ws.word_fc[i+l-1];
            ws.span_fc[i*MS+(l-1)] = ssum;
        }
    }
    // initial state
    u64 init_hist = LM::pack3((u16)lm.BOS,(u16)lm.BOS,(u16)lm.BOS);
    Candidate start; start.score=0.0f; start.fc_cov=0.0f; start.rank_score=ws.total_fc; start.key={0,0,(init_hist<<8)|0}; start.parent=-1; start.opt_type=3; start.opt_ref=0; start.span_start=0; start.span_end=0;
    ws.stacks[0].push_back(start);

    for(int c=0;c<I;c++){
        if(ws.stacks[c].empty()) continue;
        prune_stack(ws.stacks[c], (size_t)P.beam, ws.seen);
        // append kept states to global storage
        size_t gbase=ws.kept_states.size();
        ws.kept_states.insert(ws.kept_states.end(), ws.stacks[c].begin(), ws.stacks[c].end());
        size_t ncur=ws.stacks[c].size();
        for(size_t qi=0; qi<ncur; qi++){
            Candidate st=ws.kept_states[gbase+qi];
            i32 gid=(i32)(gbase+qi);
            u64 mask0=st.key.a, mask1=st.key.b;
            int le=(int)(st.key.c & 0xFF)-1;
            u64 hist=st.key.c >> 8;
            int start_lo, start_hi;
            if(le<0){ start_lo=0; start_hi=0; }
            else {
                start_lo=max(0, le + 1 - P.dist_limit);
                start_hi=min(I-1, le + 1 + P.dist_limit);
            }
            for(int start=start_lo; start<=start_hi; start++){
                // if already covered skip
                bool cov = (start<64)? ((mask0>>start)&1ULL) : ((mask1>>(start-64))&1ULL);
                if(cov) continue;
                int distfeat=0;
                if(le>=0){ int d=abs(start-(le+1))-1; if(d<0)d=0; distfeat=d; }
                // spans
                for(int l=1; l<=MS && start+l<=I; l++){
                    int idx=start*MS+(l-1);
                    u64 sm0=ws.span_m0[idx], sm1=ws.span_m1[idx];
                    if((mask0 & sm0) || (mask1 & sm1)) break;
                    int end=start+l-1;
                    int ncovered = c + l;
                    int group=ws.span_group[idx];
                    u64 base_newm0=mask0|sm0, base_newm1=mask1|sm1;
                    int fu=first_uncovered_pos(base_newm0,base_newm1,I);
                    bool reachable = (fu>=I) || ((end + 1 - fu) <= P.dist_limit);
                    if(!reachable) continue;
                    // phrase options
                    if(group>=0){
                        u32 goff=pt.group_off[group];
                        u32 gcnt=pt.group_cnt[group];
                        int nopt=min<int>(gcnt, P.max_opts);
                        int oclass;
                        if(le<0 || start==le+1) oclass=0;
                        else if(start<=le) oclass=1;
                        else oclass=2;
                        u64 newm0=base_newm0, newm1=base_newm1;
                        for(int oi=0; oi<nopt; oi++){
                            const MemEntry &e=pt.entries[goff+oi];
                            u64 h=hist; float lmsum=0.0f;
                            for(int z=0;z<e.len;z++){
                                u32 w=e.ids[z];
                                lmsum += ws.lmq.score(h,w);
                                h=LM::update_hist(h,w);
                            }
                            float sc = st.score + e.base + P.w_lm*lmsum + P.w_dist*(float)distfeat + e.orient[oclass];
                            Candidate cand;
                            cand.score=sc; cand.fc_cov=st.fc_cov + ws.span_fc[idx];
                            cand.rank_score=sc + (ws.total_fc - cand.fc_cov);
                            cand.key={newm0,newm1,(h<<8)|(u64)(end+1)};
                            cand.parent=gid; cand.opt_type=0; cand.opt_ref=goff+oi;
                            cand.span_start=(u16)start; cand.span_end=(u16)end;
                            auto &dest=ws.stacks[ncovered];
                            dest.push_back(cand);
                            if(dest.size() > (size_t)P.beam*12) prune_stack(dest, (size_t)P.beam*4, ws.seen);
                        }
                    }
                    // fallback only for single-word span when no phrase group
                    if(l==1 && group<0){
                        u64 newm0=base_newm0, newm1=base_newm1;
                        for(const FallbackOpt &fo: ws.fallbacks[start]){
                            if(fo.len==0){
                                float sc=st.score + fo.base + P.w_dist*(float)distfeat;
                                Candidate cand;
                                cand.score=sc; cand.fc_cov=st.fc_cov + ws.span_fc[idx];
                                cand.rank_score=sc + (ws.total_fc - cand.fc_cov);
                                cand.key={newm0,newm1,(hist<<8)|(u64)(end+1)};
                                cand.parent=gid; cand.opt_type=2; cand.opt_ref=0;
                                cand.span_start=(u16)start; cand.span_end=(u16)end;
                                auto &dest=ws.stacks[ncovered]; dest.push_back(cand);
                                if(dest.size()>(size_t)P.beam*12) prune_stack(dest,(size_t)P.beam*4,ws.seen);
                            } else {
                                float lms=ws.lmq.score(hist,fo.tok);
                                u64 h=LM::update_hist(hist,fo.tok);
                                float sc=st.score + fo.base + P.w_lm*lms + P.w_dist*(float)distfeat;
                                Candidate cand;
                                cand.score=sc; cand.fc_cov=st.fc_cov + ws.span_fc[idx];
                                cand.rank_score=sc + (ws.total_fc - cand.fc_cov);
                                cand.key={newm0,newm1,(h<<8)|(u64)(end+1)};
                                cand.parent=gid; cand.opt_type=1; cand.opt_ref=fo.tok;
                                cand.span_start=(u16)start; cand.span_end=(u16)end;
                                auto &dest=ws.stacks[ncovered]; dest.push_back(cand);
                                if(dest.size()>(size_t)P.beam*12) prune_stack(dest,(size_t)P.beam*4,ws.seen);
                            }
                        }
                    }
                }
            }
        }
        // free current stack to save memory
        vector<Candidate>().swap(ws.stacks[c]);
    }
    if(ws.stacks[I].empty()){
        return "";
    }
    prune_stack(ws.stacks[I], (size_t)max(P.beam,1), ws.seen);
    float bestsc=-1e30f; const Candidate* best=nullptr;
    for(const auto &cand: ws.stacks[I]){
        u64 hist=cand.key.c>>8;
        float eos=ws.lmq.score(hist,(u32)lm.EOS);
        float sc=cand.score + P.w_lm*eos;
        if(sc>bestsc){ bestsc=sc; best=&cand; }
    }
    if(!best) return "";
    // traceback
    vector<u32> outtoks;
    vector<u32> span_codes;
    auto emit_candidate = [&](const Candidate &cand){
        if(cand.opt_type!=3) span_codes.push_back(((u32)cand.span_start<<16)|(u32)cand.span_end);
        if(cand.opt_type==0){
            const MemEntry &e=pt.entries[cand.opt_ref];
            for(int k=(int)e.len-1;k>=0;k--) outtoks.push_back(e.ids[k]);
        } else if(cand.opt_type==1){
            outtoks.push_back(cand.opt_ref);
        }
    };
    emit_candidate(*best);
    i32 par=best->parent;
    while(par>=0){
        const Candidate &pc=ws.kept_states[par];
        emit_candidate(pc);
        par=pc.parent;
    }
    reverse(outtoks.begin(),outtoks.end());
    reverse(span_codes.begin(),span_codes.end());
    int prev_end=-1;
    for(u32 code: span_codes){
        int st=(int)(code>>16), en=(int)(code&0xFFFF);
        if(prev_end>=0){
            if(st==prev_end+1) ws.trM++; else if(st<=prev_end) ws.trS++; else ws.trD++;
        }
        prev_end=en;
    }
    ws.ntok += (long long)outtoks.size();
    ws.nphr += (long long)span_codes.size();
    // convert to strings
    string res;
    res.reserve(outtoks.size()*6);
    for(size_t k=0;k<outtoks.size();k++){
        u32 id=outtoks[k];
        string w;
        if(id>=1000000u){
            size_t di=(size_t)(id-1000000u);
            if(di<ws.dyn_strings.size()) w=ws.dyn_strings[di];
        } else {
            if(id < tgt_vocab.size()) w=tgt_vocab[id];
        }
        if(w.empty()) continue;
        if(!res.empty()) res.push_back(' ');
        res += w;
    }
    return res;
}

static int cmd_decode(int argc, char** argv){
    if(argc<6){ cerr<<"usage: decode art_dir phrase lm input output [key=val...]\n"; return 1; }
    string ad=argv[2], phr_path=argv[3], lm_path=argv[4], in_path=argv[5], out_path=argv[6];
    DecodeParams P;
    for(int i=7;i<argc;i++) if(!DecodeParams::parse(argv[i], P)){ cerr<<"bad param "<<argv[i]<<"\n"; return 1; }
    cerr<<"params: "<<P<<"\n";
    LM lm; if(!read_lm(lm_path,lm)){ cerr<<"cannot load LM\n"; return 1; }
    auto sv=read_vocab(ad+"/src_vocab.txt");
    auto tv=read_vocab(ad+"/tgt_vocab.txt");
    unordered_map<string,u32> src_map, tgt_map;
    src_map.reserve(sv.size()*2); tgt_map.reserve(tv.size()*2);
    for(size_t i=0;i<sv.size();i++) src_map.emplace(sv[i],(u32)i);
    for(size_t i=0;i<tv.size();i++) tgt_map.emplace(tv[i],(u32)i);
    vector<i32> copy_target(sv.size(),-1);
    for(size_t i=1;i<sv.size();i++){
        auto it=tgt_map.find(sv[i]);
        if(it!=tgt_map.end() && it->second>0) copy_target[i]=(i32)it->second;
    }
    LexArrays lex_src, lex_tgt;
    lex_src.load(ad+"/lex_src.bin"); lex_tgt.load(ad+"/lex_tgt.bin");
    PhraseTable pt; pt.load(phr_path, P);
    ifstream in(in_path);
    if(!in){ cerr<<"cannot open input\n"; return 1; }
    vector<string> lines; string line;
    while(getline(in,line)){ if(!line.empty() && line.back()=='\r') line.pop_back(); lines.push_back(line); }
    vector<string> results(lines.size());
    auto t0=chrono::steady_clock::now();
    int progress=0;
    int nth=omp_get_max_threads();
    vector<array<long long,5>> tstats(nth);
    for(auto &a: tstats) a={0,0,0,0,0};
    #pragma omp parallel
    {
        int tid=omp_get_thread_num();
        DecodeWorkspace ws(&lm, P.beam);
        #pragma omp for schedule(dynamic,4)
        for(size_t li=0; li<lines.size(); li++){
            auto toks=split_ws(lines[li]);
            if(toks.empty()){ results[li]="."; continue; }
            vector<string> chunks_out;
            size_t p=0;
            while(p<toks.size()){
                size_t remain=toks.size()-p;
                size_t take=min<size_t>(120, remain);
                if(remain>120){
                    // try split at punctuation in [80,120]
                    size_t best=0;
                    for(size_t q=min<size_t>(120,remain); q>80; q--){
                        const string &tk=toks[p+q-1];
                        if(tk=="."||tk==","||tk==";"||tk==":"||tk=="?"||tk=="!"){ best=q; break; }
                    }
                    if(best>0) take=best;
                }
                vector<string> sub(toks.begin()+p, toks.begin()+p+take);
                string out=decode_chunk(sub, pt, lm, lex_src, lex_tgt, src_map, tgt_map, copy_target, tv, P, ws);
                if(!out.empty()) chunks_out.push_back(out);
                p += take;
            }
            string res;
            for(auto &x: chunks_out){ if(!res.empty()) res.push_back(' '); res += x; }
            if(res.empty()){
                // guarantee nonempty output
                auto it=tgt_map.find(toks[0]);
                if(it!=tgt_map.end() && it->second>0) res=toks[0];
                else res=".";
            }
            results[li]=res;
            #pragma omp atomic
            progress++;
            if((progress % 500)==0){
                #pragma omp critical
                cerr<<"decoded "<<progress<<" / "<<lines.size()<<" time "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<"s\n";
            }
        }
        tstats[tid][0]+=ws.trM; tstats[tid][1]+=ws.trS; tstats[tid][2]+=ws.trD; tstats[tid][3]+=ws.nphr; tstats[tid][4]+=ws.ntok;
    }
    { long long a[5]={0,0,0,0,0}; for(auto &x:tstats) for(int z=0;z<5;z++) a[z]+=x[z];
      cerr<<"pathstats segments "<<a[3]<<" words "<<a[4]<<" M "<<a[0]<<" S "<<a[1]<<" D "<<a[2]<<"\n"; }
    ofstream out(out_path);
    if(!out){ cerr<<"cannot write output\n"; return 1; }
    for(auto &r: results) out<<r<<"\n";
    cerr<<"decode done "<<lines.size()<<" lines in "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<"s\n";
    return 0;
}

int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    if(argc<2){ cerr<<"commands: trainlm extract decode\n"; return 1; }
    string cmd=argv[1];
    if(cmd=="trainlm") return cmd_trainlm(argc, argv);
    if(cmd=="lmtest") return cmd_lmtest(argc, argv);
    if(cmd=="extract") return cmd_extract(argc, argv);
    if(cmd=="decode") return cmd_decode(argc, argv);
    cerr<<"unknown command "<<cmd<<"\n";
    return 1;
}
