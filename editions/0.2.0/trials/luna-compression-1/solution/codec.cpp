#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>

#ifndef PPM_MAX_ORDER
#define PPM_MAX_ORDER 22
#endif
#ifndef PPM_ESCAPE_MODE
#define PPM_ESCAPE_MODE 2
#endif
#ifndef PPM_FREQ_MODE
#define PPM_FREQ_MODE 0
#endif
#ifndef PPM_TABLE_SHIFT
#define PPM_TABLE_SHIFT 13
#endif
#ifndef PPM_TABLE_CAP
#define PPM_TABLE_CAP 22
#endif
#ifndef PPM_INTERP
#define PPM_INTERP 1
#endif
#ifndef PPM_MIX_BETA
#define PPM_MIX_BETA 1550
#endif
#ifndef PPM_LAST_MASS
#define PPM_LAST_MASS 22
#endif
#ifndef PPM_SCALE
#define PPM_SCALE 24576
#endif
static constexpr int MAX_ORDER = PPM_MAX_ORDER;
static constexpr int NSYM = 256;
static constexpr uint64_t BASE = 257;

class BitOut {
    FILE *f;
    uint8_t byte = 0;
    unsigned used = 0;
public:
    explicit BitOut(FILE *fp): f(fp) {}
    void put(unsigned b) {
        byte = uint8_t((byte << 1) | (b & 1));
        if (++used == 8) { if (std::fputc(byte, f) == EOF) throw std::runtime_error("write failed"); byte = 0; used = 0; }
    }
    void finish() {
        if (used) { byte <<= (8 - used); if (std::fputc(byte, f) == EOF) throw std::runtime_error("write failed"); byte=0; used=0; }
    }
};
class BitIn {
    FILE *f;
    uint8_t byte=0;
    unsigned left=0;
public:
    explicit BitIn(FILE *fp): f(fp) {}
    unsigned get() {
        if (!left) { int c=std::fgetc(f); byte=(c==EOF)?0:uint8_t(c); left=8; }
        unsigned b=(byte>>7)&1; byte<<=1; --left; return b;
    }
};
class ArithmeticEncoder {
    static constexpr uint32_t HALF=0x80000000u, Q1=0x40000000u, Q3=0xc0000000u;
    BitOut &out;
    uint32_t low=0, high=0xffffffffu;
    uint64_t pending=0;
    void emit(unsigned b) { out.put(b); while (pending) { out.put(b^1); --pending; } }
public:
    explicit ArithmeticEncoder(BitOut &o):out(o){}
    void encode(uint32_t cum, uint32_t freq, uint32_t total, int line=0) {
        if (!freq || !total || uint64_t(cum)+freq>total) { std::fprintf(stderr,"bad arithmetic interval\n"); throw std::runtime_error("bad arithmetic interval"); }
        uint64_t r=uint64_t(high)-low+1;
        uint32_t nl=low + uint32_t((r*cum)/total);
        uint32_t nh=low + uint32_t((r*(uint64_t(cum)+freq))/total) - 1;
        low=nl; high=nh;
        for (;;) {
            if (high < HALF) emit(0);
            else if (low >= HALF) { emit(1); low-=HALF; high-=HALF; }
            else if (low >= Q1 && high < Q3) { ++pending; low-=Q1; high-=Q1; }
            else break;
            low <<= 1; high=(high<<1)|1u;
        }
    }
    void finish() { ++pending; if (low<Q1) emit(0); else emit(1); out.finish(); }
};
class ArithmeticDecoder {
    static constexpr uint32_t HALF=0x80000000u, Q1=0x40000000u, Q3=0xc0000000u;
    BitIn &in;
    uint32_t low=0, high=0xffffffffu, code=0;
public:
    explicit ArithmeticDecoder(BitIn &i):in(i) { for(int j=0;j<32;++j) code=(code<<1)|in.get(); }
    uint32_t getCum(uint32_t total) {
        uint64_t r=uint64_t(high)-low+1;
        uint64_t off=uint64_t(code)-low;
        uint64_t v=((off+1)*total-1)/r;
        if (v>=total) throw std::runtime_error("bad arithmetic code");
        return uint32_t(v);
    }
    void update(uint32_t cum, uint32_t freq, uint32_t total) {
        if (!freq || !total || cum+freq>total) throw std::runtime_error("bad arithmetic interval");
        uint64_t r=uint64_t(high)-low+1;
        uint32_t nl=low + uint32_t((r*cum)/total);
        uint32_t nh=low + uint32_t((r*(uint64_t(cum)+freq))/total) - 1;
        low=nl; high=nh;
        for (;;) {
            if (high < HALF) {}
            else if (low >= HALF) { code-=HALF; low-=HALF; high-=HALF; }
            else if (low >= Q1 && high < Q3) { code-=Q1; low-=Q1; high-=Q1; }
            else break;
            low <<= 1; high=(high<<1)|1u; code=(code<<1)|in.get();
        }
    }
};

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct DenseContext {
    uint16_t count[256];
    uint16_t block[16];
    uint64_t seen[4];
    uint32_t total;
    uint16_t types;
    uint16_t pad;
    DenseContext() : count{}, block{}, seen{}, total(0), types(0), pad(0) {}
    static inline uint32_t weight(uint16_t c) {
#if PPM_FREQ_MODE == 1
        return c ? uint32_t(2)*c-1 : 0;
#elif PPM_FREQ_MODE == 2
        return c ? uint32_t(c)+1 : 0;
#else
        return c;
#endif
    }
    inline void update(uint8_t s) {
        if (total >= 4096) {
            total=0; std::memset(block,0,sizeof(block));
            for (int i=0;i<256;++i) {
                uint16_t v=count[i];
                if (v) { v=uint16_t((v+1)>>1); count[i]=v; total+=v; block[i>>4]+=v; }
            }
        }
        if (!count[s]) { ++types; seen[s>>6] |= uint64_t(1) << (s&63); }
        ++count[s]; ++total; ++block[s>>4]; pad=s;
    }
    inline uint32_t prefix(uint8_t s) const {
        unsigned b=s>>4;
        uint32_t v=0;
        for (unsigned j=0;j<b;++j) {
#if PPM_FREQ_MODE == 1
            unsigned sw=j>>2, sh=(j&3)*16;
            v+=uint32_t(2)*block[j]-__builtin_popcountll((seen[sw]>>sh)&0xffffu);
#else
            v+=block[j];
#endif
        }
        unsigned start=b<<4;
        for (unsigned j=start;j<s;++j) v+=weight(count[j]);
        return v;
    }
    inline uint32_t sumMask(const uint64_t m[4]) const {
        uint32_t v=0;
        for (unsigned w=0;w<4;++w) {
            uint64_t bits=seen[w]&m[w];
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[w*64+b]); bits&=bits-1; }
        }
        return v;
    }
    inline uint32_t sumMaskBefore(const uint64_t m[4], uint8_t s) const {
        uint32_t v=0;
        unsigned lim=s>>6;
        for (unsigned w=0;w<lim;++w) {
            uint64_t bits=seen[w]&m[w];
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[w*64+b]); bits&=bits-1; }
        }
        unsigned rem=s&63;
        if (rem) {
            uint64_t bits=seen[lim]&m[lim]&((uint64_t(1)<<rem)-1);
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[lim*64+b]); bits&=bits-1; }
        }
        return v;
    }
    inline uint32_t sumAvailableBefore(const uint64_t ex[4], uint8_t s) const {
        uint32_t nAvailBefore=0, nExBefore=0;
        unsigned lim=s>>6;
        for(unsigned w=0;w<lim;++w) {
            uint64_t q=seen[w]; nAvailBefore+=__builtin_popcountll(q & ~ex[w]); nExBefore+=__builtin_popcountll(q & ex[w]);
        }
        unsigned rem=s&63;
        if(rem) {
            uint64_t q=seen[lim]&((uint64_t(1)<<rem)-1);
            nAvailBefore+=__builtin_popcountll(q & ~ex[lim]); nExBefore+=__builtin_popcountll(q & ex[lim]);
        }
        uint32_t raw=prefix(s);
        if (nAvailBefore <= nExBefore) {
            uint32_t v=0;
            for(unsigned w=0;w<lim;++w) {
                uint64_t bits=seen[w]&~ex[w];
                while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[w*64+b]); bits&=bits-1; }
            }
            if(rem) {
                uint64_t bits=seen[lim]&~ex[lim]&((uint64_t(1)<<rem)-1);
                while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[lim*64+b]); bits&=bits-1; }
            }
            return v;
        }
        return raw-sumMaskBefore(ex,s);
    }
    inline uint32_t available(const uint64_t ex[4], uint32_t &nAvail) const {
        uint32_t nEx=0;
        for(unsigned w=0;w<4;++w) nEx+=__builtin_popcountll(seen[w]&ex[w]);
        nAvail=uint32_t(types)-nEx;
        if (!nAvail) return 0;
        if (nEx <= nAvail) return (PPM_FREQ_MODE==1 ? uint32_t(2)*total-types : total)-sumMask(ex);
        uint32_t v=0;
        for(unsigned w=0;w<4;++w) {
            uint64_t bits=seen[w]&~ex[w];
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=weight(count[w*64+b]); bits&=bits-1; }
        }
        return v;
    }
    inline uint8_t select(uint32_t rank, const uint64_t ex[4]) const {
        uint32_t original=rank, baseRank=rank;
        for (;;) {
            uint32_t sum=0; int found=-1;
            for (int w=0;w<4 && found<0;++w) {
                uint64_t bits=seen[w];
                while(bits) {
                    unsigned b=__builtin_ctzll(bits); bits&=bits-1;
                    uint32_t c=weight(count[w*64+b]);
                    if (baseRank < sum+c) { found=int(w*64+b); break; }
                    sum+=c;
                }
            }
            if (found<0) throw std::runtime_error("dense rank overflow");
            uint8_t s=uint8_t(found);
            bool isEx=((ex[s>>6]>>(s&63))&1)!=0;
            uint32_t shift=sumMaskBefore(ex,s) + (isEx ? count[s] : 0);
            uint32_t next=original+shift;
            if (!isEx && next==baseRank) return s;
            if (next<=baseRank) throw std::runtime_error("dense select stalled");
            baseRank=next;
        }
    }
};

struct Node {
    uint64_t key;
    uint32_t total;
    uint16_t count[16];
    uint8_t sym[16];
    uint8_t n;
    uint8_t used;
    uint16_t pad;
};
static_assert(sizeof(Node)==64,"unexpected node layout");
class SparseModel {
    size_t buckets, mask;
    std::vector<Node> nodes;
    std::vector<uint8_t> replace;
public:
    SparseModel(): buckets(1), mask(0), nodes(4), replace(1,0) {}
    explicit SparseModel(unsigned logBuckets): buckets(size_t(1)<<logBuckets), mask(buckets-1), nodes(buckets*4), replace(buckets,0) {}
    inline Node *find(uint64_t key, uint64_t h) {
        Node *p=&nodes[(h&mask)*4];
        for(int w=0;w<4;++w) if(p[w].used && p[w].key==key) return p+w;
        return nullptr;
    }
    inline Node *create(uint64_t key, uint64_t h) {
        Node *p=&nodes[(h&mask)*4];
        for(int w=0;w<4;++w) if(p[w].used && p[w].key==key) return p+w;
        unsigned way=replace[h&mask]++ & 3;
        Node *q=p+way;
        q->key=key; q->total=0; q->n=0; q->used=1; q->pad=0;
        return q;
    }
    static inline bool contains(const Node *p, uint8_t s, int *where=nullptr) {
        for(int j=0;j<p->n;++j) if(p->sym[j]==s) { if(where)*where=j; return true; }
        return false;
    }
    static inline void update(Node *p, uint8_t s) {
        p->pad=s;
        int j=-1;
        for(int i=0;i<p->n;++i) if(p->sym[i]==s) { j=i; break; }
        if (j>=0) {
            if (p->total>=8192 || p->count[j]==65535) {
                uint32_t t=0;
                for(int i=0;i<p->n;++i) { p->count[i]=uint16_t((p->count[i]+1)>>1); t+=p->count[i]; }
                p->total=t;
            }
            ++p->count[j]; ++p->total; return;
        }
        if (p->n<16) { p->sym[p->n]=s; p->count[p->n]=1; ++p->n; ++p->total; return; }
        int m=0;
        for(int i=1;i<16;++i) if(p->count[i]<p->count[m]) m=i;
        p->total-=p->count[m]; p->sym[m]=s; p->count[m]=1; ++p->total;
    }
};

class PPM {
    DenseContext order1[256];
    std::vector<DenseContext> order2;
    SparseModel sparse[MAX_ORDER+1];
    uint16_t globalCount[256]{};
    uint16_t globalBlock[16]{};
    uint16_t globalFenwick[17]{};
    uint32_t globalSum=0;
    uint64_t hist[MAX_ORDER+1]{};
    uint64_t pos=0;

    inline uint32_t globalPrefix(uint8_t s) const {
        unsigned b=s>>4;
        uint32_t v=0;
        for(unsigned i=b;i;i-=i&-i) v+=globalFenwick[i];
        unsigned start=b<<4;
        for(unsigned j=start;j<s;++j) v+=globalCount[j];
        return v+(s&15);
    }
    inline uint32_t globalTotal() const { return globalSum+256; }
    void rebuildGlobalTree() {
        std::memset(globalFenwick,0,sizeof(globalFenwick));
        for(unsigned i=0;i<16;++i) {
            uint32_t base=16+globalBlock[i];
            unsigned j=i+1;
            while(j<=16) { globalFenwick[j]+=uint16_t(base); j+=j&-j; }
        }
    }
    void globalUpdate(uint8_t s) {
        if(globalSum>=8192) {
            globalSum=0; std::memset(globalBlock,0,sizeof(globalBlock));
            for(int i=0;i<256;++i) { globalCount[i]>>=1; globalSum+=globalCount[i]; globalBlock[i>>4]+=globalCount[i]; }
            rebuildGlobalTree();
        }
        ++globalCount[s]; ++globalSum; ++globalBlock[s>>4];
        unsigned j=(s>>4)+1;
        while(j<=16) { ++globalFenwick[j]; j+=j&-j; }
    }
    inline uint8_t selectGlobal(uint32_t rank) const {
        unsigned idx=0; uint32_t sum=0;
        for(unsigned step=16;step;step>>=1) {
            unsigned next=idx+step;
            if(next<=16 && sum+globalFenwick[next]<=rank) { idx=next; sum+=globalFenwick[next]; }
        }
        if(idx>=16) throw std::runtime_error("global rank overflow");
        unsigned start=idx*16;
        for(unsigned s=start;s<start+16;++s) {
            uint32_t f=uint32_t(globalCount[s])+1;
            if(rank-sum<f) return uint8_t(s);
            sum+=f;
        }
        throw std::runtime_error("global select failed");
    }
    static inline bool excluded(const uint64_t ex[4], uint8_t s) { return (ex[s>>6]>>(s&63))&1; }
    static inline void exclude(uint64_t ex[4], uint8_t s) { ex[s>>6]|=uint64_t(1)<<(s&63); }
    static inline uint32_t escapeWeight(uint32_t n) {
        if(!n) return 0;
#if PPM_ESCAPE_MODE == 0
        return 1;
#elif PPM_ESCAPE_MODE == 1
        return (n+1)/2;
#elif PPM_ESCAPE_MODE == 3
        return n*2;
#else
        return n;
#endif
    }
    inline uint32_t excludedGlobalWeight(const uint64_t ex[4]) {
        uint32_t v=0;
        for(unsigned w=0;w<4;++w) {
            uint64_t bits=ex[w];
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=uint32_t(globalCount[w*64+b])+1; bits&=bits-1; }
        }
        return v;
    }
    inline uint32_t excludedGlobalBefore(const uint64_t ex[4], uint8_t s) const {
        uint32_t v=0; unsigned lim=s>>6;
        for(unsigned w=0;w<lim;++w) {
            uint64_t bits=ex[w];
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=uint32_t(globalCount[w*64+b])+1; bits&=bits-1; }
        }
        unsigned rem=s&63;
        if(rem) { uint64_t bits=ex[lim]&((uint64_t(1)<<rem)-1);
            while(bits) { unsigned b=__builtin_ctzll(bits); v+=uint32_t(globalCount[lim*64+b])+1; bits&=bits-1; }
        }
        return v;
    }
    inline void updateModels(uint8_t s, Node *cached[9], uint64_t key[9], uint64_t hsh[9]) {
        if(pos>=1) order1[uint8_t(hist[1])].update(s);
        if(pos>=2) {
            uint64_t hv=hist[2];
            uint32_t a=uint32_t(hv/BASE), b=uint32_t(hv%BASE);
            order2[(a<<8)|b].update(s);
        }
        for(int k=3;k<=MAX_ORDER;++k) if(pos>=uint64_t(k)) {
            Node *p=cached[k];
            if(!p) p=sparse[k].create(key[k],hsh[k]);
            SparseModel::update(p,s);
        }
        globalUpdate(s);
        for(int k=MAX_ORDER;k>=2;--k) hist[k]=hist[k-1]*BASE+s;
        hist[1]=s;
        ++pos;
    }
    inline void processEncode(uint8_t s, ArithmeticEncoder &ac) {
        Node *cache[MAX_ORDER+1]{}; uint64_t keys[MAX_ORDER+1]{}, hashes[MAX_ORDER+1]{};
        for(int k=3;k<=MAX_ORDER;++k) if(pos>=uint64_t(k)) {
            keys[k]=hist[k]; hashes[k]=mix64(keys[k]); cache[k]=sparse[k].find(keys[k],hashes[k]);
        }
        uint64_t ex[4]={0,0,0,0};
        bool encoded=false;
        for(int k=MAX_ORDER;k>=3 && !encoded;--k) if(pos>=uint64_t(k)) {
            Node *p=cache[k]; if(!p || !p->n) continue;
            uint32_t availableTypes=0, availableSum=0;
            int target=-1;
            for(int j=0;j<p->n;++j) {
                uint8_t t=p->sym[j];
                if(!excluded(ex,t)) { ++availableTypes; availableSum+=DenseContext::weight(p->count[j]); if(t==s) target=j; }
            }
            if(!availableTypes) continue;
            uint32_t esc=escapeWeight(availableTypes);
            uint32_t total=availableSum+esc;
            if(target>=0) {
                uint32_t cum=0;
                for(int j=0;j<target;++j) if(!excluded(ex,p->sym[j])) cum+=DenseContext::weight(p->count[j]);
                ac.encode(cum,DenseContext::weight(p->count[target]),total,__LINE__); encoded=true;
            } else {
                ac.encode(availableSum,esc,total,__LINE__);
                for(int j=0;j<p->n;++j) exclude(ex,p->sym[j]);
            }
        }
        if(!encoded) {
            for(int which=2;which>=1 && !encoded;--which) {
                if(pos<uint64_t(which)) continue;
                unsigned idx;
                if(which==1) idx=uint8_t(hist[1]);
                else { uint64_t hv=hist[2]; idx=(uint32_t(hv/BASE)<<8)|uint32_t(hv%BASE); }
                DenseContext &c=(which==1)?order1[idx]:order2[idx];
                uint32_t avTypes=0, avSum=c.available(ex,avTypes);
                if(!avTypes) continue;
                uint32_t esc=escapeWeight(avTypes);
                uint32_t total=avSum+esc;
                uint32_t f=DenseContext::weight(c.count[s]);
                if(f && !excluded(ex,s)) {
                    uint32_t cum=c.sumAvailableBefore(ex,s);
                    ac.encode(cum,f,total,__LINE__); encoded=true;
                } else {
                    ac.encode(avSum,esc,total,__LINE__);
                    for(unsigned w=0;w<4;++w) ex[w]|=c.seen[w];
                }
            }
        }
        if(!encoded) {
            uint32_t total=globalTotal()-excludedGlobalWeight(ex);
            uint32_t cum=globalPrefix(s);
            for(unsigned w=0;w<4;++w) {
                uint64_t bits=ex[w];
                while(bits) { unsigned b=__builtin_ctzll(bits); unsigned sym=w*64+b; if(sym<s) cum-=uint32_t(globalCount[sym])+1; bits&=bits-1; }
            }
            uint32_t freq=uint32_t(globalCount[s])+1;
            ac.encode(cum,freq,total,__LINE__);
        }
        updateModels(s,cache,keys,hashes);
    }
    inline uint8_t processDecode(ArithmeticDecoder &ac) {
        Node *cache[MAX_ORDER+1]{}; uint64_t keys[MAX_ORDER+1]{}, hashes[MAX_ORDER+1]{};
        for(int k=3;k<=MAX_ORDER;++k) if(pos>=uint64_t(k)) {
            keys[k]=hist[k]; hashes[k]=mix64(keys[k]); cache[k]=sparse[k].find(keys[k],hashes[k]);
        }
        uint64_t ex[4]={0,0,0,0};
        uint8_t s=0; bool decoded=false;
        for(int k=MAX_ORDER;k>=3 && !decoded;--k) if(pos>=uint64_t(k)) {
            Node *p=cache[k]; if(!p || !p->n) continue;
            uint32_t availableTypes=0, availableSum=0;
            for(int j=0;j<p->n;++j) if(!excluded(ex,p->sym[j])) { ++availableTypes; availableSum+=DenseContext::weight(p->count[j]); }
            if(!availableTypes) continue;
            uint32_t esc=escapeWeight(availableTypes);
            uint32_t total=availableSum+esc;
            uint32_t v=ac.getCum(total), cum=0;
            if(v<availableSum) {
                for(int j=0;j<p->n;++j) if(!excluded(ex,p->sym[j])) {
                    uint32_t f=DenseContext::weight(p->count[j]);
                    if(v<cum+f) { s=p->sym[j]; ac.update(cum,f,total); decoded=true; break; }
                    cum+=f;
                }
                if(!decoded) throw std::runtime_error("sparse symbol not found");
            } else {
                ac.update(availableSum,esc,total);
                for(int j=0;j<p->n;++j) exclude(ex,p->sym[j]);
            }
        }
        if(!decoded) {
            for(int which=2;which>=1 && !decoded;--which) {
                if(pos<uint64_t(which)) continue;
                unsigned idx;
                if(which==1) idx=uint8_t(hist[1]);
                else { uint64_t hv=hist[2]; idx=(uint32_t(hv/BASE)<<8)|uint32_t(hv%BASE); }
                DenseContext &c=(which==1)?order1[idx]:order2[idx];
                uint32_t avTypes=0, avSum=c.available(ex,avTypes);
                if(!avTypes) continue;
                uint32_t esc=escapeWeight(avTypes);
                uint32_t total=avSum+esc;
                uint32_t v=ac.getCum(total);
                if(v<avSum) {
                    s=c.select(v,ex);
                    uint32_t freq=DenseContext::weight(c.count[s]);
                    uint32_t cum=c.sumAvailableBefore(ex,s);
                    ac.update(cum,freq,total); decoded=true;
                } else {
                    ac.update(avSum,esc,total);
                    for(unsigned w=0;w<4;++w) ex[w]|=c.seen[w];
                }
            }
        }
        if(!decoded) {
            uint32_t total=globalTotal()-excludedGlobalWeight(ex);
            uint32_t v=ac.getCum(total), baseRank=v;
            for(;;) {
                s=selectGlobal(baseRank);
                bool isEx=excluded(ex,s);
                uint32_t next=v+excludedGlobalBefore(ex,s)+(isEx ? uint32_t(globalCount[s])+1 : 0);
                if(!isEx && next==baseRank) break;
                if(next<=baseRank) throw std::runtime_error("global select stalled");
                baseRank=next;
            }
            uint32_t cum=globalPrefix(s);
            for(unsigned w=0;w<4;++w) {
                uint64_t bits=ex[w];
                while(bits) { unsigned b=__builtin_ctzll(bits); unsigned sym=w*64+b; if(sym<s) cum-=uint32_t(globalCount[sym])+1; bits&=bits-1; }
            }
            uint32_t freq=uint32_t(globalCount[s])+1;
            ac.update(cum,freq,total);
        }
        updateModels(s,cache,keys,hashes);
        return s;
    }
#if PPM_INTERP
    void buildInterpolated(Node *cache[MAX_ORDER+1], uint64_t key[MAX_ORDER+1], uint64_t hsh[MAX_ORDER+1],
                           DenseContext *dc[MAX_ORDER+1], uint32_t f[256], uint32_t bs[16], uint32_t &total) {
        uint32_t N[MAX_ORDER+1]={0}, T[MAX_ORDER+1]={0};
        for(int k=1;k<=MAX_ORDER;++k) {
            if(k==1 || k==2) {
                DenseContext *c=dc[k]; if(c && c->total) { N[k]=c->total;T[k]=c->types; }
            } else {
                Node *p=cache[k]; if(p && p->n) { N[k]=p->total;T[k]=p->n; }
            }
        }
        double coef[MAX_ORDER+1]{}; double rem=1.0;
        for(int k=MAX_ORDER;k>=1;--k) if(N[k] && T[k]) {
            double esc=double(T[k])*double(PPM_MIX_BETA)/100.0;
            double den=double(N[k])+esc; coef[k]=rem*(double(N[k])/den); rem*=esc/den;
        }
        coef[0]=rem;
        constexpr uint32_t SCALE=PPM_SCALE, Q=256;
        uint64_t ug=uint64_t(std::llround(coef[0]*double(SCALE)*Q/double(globalTotal())));
        for(int i=0;i<16;++i) bs[i]=0;
        total=0;
        for(unsigned s=0;s<256;++s) {
            uint32_t v=uint32_t((ug*(uint64_t(globalCount[s])+1))/Q);
            if(v<1)v=1; f[s]=v; bs[s>>4]+=v; total+=v;
        }
        for(int k=1;k<=MAX_ORDER;++k) if(N[k] && T[k] && coef[k]>0) {
            double gamm=double(PPM_LAST_MASS)/100.0;
            uint64_t u=uint64_t(std::llround(coef[k]*double(SCALE)*Q*(1.0-gamm)/double(N[k])));
            uint32_t bonus=uint32_t(std::llround(coef[k]*double(SCALE)*gamm));
            if(k>=3) {
                Node *p=cache[k];
                for(int j=0;j<p->n;++j) {
                    unsigned s=p->sym[j]; uint32_t add=uint32_t((u*p->count[j])/Q);
                    if(s==uint8_t(p->pad))add+=bonus;
                    f[s]+=add;bs[s>>4]+=add;total+=add;
                }
            } else {
                DenseContext *c=dc[k];
                for(unsigned w=0;w<4;++w) {
                    uint64_t bits=c->seen[w];
                    while(bits) { unsigned b=__builtin_ctzll(bits); unsigned s=w*64+b; uint32_t add=uint32_t((u*c->count[s])/Q);if(s==uint8_t(c->pad))add+=bonus; f[s]+=add;bs[s>>4]+=add;total+=add;bits&=bits-1; }
                }
            }
        }
        (void)key; (void)hsh;
    }
    inline void processMixEncode(uint8_t s, ArithmeticEncoder &ac) {
        Node *cache[MAX_ORDER+1]{}; uint64_t keys[MAX_ORDER+1]{}, hashes[MAX_ORDER+1]{};
        DenseContext *dc[MAX_ORDER+1]{};
        if(pos>=1) dc[1]=&order1[uint8_t(hist[1])];
        if(pos>=2) {uint64_t hv=hist[2];unsigned idx=(uint32_t(hv/BASE)<<8)|uint32_t(hv%BASE);dc[2]=&order2[idx];}
        for(int k=3;k<=MAX_ORDER;++k) if(pos>=uint64_t(k)) {keys[k]=hist[k];hashes[k]=mix64(keys[k]);cache[k]=sparse[k].find(keys[k],hashes[k]);}
        uint32_t f[256],bs[16],total=0;buildInterpolated(cache,keys,hashes,dc,f,bs,total);
        uint32_t cum=0;unsigned b=s>>4;for(unsigned j=0;j<b;++j)cum+=bs[j];for(unsigned j=b*16;j<s;++j)cum+=f[j];
        ac.encode(cum,f[s],total,__LINE__);
        updateModels(s,cache,keys,hashes);
    }
    inline uint8_t processMixDecode(ArithmeticDecoder &ac) {
        Node *cache[MAX_ORDER+1]{}; uint64_t keys[MAX_ORDER+1]{}, hashes[MAX_ORDER+1]{};
        DenseContext *dc[MAX_ORDER+1]{};
        if(pos>=1) dc[1]=&order1[uint8_t(hist[1])];
        if(pos>=2) {uint64_t hv=hist[2];unsigned idx=(uint32_t(hv/BASE)<<8)|uint32_t(hv%BASE);dc[2]=&order2[idx];}
        for(int k=3;k<=MAX_ORDER;++k) if(pos>=uint64_t(k)) {keys[k]=hist[k];hashes[k]=mix64(keys[k]);cache[k]=sparse[k].find(keys[k],hashes[k]);}
        uint32_t f[256],bs[16],total=0;buildInterpolated(cache,keys,hashes,dc,f,bs,total);
        uint32_t v=ac.getCum(total),cum=0; unsigned b=0;
        while(b<16 && v>=bs[b]) {v-=bs[b];cum+=bs[b];++b;}
        if(b>=16)throw std::runtime_error("mixture block overflow");
        unsigned s=b*16;
        for(;s<b*16+16;++s) {if(v<f[s])break;v-=f[s];cum+=f[s];}
        if(s>=b*16+16)throw std::runtime_error("mixture symbol overflow");
        ac.update(cum,f[s],total);
        updateModels(uint8_t(s),cache,keys,hashes);
        return uint8_t(s);
    }
#endif
public:
    PPM(): order2(65536) {
        for(int k=3;k<=MAX_ORDER;++k) {
            unsigned lg=unsigned(k+PPM_TABLE_SHIFT);
            if(PPM_TABLE_CAP>0 && lg>PPM_TABLE_CAP) lg=PPM_TABLE_CAP;
            sparse[k]=SparseModel(lg);
        }
        rebuildGlobalTree();
    }
    void encode(FILE *in, FILE *out, uint64_t n) {
        BitOut bo(out); ArithmeticEncoder ac(bo);
        for(uint64_t i=0;i<n;++i) { int c=std::fgetc(in); if(c==EOF) throw std::runtime_error("input shortened");
#if PPM_INTERP
            processMixEncode(uint8_t(c),ac);
#else
            processEncode(uint8_t(c),ac);
#endif
        }
        if(std::fgetc(in)!=EOF) throw std::runtime_error("input grew");
        ac.finish();
    }
    void decode(FILE *in, FILE *out, uint64_t n) {
        BitIn bi(in); ArithmeticDecoder ac(bi);
        std::array<uint8_t,1<<16> buf{}; size_t used=0;
        for(uint64_t i=0;i<n;++i) {
            try {
#if PPM_INTERP
                buf[used++]=processMixDecode(ac);
#else
                buf[used++]=processDecode(ac);
#endif
            } catch(...) { if(used) std::fwrite(buf.data(),1,used,out); std::fprintf(stderr,"decode position=%llu\n",(unsigned long long)i); throw; }
            if(used==buf.size()) { if(std::fwrite(buf.data(),1,used,out)!=used) throw std::runtime_error("output write failed"); used=0; }
        }
        if(used && std::fwrite(buf.data(),1,used,out)!=used) throw std::runtime_error("output write failed");
    }
};

static void writeHeader(FILE *f, uint64_t n) {
    const uint8_t magic[8]={'P','P','M','8','A','C','1',0};
    if(std::fwrite(magic,1,8,f)!=8) throw std::runtime_error("header write failed");
    for(int i=0;i<8;++i) if(std::fputc(uint8_t(n>>(8*i)),f)==EOF) throw std::runtime_error("header write failed");
}
static uint64_t readHeader(FILE *f) {
    const uint8_t magic[8]={'P','P','M','8','A','C','1',0}; uint8_t b[8];
    if(std::fread(b,1,8,f)!=8 || std::memcmp(b,magic,8)) throw std::runtime_error("invalid archive");
    uint64_t n=0;
    for(int i=0;i<8;++i) { int c=std::fgetc(f); if(c==EOF) throw std::runtime_error("truncated header"); n|=uint64_t(uint8_t(c))<<(8*i); }
    return n;
}
static int run(const char *mode,const char *src,const char *dst) {
    FILE *in=std::fopen(src,"rb"); if(!in) { std::perror("input open"); return 2; }
    FILE *out=std::fopen(dst,"wb"); if(!out) { std::perror("output open"); std::fclose(in); return 2; }
    try {
        if(mode[0]=='c') {
            if(fseeko(in,0,SEEK_END)) throw std::runtime_error("cannot seek input");
            off_t end=ftello(in); if(end<0) throw std::runtime_error("cannot size input");
            if(fseeko(in,0,SEEK_SET)) throw std::runtime_error("cannot rewind input");
            uint64_t n=uint64_t(end); writeHeader(out,n); PPM model; model.encode(in,out,n);
        } else if(mode[0]=='d') {
            uint64_t n=readHeader(in); PPM model; model.decode(in,out,n);
        } else throw std::runtime_error("mode must be c or d");
        if(std::fflush(out)) throw std::runtime_error("output flush failed");
        std::fclose(in); std::fclose(out); return 0;
    } catch(const std::exception &e) {
        std::fprintf(stderr,"ppm: %s\n",e.what()); std::fclose(in); std::fclose(out); /* retain partial output for local diagnosis */ return 2;
    }
}
int main(int argc,char **argv) {
    if(argc!=4) { std::fprintf(stderr,"usage: ppm c|d input output\n"); return 2; }
    return run(argv[1],argv[2],argv[3]);
}
