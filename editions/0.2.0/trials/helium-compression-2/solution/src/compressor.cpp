// Standalone lossless compressor v3 (WCM5 - Ultra-Fast Integer-Table Edition):
//   - Dynamic WRT v2 (unused ASCII ctrl slots, XML tags, entities, repeated punct runs, case-folded words)
//   - 19 cache-line ContextMaps (orders 2..12, sparse, token 1..3, indirect, morph, XML, word-only, b1/b2/b3)
//     with cached StateMap8 & RunMap probs (ZERO integer divisions in hot loop!)
//   - Upgraded 4-way Multi-Match (3/5/8/14B) with distance/agreement empirical accuracy
//   - Suffix-link trie PPM-II (order up to 14, 256-way exclusion, SEE, Information Inheritance)
//   - SuperTokenLM (2-way TokTab2 orders 1..4, word-only, skip, flat epoch-decayed bigram/trigram/unigram caches,
//     escape-invariant token Match Model, literal o1 & dict-vs-lit predictor)
//   - Strictly non-GD mixing: causal direct-Cholesky Ridge Regression (probability space, EVERY bit update),
//     5x 2D empirical Beta-Bernoulli Copulas (SSE2D, integer multiply-shift), wide HashSSE cascade (prefetched!),
//     exact Fixed-Share HMM Bayesian filtering, 2-stage final SSE calibration, and 12-bit binary range coder.
//
// ZERO neural networks, ZERO gradient descent, ZERO external data/libraries.

#include "wrt.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

class BinRangeEnc {
    FILE* f; uint32_t low = 0, range = 0xFFFFFFFFu;
    static constexpr uint32_t TOP = 1u << 24, BOT = 1u << 16;
    uint8_t buf[1 << 16]; size_t pos = 0;
    inline void put(uint8_t b) { buf[pos++] = b; if (pos == sizeof(buf)) { fwrite(buf, 1, pos, f); pos = 0; } }
public:
    explicit BinRangeEnc(FILE* fp) : f(fp) {}
    inline void encode(int bit, int p12) {
        uint32_t p = uint32_t(p12 < 1 ? 1 : (p12 > 4095 ? 4095 : p12));
        uint32_t mid = (range >> 12) * p;
        if (bit) range = mid; else { low += mid; range -= mid; }
        while ((low ^ (low + range)) < TOP || (range < BOT && ((range = (0u - low) & (BOT - 1)), 1))) {
            put(uint8_t(low >> 24)); low <<= 8; range <<= 8;
        }
    }
    void finish() { for (int i = 0; i < 4; ++i) { put(uint8_t(low >> 24)); low <<= 8; } if (pos) { fwrite(buf, 1, pos, f); pos = 0; } }
};

class BinRangeDec {
    FILE* f; uint32_t low = 0, code = 0, range = 0xFFFFFFFFu;
    static constexpr uint32_t TOP = 1u << 24, BOT = 1u << 16;
    uint8_t buf[1 << 16]; size_t pos = 0, len = 0;
    inline uint8_t get() { if (pos == len) { len = fread(buf, 1, sizeof(buf), f); pos = 0; if (!len) return 0; } return buf[pos++]; }
public:
    explicit BinRangeDec(FILE* fp) : f(fp) { for (int i = 0; i < 4; ++i) code = (code << 8) | get(); }
    inline int decode(int p12) {
        uint32_t p = uint32_t(p12 < 1 ? 1 : (p12 > 4095 ? 4095 : p12));
        uint32_t mid = (range >> 12) * p; int bit;
        if (uint32_t(code - low) < mid) { bit = 1; range = mid; }
        else { bit = 0; low += mid; range -= mid; }
        while ((low ^ (low + range)) < TOP || (range < BOT && ((range = (0u - low) & (BOT - 1)), 1))) {
            code = (code << 8) | get(); low <<= 8; range <<= 8;
        }
        return bit;
    }
};

// Fast lookup tables: stretch + reciprocal division table (ZERO div instructions in hot loop!)
static float g_stretch[4096];
static uint32_t g_inv[4097]; // g_inv[s] = (1u << 24) / s => (n1 * g_inv[n0+n1]) >> 12 ~= (n1<<12)/(n0+n1)
static void init_tables() {
    for (int i = 0; i < 4096; ++i) {
        double p = std::clamp((i + 0.5) / 4096.0, 1e-4, 1.0 - 1e-4);
        g_stretch[i] = float(std::log(p / (1.0 - p)));
    }
    g_inv[0] = 0;
    for (int s = 1; s <= 4096; ++s) g_inv[s] = uint32_t((1u << 24) / uint32_t(s));
}
static inline float stretch(int p12) { return g_stretch[std::clamp(p12, 0, 4095)]; }
static inline int fast_p12(uint32_t n1, uint32_t sum) {
    return int((n1 * g_inv[sum]) >> 12);
}
static inline uint64_t h64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static inline uint32_t h32(uint64_t x) { return uint32_t(h64(x)); }

struct StateTable {
    uint8_t nxt[256][2]; uint16_t init_n0[256], init_n1[256];
    void init() {
        struct S { uint8_t n0, n1, last; }; std::vector<S> states;
        int idm[66][66][3]; memset(idm, -1, sizeof(idm));
        auto sp=[](int v){return v<=8?v:(v<=10?10:(v<=13?12:(v<=17?16:(v<=22?20:(v<=29?26:(v<=38?34:(v<=50?46:64)))))));};
        auto sm=[](int v){return v<=4?v:(v<=6?5:(v<=8?7:(v<=11?10:(v<=15?13:18))));};
        auto gs=[&](int n0,int n1,int l)->int{
            if(n0>0&&n1>0){n0=sm(n0);n1=sm(n1);}else{n0=sp(n0);n1=sp(n1);}
            if(idm[n0][n1][l]>=0)return idm[n0][n1][l];
            if(states.size()>=256){int b=0,bd=100000;for(int i=0;i<int(states.size());++i){int d=std::abs(int(states[i].n0)-n0)+std::abs(int(states[i].n1)-n1)+(states[i].last==l?0:2);if(d<bd){bd=d;b=i;}}return b;}
            int id=int(states.size());states.push_back({uint8_t(n0),uint8_t(n1),uint8_t(l)});idm[n0][n1][l]=id;return id;
        };
        auto tr=[](const S& s,int b)->S{
            int n0=s.n0,n1=s.n1;
            if(b==0){if(n1>=4&&s.last==2)n1=(n1+2)>>1;else if(n1>12)n1=(n1+1)>>1;n0++;if(n1==0)return{uint8_t(std::min(n0,64)),0,1};if(n0>18||n1>18){n0=(n0+1)>>1;n1=(n1+1)>>1;}return{uint8_t(std::min(n0,18)),uint8_t(std::min(n1,18)),1};}
            else    {if(n0>=4&&s.last==1)n0=(n0+2)>>1;else if(n0>12)n0=(n0+1)>>1;n1++;if(n0==0)return{0,uint8_t(std::min(n1,64)),2};if(n0>18||n1>18){n0=(n0+1)>>1;n1=(n1+1)>>1;}return{uint8_t(std::min(n0,18)),uint8_t(std::min(n1,18)),2};}
        };
        gs(0,0,0); for(int r:{1,2,3,4,5,6,7,8,10,12,16,20,26,34,46,64}){gs(r,0,1);gs(0,r,2);}
        for(size_t i=0;i<states.size();++i) for(int b=0;b<2;++b){S ns=tr(states[i],b);nxt[i][b]=uint8_t(gs(ns.n0,ns.n1,ns.last));}
        for(size_t i=0;i<256;++i){if(i<states.size()){init_n0[i]=states[i].n0*2+1;init_n1[i]=states[i].n1*2+1;}else{init_n0[i]=init_n1[i]=1;nxt[i][0]=nxt[i][1]=0;}}
    }
};
static StateTable g_st;

// Cached prob StateMap8: p() is a single L1 table load (ZERO div!)
struct StateMap8 {
    uint16_t c0[8][256], c1[8][256], pc[8][256];
    void init(){
        for(int g=0;g<8;++g) for(int s=0;s<256;++s){
            c0[g][s]=g_st.init_n0[s]; c1[g][s]=g_st.init_n1[s];
            pc[g][s]=uint16_t(fast_p12(c1[g][s], uint32_t(c0[g][s]+c1[g][s])));
        }
    }
    inline int p(int g, uint8_t s) const { return pc[g][s]; }
    inline void u(int g, uint8_t s, int b) {
        uint16_t n0 = c0[g][s], n1 = c1[g][s];
        if (b) n1++; else n0++;
        uint32_t sum = uint32_t(n0) + uint32_t(n1);
        if (sum >= 4096) { n0 = uint16_t((n0+1)>>1); n1 = uint16_t((n1+1)>>1); sum = uint32_t(n0)+uint32_t(n1); }
        c0[g][s] = n0; c1[g][s] = n1;
        pc[g][s] = uint16_t(fast_p12(n1, sum));
    }
};

struct alignas(16) CmEntry { uint32_t tag; uint8_t state[7]; uint8_t last_b, run_c, hits, alt_b, pad; };
struct alignas(64) CmBucket { CmEntry e[4]; };
struct ContextMap {
    std::vector<CmBucket> buckets; uint32_t mask=0; StateMap8 sm;
    uint16_t rm_c0[24], rm_c1[24], rm_p[24];
    CmEntry *root_e=nullptr, *cur_e=nullptr; int sub_idx=0, last_rb=0, last_rp=0, last_g=0;
    uint8_t last_st=0, last_rh=0, slb=0, src=0, shits=0; uint32_t bh=0;
    void init(size_t p2){
        buckets.assign(p2, CmBucket{}); mask=uint32_t(p2-1); sm.init();
        for(int i=0;i<24;++i){
            rm_c0[i]=1; rm_c1[i]=uint16_t(2+(i&7)*3);
            rm_p[i]=uint16_t(std::clamp(fast_p12(rm_c1[i], rm_c0[i]+rm_c1[i]), 2048, 4094));
        }
    }
    inline void prefetch(uint64_t hh) const { __builtin_prefetch(&buckets[uint32_t(hh)&mask], 0, 1); }
    inline CmEntry* get(uint32_t h, uint32_t tag) {
        CmBucket& bk = buckets[h & mask];
        int v = 0, ms = 1 << 30;
        for (int i = 0; i < 4; ++i) {
            uint32_t t = bk.e[i].tag;
            if (t == tag) return &bk.e[i];
            if (!t) { bk.e[i] = CmEntry{}; bk.e[i].tag = tag; return &bk.e[i]; }
            int sc = int(bk.e[i].hits) * 4 + int(bk.e[i].run_c);
            if (sc < ms) { ms = sc; v = i; }
        }
        bk.e[v] = CmEntry{}; bk.e[v].tag = tag; return &bk.e[v];
    }
    inline void set_ctx(uint64_t hh) {
        bh = uint32_t(hh); uint32_t tg = (uint32_t(hh >> 32) & ~3u) | 1u;
        root_e = get(bh, tg); cur_e = root_e;
        slb = root_e->last_b; src = root_e->run_c; shits = root_e->hits; sub_idx = 0;
    }
    inline void prefetch_sub(int bp, int c0) const {
        uint64_t hh = h64((uint64_t(bh) << 16) ^ uint64_t(c0) ^ (bp == 4 ? 0xA5A5A5A5ULL : 0x5A5A5A5AULL));
        __builtin_prefetch(&buckets[uint32_t(hh) & mask], 0, 1);
    }
    inline void predict(int bp, int c0, int& pst, int& prm) {
        if (bp == 7) { cur_e = root_e; sub_idx = 0; }
        else if (bp == 4 || bp == 1) {
            uint64_t hh = h64((uint64_t(bh) << 16) ^ uint64_t(c0) ^ (bp == 4 ? 0xA5A5A5A5ULL : 0x5A5A5A5AULL));
            cur_e = get(uint32_t(hh), (uint32_t(hh >> 32) & ~3u) | (bp == 4 ? 2u : 3u));
            if (cur_e->hits < 255) cur_e->hits++;
            sub_idx = 0;
        }
        last_st = cur_e->state[sub_idx]; last_g = bp; pst = sm.p(last_g, last_st);
        last_rh = 0; prm = 2048;
        if (src > 0 && (slb >> (bp + 1)) == (c0 & ((1 << (7 - bp)) - 1))) {
            last_rh = 1; last_rp = (slb >> bp) & 1;
            int rb = src<=1?0:(src<=2?1:(src<=4?2:(src<=7?3:(src<=12?4:(src<=20?5:(src<=35?6:7))))));
            last_rb = rb + ((shits == src) ? 0 : (shits >= 4 ? 16 : 8));
            int pm = rm_p[last_rb];
            prm = last_rp ? pm : (4096 - pm);
        }
    }
    inline void upd_bit(int bit) {
        sm.u(last_g, last_st, bit);
        cur_e->state[sub_idx] = g_st.nxt[last_st][bit];
        sub_idx = (sub_idx << 1) + 1 + bit;
        if (last_rh) {
            uint16_t n0 = rm_c0[last_rb], n1 = rm_c1[last_rb];
            if (bit == last_rp) n1++; else n0++;
            uint32_t s = uint32_t(n0) + uint32_t(n1);
            if (s >= 4096) { n0 = uint16_t((n0+1)>>1); n1 = uint16_t((n1+1)>>1); s = uint32_t(n0)+uint32_t(n1); }
            rm_c0[last_rb] = n0; rm_c1[last_rb] = n1;
            rm_p[last_rb] = uint16_t(std::clamp(fast_p12(n1, s), 2048, 4094));
        }
    }
    inline void upd_byte(uint8_t sym) {
        if (root_e->hits < 255) root_e->hits++;
        if (root_e->hits == 1 || root_e->last_b == sym) { if (root_e->run_c < 255) root_e->run_c++; root_e->last_b = sym; }
        else { root_e->alt_b = root_e->last_b; root_e->last_b = sym; root_e->run_c = 1; }
    }
};

struct DirectCnt {
    std::vector<uint32_t> tab; uint32_t mask; uint16_t lim;
    void init(size_t p2, uint16_t l = 512) { tab.assign(p2, (1u<<16)|1u); mask=uint32_t(p2-1); lim=l; }
    inline int p(uint32_t idx) const { uint32_t v=tab[idx&mask]; return fast_p12(v&0xFFFFu, (v>>16)+(v&0xFFFFu)); }
    inline void u(uint32_t idx, int b) { uint32_t& v=tab[idx&mask]; uint32_t n0=v>>16,n1=v&0xFFFFu; if(b)n1++;else n0++; if(n0+n1>=lim){n0=(n0+1)>>1;n1=(n1+1)>>1;} v=(n0<<16)|n1; }
};

struct TokList { uint32_t tag=0, tot=0; uint16_t id[12], cnt[12]; uint8_t n=0, n1=0; };
struct TokTab2 {
    struct Bkt { TokList e[2]; }; std::vector<Bkt> tab; uint32_t mask=0;
    void init(size_t p2){ tab.assign(p2,Bkt{}); mask=uint32_t(p2-1); }
    inline const TokList* find(uint64_t hh)const{ uint32_t tg=uint32_t(hh>>32);if(!tg)tg=1;const Bkt& b=tab[uint32_t(hh)&mask];return b.e[0].tag==tg?&b.e[0]:(b.e[1].tag==tg?&b.e[1]:nullptr); }
    inline void add(uint64_t hh, uint16_t sym, uint16_t max_tot = 4000){
        uint32_t tg=uint32_t(hh>>32);if(!tg)tg=1;Bkt& b=tab[uint32_t(hh)&mask];TokList* tl=nullptr;
        if(b.e[0].tag==tg)tl=&b.e[0];else if(b.e[1].tag==tg)tl=&b.e[1];
        else{tl=(!b.e[0].tag)?&b.e[0]:((!b.e[1].tag)?&b.e[1]:(b.e[0].tot<=b.e[1].tot?&b.e[0]:&b.e[1]));*tl=TokList{};tl->tag=tg;tl->n=1;tl->n1=1;tl->id[0]=sym;tl->cnt[0]=1;tl->tot=1;return;}
        tl->tot++;if(tl->tot>=max_tot){uint32_t s=0;uint8_t nn1=0;for(int i=0;i<tl->n;++i){tl->cnt[i]=uint16_t((tl->cnt[i]+1)>>1);s+=tl->cnt[i];if(tl->cnt[i]==1)nn1++;}tl->tot=s;tl->n1=nn1;}
        for(int i=0;i<tl->n;++i)if(tl->id[i]==sym){if(tl->cnt[i]==1&&tl->n1>0)tl->n1--;tl->cnt[i]++;if(i>0&&tl->cnt[i]>tl->cnt[i-1]){std::swap(tl->id[i],tl->id[i-1]);std::swap(tl->cnt[i],tl->cnt[i-1]);}return;}
        if(tl->n<12){tl->id[tl->n]=sym;tl->cnt[tl->n]=1;tl->n++;if(tl->n1<255)tl->n1++;}else{if(tl->cnt[11]>1&&tl->n1<255)tl->n1++;tl->id[11]=sym;tl->cnt[11]=1;}
    }
};

struct FastCache {
    struct Entry { uint32_t key=0; uint32_t epoch=0; uint16_t id[8]; uint16_t cnt[8]; uint8_t n=0, pad=0; };
    std::vector<Entry> tab; uint32_t mask=0, window=8192;
    void init(size_t p2, uint32_t win) { tab.assign(p2, Entry{}); mask = uint32_t(p2 - 1); window = win; }
    inline const Entry* find(uint32_t key, uint32_t now) const {
        if (!key) key = 1; const Entry& e = tab[h32(key) & mask];
        return (e.key == key && (now - e.epoch) <= window) ? &e : nullptr;
    }
    inline void add(uint32_t key, uint16_t sym, uint32_t now) {
        if (!key) key = 1; Entry& e = tab[h32(key) & mask];
        if (e.key != key || (now - e.epoch) > window) { e = Entry{}; e.key=key; e.epoch=now; e.n=1; e.id[0]=sym; e.cnt[0]=1; return; }
        if ((now - e.epoch) > (window >> 2)) { for (int i=0;i<e.n;++i) e.cnt[i]=uint16_t(std::max(1, e.cnt[i]>>1)); }
        e.epoch = now;
        for (int i=0;i<e.n;++i) if (e.id[i]==sym){ if(e.cnt[i]<60000)e.cnt[i]++; if(i>0&&e.cnt[i]>e.cnt[i-1]){std::swap(e.id[i],e.id[i-1]);std::swap(e.cnt[i],e.cnt[i-1]);} return; }
        if (e.n<8){ e.id[e.n]=sym; e.cnt[e.n]=1; e.n++; } else { e.id[7]=sym; e.cnt[7]=1; }
    }
};

struct SuperTokenLM {
    TokTab2 o1, o2, o3, o4, wo1, wo2, sk2, sk13;
    FastCache bc, tc;
    const wrt::Codec* cd = nullptr;
    const std::vector<uint8_t>* code_b0 = nullptr, *code_b1 = nullptr, *code_len = nullptr;
    size_t dict_sz = 0;
    std::vector<uint32_t> lit_cnt, lit_tot;
    uint32_t lead_dict_c[256*4], lead_lit_c[256*4], lead_o0[256], lead_o0_tot=256;
    std::vector<uint16_t> uc1_r, uc2_r, uc1_c, uc2_c; int uc1_p=0,uc1_f=0,uc2_p=0,uc2_f=0, V=0;
    std::vector<uint16_t> tok_hist; std::vector<int32_t> tm_ht2, tm_ht3; uint32_t tm_m = 0;
    struct TMc{int32_t pos=-1,len=0;bool alive=false;} tmc[6]; uint32_t tm_h[16], tm_t[16];
    float P_mkn[256], T_mkn[256], P_cac[256], T_cac[256], P_tm[256], T_tm[256]; bool has_mkn=false, has_cac=false, has_tm=false;
    struct Cand{uint16_t id;float pm,pc,pt;} cands[128]; int n_cands=0;
    float mass_mkn=0, mass_cac=0, mass_tm=0, p_is_dict=0.5f;
    uint16_t tp1=0, tp2=0, tp3=0, tp4=0, wp1=0, wp2=0; uint8_t cur_b2c=0; uint32_t tok_epoch=0;

    void init(const wrt::Codec* c, const std::vector<uint8_t>* b0, const std::vector<uint8_t>* b1,
              const std::vector<uint8_t>* cl, size_t dsz, size_t slen) {
        cd=c; code_b0=b0; code_b1=b1; code_len=cl; dict_sz=dsz; V=int(dsz)+1;
        int sh = (slen > 15000000) ? 2 : ((slen > 2000000) ? 1 : 0);
        int sh_w = (slen > 15000000) ? 1 : 0;
        o1.init(size_t(1)<<(18+sh_w)); o2.init(size_t(1)<<(19+sh)); o3.init(size_t(1)<<(19+sh)); o4.init(size_t(1)<<(19+sh));
        wo1.init(size_t(1)<<(17+sh_w)); wo2.init(size_t(1)<<(18+sh_w)); sk2.init(size_t(1)<<(17+sh_w)); sk13.init(size_t(1)<<(18+sh_w));
        uint32_t cwin = (slen > 15000000) ? 16384u : 8192u;
        bc.init(size_t(1)<<(16+sh_w), cwin); tc.init(size_t(1)<<(16+sh_w), cwin);
        lit_cnt.assign(256*256, 1); lit_tot.assign(256, 256);
        for(int i=0;i<256*4;++i){lead_dict_c[i]=2;lead_lit_c[i]=2;} for(int i=0;i<256;++i) lead_o0[i]=1;
        uc1_r.assign(512,0); uc1_c.assign(V+4,0); uc2_r.assign(4096,0); uc2_c.assign(V+4,0);
        tok_hist.reserve(slen/2 + 1024);
        size_t tms = size_t(1)<<(20+sh); tm_ht2.assign(tms,-1); tm_ht3.assign(tms,-1); tm_m=uint32_t(tms-1);
        for(int k=0;k<16;++k){tm_h[k]=uint32_t(2+k*3);tm_t[k]=uint32_t(5+k*3);}
    }
    inline void add_cand(uint16_t id,float pm,float pc,float pt){for(int i=0;i<n_cands;++i)if(cands[i].id==id){cands[i].pm+=pm;cands[i].pc+=pc;cands[i].pt+=pt;return;}if(n_cands<128)cands[n_cands++]={id,pm,pc,pt};}
    static void build_tree(const float* P,float* T){for(int i=0;i<128;++i)T[128+i]=P[i*2]+P[i*2+1];for(int i=127;i>=1;--i)T[i]=T[i*2]+T[i*2+1];}
    void prepare_lead(uint8_t prev_b,uint8_t prev2_b,bool after_esc){
        n_cands=0;mass_mkn=0;mass_cac=0;mass_tm=0;has_mkn=has_cac=has_tm=false;if(!tp1)return;
        cur_b2c=uint8_t(cd->role_of[prev2_b]&3);int didx=int(prev_b)*4+cur_b2c;
        p_is_dict=after_esc?0.995f:(float(lead_dict_c[didx])/float(lead_dict_c[didx]+lead_lit_c[didx]));
        uint64_t h1=h64(tp1^(after_esc?0x5555ULL:(uint64_t(prev_b)<<24))),h2=h64(tp1^(h64(tp2)*0x517cc1b727220a95ULL)),h3=h64(h2^(h64(tp3)*0x9e3779b97f4a7c15ULL)),h4=h64(h3^(h64(tp4)*0xbf58476d1ce4e5b9ULL));
        uint64_t hw1=h64(wp1+0x222222ULL),hw2=h64(wp1^(h64(wp2)*0x3333333ULL)),hs2=h64(tp2+0x111111ULL),hs13=h64(tp1^(h64(tp3)*0x7777777ULL));
        auto mix_m=[&](const TokTab2& tb,uint64_t hh,float& rw,float wt){if(rw<=0.005f)return;const TokList* tl=tb.find(hh);if(!tl||!tl->tot)return;float esc=std::clamp((0.78f*tl->n1+0.55f*(tl->n-tl->n1))/tl->tot,0.03f,0.93f);float inv=wt*rw*(1-esc)/tl->tot;for(int i=0;i<tl->n;++i)add_cand(tl->id[i],tl->cnt[i]*inv,0,0);rw*=(1-wt*(1-esc));};
        float rm=1.0f; mix_m(o4,h4,rm,1); mix_m(o3,h3,rm,1); mix_m(o2,h2,rm,1); mix_m(wo2,hw2,rm,0.35f); mix_m(o1,h1,rm,0.85f); mix_m(wo1,hw1,rm,0.30f); mix_m(sk13,hs13,rm,0.35f); mix_m(sk2,hs2,rm,0.30f);
        for(int i=0;i<n_cands;++i) mass_mkn+=cands[i].pm;
        uint32_t tk=h32(tp1^(h64(tp2)*0x517cc1b727220a95ULL));
        if(const auto* te=tc.find(tk, tok_epoch)){uint32_t s=0;for(int i=0;i<te->n;++i)s+=te->cnt[i];float st=float(s)/(s+1.2f),iv=st*0.50f/s;for(int i=0;i<te->n;++i)add_cand(te->id[i],0,te->cnt[i]*iv,0);mass_cac+=st*0.50f;}
        if(const auto* be=bc.find(tp1, tok_epoch)){uint32_t s=0;for(int i=0;i<be->n;++i)s+=be->cnt[i];float st=float(s)/(s+1.5f),wbc=(1-mass_cac)*0.68f,iv=st*wbc/s;for(int i=0;i<be->n;++i)add_cand(be->id[i],0,be->cnt[i]*iv,0);mass_cac+=st*wbc;}
        float ru=std::max(0.0f,1-mass_cac);
        if(uc1_f>10){float ui=ru*0.45f/uc1_f;for(int i=0;i<n_cands;++i){uint16_t u=cands[i].id<V?uc1_c[cands[i].id]:0;if(u){float a=u*ui;cands[i].pc+=a;mass_cac+=a;}}}
        if(uc2_f>20){float ui=ru*0.35f/uc2_f;for(int i=0;i<n_cands;++i){uint16_t u=cands[i].id<V?uc2_c[cands[i].id]:0;if(u){float a=u*ui;cands[i].pc+=a;mass_cac+=a;}}}
        mass_cac=std::min(0.98f,mass_cac);
        int thn=int(tok_hist.size()); float rem_t=1.0f;
        for(int k=0;k<6;++k) if(tmc[k].alive&&tmc[k].pos<thn){int lbi=std::min(7,tmc[k].len<=2?0:(tmc[k].len==3?1:(tmc[k].len==4?2:(tmc[k].len<=6?3:(tmc[k].len<=9?4:(tmc[k].len<=14?5:6))))));float pm=float(tm_h[lbi])/tm_t[lbi];add_cand(tok_hist[tmc[k].pos],0,0,rem_t*pm*0.85f);mass_tm+=rem_t*pm*0.85f;rem_t*=(1-pm*0.85f);}
        auto fill=[&](float* P,float mass,int wh){
            float rd=p_is_dict*std::max(0.0f,1-mass), lw=1-p_is_dict;
            const uint32_t* lc=&lit_cnt[size_t(prev_b)*256]; float ilt=lw/lit_tot[prev_b], io0=rd/lead_o0_tot;
            for(int b=0;b<256;++b) P[b]=io0*lead_o0[b]+ilt*lc[b];
            for(int i=0;i<n_cands;++i){int id=int(cands[i].id)-1;if(id>=0&&size_t(id)<dict_sz)P[(*code_b0)[id]]+=p_is_dict*(wh==0?cands[i].pm:(wh==1?cands[i].pc:cands[i].pt));}
        };
        if(mass_mkn>0.015f){has_mkn=true;fill(P_mkn,mass_mkn,0);build_tree(P_mkn,T_mkn);}
        if(mass_cac>0.015f){has_cac=true;fill(P_cac,mass_cac,1);build_tree(P_cac,T_cac);}
        if(mass_tm>0.05f){has_tm=true;fill(P_tm,mass_tm,2);build_tree(P_tm,T_tm);}
    }
    void prepare_lo(uint8_t lead_b){
        has_mkn=has_cac=has_tm=false;if(!n_cands)return;float sm=0,sc=0,st=0;memset(P_mkn,0,1024);memset(P_cac,0,1024);memset(P_tm,0,1024);
        for(int i=0;i<n_cands;++i){int id=int(cands[i].id)-1;if(id>=0&&size_t(id)<dict_sz&&(*code_len)[id]==2&&(*code_b0)[id]==lead_b){uint8_t b1=(*code_b1)[id];P_mkn[b1]+=cands[i].pm;sm+=cands[i].pm;P_cac[b1]+=cands[i].pc;sc+=cands[i].pc;P_tm[b1]+=cands[i].pt;st+=cands[i].pt;}}
        if(sm>1e-4f){has_mkn=true;float e=std::max(0.04f,0.32f*(1-std::min(1.0f,mass_mkn))),nm=(1-e)/sm;for(int b=0;b<256;++b)P_mkn[b]=P_mkn[b]*nm+e/256;build_tree(P_mkn,T_mkn);}
        if(sc>1e-4f){has_cac=true;float e=std::max(0.05f,0.38f*(1-std::min(1.0f,mass_cac))),nm=(1-e)/sc;for(int b=0;b<256;++b)P_cac[b]=P_cac[b]*nm+e/256;build_tree(P_cac,T_cac);}
        if(st>1e-4f){has_tm=true;float e=std::max(0.04f,0.30f*(1-std::min(1.0f,mass_tm))),nm=(1-e)/st;for(int b=0;b<256;++b)P_tm[b]=P_tm[b]*nm+e/256;build_tree(P_tm,T_tm);}
    }
    inline int pred_mkn(int bp,int c0)const{if(!has_mkn)return 2048;float t=T_mkn[c0];if(t<1e-9f)return 2048;return std::clamp(int((((bp>0)?T_mkn[(c0<<1)|1]:P_mkn[((c0&127)<<1)|1])/t)*4096.0f+0.5f),1,4095);}
    inline int pred_cac(int bp,int c0)const{if(!has_cac)return 2048;float t=T_cac[c0];if(t<1e-9f)return 2048;return std::clamp(int((((bp>0)?T_cac[(c0<<1)|1]:P_cac[((c0&127)<<1)|1])/t)*4096.0f+0.5f),1,4095);}
    inline int pred_tm(int bp,int c0)const{if(!has_tm)return 2048;float t=T_tm[c0];if(t<1e-9f)return 2048;return std::clamp(int((((bp>0)?T_tm[(c0<<1)|1]:P_tm[((c0&127)<<1)|1])/t)*4096.0f+0.5f),1,4095);}
    void observe_lead(uint8_t prev_b,uint8_t sym,bool is_d,bool after_esc){
        if(!after_esc){int didx=int(prev_b)*4+cur_b2c;if(is_d)lead_dict_c[didx]++;else lead_lit_c[didx]++;if(lead_dict_c[didx]+lead_lit_c[didx]>=4096){lead_dict_c[didx]=(lead_dict_c[didx]+1)>>1;lead_lit_c[didx]=(lead_lit_c[didx]+1)>>1;}}
        if(!is_d){lit_cnt[size_t(prev_b)*256+sym]++;lit_tot[prev_b]++;if(lit_tot[prev_b]>=16384){uint32_t s=0;for(int b=0;b<256;++b){uint32_t v=(lit_cnt[size_t(prev_b)*256+b]+1)>>1;lit_cnt[size_t(prev_b)*256+b]=v;s+=v;}lit_tot[prev_b]=s;}}
    }
    void observe_tok(uint16_t tid,uint8_t prev_b,bool after_esc,bool is_word){
        if(!tid||tid>=V)return; tok_epoch++;
        int id=int(tid)-1;lead_o0[(*code_b0)[id]]++;lead_o0_tot++;
        if(lead_o0_tot>=65536){lead_o0_tot=0;for(int b=0;b<256;++b){lead_o0[b]=(lead_o0[b]+1)>>1;lead_o0_tot+=lead_o0[b];}}
        int thn=int(tok_hist.size());for(int k=0;k<6;++k)if(tmc[k].alive&&tmc[k].pos<thn){int lbi=std::min(7,tmc[k].len<=2?0:(tmc[k].len==3?1:(tmc[k].len==4?2:(tmc[k].len<=6?3:(tmc[k].len<=9?4:(tmc[k].len<=14?5:6))))));if(tok_hist[tmc[k].pos]==tid){tm_h[lbi]++;tmc[k].pos++;tmc[k].len++;}else tmc[k].alive=false;tm_t[lbi]++;if(tm_t[lbi]>=4096){tm_h[lbi]=(tm_h[lbi]+1)>>1;tm_t[lbi]=(tm_t[lbi]+1)>>1;}}
        tok_hist.push_back(tid);thn=int(tok_hist.size());
        auto try_tm=[&](int32_t cand,int ml){if(cand<ml||cand>=thn)return;int l=0;while(l<32&&cand-1-l>=0&&thn-1-l>=0&&tok_hist[cand-1-l]==tok_hist[thn-1-l])l++;if(l<ml)return;int idx=-1,m=l;for(int k=0;k<6;++k){if(tmc[k].alive&&tmc[k].pos==cand)return;if(!tmc[k].alive){idx=k;break;}if(tmc[k].len<m){m=tmc[k].len;idx=k;}}if(idx>=0)tmc[idx]={cand,l,true};};
        if(thn>=3){uint32_t h=h32(tok_hist[thn-1]^(h64(tok_hist[thn-2])*0x517cc1b727220a95ULL)^(h64(tok_hist[thn-3])*0x9e3779b97f4a7c15ULL))&tm_m;int32_t c=tm_ht3[h];tm_ht3[h]=thn;if(c>=3)try_tm(c,3);}
        if(thn>=2){uint32_t h=h32(tok_hist[thn-1]^(h64(tok_hist[thn-2])*0x517cc1b727220a95ULL))&tm_m;int32_t c=tm_ht2[h];tm_ht2[h]=thn;if(c>=2)try_tm(c,2);}
        if(tp1){
            uint64_t h1=h64(tp1^(after_esc?0x5555ULL:(uint64_t(prev_b)<<24))),h2=h64(tp1^(h64(tp2)*0x517cc1b727220a95ULL)),h3=h64(h2^(h64(tp3)*0x9e3779b97f4a7c15ULL)),h4=h64(h3^(h64(tp4)*0xbf58476d1ce4e5b9ULL));
            o1.add(h1,tid);o2.add(h2,tid);if(tp3)o3.add(h3,tid);if(tp4)o4.add(h4,tid);
            if(tp2)sk2.add(h64(tp2+0x111111ULL),tid);if(tp3)sk13.add(h64(tp1^(h64(tp3)*0x7777777ULL)),tid);
            if(wp1)wo1.add(h64(wp1+0x222222ULL),tid);if(wp2)wo2.add(h64(wp1^(h64(wp2)*0x3333333ULL)),tid);
            bc.add(tp1,tid,tok_epoch); if(tp2) tc.add(h32(tp1^(h64(tp2)*0x517cc1b727220a95ULL)),tid,tok_epoch);
        }
        if(uc1_f==int(uc1_r.size())){uint16_t o=uc1_r[uc1_p];if(uc1_c[o]>0)uc1_c[o]--;}else uc1_f++;uc1_r[uc1_p]=tid;uc1_c[tid]++;uc1_p=(uc1_p+1)&(int(uc1_r.size())-1);
        if(uc2_f==int(uc2_r.size())){uint16_t o=uc2_r[uc2_p];if(uc2_c[o]>0)uc2_c[o]--;}else uc2_f++;uc2_r[uc2_p]=tid;uc2_c[tid]++;uc2_p=(uc2_p+1)&(int(uc2_r.size())-1);
        if(is_word){wp2=wp1;wp1=tid;} tp4=tp3;tp3=tp2;tp2=tp1;tp1=tid;
    }
};

struct MatchModel4 {
    struct Slot4 { int32_t p[4] = {-1,-1,-1,-1}; };
    std::vector<Slot4> ht3, ht5, ht8, ht14;
    uint32_t m3, m5, m8, m14; const uint8_t* buf = nullptr;
    struct Cand { int32_t pos = -1, len = 0; bool alive = false; } cands[8];
    uint16_t mc0[64], mc1[64], mp1[64], mc0_2[32], mc1_2[32], mp2[32];
    int lb = -1, lp = 0, lb2 = -1, lp2 = 0; int32_t cur_pos = 0;
    void init(const uint8_t* d, size_t slen) {
        buf=d;
        size_t p3=(slen>15000000)?(1u<<21):((slen>500000)?(1u<<19):(1u<<15));
        size_t pL=(slen>15000000)?(1u<<23):((slen>2000000)?(1u<<21):((slen>500000)?(1u<<20):(1u<<15)));
        ht3.assign(p3,{});m3=uint32_t(p3-1);ht5.assign(pL,{});m5=uint32_t(pL-1);ht8.assign(pL,{});m8=uint32_t(pL-1);ht14.assign(pL,{});m14=uint32_t(pL-1);
        for(int i=0;i<64;++i){mc0[i]=1;mc1[i]=uint16_t(3+(i>>1)*4);mp1[i]=uint16_t(std::clamp(fast_p12(mc1[i],mc0[i]+mc1[i]),2048,4094));}
        for(int i=0;i<32;++i){mc0_2[i]=1;mc1_2[i]=uint16_t(2+(i>>1)*3);mp2[i]=uint16_t(std::clamp(fast_p12(mc1_2[i],mc0_2[i]+mc1_2[i]),2048,4092));}
    }
    inline void try_add(int32_t pos, int32_t cand, int ml, int mb) {
        if(cand<ml||cand>=pos)return;
        if(buf[cand-1]!=buf[pos-1]||buf[cand-2]!=buf[pos-2])return;
        int l=2; while(l<mb&&cand-1-l>=0&&pos-1-l>=0&&buf[cand-1-l]==buf[pos-1-l])l++;
        if(l<ml)return;
        int idx=-1,m=l; for(int k=0;k<8;++k){if(cands[k].alive&&cands[k].pos==cand)return;if(!cands[k].alive){idx=k;break;}if(cands[k].len<m){m=cands[k].len;idx=k;}}
        if(idx>=0)cands[idx]={cand,l,true};
    }
    void on_byte(int32_t pos) {
        cur_pos=pos;
        for(int k=0;k<8;++k) if(cands[k].alive){if(pos>0&&cands[k].pos>0&&buf[cands[k].pos-1]==buf[pos-1]){cands[k].pos++;cands[k].len++;}else cands[k].alive=false;}
        auto uh=[&](std::vector<Slot4>& ht,uint32_t m,uint32_t h,int ml,int mb){Slot4& s=ht[h&m];int32_t c0=s.p[0],c1=s.p[1],c2=s.p[2],c3=s.p[3];s.p[3]=c2;s.p[2]=c1;s.p[1]=c0;s.p[0]=pos;
            if(c0>=ml)try_add(pos,c0,ml,mb);if(c1>=ml)try_add(pos,c1,ml,mb);if(c2>=ml)try_add(pos,c2,ml,mb);if(c3>=ml)try_add(pos,c3,ml,mb);};
        if(pos>=14){uint64_t a,b;memcpy(&a,buf+pos-14,8);memcpy(&b,buf+pos-8,8);uh(ht14,m14,h32(a^h64(b)),8,192);}
        if(pos>=8){uint64_t a;memcpy(&a,buf+pos-8,8);uh(ht8,m8,h32(a),5,64);}
        if(pos>=5){uint64_t a=0;memcpy(&a,buf+pos-5,5);uh(ht5,m5,h32(a*0x517cc1b727220a95ULL),4,32);}
        if(pos>=3){uint32_t a=0;memcpy(&a,buf+pos-3,3);uh(ht3,m3,h32(uint64_t(a)*0x9e3779b97f4a7c15ULL),3,16);}
    }
    void predict(int bp, int c0, int& p1, int& p2, int& lbkt) {
        int sh=bp+1,mp=(1<<(7-bp))-1,pref=c0&mp;
        int bl=0,bb=-1,bdist=0,l2=0,b2=-1,n0=0,n1=0; float w0=0,w1=0;
        for(int k=0;k<8;++k) if(cands[k].alive){uint8_t mb=buf[cands[k].pos];if((mb>>sh)==pref){int bt=(mb>>bp)&1;float wt=float(cands[k].len)*(cur_pos-cands[k].pos<65536?1.3f:1.0f);if(bt){n1++;w1+=wt;}else{n0++;w0+=wt;}if(cands[k].len>bl){l2=bl;b2=bb;bl=cands[k].len;bb=bt;bdist=cur_pos-cands[k].pos;}else if(cands[k].len>l2){l2=cands[k].len;b2=bt;}}}
        if(!bl){lbkt=0;lb=lb2=-1;p1=p2=2048;return;}
        int lbi=bl<4?0:(bl<5?1:(bl<7?2:(bl<10?3:(bl<15?4:(bl<24?5:(bl<40?6:7))))));
        lbkt=lbi+1;lb=(lbi<<2)|(((n0>0&&n1>0)?0:((n0+n1>=2)?1:0))<<1)|(bdist<32768?1:0);lp=bb;
        int pm=mp1[lb]; p1=bb?pm:(4096-pm);
        int pr=std::clamp(int(((w1+0.5f)/(w0+w1+1.0f))*4096.0f+0.5f),16,4080);
        if(l2>0){int lbi2=std::min(7,l2<4?0:(l2<6?1:(l2<9?2:(l2<14?3:(l2<22?4:(l2<36?5:6))))));lb2=(lbi2<<1)|(b2==bb?1:0);lp2=b2;int pm2=mp2[lb2];p2=(pr+(b2?pm2:(4096-pm2)))>>1;}else{lb2=-1;p2=pr;}
    }
    inline void upd(int bit){
        if(lb>=0){uint16_t n0=mc0[lb],n1=mc1[lb];if(bit==lp)n1++;else n0++;uint32_t s=n0+n1;if(s>=4096){n0=(n0+1)>>1;n1=(n1+1)>>1;s=n0+n1;}mc0[lb]=n0;mc1[lb]=n1;mp1[lb]=uint16_t(std::clamp(fast_p12(n1,s),2048,4094));}
        if(lb2>=0){uint16_t n0=mc0_2[lb2],n1=mc1_2[lb2];if(bit==lp2)n1++;else n0++;uint32_t s=n0+n1;if(s>=4096){n0=(n0+1)>>1;n1=(n1+1)>>1;s=n0+n1;}mc0_2[lb2]=n0;mc1_2[lb2]=n1;mp2[lb2]=uint16_t(std::clamp(fast_p12(n1,s),2048,4092));}
    }
};

struct SymCnt{uint8_t sym,freq;}; struct PpmCtx{uint32_t suffix,stats;uint16_t num_stats,summ_freq;uint8_t s0,f0,depth,flags;};
struct SeeBin{uint16_t hit=1,esc=1;double p()const{return double(hit)/(hit+esc);}void u(bool h,uint16_t l=1024){if(h)hit++;else esc++;if(hit+esc>=l){hit=(hit+1)>>1;esc=(esc+1)>>1;}}};
struct PPMIIExpert {
    int MAX_ORD=14; std::vector<PpmCtx> nodes; std::vector<SymCnt> pool; std::vector<uint32_t> fl[9];
    struct Edge{uint64_t key;uint32_t child;}; std::vector<Edge> edges; size_t emask=0,eused=0,ecap=0;
    std::vector<SeeBin> bs,ms; uint32_t em[256]={0},eg=0,cur=1,max_n=12000000; int pe=0; uint8_t pb=0;
    const uint8_t* role_of=nullptr; float P[256],T[256]; uint32_t ch[32]; int cl=0;
    static inline int lb8(uint32_t v){return v<=1?0:(v<=2?1:(v<=4?2:(v<=8?3:(v<=16?4:(v<=32?5:(v<=64?6:7))))));}
    int sc(uint8_t b)const{int r=role_of[b];if(r==2)return 0;if(r==1)return 1;if(r>=3)return 2;if(b==' '||b=='\n')return 3;if(b>='0'&&b<='9')return 4;if(b>='a'&&b<='z')return 5;return 6;}
    int bi(const PpmCtx& c,const PpmCtx* p)const{return (((std::min(int(c.f0),15)*8+(p?lb8(p->num_stats):7))*8+std::min(int(c.depth),7))*7+sc(pb))*2+pe;}
    int mi(const PpmCtx& c,const PpmCtx* p,uint32_t k,uint32_t t)const{int pns=p?(p->num_stats<=2?0:(p->num_stats<=8?1:(p->num_stats<=32?2:3))):3;int ob=c.depth<=1?0:(c.depth<=3?1:(c.depth<=6?2:3));return ((((std::min(int(k),15)*8+lb8(t))*4+pns)*4+ob)*7+sc(pb))*2+pe;}
    void init(int ord,size_t ep2,uint32_t mn,const uint8_t* ro){MAX_ORD=ord;max_n=mn;role_of=ro;nodes.clear();nodes.reserve(std::min<uint32_t>(mn,4000000));nodes.push_back({});nodes.push_back({});pool.clear();pool.reserve(std::min<size_t>(size_t(mn)*2,24000000));for(int k=0;k<9;++k)fl[k].clear();edges.assign(ep2,{0,0});emask=ep2-1;eused=0;ecap=(ep2*7)/10;bs.assign(16*8*8*7*2,{2,2});ms.assign(16*8*4*4*7*2,{4,2});for(int f=0;f<16;++f)for(int r=0;r<8*8*7*2;++r)bs[f*(8*8*7*2)+r]={uint16_t(1+f),uint16_t(f==0?3:2)};cur=1;pe=0;pb=0;}
    void prepare_byte(){cl=0;uint32_t ci=cur;while(ci&&cl<32){ch[cl++]=ci;ci=nodes[ci].suffix;}eg++;double rm=1.0;memset(P,0,1024);
        for(int idx=0;idx<cl;++idx){const PpmCtx& c=nodes[ch[idx]];if(!c.num_stats)continue;const PpmCtx* p=c.suffix?&nodes[c.suffix]:nullptr;
            if(c.num_stats==1){if(em[c.s0]==eg)continue;double ps=std::clamp(bs[bi(c,p)].p(),0.01,0.995);P[c.s0]+=float(rm*ps);rm*=(1-ps);em[c.s0]=eg;}
            else{const SymCnt* s=&pool[c.stats];uint32_t tot=0,k=0;for(int i=0;i<c.num_stats;++i)if(em[s[i].sym]!=eg){tot+=s[i].freq;k++;}if(!tot)continue;
                if(c.num_stats==256){double iv=rm/tot;for(int i=0;i<c.num_stats;++i)if(em[s[i].sym]!=eg)P[s[i].sym]+=float(s[i].freq*iv);rm=0;break;}
                double ps=std::clamp(ms[mi(c,p,k,tot)].p(),0.02,0.995),scl=rm*ps/tot;for(int i=0;i<c.num_stats;++i)if(em[s[i].sym]!=eg){P[s[i].sym]+=float(s[i].freq*scl);em[s[i].sym]=eg;}rm*=(1-ps);}if(rm<1e-5)break;}
        if(rm>0){int r=0;for(int b=0;b<256;++b)if(em[b]!=eg)r++;if(r){float u=float(rm/r);for(int b=0;b<256;++b)if(em[b]!=eg)P[b]+=u;}}
        for(int i=0;i<128;++i)T[128+i]=P[i*2]+P[i*2+1];for(int i=127;i>=1;--i)T[i]=T[i*2]+T[i*2+1];}
    inline int pred(int bp,int c0)const{float t=T[c0];if(t<1e-9f)return 2048;return std::clamp(int((((bp>0)?T[(c0<<1)|1]:P[((c0&127)<<1)|1])/t)*4096+0.5f),1,4095);}
    uint32_t ap(int k){if(!fl[k].empty()){uint32_t o=fl[k].back();fl[k].pop_back();return o;}uint32_t o=uint32_t(pool.size());pool.resize(o+(1u<<k));return o;}
    void rs(PpmCtx& c){if(c.num_stats==1){c.f0=uint8_t((c.f0+1)>>1);c.summ_freq=c.f0;return;}SymCnt* s=&pool[c.stats];uint16_t sm=0;for(int i=0;i<c.num_stats;++i){s[i].freq=uint8_t((s[i].freq+1)>>1);sm+=s[i].freq;}c.summ_freq=sm;}
    void un(uint32_t ci,uint8_t sym,uint8_t inf){PpmCtx& c=nodes[ci];if(!c.num_stats){c.num_stats=1;c.s0=sym;c.f0=inf;c.summ_freq=inf;return;}
        if(c.num_stats==1){if(c.s0==sym){if(c.f0>=120)rs(c);c.f0++;c.summ_freq++;return;}uint32_t o=ap(1);pool[o]={c.s0,c.f0};pool[o+1]={sym,inf};c.stats=o;c.num_stats=2;c.summ_freq=uint16_t(c.f0+inf);return;}
        SymCnt* s=&pool[c.stats];for(int i=0;i<c.num_stats;++i)if(s[i].sym==sym){if(s[i].freq>=120||c.summ_freq>=32000){rs(c);s=&pool[c.stats];}s[i].freq++;c.summ_freq++;if(i>0&&s[i].freq>s[i-1].freq)std::swap(s[i],s[i-1]);return;}
        int ns=c.num_stats;if(ns>=256)return;if((ns&(ns-1))==0){int ok=31-__builtin_clz(uint32_t(ns));uint32_t no=ap(ok+1);memcpy(&pool[no],&pool[c.stats],ns*2);fl[ok].push_back(c.stats);c.stats=no;s=&pool[c.stats];}
        if(c.summ_freq>=32000){rs(c);s=&pool[c.stats];}s[ns]={sym,inf};c.num_stats=uint16_t(ns+1);c.summ_freq+=inf;}
    void update_byte(uint8_t sym){eg++;int fnd=-1,ec=0;
        for(int idx=0;idx<cl;++idx){const PpmCtx& c=nodes[ch[idx]];if(!c.num_stats)continue;const PpmCtx* p=c.suffix?&nodes[c.suffix]:nullptr;
            if(c.num_stats==1){if(em[c.s0]==eg)continue;int b=bi(c,p);if(c.s0==sym){bs[b].u(true);fnd=idx;break;}bs[b].u(false);em[c.s0]=eg;ec++;}
            else{const SymCnt* s=&pool[c.stats];uint32_t tot=0,fq=0,k=0;for(int i=0;i<c.num_stats;++i)if(em[s[i].sym]!=eg){tot+=s[i].freq;k++;if(s[i].sym==sym)fq=s[i].freq;}if(!tot)continue;if(c.num_stats==256){fnd=idx;break;}int m=mi(c,p,k,tot);if(fq){ms[m].u(true);fnd=idx;break;}ms[m].u(false);for(int i=0;i<c.num_stats;++i)em[s[i].sym]=eg;ec++;}}
        int su=(fnd<0)?(cl-1):fnd;uint8_t pf=1;uint32_t ps=2;if(fnd>=0){const PpmCtx& fc=nodes[ch[fnd]];ps=std::max(1u,uint32_t(fc.summ_freq));if(fc.num_stats==1)pf=fc.f0;else{const SymCnt* s=&pool[fc.stats];for(int i=0;i<fc.num_stats;++i)if(s[i].sym==sym){pf=s[i].freq;break;}}}
        for(int idx=su;idx>=0;--idx)un(ch[idx],sym,(idx<su&&fnd>=0&&pf*2>=ps)?2:1);
        uint32_t nc[32];int df=-1;for(int idx=0;idx<cl;++idx){uint64_t k=(uint64_t(ch[idx])<<8)|sym|(1ULL<<40);size_t i=size_t(h64(k))&emask;uint32_t cd=0;while(edges[i].key){if(edges[i].key==k){cd=edges[i].child;break;}i=(i+1)&emask;}nc[idx]=cd;if(cd){df=idx;break;}}
        if(df==0)cur=nc[0];else{uint32_t cs=(df>=0)?nc[df]:1;if(df<0)df=cl;int cr=0;for(int idx=df-1;idx>=0;--idx){uint32_t par=ch[idx];if(nodes[par].depth>=MAX_ORD||uint32_t(nodes.size())>=max_n||eused>=ecap)break;if(nodes[par].depth>=5&&nodes[par].summ_freq<2&&cr>0)break;uint32_t nid=uint32_t(nodes.size());PpmCtx nn{};nn.suffix=cs;nn.depth=uint8_t(nodes[par].depth+1);nodes.push_back(nn);uint64_t k=(uint64_t(par)<<8)|sym|(1ULL<<40);size_t i=size_t(h64(k))&emask;while(edges[i].key&&edges[i].key!=k)i=(i+1)&emask;if(!edges[i].key)eused++;edges[i]={k,nid};cs=nid;cr++;if(nodes[par].depth>=6&&nodes[par].summ_freq==1)break;}cur=cs;}
        pe=ec>0?1:0;pb=sym;}
};

struct IndirectMap{std::vector<uint32_t> t;uint32_t m;void init(size_t p2){t.assign(p2,0);m=uint32_t(p2-1);}uint32_t get(uint32_t h)const{return t[h&m];}void push(uint32_t h,uint8_t b){t[h&m]=(t[h&m]<<8)|b;}};
static bool solve_spd(int M,const double* A,const double* b,double* x){double L[40*40];for(int i=0;i<M;++i)for(int j=0;j<=i;++j){double s=A[i*M+j];for(int k=0;k<j;++k)s-=L[i*M+k]*L[j*M+k];if(i==j){if(s<=1e-12)return false;L[i*M+j]=std::sqrt(s);}else L[i*M+j]=s/L[j*M+j];}double y[40];for(int i=0;i<M;++i){double s=b[i];for(int k=0;k<i;++k)s-=L[i*M+k]*y[k];y[i]=s/L[i*M+i];}for(int i=M-1;i>=0;--i){double s=y[i];for(int k=i+1;k<M;++k)s-=L[k*M+i]*x[k];x[i]=s/L[i*M+i];}return true;}

struct RidgeMixer{int M,NB,refit,age;double lam;std::vector<double> XX,Xy;std::vector<float> w;std::vector<int> cnt;
    void init(int m,int nb,int rf=1024,double l=12.0,int ae=16384){M=m;NB=nb;refit=rf;lam=l;age=ae;XX.assign(size_t(NB)*M*M,0);Xy.assign(size_t(NB)*M,0);w.assign(size_t(NB)*M,0);cnt.assign(NB,0);for(int b=0;b<NB;++b)for(int i=0;i<M-1;++i)w[size_t(b)*M+i]=1.0f/(M-1);}
    inline float mix(int bkt,const float* x)const{const float* wb=&w[size_t(bkt)*M];float s=0;for(int i=0;i<M;++i)s+=wb[i]*x[i];return s;}
    inline void upd(int bkt,const float* x,int y,bool du){if(!du)return;double* xx=&XX[size_t(bkt)*M*M];double* xy=&Xy[size_t(bkt)*M];double yt=y?0.5:-0.5;
        for(int i=0;i<M;++i){double xi=x[i];xy[i]+=xi*yt;double* r=xx+i*M;for(int j=i;j<M;++j)r[j]+=xi*x[j];}
        int c=++cnt[bkt];if(c%refit==0){double A[40*40],sol[40];for(int i=0;i<M;++i)for(int j=i;j<M;++j){double v=xx[i*M+j]+(i==j?lam:0);A[i*M+j]=A[j*M+i]=v;}if(solve_spd(M,A,xy,sol))for(int i=0;i<M;++i)w[size_t(bkt)*M+i]=float(sol[i]);
            if(c>=age){for(int i=0;i<M;++i){xy[i]*=0.85;for(int j=i;j<M;++j)xx[i*M+j]*=0.85;}cnt[bkt]=0;}}}};

// ZERO-division integer SSE, HashSSE, and SSE2D using g_inv[] reciprocal table!
// Packed uint32_t = (n0 << 16) | n1, with n0 + n1 <= 4096 (always safe for g_inv!)
struct FastSSE {
    static constexpr int B = 33;
    int nc, max_cnt, last_idx = 0; std::vector<uint32_t> cnt;
    void init(int n, int lim = 512, int iw = 4) {
        nc = n; max_cnt = lim; cnt.resize(size_t(n) * B);
        for (int c = 0; c < n; ++c) for (int q = 0; q < B; ++q) {
            double p = 1.0 / (1.0 + std::exp(-(q - 16) * (18.0 / 32.0)));
            cnt[size_t(c)*B+q] = (std::max(1u,uint32_t(std::round((1-p)*iw)))<<16) | std::max(1u,uint32_t(std::round(p*iw)));
        }
    }
    inline int map(int ctx, int p12) {
        // Pure fixed-point linear interpolation on stretch(p12) — ZERO FP division!
        float pos = std::clamp((stretch(p12) + 9.0f) * (32.0f / 18.0f), 0.0f, 31.999f);
        int q = int(pos);
        int frac = int((pos - q) * 256.0f);
        size_t bs = size_t(ctx % nc) * B + q;
        uint32_t v0 = cnt[bs], v1 = cnt[bs + 1];
        int p0 = fast_p12(v0 & 0xFFFFu, (v0 >> 16) + (v0 & 0xFFFFu));
        int p1 = fast_p12(v1 & 0xFFFFu, (v1 >> 16) + (v1 & 0xFFFFu));
        last_idx = int(bs) + (frac >= 128 ? 1 : 0);
        return std::clamp((p0 * (256 - frac) + p1 * frac) >> 8, 1, 4095);
    }
    inline void u(int bit) {
        uint32_t& v = cnt[last_idx]; uint32_t n0 = v >> 16, n1 = v & 0xFFFFu;
        if (bit) n1++; else n0++;
        if (int(n0 + n1) >= max_cnt) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
        v = (n0 << 16) | n1;
    }
};

struct FastHashSSE {
    static constexpr int B = 17; // 2x smaller DRAM footprint -> 2x fewer L3 cache misses!
    int mask, max_cnt, last_idx = 0; std::vector<uint32_t> cnt;
    void init(int pow2_n, int lim = 256, int iw = 10) {
        mask = pow2_n - 1; max_cnt = lim; cnt.resize(size_t(pow2_n) * B);
        for (int c = 0; c < pow2_n; ++c) for (int q = 0; q < B; ++q) {
            double p = 1.0 / (1.0 + std::exp(-(q - 8) * (16.0 / 16.0)));
            cnt[size_t(c)*B+q] = (std::max(1u,uint32_t(std::round((1-p)*iw)))<<16) | std::max(1u,uint32_t(std::round(p*iw)));
        }
    }
    inline void prefetch(uint32_t ctx) const { __builtin_prefetch(&cnt[size_t(ctx & mask) * B], 0, 1); }
    inline int map(uint32_t ctx, int p12) {
        float pos = std::clamp(stretch(p12) + 8.0f, 0.0f, 15.999f);
        int q = int(pos);
        int frac = int((pos - q) * 256.0f);
        size_t bs = size_t(ctx & mask) * B + q;
        uint32_t v0 = cnt[bs], v1 = cnt[bs + 1];
        int p0 = fast_p12(v0 & 0xFFFFu, (v0 >> 16) + (v0 & 0xFFFFu));
        int p1 = fast_p12(v1 & 0xFFFFu, (v1 >> 16) + (v1 & 0xFFFFu));
        last_idx = int(bs) + (frac >= 128 ? 1 : 0);
        return std::clamp((p0 * (256 - frac) + p1 * frac) >> 8, 1, 4095);
    }
    inline void u(int bit) {
        uint32_t& v = cnt[last_idx]; uint32_t n0 = v >> 16, n1 = v & 0xFFFFu;
        if (bit) n1++; else n0++;
        if (int(n0 + n1) >= max_cnt) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
        v = (n0 << 16) | n1;
    }
};

struct FastSSE2D {
    static constexpr int G = 19;
    int nc, max_cnt, last_idx = 0; std::vector<uint32_t> cnt;
    void init(int nctx, int lim = 512, int iw = 5) {
        nc = nctx; max_cnt = lim; cnt.resize(size_t(nc) * G * G);
        for (int c = 0; c < nctx; ++c) for (int a = 0; a < G; ++a) for (int b = 0; b < G; ++b) {
            double za = (a - 9) * (16.0 / 18.0), zb = (b - 9) * (16.0 / 18.0);
            double p = 1.0 / (1.0 + std::exp(-0.5 * (za + zb)));
            cnt[(size_t(c)*G+a)*G+b] = (std::max(1u,uint32_t(std::round((1-p)*iw)))<<16) | std::max(1u,uint32_t(std::round(p*iw)));
        }
    }
    inline int map(int ctx, int p1, int p2) {
        float za = std::clamp((stretch(p1) + 8.0f) * (18.0f / 16.0f), 0.0f, 17.999f);
        float zb = std::clamp((stretch(p2) + 8.0f) * (18.0f / 16.0f), 0.0f, 17.999f);
        int qa = int(za), qb = int(zb);
        int fa = int((za - qa) * 256.0f), fb = int((zb - qb) * 256.0f);
        size_t bs = size_t(ctx % nc) * G * G + qa * G + qb;
        uint32_t v00 = cnt[bs], v10 = cnt[bs + G], v01 = cnt[bs + 1], v11 = cnt[bs + G + 1];
        int p00 = fast_p12(v00&0xFFFFu, (v00>>16)+(v00&0xFFFFu));
        int p10 = fast_p12(v10&0xFFFFu, (v10>>16)+(v10&0xFFFFu));
        int p01 = fast_p12(v01&0xFFFFu, (v01>>16)+(v01&0xFFFFu));
        int p11 = fast_p12(v11&0xFFFFu, (v11>>16)+(v11&0xFFFFu));
        int pa0 = (p00 * (256 - fa) + p10 * fa) >> 8;
        int pa1 = (p01 * (256 - fa) + p11 * fa) >> 8;
        last_idx = int(bs) + (fa >= 128 ? G : 0) + (fb >= 128 ? 1 : 0);
        return std::clamp((pa0 * (256 - fb) + pa1 * fb) >> 8, 1, 4095);
    }
    inline void u(int bit) {
        uint32_t& v = cnt[last_idx]; uint32_t n0 = v >> 16, n1 = v & 0xFFFFu;
        if (bit) n1++; else n0++;
        if (int(n0 + n1) >= max_cnt) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
        v = (n0 << 16) | n1;
    }
};

struct DictMeta { uint32_t suf3=0, pref2=0, tag_h=0; uint8_t len_bkt=0, kind=0; };

struct ModelEngine {
    static constexpr int NCM = 19;
    static constexpr int M = 34;
    static constexpr int NF = 9;
    const wrt::Codec* cd; const std::vector<std::string>* dict;
    std::vector<uint8_t> code_b0, code_b1, code_len; std::vector<DictMeta> dm;
    std::vector<uint8_t> history; bool use_wrt; uint8_t zero_role[256] = {0};

    ContextMap cms[NCM]; DirectCnt t_o0, t_o1; IndirectMap imap2;
    MatchModel4 mm; PPMIIExpert ppm; SuperTokenLM tlm;
    RidgeMixer rp_f, rp_c;
    FastSSE sse_rp, sse_fin, sse_fin2;
    FastHashSSE sse_o1, sse_b12, sse_b123, sse_tok;
    FastSSE2D cop1, cop2, cop3, cop4, cop5;
    double fs_w[32][NF];

    uint8_t hist[16] = {0};
    uint64_t tok_cur=0, tok_p1=0, tok_p2=0, tok_p3=0, wonly_p1=0, wonly_p2=0;
    uint32_t prev_suf3=0, prev_pref2=0, prev_len=0, prev_case=0, cur_xml_tag=0;
    int tstate=0, col=0, pcase=0, in_brk=0, in_brc=0, in_par=0, sent_pos=0;

    uint64_t hs[NCM]; int role4=0, p1_cls=0; uint32_t h_o1=0;
    bool is_lead=false, after_esc=false;
    float cur_xp[M]; double cur_ep[NF]; int cur_bf=0, cur_bc=0, cur_b32=0;

    ModelEngine(const wrt::Codec* c, const std::vector<std::string>* d, size_t slen, bool wrt_mode)
        : cd(c), dict(d), use_wrt(wrt_mode) {
        history.resize(slen);
        if (use_wrt && d && cd) {
            size_t D = d->size();
            code_b0.resize(D); code_b1.resize(D); code_len.resize(D); dm.resize(D);
            for (size_t i = 0; i < D; ++i) {
                if (int(i) < cd->N1) { code_b0[i] = cd->s1[i]; code_b1[i] = 0; code_len[i] = 1; }
                else if (int(i) < cd->N1 + cd->N2) { int x = int(i) - cd->N1; code_b0[i] = cd->s2[x >> 8]; code_b1[i] = uint8_t(x & 255); code_len[i] = 2; }
                else { int x = int(i) - cd->N1 - cd->N2; code_b0[i] = cd->e_w3; code_b1[i] = uint8_t((x >> 8) & 255); code_len[i] = 3; }
                const auto& s = (*d)[i]; DictMeta m;
                if (!s.empty() && s[0]=='<') { m.kind=1; m.tag_h=h32(std::hash<std::string>{}(s)); }
                else if (!s.empty() && s[0]=='&') { m.kind=2; m.tag_h=h32(std::hash<std::string>{}(s)); }
                else if (!s.empty() && wrt::is_al(uint8_t(s[0]))) {
                    m.kind=0; size_t L=s.size(); m.len_bkt=uint8_t(L<=2?0:(L<=4?1:(L<=6?2:(L<=9?3:4))));
                    if(L>=2) m.suf3=uint32_t((uint8_t(s[L-2])<<8)|uint8_t(s[L-1]));
                    if(L>=3) m.suf3|=uint32_t(uint8_t(s[L-3])<<16);
                    if(L>=2) m.pref2=uint32_t((uint8_t(s[0])<<8)|uint8_t(s[1]));
                } else m.kind=3;
                dm[i] = m;
            }
        }
        int sh = (slen > 15000000) ? 1 : ((slen > 1000000) ? 0 : -4);
        int sh_hot = (slen > 15000000) ? 2 : ((slen > 2000000) ? 1 : ((slen > 1000000) ? 0 : -4));
        auto sz = [&](int base) { return size_t(1) << std::max(10, base + sh); };
        auto szh = [&](int base) { return size_t(1) << std::max(10, base + sh_hot); };
        cms[0].init(sz(18)); cms[1].init(sz(20)); cms[2].init(szh(20)); cms[3].init(szh(20));
        cms[4].init(szh(20)); cms[5].init(szh(20)); cms[6].init(sz(20));
        cms[7].init(sz(19)); cms[8].init(sz(19));
        cms[9].init(szh(20)); cms[10].init(szh(20)); cms[11].init(sz(20));
        cms[12].init(sz(19)); cms[13].init(sz(20)); cms[14].init(sz(20)); cms[15].init(sz(20));
        cms[16].init(1<<12); cms[17].init(1<<14); cms[18].init(1<<14);

        t_o0.init(1<<8, 1024); t_o1.init(1<<17, 512);
        imap2.init(sz(18));
        mm.init(history.data(), slen);
        size_t ppm_e = (slen > 15000000) ? (1u<<26) : ((slen > 1000000) ? (1u<<24) : (1u<<19));
        uint32_t ppm_n = (slen > 15000000) ? 46000000u : ((slen > 1000000) ? 12000000u : 250000u);
        ppm.init(14, ppm_e, ppm_n, use_wrt ? cd->role_of : zero_role);
        if (use_wrt) tlm.init(cd, &code_b0, &code_b1, &code_len, dict->size(), slen);

        rp_f.init(M, 64, 1024, 12.0, 16384);
        rp_c.init(M, 16, 512, 12.0, 16384);

        int hsz = (slen > 15000000) ? (1<<20) : ((slen > 1000000) ? (1<<19) : (1<<15));
        sse_rp.init(128, 512, 4);
        sse_o1.init((slen > 1000000) ? (1<<17) : (1<<14), 256, 8);
        sse_b12.init(hsz, 256, 10);
        sse_b123.init(hsz, 256, 14);
        sse_tok.init(hsz, 256, 10);
        cop1.init(32, 512, 5); cop2.init(32, 512, 5); cop3.init(32, 512, 5);
        cop4.init(32, 512, 5); cop5.init(32, 512, 5);
        sse_fin.init(256, 1024, 6);
        sse_fin2.init(512, 1024, 6);
        for(int b=0;b<32;++b) for(int k=0;k<NF;++k) fs_w[b][k] = 1.0/NF;
    }

    inline int bcls(uint8_t b) const {
        if (use_wrt) { int r=cd->role_of[b]; if(r==2)return 0; if(r==1)return 1; if(r>=3)return 2; }
        if(b>='0'&&b<='9')return 3; if(b==' '||b=='\n')return 4;
        if(b=='['||b==']'||b=='{'||b=='}'||b=='|'||b=='=')return 5;
        if(b=='.'||b==','||b==':'||b==';'||b=='\''||b=='"')return 6; return 7;
    }

    void begin_byte(int32_t pos) {
        mm.on_byte(pos); ppm.prepare_byte();
        is_lead = (tstate==0 || tstate==5); after_esc = (tstate==5);
        if (use_wrt) {
            if(is_lead) tlm.prepare_lead(hist[0], hist[1], after_esc);
            else if(tstate==1) tlm.prepare_lo(hist[0]);
            else tlm.has_mkn = tlm.has_cac = tlm.has_tm = false;
        }
        uint64_t b1=hist[0],b2=hist[1],b3=hist[2],b4=hist[3];
        uint64_t k8=0; for(int k=0;k<8;++k) k8=(k8<<8)|hist[k];
        uint64_t k14=0; for(int k=8;k<14;++k) k14=(k14<<8)|hist[k];
        uint32_t col_b=col==0?0:(col<8?1:(col<32?2:(col<80?3:4))), sp_b=sent_pos<4?0:(sent_pos<16?1:(sent_pos<48?2:3));
        hs[0] = h64(b1|(b2<<8)|(uint64_t(tstate)<<20));
        hs[1] = h64(b1|(b2<<8)|(b3<<16)|(uint64_t(tstate)<<28));
        hs[2] = h64(b1|(b2<<8)|(b3<<16)|(b4<<24));
        hs[3] = h64(k8>>24); hs[4] = h64(k8>>16); hs[5] = h64(k8); hs[6] = h64(k8^h64(k14>>16));
        hs[7] = h64(b1|(b3<<8)|(uint64_t(tstate)<<20));
        hs[8] = h64((b2<<8)|(b4<<16)|(b1>>4)|(uint64_t(tstate)<<20));
        hs[9] = h64(tok_p1^h64(tok_cur)^(uint64_t(tstate)<<56));
        hs[10]= h64(tok_p2^h64(tok_p1)^h64(tok_cur+0x12345));
        hs[11]= h64(tok_p3^(tok_p1*0x517cc1b727220a95ULL)^h64(tok_cur+0x77777));
        hs[12]= h64(uint64_t(imap2.get(uint32_t(h64(b1|(b2<<8)))))^(b1<<32)^(uint64_t(tstate)<<48));
        hs[13]= use_wrt ? h64((uint64_t(prev_suf3)<<24)|(uint64_t(prev_len)<<12)|(uint64_t(prev_case)<<8)|uint64_t(tstate)|(b1<<48)|(uint64_t(prev_pref2)<<32))
                        : h64(b1|(b2<<8)|(b3<<16)|(uint64_t(col_b)<<24));
        hs[14]= use_wrt ? h64((uint64_t(cur_xml_tag)<<20)^(uint64_t(in_brk)<<12)^(uint64_t(in_brc)<<14)^(uint64_t(in_par)<<16)^(uint64_t(col_b)<<8)^(uint64_t(sp_b)<<5)^b1^(tok_p1<<32))
                        : h64(tok_p1^(b1<<24)|(b2<<32));
        hs[15]= h64(wonly_p2^(wonly_p1*0x9e3779b97f4a7c15ULL)^h64(tok_cur+0x33333)^(uint64_t(tstate)<<56));
        hs[16]= h64(b1|(uint64_t(tstate)<<12)|0x1111);
        hs[17]= h64(b2|(uint64_t(tstate)<<12)|0x2222);
        hs[18]= h64(b3|(uint64_t(tstate)<<12)|0x3333);
        for(int k=0;k<NCM;++k) cms[k].prefetch(hs[k]);
        for(int k=0;k<NCM;++k) cms[k].set_ctx(hs[k]);
        role4 = (tstate==1?1:(tstate==3||tstate==4?2:(tstate==5?3:0)));
        p1_cls = bcls(uint8_t(b1)); h_o1 = uint32_t((b1 << 9) | ((role4 & 1) << 8));
    }

    inline int predict_bit(int bp, int c0) {
        // Prefetch wide HashSSE entries right before computing Ridge + ContextMap!
        uint32_t h_so1 = h32((uint64_t(hist[0])<<10)|(uint64_t(c0)<<2)|uint64_t(role4));
        uint32_t h_b12 = h32((uint64_t(hist[0])<<16)|(uint64_t(hist[1])<<8)|uint64_t(c0)^(uint64_t(role4)<<26));
        uint32_t h_b123= h32((uint64_t(hist[0])<<16)|(uint64_t(hist[1])<<8)|uint64_t(c0)^(uint64_t(hist[2])<<24));
        uint32_t h_tok = h32(tok_p1^(uint64_t(c0)<<24)^(uint64_t(tstate)<<36)^h64(tok_cur+99));
        sse_o1.prefetch(h_so1); sse_b12.prefetch(h_b12); sse_b123.prefetch(h_b123); sse_tok.prefetch(h_tok);

        int ps[NCM], pr[NCM]; for(int k=0;k<NCM;++k) cms[k].predict(bp,c0,ps[k],pr[k]);
        int p_o0=t_o0.p(uint32_t(c0)), p_o1=t_o1.p(h_o1|uint32_t(c0));
        int p_m1=2048, p_m2=2048, lbkt=0; mm.predict(bp,c0,p_m1,p_m2,lbkt);
        int p_ppm=ppm.pred(bp,c0);
        int p_tm=use_wrt?tlm.pred_mkn(bp,c0):2048;
        int p_tc=use_wrt?tlm.pred_cac(bp,c0):2048;
        int p_tt=use_wrt?tlm.pred_tm(bp,c0):2048;

        int p12[M-1]={p_o0,p_o1,ps[0],ps[1],ps[2],ps[3],ps[4],ps[5],ps[6],ps[7],ps[8],ps[9],ps[10],ps[11],ps[12],ps[13],ps[14],ps[15],ps[16],ps[17],ps[18],
                      pr[1],pr[2],pr[3],pr[9],pr[10],pr[13],
                      p_m1,p_m2, p_ppm, p_tm,p_tc,p_tt};
        for(int m=0;m<M-1;++m) cur_xp[m]=(std::clamp(p12[m],1,4095)/4096.0f)-0.5f;
        cur_xp[M-1]=1.0f;

        cur_bf=(bp<<3)|((lbkt>0?1:0)<<2)|role4; cur_bc=(bp<<1)|(lbkt>0?1:0); cur_b32=(bp<<2)|((lbkt>0?1:0)<<1)|(role4==1?1:0);
        float pf_f=rp_f.mix(cur_bf,cur_xp), pf_c=rp_c.mix(cur_bc,cur_xp);
        float al=float(rp_f.cnt[cur_bf]+1)/float(rp_f.cnt[cur_bf]+1500);
        int p_rp=std::clamp(int((al*pf_f+(1-al)*pf_c+0.5f)*4096.0f+0.5f),1,4095);

        int sctx=(bp<<4)|((lbkt>0?1:0)<<3)|role4|((p1_cls&1)<<2);
        int p_srp=sse_rp.map(sctx,p_rp), p_rpb=(p_rp+p_srp)>>1;
        int p_c1=cop1.map(cur_b32, p_rp, p_ppm);
        int p_c2=cop2.map(cur_b32, p_c1, (p_tm*2+p_tc+p_tt)>>2);
        int p_so1_r=sse_o1.map(h_so1, p_c1);
        int p_so1=(p_so1_r*3 + p_c1)>>2;
        int p_sb12_r=sse_b12.map(h_b12, p_so1);
        int p_sb12=(p_sb12_r + p_so1)>>1;
        int p_sb123_r=sse_b123.map(h_b123, p_sb12);
        int p_sb123=(p_sb123_r + p_sb12*2)/3;
        int p_stok_r=sse_tok.map(h_tok, p_c2);
        int p_stok=(p_stok_r*3 + p_c2)>>2;
        int p_c3=cop3.map(cur_b32, p_c1, p_sb12);
        int p_c4=cop4.map(cur_b32, p_c3, p_m1);
        int p_c5=cop5.map(cur_b32, p_c3, p_stok);

        cur_ep[0]=p_rpb/4096.0; cur_ep[1]=p_so1/4096.0; cur_ep[2]=p_sb12/4096.0; cur_ep[3]=p_sb123/4096.0;
        cur_ep[4]=p_stok/4096.0; cur_ep[5]=p_c1/4096.0; cur_ep[6]=p_c3/4096.0; cur_ep[7]=p_c4/4096.0; cur_ep[8]=p_c5/4096.0;
        double pfd=0; for(int k=0;k<NF;++k) pfd+=fs_w[cur_b32][k]*cur_ep[k];
        int p_fs=std::clamp(int(pfd*4096+0.5),1,4095);
        int p_sf1=sse_fin.map((bp<<5)|(std::min(lbkt,3)<<3)|p1_cls, p_fs);
        int p_sf2=sse_fin2.map((bp<<6)|(std::min(lbkt,3)<<4)|(role4<<2)|(p1_cls&3), p_fs);
        return std::clamp((p_sf1 + p_sf2)>>1, 1, 4095);
    }

    inline void update_bit(int i, int bp, int c0, int bit) {
        double z=1e-12; for(int k=0;k<NF;++k){fs_w[cur_b32][k]*=std::max(bit?cur_ep[k]:1-cur_ep[k],1e-4);z+=fs_w[cur_b32][k];}
        for(int k=0;k<NF;++k) fs_w[cur_b32][k]=0.996*(fs_w[cur_b32][k]/z)+0.004/NF;
        bool du=((bp&1)==(i&1)); rp_f.upd(cur_bf,cur_xp,bit,du); rp_c.upd(cur_bc,cur_xp,bit,du);
        sse_rp.u(bit); sse_o1.u(bit); sse_b12.u(bit); sse_b123.u(bit); sse_tok.u(bit);
        cop1.u(bit); cop2.u(bit); cop3.u(bit); cop4.u(bit); cop5.u(bit); sse_fin.u(bit); sse_fin2.u(bit);
        t_o0.u(uint32_t(c0),bit); t_o1.u(h_o1|uint32_t(c0),bit);
        for(int k=0;k<NCM;++k) cms[k].upd_bit(bit);
        // Prefetch next subtree buckets at bp==5 (for bp==4) and bp==2 (for bp==1)!
        if (bp == 5 || bp == 2) {
            int nc0 = (c0 << 1) | bit;
            for (int k = 0; k < NCM; ++k) cms[k].prefetch_sub(bp - 1, nc0);
        }
        mm.upd(bit);
    }

    inline void finish_byte(int32_t pos, uint8_t sym) {
        history[pos] = sym;
        for(int k=0;k<NCM;++k) cms[k].upd_byte(sym);
        ppm.update_byte(sym);
        imap2.push(uint32_t(h64(uint64_t(hist[0])|(uint64_t(hist[1])<<8))), sym);
        if (use_wrt) {
            if(is_lead){ int r=cd->role_of[sym]; tlm.observe_lead(hist[0], sym, r==1||r==2||r==5, after_esc); }
            auto ftok=[&](int id){
                tok_p3=tok_p2;tok_p2=tok_p1;tok_p1=uint64_t(id)|0x100000ULL;bool is_w=false;
                if(id>=0&&size_t(id)<dict->size()){
                    const auto& d=dm[id]; is_w=(d.kind==0);
                    if(d.kind==0){wonly_p2=wonly_p1;wonly_p1=uint64_t(id)|0x100000ULL;prev_suf3=d.suf3;prev_pref2=d.pref2;prev_len=d.len_bkt;prev_case=pcase;}
                    else if(d.kind==1){const auto& s=(*dict)[id];if(s.size()>=2&&s[1]!='/')cur_xml_tag=d.tag_h;else if(s.size()>=2&&s[1]=='/')cur_xml_tag=0;}
                    if(id+1<65535) tlm.observe_tok(uint16_t(id+1),hist[0],after_esc,is_w);
                }
                tok_cur=0;pcase=0;tstate=0;
            };
            if(tstate==1) ftok(cd->N1+(cd->p2_idx[hist[0]]<<8)+int(sym));
            else if(tstate==2){tok_cur=tok_cur*131+sym+1;tstate=0;}
            else if(tstate==3) tstate=4;
            else if(tstate==4) ftok(cd->N1+cd->N2+(int(hist[0])<<8)+int(sym));
            else{
                int r=cd->role_of[sym];
                if(r==2){tstate=1;tok_cur=sym;}
                else if(r==1) ftok(cd->id_of_1b[sym]);
                else if(r==3) tstate=2;
                else if(r==5) tstate=3;
                else if(r==4){if(sym==cd->e_cap||sym==cd->e_nc)pcase=1;else if(sym==cd->e_all||sym==cd->e_na)pcase=2;tstate=5;}
                else{tstate=0;
                    if(sym=='[')in_brk=std::min(in_brk+1,3);else if(sym==']')in_brk=std::max(in_brk-1,0);
                    else if(sym=='{')in_brc=std::min(in_brc+1,3);else if(sym=='}')in_brc=std::max(in_brc-1,0);
                    else if(sym=='(')in_par=std::min(in_par+1,3);else if(sym==')')in_par=std::max(in_par-1,0);
                    if(sym=='\n'){col=0;sent_pos=0;}else{col++;sent_pos++;}if(sym=='.')sent_pos=0;
                    if(wrt::is_al(sym))tok_cur=tok_cur*131+sym+1;
                    else if(tok_cur){tok_p3=tok_p2;tok_p2=tok_p1;tok_p1=h64(tok_cur)|0x800000ULL;tok_cur=0;}else if(sym!=' '){tok_p3=tok_p2;tok_p2=tok_p1;tok_p1=sym;}
                }
            }
        } else {
            col=(sym=='\n')?0:(col+1);
            if(wrt::is_al(sym)) tok_cur=tok_cur*131+sym+1;
            else if(tok_cur){tok_p3=tok_p2;tok_p2=tok_p1;tok_p1=tok_cur;tok_cur=0;}
        }
        for(int k=15;k>0;--k) hist[k]=hist[k-1]; hist[0]=sym;
    }

    void encode_buf(BinRangeEnc& rc, const uint8_t* data, size_t n) {
        for (size_t i=0; i<n; ++i) {
            begin_byte(int32_t(i)); uint8_t sym=data[i]; int c0=1;
            for (int bp=7; bp>=0; --bp) { int bit=(sym>>bp)&1; rc.encode(bit, predict_bit(bp,c0)); update_bit(int(i),bp,c0,bit); c0=(c0<<1)|bit; }
            finish_byte(int32_t(i), sym);
        }
    }
    void decode_buf(BinRangeDec& rd, uint8_t* out, size_t n) {
        for (size_t i=0; i<n; ++i) {
            begin_byte(int32_t(i)); int c0=1;
            for (int bp=7; bp>=0; --bp) { int bit=rd.decode(predict_bit(bp,c0)); update_bit(int(i),bp,c0,bit); c0=(c0<<1)|bit; }
            uint8_t sym=uint8_t(c0&0xFF); out[i]=sym; finish_byte(int32_t(i), sym);
        }
    }
};

static void write_u32(FILE* f, uint32_t x) { for(int i=0;i<4;++i) fputc(int((x>>(8*i))&0xFF), f); }
static void write_u64(FILE* f, uint64_t x) { for(int i=0;i<8;++i) fputc(int((x>>(8*i))&0xFF), f); }
static uint32_t read_u32(FILE* f) { uint32_t x=0; for(int i=0;i<4;++i){int c=fgetc(f); if(c<0)c=0; x|=uint32_t(uint8_t(c))<<(8*i);} return x; }
static uint64_t read_u64(FILE* f) { uint64_t x=0; for(int i=0;i<8;++i){int c=fgetc(f); if(c<0)c=0; x|=uint64_t(uint8_t(c))<<(8*i);} return x; }

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "Usage: %s [e|d] input output\n", argv[0]); return 1; }
    init_tables(); g_st.init();
    bool enc_mode = (argv[1][0] == 'e');
    FILE* fin = fopen(argv[2], "rb"); if (!fin) { perror("fopen in"); return 1; }
    FILE* fout = fopen(argv[3], "wb"); if (!fout) { perror("fopen out"); return 1; }

    if (enc_mode) {
        fseek(fin, 0, SEEK_END); size_t n = size_t(ftell(fin)); fseek(fin, 0, SEEK_SET);
        std::vector<uint8_t> data(n);
        if (n > 0 && fread(data.data(), 1, n, fin) != n) { fprintf(stderr, "read err\n"); return 1; }
        fwrite("WCM5", 1, 4, fout);
        write_u64(fout, uint64_t(n));
        if (n < 4096) {
            fputc(0, fout); if (n > 0) fwrite(data.data(), 1, n, fout);
            fclose(fin); fclose(fout); return 0;
        }
        auto we = wrt::encode(data.data(), n, 12, 80, 65000);
        if (we.stream.size() + we.dict_packed.size() < (n * 9) / 10) {
            fputc(1, fout);
            fputc(uint8_t(we.codec.ctrl_slots.size()), fout);
            if (!we.codec.ctrl_slots.empty()) fwrite(we.codec.ctrl_slots.data(), 1, we.codec.ctrl_slots.size(), fout);
            fputc(uint8_t(we.codec.pref2), fout);
            write_u32(fout, we.n1); write_u32(fout, we.n2); write_u32(fout, we.n3);
            write_u32(fout, uint32_t(we.dict_packed.size()));
            write_u32(fout, uint32_t(we.stream.size()));
            BinRangeEnc rc(fout);
            if (!we.dict_packed.empty()) {
                ModelEngine* de = new ModelEngine(nullptr, nullptr, we.dict_packed.size(), false);
                de->encode_buf(rc, we.dict_packed.data(), we.dict_packed.size());
                delete de;
            }
            {
                ModelEngine* me = new ModelEngine(&we.codec, &we.dict, we.stream.size(), true);
                me->encode_buf(rc, we.stream.data(), we.stream.size());
                delete me;
            }
            rc.finish();
        } else {
            fputc(2, fout);
            BinRangeEnc rc(fout);
            ModelEngine* me = new ModelEngine(nullptr, nullptr, n, false);
            me->encode_buf(rc, data.data(), n);
            delete me;
            rc.finish();
        }
    } else {
        char magic[4] = {0};
        if (fread(magic, 1, 4, fin) != 4 || memcmp(magic, "WCM5", 4) != 0) { fprintf(stderr, "bad magic\n"); return 1; }
        size_t n = size_t(read_u64(fin));
        int mode = fgetc(fin);
        if (mode == 0) {
            std::vector<uint8_t> raw(n);
            if (n > 0 && fread(raw.data(), 1, n, fin) != n) { fprintf(stderr, "short raw\n"); return 1; }
            if (n > 0) fwrite(raw.data(), 1, n, fout);
        } else if (mode == 1) {
            int nc = fgetc(fin); if (nc < 0 || nc > 32) { fprintf(stderr, "bad ctrl\n"); return 1; }
            std::vector<uint8_t> ctrl(nc);
            if (nc > 0 && fread(ctrl.data(), 1, nc, fin) != size_t(nc)) { fprintf(stderr, "short ctrl\n"); return 1; }
            int pref2 = fgetc(fin);
            wrt::Codec cd; cd.init(ctrl, pref2);
            uint32_t n1 = read_u32(fin), n2 = read_u32(fin), n3 = read_u32(fin);
            uint32_t dlen = read_u32(fin), slen = read_u32(fin);
            BinRangeDec rd(fin);
            std::vector<uint8_t> dp(dlen);
            if (dlen > 0) {
                ModelEngine* de = new ModelEngine(nullptr, nullptr, dlen, false);
                de->decode_buf(rd, dp.data(), dlen);
                delete de;
            }
            std::vector<std::string> dict; dict.reserve(n1 + n2 + n3);
            size_t pos = 0;
            if (!wrt::unpack_dict_tier(dp.data(), pos, dlen, n1, dict) ||
                !wrt::unpack_dict_tier(dp.data(), pos, dlen, n2, dict) ||
                !wrt::unpack_dict_tier(dp.data(), pos, dlen, n3, dict)) {
                fprintf(stderr, "bad dict\n"); return 1;
            }
            std::vector<uint8_t> stream(slen);
            {
                ModelEngine* me = new ModelEngine(&cd, &dict, slen, true);
                me->decode_buf(rd, stream.data(), slen);
                delete me;
            }
            auto orig = wrt::decode(stream.data(), slen, dict, cd);
            if (orig.size() != n) { fprintf(stderr, "size mismatch %zu vs %zu\n", orig.size(), n); return 1; }
            if (n > 0) fwrite(orig.data(), 1, n, fout);
        } else if (mode == 2) {
            BinRangeDec rd(fin);
            std::vector<uint8_t> out(n);
            ModelEngine* me = new ModelEngine(nullptr, nullptr, n, false);
            me->decode_buf(rd, out.data(), n);
            delete me;
            if (n > 0) fwrite(out.data(), 1, n, fout);
        } else {
            fprintf(stderr, "bad mode\n"); return 1;
        }
    }
    fclose(fin); fclose(fout);
    return 0;
}
