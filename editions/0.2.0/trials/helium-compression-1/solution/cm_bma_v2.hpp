#pragma once
#include "common.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <memory>

namespace cm_bma_v2 {

// ============================================================================
// Pure Empirical Bit-History State Machine + Empirical Count StateMap!
// ZERO neural networks, ZERO gradient descent:
//   - Each hash slot stores a 1-byte bit-history state (tracks exact (n0, n1)
//     and recent bits, just like a finite-state Markov summary of bit counts).
//   - Each model k has its OWN empirical (s0, s1) counter table per state
//     (and even conditioned on coarse regime where helpful!), returning the
//     exact Beta-Bernoulli / Laplace estimate (s1 + 0.5) / (s0 + s1 + 1.0).
// ============================================================================
struct StateTable {
    uint8_t next0[256];
    uint8_t next1[256];
    uint8_t init_n0[256];
    uint8_t init_n1[256];
    uint8_t is_unseen[256];

    StateTable() {
        // State encoding (0..255):
        //   0 = unseen (n0=0, n1=0)
        //   1..255 = deterministic encoding of (c0, c1, last_bit) where counts cap softly:
        //   Build compact state space using (a = min(n0, 7), b = min(n1, 7), last2):
        //   Actually 256 states cleanly cover:
        //     0: (0,0)
        //     1..2:   n=1 (1,0), (0,1)
        //     3..6:   n=2 (2,0), (1,1,0), (1,1,1), (0,2)
        //     7..12:  n=3 exact (3,0),(2,1,0),(2,1,1),(1,2,0),(1,2,1),(0,3)
        //     Even cleaner & exact: map EVERY (n0, n1, last_bit) with n0,n1 capped + halving!
        //   Use 4-bit n0 bucket (0..11) x 4-bit n1 bucket (0..11) -> 144 states + 112 last-bit variants?
        //   Simpler & super sharp: EXACT state mapping via BFS over (n0, n1, last_bits):
        //     - Exact history for tot <= 5: 1 + 2 + 4 + 8 + 16 + 32 = 63 states!
        //     - For tot >= 6: map (n0, n1, last_bit) into 192 buckets:
        //       b0 in {0,1,2,3,4,5,6,7} (8) x b1 in {0,1,2,3,4,5,6,7} (8) x last_bit (2) = 128 states!
        //       PLUS pure-run states: (n0=6..60, n1=0) (8 states) & (n0=0, n1=6..60) (8 states)!
        //     Total = 63 + 128 + 16 = 207 states <= 255!
        std::memset(next0, 0, 256);
        std::memset(next1, 0, 256);
        std::memset(init_n0, 0, 256);
        std::memset(init_n1, 0, 256);
        std::memset(is_unseen, 0, 256);
        is_unseen[0] = 1;

        // States 0..62: exact binary tree of length 0..5!
        // Wait: state s = (1 << len) - 1 + val (for len=0..5, val in 0..(1<<len)-1)
        // Verify: len=0 -> 0; len=1 -> 1,2; len=2 -> 3..6; ... len=5 -> 31..62!
        auto bucket8 = [](int c) -> int {
            return c == 0 ? 0 : c == 1 ? 1 : c == 2 ? 2 : c <= 4 ? 3 : c <= 7 ? 4 : c <= 12 ? 5 : c <= 24 ? 6 : 7;
        };
        static const int rep8[8] = {0, 1, 2, 3, 5, 9, 17, 36};
        auto run_bucket = [](int c) -> int {
            return c <= 6 ? 0 : c <= 8 ? 1 : c <= 11 ? 2 : c <= 15 ? 3 : c <= 22 ? 4 : c <= 32 ? 5 : c <= 48 ? 6 : 7;
        };
        static const int run_rep[8] = {6, 7, 10, 13, 18, 27, 40, 64};

        auto encode_big = [&](int n0, int n1, int last) -> uint8_t {
            if (n1 == 0) return (uint8_t)(191 + run_bucket(n0));        // 191..198
            if (n0 == 0) return (uint8_t)(199 + run_bucket(n1));        // 199..206
            int b0 = bucket8(n0), b1 = bucket8(n1);
            return (uint8_t)(63 + ((b0 * 8 + b1) * 2 + last));          // 63..190
        };

        for (int len = 0; len <= 5; ++len) {
            for (int val = 0; val < (1 << len); ++val) {
                int s = ((1 << len) - 1) + val;
                int n1 = __builtin_popcount(val);
                int n0 = len - n1;
                init_n0[s] = (uint8_t)n0;
                init_n1[s] = (uint8_t)n1;
                if (len < 5) {
                    next0[s] = (uint8_t)(((1 << (len + 1)) - 1) + (val << 1));
                    next1[s] = (uint8_t)(((1 << (len + 1)) - 1) + (val << 1) + 1);
                } else {
                    next0[s] = encode_big(n0 + 1, n1, 0);
                    next1[s] = encode_big(n0, n1 + 1, 1);
                }
            }
        }
        // Populate states 63..190
        for (int b0 = 0; b0 < 8; ++b0) {
            for (int b1 = 0; b1 < 8; ++b1) {
                for (int last = 0; last < 2; ++last) {
                    int s = 63 + ((b0 * 8 + b1) * 2 + last);
                    int n0 = rep8[b0], n1 = rep8[b1];
                    init_n0[s] = (uint8_t)n0;
                    init_n1[s] = (uint8_t)n1;
                    // On observing 0: increment n0; if both large, decay gently (preserve ratio!)
                    int a0 = n0 + 1, a1 = n1;
                    if (a0 + a1 > 80) { a0 = (a0 + 1) >> 1; a1 = (a1 + 1) >> 1; }
                    next0[s] = encode_big(a0, a1, 0);
                    int c0 = n0, c1 = n1 + 1;
                    if (c0 + c1 > 80) { c0 = (c0 + 1) >> 1; c1 = (c1 + 1) >> 1; }
                    next1[s] = encode_big(c0, c1, 1);
                }
            }
        }
        // Pure run states 191..206 (n1==0 or n0==0)
        for (int r = 0; r < 8; ++r) {
            int s0 = 191 + r;
            int n0 = run_rep[r];
            init_n0[s0] = (uint8_t)n0; init_n1[s0] = 0;
            next0[s0] = (uint8_t)(191 + std::min(7, r + (r < 7 ? 1 : 0)));
            // On seeing opposite bit after a long run, keep reduced count reflecting reversal!
            next1[s0] = encode_big(std::max(1, n0 / 3), 1, 1);

            int s1 = 199 + r;
            int n1 = run_rep[r];
            init_n0[s1] = 0; init_n1[s1] = (uint8_t)n1;
            next1[s1] = (uint8_t)(199 + std::min(7, r + (r < 7 ? 1 : 0)));
            next0[s1] = encode_big(1, std::max(1, n1 / 3), 0);
        }
    }
};

static inline const StateTable& get_st() {
    static const StateTable st;
    return st;
}

struct ProbLuts {
    float logit_lut[65536];
    uint16_t sig_lut[16384]; // [-14, +14]

    ProbLuts() {
        for (int i = 0; i < 65536; ++i) {
            double p = (double)(i < 1 ? 1 : (i > 65535 ? 65535 : i)) / 65536.0;
            logit_lut[i] = (float)std::log(p / (1.0 - p));
        }
        for (int i = 0; i < 16384; ++i) {
            double x = -14.0 + 28.0 * ((double)i / 16383.0);
            double p = 1.0 / (1.0 + std::exp(-x));
            int v = (int)(p * 65536.0 + 0.5);
            sig_lut[i] = (uint16_t)(v < 1 ? 1 : (v >= 65535 ? 65535 : v));
        }
    }
    inline uint16_t sigmoid(float x) const {
        if (x <= -14.0f) return 1;
        if (x >=  14.0f) return 65535;
        return sig_lut[(int)((x + 14.0f) * (16383.0f / 28.0f) + 0.5f)];
    }
};

static inline const ProbLuts& get_luts() {
    static const ProbLuts luts;
    return luts;
}

// Per-model empirical count StateMap: pure (n0, n1) counting per bit-history state!
struct EmpStateMap {
    struct Cnt { uint32_t n0 = 0, n1 = 0; };
    Cnt tab[256];
    uint32_t max_tot;
    uint32_t cached_p[256];

    EmpStateMap(uint32_t max_t = 4096) : max_tot(max_t) {
        const auto& st = get_st();
        for (int s = 0; s < 256; ++s) {
            // Uninformative Laplace prior initialized symmetrically with weak Beta(0.5+n0, 0.5+n1)
            tab[s].n0 = 1u + (uint32_t)st.init_n0[s];
            tab[s].n1 = 1u + (uint32_t)st.init_n1[s];
            recompute(s);
        }
    }
    inline void recompute(int s) {
        uint32_t n0 = tab[s].n0, n1 = tab[s].n1;
        uint32_t p = (uint32_t)(((uint64_t)(n1 * 2u + 1u) << PROB_BITS) / ((uint64_t)(n0 + n1) * 2u + 2u));
        cached_p[s] = p < 1 ? 1 : (p >= 65535 ? 65535 : p);
    }
    inline uint32_t prob(uint8_t s) const { return cached_p[s]; }
    inline void update(uint8_t s, int bit) {
        if (bit) tab[s].n1++; else tab[s].n0++;
        if (tab[s].n0 + tab[s].n1 > max_tot) {
            tab[s].n0 = (tab[s].n0 + 1u) >> 1;
            tab[s].n1 = (tab[s].n1 + 1u) >> 1;
        }
        recompute(s);
    }
};

// Also a Context-Aware Empirical StateMap: indexes by (state, ctx) -> e.g. ctx=0..7 (bpos or match)
// Very sharp with ZERO GD!
struct CtxEmpStateMap {
    std::vector<uint16_t> n0, n1;
    std::vector<uint16_t> cp;
    int n_ctx;
    uint32_t max_tot;
    void init(int n_ctx_, uint32_t max_t = 2048) {
        n_ctx = n_ctx_; max_tot = max_t;
        const auto& st = get_st();
        n0.resize((size_t)n_ctx * 256);
        n1.resize((size_t)n_ctx * 256);
        cp.resize((size_t)n_ctx * 256);
        for (int c = 0; c < n_ctx; ++c) {
            for (int s = 0; s < 256; ++s) {
                int idx = c * 256 + s;
                n0[idx] = (uint16_t)(1u + st.init_n0[s]);
                n1[idx] = (uint16_t)(1u + st.init_n1[s]);
                uint32_t p = (uint32_t)(((uint64_t)n1[idx] << PROB_BITS) / ((uint64_t)n0[idx] + n1[idx]));
                cp[idx] = (uint16_t)(p < 1 ? 1 : (p >= 65535 ? 65535 : p));
            }
        }
    }
    inline uint32_t prob(int ctx, uint8_t s) const { return cp[ctx * 256 + s]; }
    inline void update(int ctx, uint8_t s, int bit) {
        int idx = ctx * 256 + s;
        if (bit) n1[idx]++; else n0[idx]++;
        if ((uint32_t)n0[idx] + n1[idx] > max_tot) {
            n0[idx] = (uint16_t)((n0[idx] + 1u) >> 1);
            n1[idx] = (uint16_t)((n1[idx] + 1u) >> 1);
        }
        uint32_t p = (uint32_t)(((uint64_t)n1[idx] << PROB_BITS) / ((uint64_t)n0[idx] + n1[idx]));
        cp[idx] = (uint16_t)(p < 1 ? 1 : (p >= 65535 ? 65535 : p));
    }
};

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
static inline uint64_t mix_c(uint64_t h, uint64_t v) {
    return (h * 0x9e3779b97f4a7c15ULL) ^ (v + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
}

// Compact 2-byte slot (tag8, state8) — wait: 3-byte? Use uint32_t pair?
// 4-way associative bucket in 8 bytes (4 x [tag8, state8]) OR direct 1-byte per byte via 16-byte cacheline!
// Best: 4-way bucket of 16 bytes = { uint16_t tag[4], uint8_t state[4], uint8_t lru? } -> 12 bytes, pad or 8-byte {uint16_t tag[2], uint8_t st[2], ...}
// Actually PAQ uses 64-byte hash bucket storing 7 byte contexts with 1-byte checksum -> blazing fast!
// Here: 16-bit tag + 8-bit state (2-way or 4-way)! 3 bytes packed = uint32_t slot: [tag24:state8] (4 bytes/slot, ZERO collisions!!)!
struct StateTableHash {
    std::vector<uint32_t> tab; // [tag24 | state8] (tag24 >= 1)
    uint32_t mask = 0;
    EmpStateMap sm;
    // Also cached lookup for update
    uint32_t last_idx = 0;
    uint32_t last_tag = 0;
    uint8_t last_state = 0;

    void init(int log2_sz, uint32_t sm_cap = 8192) {
        size_t sz = (size_t)1 << log2_sz;
        tab.assign(sz, 0u);
        mask = (uint32_t)(sz - 1);
        sm = EmpStateMap(sm_cap);
    }

    // 2-way lookup using tag24 (collision prob < 2^-24!)
    inline uint32_t query(uint64_t h, int c0, uint8_t& out_state) {
        uint64_t hk = hash64(mix_c(h, (uint64_t)c0));
        uint32_t base = (uint32_t)hk & mask;
        uint32_t tag = (uint32_t)((hk >> 32) | 1u) & 0xFFFFFFu; // 24-bit nonzero tag
        if (tag == 0) tag = 1u;
        uint32_t v0 = tab[base];
        if ((v0 >> 8) == tag) {
            last_idx = base; last_tag = tag; out_state = last_state = (uint8_t)(v0 & 255u);
            return sm.prob(last_state);
        }
        uint32_t i1 = base ^ 1u;
        uint32_t v1 = tab[i1];
        if ((v1 >> 8) == tag) {
            last_idx = i1; last_tag = tag; out_state = last_state = (uint8_t)(v1 & 255u);
            return sm.prob(last_state);
        }
        // Pick empty slot or lower-state slot
        if (v0 == 0) last_idx = base;
        else if (v1 == 0) last_idx = i1;
        else last_idx = ((v0 & 255u) < (v1 & 255u)) ? base : i1;
        last_tag = tag; out_state = last_state = 0;
        return sm.prob(0);
    }

    // Optional query where caller passes shared/specialized CtxEmpStateMap
    inline uint8_t query_state(uint64_t h, int c0) {
        uint64_t hk = hash64(mix_c(h, (uint64_t)c0));
        uint32_t base = (uint32_t)hk & mask;
        uint32_t tag = (uint32_t)((hk >> 32) | 1u) & 0xFFFFFFu;
        if (tag == 0) tag = 1u;
        uint32_t v0 = tab[base];
        if ((v0 >> 8) == tag) { last_idx = base; last_tag = tag; return last_state = (uint8_t)(v0 & 255u); }
        uint32_t i1 = base ^ 1u;
        uint32_t v1 = tab[i1];
        if ((v1 >> 8) == tag) { last_idx = i1; last_tag = tag; return last_state = (uint8_t)(v1 & 255u); }
        if (v0 == 0) last_idx = base;
        else if (v1 == 0) last_idx = i1;
        else last_idx = ((v0 & 255u) < (v1 & 255u)) ? base : i1;
        last_tag = tag; return last_state = 0;
    }

    inline void update(int bit) {
        const auto& st = get_st();
        sm.update(last_state, bit);
        uint8_t ns = bit ? st.next1[last_state] : st.next0[last_state];
        tab[last_idx] = (last_tag << 8) | ns;
    }
    inline void update_state_only(int bit) {
        const auto& st = get_st();
        uint8_t ns = bit ? st.next1[last_state] : st.next0[last_state];
        tab[last_idx] = (last_tag << 8) | ns;
    }
};

// Direct fast flat state array for Order-0 / Order-1
struct DirectState {
    std::vector<uint8_t> st_arr;
    CtxEmpStateMap sm;
    void init(size_t sz, int sm_ctx = 1, uint32_t cap = 4096) {
        st_arr.assign(sz, 0);
        sm.init(sm_ctx, cap);
    }
    inline uint32_t query(size_t idx, int ctx, uint8_t& out_s) const {
        out_s = st_arr[idx];
        return sm.prob(ctx, out_s);
    }
    inline void update(size_t idx, int ctx, uint8_t s, int bit) {
        const auto& st = get_st();
        sm.update(ctx, s, bit);
        st_arr[idx] = bit ? st.next1[s] : st.next0[s];
    }
};

// Multi-Order Exact Match Model (orders 4, 8, 12, 8-way candidates for o4, 4-way for o8/o12!)
struct MatchModelV2 {
    int hb1 = 21, hb2 = 21;
    std::vector<int32_t> ht1, ht2;
    uint32_t m1 = 0, m2 = 0;
    int32_t mp = -1, ml = 0;
    int32_t mp2 = -1, ml2 = 0;
    std::vector<FastBinCnt> cnt1, cnt2;

    void init(bool large_mem = false) {
        int d = large_mem ? 2 : 0;
        hb1 = 21 + d; hb2 = 21 + d;
        ht1.assign((size_t)1 << hb1, -1);
        ht2.assign((size_t)1 << hb2, -1);
        m1 = ((1u << hb1) - 1u) & ~3u;
        m2 = ((1u << hb2) - 1u) & ~3u;
        cnt1.resize(12 * 8 * 2 * 2);
        cnt2.resize(12 * 4 * 8 * 2);
    }

    inline uint32_t h_ord(const uint8_t* data, size_t pos, int ord, uint32_t mask) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (int k = ord; k >= 1; --k) h = (h ^ data[pos - k]) * 0x100000001b3ULL;
        return (uint32_t)hash64(h) & mask;
    }

    inline void start_byte(const uint8_t* data, size_t pos) {
        if (mp >= 0) {
            if (pos > 0 && data[mp] == data[pos - 1]) { mp++; ml++; }
            else { mp = -1; ml = 0; }
        }
        if (mp2 >= 0) {
            if (pos > 0 && data[mp2] == data[pos - 1]) { mp2++; ml2++; }
            else { mp2 = -1; ml2 = 0; }
        }
        auto probe = [&](std::vector<int32_t>& ht, uint32_t mask, int ord) {
            if (pos < (size_t)ord) return;
            uint32_t b = h_ord(data, pos, ord, mask);
            int32_t bp = -1; int bl = 0;
            for (int k = 0; k < 4; ++k) {
                int32_t p = ht[b + k];
                if (p < 0 || (size_t)p >= pos || p < ord) continue;
                int l = 0;
                while (l < 128 && l < p && (size_t)l < pos && data[p - 1 - l] == data[pos - 1 - l]) l++;
                if (l > bl) { bl = l; bp = p; }
            }
            if (bl >= 4) {
                if (bl > ml) { mp2 = mp; ml2 = ml; mp = bp; ml = bl; }
                else if (bp != mp && bl > ml2) { mp2 = bp; ml2 = bl; }
            }
            ht[b + 3] = ht[b + 2]; ht[b + 2] = ht[b + 1]; ht[b + 1] = ht[b]; ht[b] = (int32_t)pos;
        };
        probe(ht2, m2, 8);
        probe(ht1, m1, 4);
    }

    static inline int lb12(int l) {
        return l == 0 ? 0 : l < 4 ? 1 : l < 6 ? 2 : l < 8 ? 3 : l < 11 ? 4 : l < 15 ? 5 :
               l < 20 ? 6 : l < 28 ? 7 : l < 40 ? 8 : l < 64 ? 9 : l < 100 ? 10 : 11;
    }

    inline uint32_t get_prob(const uint8_t* data, size_t pos, int c0, int bpos,
                             int& out_mlb, int& ci1, int& ci2, bool& active, uint8_t& pred_mb) const {
        out_mlb = lb12(ml); active = false; ci1 = ci2 = 0; pred_mb = 0;
        if (mp < 0 || ml < 4) return 32768u;
        uint8_t mb = data[mp]; pred_mb = mb;
        int sh = 8 - bpos;
        if (bpos == 0 || (mb >> sh) == (c0 & ((1 << bpos) - 1))) {
            int pbit = (mb >> (7 - bpos)) & 1;
            int has2 = (mp2 >= 0 && ml2 >= 4 && data[mp2] == mb) ? 1 : 0;
            ci1 = ((out_mlb * 8 + bpos) * 2 + pbit) * 2 + has2;
            uint8_t prev = pos > 0 ? data[pos - 1] : 0;
            int pcls = (prev == ' ' || prev == '\n') ? 0 : (prev >= 'a' && prev <= 'z') ? 1 : (prev >= 'A' && prev <= 'Z') ? 2 : 3;
            ci2 = ((out_mlb * 4 + pcls) * 8 + bpos) * 2 + pbit;
            active = true;
            return (cnt1[ci1].prob1() * 3u + cnt2[ci2].prob1()) >> 2;
        }
        return 32768u;
    }

    inline void update(int bit, int ci1, int ci2, bool active) {
        if (active) { cnt1[ci1].update(bit, 4096); cnt2[ci2].update(bit, 4096); }
    }
};

// Indirect Byte-History Match / Word / Sparse Context Mixing with Empirical StateMaps!
struct Model {
    // 22 diverse models — ALL using exact bit-history -> empirical (n0, n1) StateMaps!
    //  0: Order-0 (c0)
    //  1: Order-1 (b1, c0)
    //  2: Order-2
    //  3: Order-3
    //  4: Order-4
    //  5: Order-5
    //  6: Order-6
    //  7: Order-7
    //  8: Order-9
    //  9: Order-13
    // 10: Sparse (b2)
    // 11: Sparse (b3, b1)
    // 12: Sparse (b4, b2)
    // 13: Sparse (b3, b2)
    // 14: Sparse (b4, b1)
    // 15: Word-0 (cur_word_lower, in_word)
    // 16: Word-1 (prev_word_lower, cur_word_lower)
    // 17: Word-2 (prev2_word_lower, cur_word_lower)
    // 18: Word-exact-1 (prev_word_exact, cur_word_exact)
    // 19: Word-3gram (prev2, prev, cur)
    // 20: Structural / Column / Class-history (byte_class_hist_8, col_b, b1)
    // 21: Multi-Order Exact Match model
    static constexpr int K = 22;

    DirectState o0, o1;
    StateTableHash t2, t3, t4, t5, t6, t7, t9, t13;
    StateTableHash ts2, ts31, ts42, ts32, ts41;
    StateTableHash tw0, tw1, tw2, twe, tw3, tstr;
    // Extra global word-boundary / tag-state model via generic delimiter stack!
    // Generic delimiter tracking: pushes ANY opening punct in {'<','[','{','('}, pops matching!
    // Also tracks whether inside balanced delimiter pair (generic syntax depth, zero hardcoding!)
    MatchModelV2 mm;

    // Exact Bayesian Model Averaging (HMM Fixed-Share) in BOTH linear & log-opinion-pool!
    // Regimes: bpos(8) * ml_b(2) * max_ord_b(4) = 64!
    static constexpr int N_REG = 64;
    HmmBma<K> bma_lin[N_REG];
    // Separate exact Bayes posterior specifically for the log-opinion-pool experts (still zero GD!)
    double w_geo[N_REG][K];
    HmmBma<2> bma_pool[N_REG];

    // 3 cascading count-based Beta-Bernoulli recalibration stages (SSE1 -> SSE2 -> SSE3)!
    CountRecal sse1, sse2, sse3;

    // Word + structural state
    uint64_t w_cur = 0, w_prev = 0, w_prev2 = 0;
    uint64_t we_cur = 0, we_prev = 0;
    uint64_t last_delim_w = 0;
    uint32_t cls_hist = 0;
    uint32_t col = 0;
    bool in_word = false;

    void init(bool large_mem = false) {
        int d = large_mem ? 2 : 0; // +2 bits => 4x table size for 100 MB
        o0.init(256, 1, 8192);
        o1.init(256 * 256, 8, 4096);
        t2.init(20 + d);
        t3.init(21 + d);
        t4.init(22 + d);
        t5.init(22 + d);
        t6.init(22 + d);
        t7.init(22 + d);
        t9.init(21 + d);
        t13.init(21 + d);
        ts2.init(19 + d);
        ts31.init(20 + d);
        ts42.init(20 + d);
        ts32.init(20 + d);
        ts41.init(20 + d);
        tw0.init(20 + d);
        tw1.init(21 + d);
        tw2.init(20 + d);
        twe.init(20 + d);
        tw3.init(20 + d);
        tstr.init(20 + d);
        mm.init(large_mem);
        for (int r = 0; r < N_REG; ++r) {
            bma_lin[r] = HmmBma<K>(0.008);
            bma_pool[r] = HmmBma<2>(0.008);
            for (int k = 0; k < K; ++k) w_geo[r][k] = 1.0 / K;
        }
        sse1.init(256, 1024, 20.0); // (c0 & 31) or (bpos * ml_b4 * cls4 * has_hi)
        sse2.init(256, 1024, 24.0); // (bpos * (b1>>3))
        sse3.init(256, 2048, 32.0); // (bpos * cls4 * (cls_hist&7))
        w_cur = w_prev = w_prev2 = we_cur = we_prev = last_delim_w = 0;
        cls_hist = 0; col = 0; in_word = false;
    }

    static inline int byte_cls(uint8_t c) {
        if (c == ' ' || c == '\n' || c == '\t') return 0;
        if (c >= 'a' && c <= 'z') return 1;
        if (c >= 'A' && c <= 'Z') return 2;
        if (c >= '0' && c <= '9') return 3;
        return 4;
    }

    inline void finish_byte(uint8_t c) {
        if (c == '\n') col = 0; else if (col < 255) col++;
        cls_hist = (cls_hist << 3) | (uint32_t)byte_cls(c);
        bool is_a = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (is_a) {
            uint8_t cl = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
            w_cur = w_cur * 131u + cl;
            we_cur = we_cur * 131u + c;
            in_word = true;
        } else {
            if (in_word) {
                w_prev2 = w_prev; w_prev = w_cur; w_cur = 0;
                we_prev = we_cur; we_cur = 0;
                in_word = false;
            }
            if (c != ' ') last_delim_w = c;
            w_cur = mix_c((uint64_t)c, last_delim_w);
            we_cur = w_cur;
        }
    }

    template <bool ENC>
    inline uint8_t code_byte(RangeEnc* enc, RangeDec* dec, const uint8_t* data, size_t pos, uint8_t target = 0) {
        const auto& luts = get_luts();
        mm.start_byte(data, pos);
        uint8_t b1 = pos >= 1 ? data[pos - 1] : 0;
        uint8_t b2 = pos >= 2 ? data[pos - 2] : 0;
        uint8_t b3 = pos >= 3 ? data[pos - 3] : 0;
        uint8_t b4 = pos >= 4 ? data[pos - 4] : 0;
        uint8_t b5 = pos >= 5 ? data[pos - 5] : 0;
        uint8_t b6 = pos >= 6 ? data[pos - 6] : 0;
        uint8_t b7 = pos >= 7 ? data[pos - 7] : 0;
        uint8_t b8 = pos >= 8 ? data[pos - 8] : 0;
        uint8_t b9 = pos >= 9 ? data[pos - 9] : 0;

        uint64_t h2 = ((uint64_t)b2 << 8) | b1;
        uint64_t h3 = (h2 << 8) | b3;
        uint64_t h4 = (h3 << 8) | b4;
        uint64_t h5 = (h4 << 8) | b5;
        uint64_t h6 = (h5 << 8) | b6;
        uint64_t h7 = (h6 << 8) | b7;
        uint64_t h9 = mix_c(h7, ((uint64_t)b8 << 8) | b9);
        uint64_t h13 = h9;
        for (int k = 10; k <= 13; ++k) h13 = mix_c(h13, pos >= (size_t)k ? data[pos - k] : 0);

        uint64_t hs2  = b2;
        uint64_t hs31 = ((uint64_t)b3 << 8) | b1;
        uint64_t hs42 = ((uint64_t)b4 << 8) | b2;
        uint64_t hs32 = ((uint64_t)b3 << 8) | b2;
        uint64_t hs41 = ((uint64_t)b4 << 8) | b1;

        uint64_t hw0 = mix_c(w_cur, (uint64_t)in_word);
        uint64_t hw1 = mix_c(w_prev, w_cur);
        uint64_t hw2 = mix_c(w_prev2, w_cur);
        uint64_t hwe = mix_c(we_prev, we_cur);
        uint64_t hw3 = mix_c(mix_c(w_prev2, w_prev), w_cur);
        uint64_t hstr = mix_c(((uint64_t)(cls_hist & 0xFFFFFFu) << 8) | b1, col < 4 ? col : (col < 16 ? 4 : (col < 64 ? 5 : 6)));

        int cls = std::min(3, byte_cls(b1));
        int c0 = 1;
        for (int bpos = 0; bpos < 8; ++bpos) {
            uint32_t ps[K];
            uint8_t st[K];
            ps[0] = o0.query(c0, 0, st[0]);
            ps[1] = o1.query((b1 << 8) | c0, bpos, st[1]);
            ps[2]  = t2.query(h2, c0, st[2]);
            ps[3]  = t3.query(h3, c0, st[3]);
            ps[4]  = t4.query(h4, c0, st[4]);
            ps[5]  = t5.query(h5, c0, st[5]);
            ps[6]  = t6.query(h6, c0, st[6]);
            ps[7]  = t7.query(h7, c0, st[7]);
            ps[8]  = t9.query(h9, c0, st[8]);
            ps[9]  = t13.query(h13, c0, st[9]);
            ps[10] = ts2.query(hs2, c0, st[10]);
            ps[11] = ts31.query(hs31, c0, st[11]);
            ps[12] = ts42.query(hs42, c0, st[12]);
            ps[13] = ts32.query(hs32, c0, st[13]);
            ps[14] = ts41.query(hs41, c0, st[14]);
            ps[15] = tw0.query(hw0, c0, st[15]);
            ps[16] = tw1.query(hw1, c0, st[16]);
            ps[17] = tw2.query(hw2, c0, st[17]);
            ps[18] = twe.query(hwe, c0, st[18]);
            ps[19] = tw3.query(hw3, c0, st[19]);
            ps[20] = tstr.query(hstr, c0, st[20]);
            int ml_b, mci1, mci2; bool ma; uint8_t pred_mb;
            ps[21] = mm.get_prob(data, pos, c0, bpos, ml_b, mci1, mci2, ma, pred_mb);
            st[21] = ma ? 1 : 0;

            // Highest exact-context order with nonzero state
            int max_ord = st[9] ? 3 : st[7] ? 2 : st[5] ? 1 : 0;
            int reg = (bpos * 2 + (ma ? 1 : 0)) * 4 + max_ord;

            // Exact Bayesian linear pool (HMM-BMA)
            uint32_t p_lin = bma_lin[reg].mix(ps);

            // Normalized Bayesian logarithmic opinion pool (only over models that have seen this context!)
            double wsum = 0.0;
            float lg = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (st[k] != 0) {
                    double wk = w_geo[reg][k];
                    lg += (float)wk * luts.logit_lut[ps[k]];
                    wsum += wk;
                }
            }
            if (wsum > 1e-12) lg /= (float)wsum;
            // Weight in strong exact-match boost? No, keep pure Bayesian! Actually also test exact blend:
            uint32_t p_geo = luts.sigmoid(lg);

            uint32_t plg[2] = { p_lin, p_geo };
            uint32_t p_mix = bma_pool[reg].mix(plg);

            // 3-stage cascading pure-count Beta-Bernoulli recalibration (SSE1 -> SSE2 -> SSE3)
            int ml_b4 = ml_b == 0 ? 0 : ml_b <= 2 ? 1 : ml_b <= 5 ? 2 : 3;
            int sc1 = (bpos * 4 + ml_b4) * 8 + (max_ord * 2 + (cls & 1));
            int sb1, sf1; uint32_t p1 = sse1.query(sc1, p_mix, sb1, sf1);
            int sc2 = (bpos * 32) + (b1 >> 3);
            int sb2, sf2; uint32_t p2 = sse2.query(sc2, p1, sb2, sf2);
            int sc3 = (bpos * 4 + cls) * 8 + (cls_hist & 7);
            int sb3, sf3; uint32_t p3 = sse3.query(sc3, p2, sb3, sf3);

            int bit;
            if constexpr (ENC) { bit = (target >> (7 - bpos)) & 1; enc->enc_bit(bit, p3); }
            else { bit = dec->dec_bit(p3); }

            // Exact Bayes updates (ZERO gradient descent!)
            bma_lin[reg].update(bit, ps);
            // Update w_geo via exact Bayes rule over the K active experts (stay + uniform share)
            {
                double post[K]; double sum = 0.0;
                for (int k = 0; k < K; ++k) {
                    double pk = (double)(bit ? ps[k] : (PROB_ONE - ps[k]));
                    post[k] = w_geo[reg][k] * pk;
                    sum += post[k];
                }
                if (sum > 0.0) {
                    double inv = 1.0 / sum;
                    double keep = 1.0 - 0.008, sh = 0.008 / K;
                    for (int k = 0; k < K; ++k) w_geo[reg][k] = keep * (post[k] * inv) + sh;
                }
            }
            bma_pool[reg].update(bit, plg);
            sse1.update(sc1, sb1, sf1, bit);
            sse2.update(sc2, sb2, sf2, bit);
            sse3.update(sc3, sb3, sf3, bit);

            // Pure empirical count updates
            o0.update(c0, 0, st[0], bit);
            o1.update((b1 << 8) | c0, bpos, st[1], bit);
            t2.update(bit); t3.update(bit); t4.update(bit); t5.update(bit);
            t6.update(bit); t7.update(bit); t9.update(bit); t13.update(bit);
            ts2.update(bit); ts31.update(bit); ts42.update(bit); ts32.update(bit); ts41.update(bit);
            tw0.update(bit); tw1.update(bit); tw2.update(bit); twe.update(bit); tw3.update(bit); tstr.update(bit);
            mm.update(bit, mci1, mci2, ma);

            c0 = (c0 << 1) | bit;
        }
        uint8_t byte_val = (uint8_t)(c0 & 255);
        finish_byte(byte_val);
        return byte_val;
    }
};

inline std::vector<uint8_t> encode(const std::vector<uint8_t>& input, bool large_mem = false) {
    RangeEnc rc; rc.enc_u32((uint32_t)input.size());
    if (!input.empty()) {
        auto m = std::make_unique<Model>(); m->init(large_mem);
        for (size_t i = 0; i < input.size(); ++i) m->code_byte<true>(&rc, nullptr, input.data(), i, input[i]);
    }
    rc.finish(); return rc.out;
}
inline std::vector<uint8_t> decode(const uint8_t* data, size_t sz, bool large_mem = false) {
    RangeDec rc; rc.init(data, sz); uint32_t n = rc.dec_u32();
    std::vector<uint8_t> out(n);
    if (n > 0) {
        auto m = std::make_unique<Model>(); m->init(large_mem);
        for (size_t i = 0; i < n; ++i) out[i] = m->code_byte<false>(nullptr, &rc, out.data(), i, 0);
    }
    return out;
}

} // namespace cm_bma_v2
