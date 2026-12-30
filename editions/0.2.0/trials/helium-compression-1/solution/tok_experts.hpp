#pragma once
#include "common.hpp"
#include "xwrt_cm.hpp"
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace tok_exp {

// ============================================================================
// Pure-Empirical Token-Level Experts for XWRT streams (ZERO NN, ZERO GD!):
//   1. Exact Global Frequency + Multi-Scale Article-Local Recency Cache for
//      1-byte (0x80..0xBF) and 2-byte (0xC0..0xF7, b1) dictionary tokens!
//      (Fits 100% in L1/L2 cache: 56 x 256 = 14,336 words!)
//   2. Exact Token-Level PPM-D (Order-1: nw_p1 -> tok, Order-2: (nw_p2,nw_p1) -> tok,
//      Skip-1: nw_p2 -> tok, Delim-O1: (delim_last, nw_p1) -> tok) storing packed
//      exact token IDs & projecting directly to exact conditional bit probabilities
//      P(bit=1 | c0) across bpos=0..7 via prefix sums!
//   3. Exact Word-Level Match Model (4-way candidates matching last 2-4 tokens!).
// ============================================================================

struct TokCacheAndFreq {
    // 2B word table: lead in [0..55] (0xC0..0xF7), trail in [0..255]
    uint32_t g_2b[56][256];      // global empirical count
    int32_t  last_2b[56][256];   // last token index where (lead, trail) occurred
    uint32_t g_2b_lead[56];      // sum over trail for each lead
    uint32_t g_2b_tot = 0;

    // 1B word table: [0..63] (0x80..0xBF)
    uint32_t g_1b[64];
    int32_t  last_1b[64];

    // Ring buffer of last 4096 1B/2B tokens for O(1) short-window (256, 1024, 4096) counts?
    // Even sharper: power-law recency LUT 1 / (age + 8)^0.85!
    float rec_lut[16385];
    float rec_short_lut[4097];
    int32_t tok_idx = 0;

    // Cached 256-entry prefix sums for current byte!
    float pref_g[257];     // global empirical frequency distribution over b1 (or b0)
    float pref_rec[257];   // article-local recency/cache distribution over b1 (or b0)
    float pref_mix[257];   // cached global-smoothed short-window recency!
    bool  has_g = false, has_rec = false;

    void init() {
        std::memset(g_2b, 0, sizeof(g_2b));
        std::memset(g_2b_lead, 0, sizeof(g_2b_lead));
        g_2b_tot = 0;
        std::memset(g_1b, 0, sizeof(g_1b));
        for (int a = 0; a < 56; ++a) for (int b = 0; b < 256; ++b) last_2b[a][b] = -1000000;
        for (int a = 0; a < 64; ++a) last_1b[a] = -1000000;
        tok_idx = 0;
        for (int d = 0; d <= 16384; ++d) rec_lut[d] = 1.0f / std::pow((float)d + 8.0f, 0.85f);
        for (int d = 0; d <= 4096; ++d)  rec_short_lut[d] = 1.0f / std::pow((float)d + 4.0f, 1.15f);
        has_g = has_rec = false;
    }

    inline void observe_1b(uint8_t b0) {
        int i = b0 - xwrt_cm::C_1B_START;
        tok_idx++;
        g_1b[i]++;
        last_1b[i] = tok_idx;
    }

    inline void observe_2b(uint8_t b0, uint8_t b1) {
        int a = b0 - xwrt_cm::C_2B_START;
        tok_idx++;
        g_2b[a][b1]++;
        g_2b_lead[a]++;
        g_2b_tot++;
        last_2b[a][b1] = tok_idx;
        if (g_2b_lead[a] > 60000) {
            uint32_t s = 0;
            for (int b = 0; b < 256; ++b) { g_2b[a][b] = (g_2b[a][b] + 1u) >> 1; s += g_2b[a][b]; }
            g_2b_lead[a] = s;
        }
    }

    inline void observe_other() { tok_idx++; }

    // Prepare exact distributions for b1 given 2-byte lead byte b0 in [0xC0..0xF7]!
    inline void prepare_2b_trail(uint8_t b0) {
        int a = b0 - xwrt_cm::C_2B_START;
        const uint32_t* gr = g_2b[a];
        const int32_t*  lr = last_2b[a];
        float pg = 0.0f, pr = 0.0f;
        // Prior strength scaled to lead bucket count so unseen words still get smooth probability!
        float prior_g = 0.35f;
        float prior_r_base = 0.0005f;
        pref_g[0] = 0.0f;
        pref_rec[0] = 0.0f;
        pref_mix[0] = 0.0f;
        for (int b = 0; b < 256; ++b) {
            float gv = (float)gr[b] + prior_g;
            int age = tok_idx - lr[b];
            float rv = prior_r_base;
            if (age >= 0 && age <= 16384) {
                rv += rec_lut[age];
                if (age <= 4096) rv += 1.5f * rec_short_lut[age];
            } else if (gr[b] > 0) {
                rv += 0.0002f * (float)gr[b];
            }
            pg += gv; pr += rv;
            pref_g[b + 1] = pg;
            pref_rec[b + 1] = pr;
            // Combined global * recency boost (empirical Bayesian prior = global, boosted by local article cache!)
            float mv = ((float)gr[b] + 0.3f) * (1.0f + (age >= 0 && age <= 4096 ? 18.0f * rec_lut[age] * 12.0f : 0.0f));
            pref_mix[b + 1] = pref_mix[b] + mv;
        }
        float ig = 1.0f / pg, ir = 1.0f / pr, im = 1.0f / pref_mix[256];
        for (int b = 1; b <= 256; ++b) { pref_g[b] *= ig; pref_rec[b] *= ir; pref_mix[b] *= im; }
        has_g = (g_2b_lead[a] > 0);
        has_rec = true;
    }

    // Prepare exact distributions for b0 at start of a token (focuses mass on 0x80..0xF7)!
    inline void prepare_lead_b0() {
        pref_g[0] = 0.0f;
        pref_rec[0] = 0.0f;
        std::memset(pref_g, 0, sizeof(pref_g));
        std::memset(pref_rec, 0, sizeof(pref_rec));
        // Only fill 0x80..0xF7 (dict tokens); non-dict bytes get smooth uniform fallback via mix with other experts
        float base_u = 1.0f;
        for (int b = 0; b < 256; ++b) {
            float gv = base_u, rv = 0.001f;
            if (b >= xwrt_cm::C_1B_START && b < xwrt_cm::C_2B_START) {
                int i = b - xwrt_cm::C_1B_START;
                gv += (float)g_1b[i];
                int age = tok_idx - last_1b[i];
                if (age >= 0 && age <= 16384) rv += rec_lut[age] * 2.0f;
            } else if (b >= xwrt_cm::C_2B_START && b < xwrt_cm::C_3B_START) {
                int a = b - xwrt_cm::C_2B_START;
                gv += (float)g_2b_lead[a];
                // Max/sum recency of words under this lead byte (quick scan? only 56*256 if needed -> skip!
                // Just use a small per-lead last_seen!)
                rv += 0.005f;
            }
            pref_g[b + 1] = pref_g[b] + gv;
            pref_rec[b + 1] = pref_rec[b] + rv;
        }
        float ig = 1.0f / pref_g[256], ir = 1.0f / pref_rec[256];
        for (int b = 1; b <= 256; ++b) { pref_g[b] *= ig; pref_rec[b] *= ir; }
        has_g = (tok_idx > 16);
        has_rec = false; // only strong on 2B trail!
    }

    static inline uint32_t pref_prob(const float pref[257], int c0, int bpos) {
        int sh = 8 - bpos;
        int lo = (c0 & ((1 << bpos) - 1)) << sh;
        int mid = lo | (1 << (sh - 1));
        int hi = lo + (1 << sh);
        float m0 = pref[mid] - pref[lo];
        float m1 = pref[hi] - pref[mid];
        float t = m0 + m1;
        if (t <= 1e-12f) return 32768u;
        int32_t p = (int32_t)((m1 / t) * 65536.0f + 0.5f);
        return (uint32_t)(p < 1 ? 1 : (p >= 65535 ? 65535 : p));
    }
};

// Exact Token-Level PPM Table (O1: nw_p1 -> b0/b1, O2: (nw_p2, nw_p1) -> b0/b1, Skip1: nw_p2 -> b0/b1)!
// Key = hash(prev_tok_context, is_trail_flag, cur_lead) -> stores top-12 exact next byte `sym` + count!
//Wait: for predicting `b1` given `(nw_p1, b0)` OR `b0` given `(nw_p2, nw_p1)`, storing EXACT `uint8_t sym`
// (with Method-D escape) inside a 32-byte CtxSlot gives TRUE symbol-level exclusion + exact counts!
struct alignas(32) TokByteSlot {
    uint32_t tag;
    uint16_t tot;
    uint8_t  n;
    uint8_t  pad;
    uint8_t  sym[12];
    uint8_t  cnt[12];
};

struct TokBytePpm {
    std::vector<TokByteSlot> tab;
    uint32_t mask = 0;
    TokByteSlot* cur_s = nullptr;
    uint32_t cur_tag = 0;
    float pref[257];
    bool active = false;

    void init(int log2_sz) {
        size_t sz = (size_t)1 << log2_sz;
        tab.assign(sz, TokByteSlot{});
        mask = (uint32_t)(sz - 1);
    }

    static inline uint64_t h64(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    // Prepare probability distribution smoothed with prior_pref[257] (e.g. from global freq or PPM-D!)
    inline void prepare(uint64_t ctx_hash, const float prior_pref[257]) {
        uint64_t hk = h64(ctx_hash);
        uint32_t idx = (uint32_t)hk & mask;
        uint32_t tag = (uint32_t)(hk >> 32) | 1u;
        TokByteSlot* s0 = &tab[idx];
        TokByteSlot* s1 = &tab[idx ^ 1u];
        if (s0->tag == tag) cur_s = s0;
        else if (s1->tag == tag) cur_s = s1;
        else if (s0->tag == 0) cur_s = s0;
        else if (s1->tag == 0) cur_s = s1;
        else cur_s = (s0->tot <= s1->tot) ? s0 : s1;
        cur_tag = tag;

        if (cur_s->tag != tag || cur_s->n == 0) {
            active = false;
            return;
        }
        active = true;
        // Method-D escape blended over prior_pref!
        uint32_t sum = cur_s->tot, unq = cur_s->n;
        float denom = (float)(2u * sum);
        float esc = (float)(unq >= 12 ? (unq + 1u) : unq) / (denom + (unq >= 12 ? 1.0f : 0.0f));
        float dist[256];
        float excl_prior = 0.0f;
        uint8_t is_in[256];
        std::memset(is_in, 0, 256);
        for (int k = 0; k < cur_s->n; ++k) is_in[cur_s->sym[k]] = 1;
        for (int c = 0; c < 256; ++c) {
            float pc = prior_pref[c + 1] - prior_pref[c];
            if (!is_in[c]) { dist[c] = pc; excl_prior += pc; }
            else dist[c] = 0.0f;
        }
        float p_scale = (excl_prior > 1e-8f) ? (esc / excl_prior) : 0.0f;
        for (int c = 0; c < 256; ++c) if (!is_in[c]) dist[c] *= p_scale;
        float m_scale = 1.0f / denom;
        for (int k = 0; k < cur_s->n; ++k) {
            dist[cur_s->sym[k]] += (float)(2u * cur_s->cnt[k] - 1u) * m_scale;
        }
        pref[0] = 0.0f;
        for (int c = 0; c < 256; ++c) pref[c + 1] = pref[c] + dist[c];
        float inv = (pref[256] > 0.0f) ? (1.0f / pref[256]) : 1.0f;
        for (int c = 1; c <= 256; ++c) pref[c] *= inv;
    }

    inline uint32_t get_bit_prob(int c0, int bpos) const {
        return TokCacheAndFreq::pref_prob(pref, c0, bpos);
    }

    inline void update(uint8_t sym) {
        TokByteSlot* s = cur_s;
        if (!s) return;
        if (s->tag != cur_tag) {
            s->tag = cur_tag; s->n = 1; s->tot = 1; s->sym[0] = sym; s->cnt[0] = 1;
            return;
        }
        int found = -1;
        for (int k = 0; k < s->n; ++k) if (s->sym[k] == sym) { found = k; break; }
        if (found >= 0) {
            s->cnt[found]++; s->tot++;
            if (s->cnt[found] > 240 || s->tot > 16000) {
                uint16_t nt = 0;
                for (int k = 0; k < s->n; ++k) { s->cnt[k] = (uint8_t)((s->cnt[k] + 1) >> 1); nt += s->cnt[k]; }
                s->tot = nt;
            }
            if (found > 0 && s->cnt[found] > s->cnt[found - 1]) {
                std::swap(s->cnt[found], s->cnt[found - 1]);
                std::swap(s->sym[found], s->sym[found - 1]);
            }
        } else {
            if (s->n < 12) { s->sym[s->n] = sym; s->cnt[s->n] = 1; s->n++; s->tot++; }
            else {
                int mn = 11;
                for (int k = 10; k >= 0; --k) if (s->cnt[k] < s->cnt[mn]) mn = k;
                if (s->cnt[mn] <= 1) { s->sym[mn] = sym; s->cnt[mn] = 1; }
            }
        }
    }
};

// Stronger 4-way Word-Level Match Model (matches exact last 2, 3, or 4 non-space tokens!)
struct XwrtWordMatchV2 {
    std::vector<int32_t> ht2, ht3; // 4-way slots!
    uint32_t m2 = 0, m3 = 0;
    int32_t pred_pos = -1, pred_len = 0;
    int32_t pred_pos2 = -1, pred_len2 = 0;
    std::vector<FastBinCnt> cnt;

    void init(int mem_level = 0) {
        int hb2 = 20 + mem_level, hb3 = 19 + mem_level;
        ht2.assign((size_t)1 << hb2, -1); m2 = (((uint32_t)1 << hb2) - 1u) & ~3u;
        ht3.assign((size_t)1 << hb3, -1); m3 = (((uint32_t)1 << hb3) - 1u) & ~3u;
        cnt.resize(8 * 8 * 2 * 2); // (tok_match_len_b4, bpos, pbit, agree2)
        pred_pos = pred_pos2 = -1; pred_len = pred_len2 = 0;
    }

    static inline uint64_t h64(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }
    static inline uint64_t mc(uint64_t h, uint64_t v) {
        return (h * 0x9e3779b97f4a7c15ULL) ^ (v + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
    }

    inline void on_token_boundary(const uint8_t* data, uint64_t nw1, uint64_t nw2, uint64_t nw3, size_t pos) {
        uint32_t b3 = (uint32_t)h64(mc(mc(nw3, nw2), nw1)) & m3;
        uint32_t b2 = (uint32_t)h64(mc(nw2, nw1)) & m2;
        int32_t bp = -1, bl = 0, bp2 = -1, bl2 = 0;
        auto check = [&](const std::vector<int32_t>& ht, uint32_t b, int base_l) {
            for (int k = 0; k < 4; ++k) {
                int32_t p = ht[b + k];
                if (p < 0 || (size_t)p >= pos || p < 4) continue;
                // Measure exact backward byte match length (up to 64)!
                int l = 0;
                while (l < 64 && l < p && (size_t)l < pos && data[p - 1 - l] == data[pos - 1 - l]) l++;
                int sc = base_l * 4 + l;
                if (sc > bl) { bp2 = bp; bl2 = bl; bp = p; bl = sc; }
                else if (p != bp && sc > bl2) { bp2 = p; bl2 = sc; }
            }
        };
        check(ht3, b3, 3);
        check(ht2, b2, 2);
        // Only overwrite pred if we got a strong match or old match died
        pred_pos = bp; pred_len = bl;
        pred_pos2 = bp2; pred_len2 = bl2;
        for (int k = 3; k > 0; --k) { ht3[b3 + k] = ht3[b3 + k - 1]; ht2[b2 + k] = ht2[b2 + k - 1]; }
        ht3[b3] = (int32_t)pos;
        ht2[b2] = (int32_t)pos;
    }

    inline uint32_t query(const uint8_t* data, int c0, int bpos, int& ci, uint8_t& act) const {
        if (pred_pos < 0) { act = 0; ci = 0; return 32768u; }
        uint8_t mb = data[pred_pos];
        int sh = 8 - bpos, pmask = (1 << bpos) - 1;
        if (bpos == 0 || (mb >> sh) == (c0 & pmask)) {
            int pbit = (mb >> (7 - bpos)) & 1;
            int agree = (pred_pos2 >= 0 && data[pred_pos2] == mb) ? 1 : 0;
            int lb = pred_len < 12 ? 0 : pred_len < 20 ? 1 : pred_len < 32 ? 2 : pred_len < 48 ? 3 :
                     pred_len < 72 ? 4 : pred_len < 100 ? 5 : pred_len < 160 ? 6 : 7;
            ci = ((lb * 8 + bpos) * 2 + pbit) * 2 + agree;
            act = 1;
            return cnt[ci].prob1();
        }
        act = 0; ci = 0; return 32768u;
    }

    inline void update(int bit, int ci, uint8_t act) {
        if (act) cnt[ci].update(bit, 4096);
    }

    inline void finish_byte(const uint8_t* data, uint8_t actual_b) {
        if (pred_pos >= 0) {
            if (data[pred_pos] == actual_b) pred_pos++;
            else pred_pos = -1;
        }
        if (pred_pos2 >= 0) {
            if (data[pred_pos2] == actual_b) pred_pos2++;
            else pred_pos2 = -1;
        }
    }
};

} // namespace tok_exp
