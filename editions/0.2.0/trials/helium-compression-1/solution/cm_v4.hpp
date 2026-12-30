#pragma once
#include "common.hpp"
#include "cm_bma_v2.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <memory>

namespace cm_v4 {

using cm_bma_v2::get_st;
using cm_bma_v2::get_luts;
using cm_bma_v2::hash64;
using cm_bma_v2::mix_c;
using cm_bma_v2::EmpStateMap;
using cm_bma_v2::CtxEmpStateMap;

// Fast LUTs for Gibbs exp(-dL / T), ScoreCal sigmoid, and logit!
struct FastLuts {
    static constexpr int EXP_N = 4096; // dL in [0, 4.0]
    float exp_lut[EXP_N];
    float sig_f[8192]; // z in [-12, 12]
    uint16_t sig_u16[8192];
    float logit_u16[65536];

    // Precomputed probability bin mapping for CountRecal (no std::log in inner loop!)
    uint16_t recal_pos[65536];

    FastLuts(double T = 0.09) {
        for (int i = 0; i < EXP_N; ++i) {
            double dl = (double)i * (4.0 / (EXP_N - 1));
            exp_lut[i] = (float)std::exp(-dl / T);
        }
        for (int i = 0; i < 8192; ++i) {
            double z = -12.0 + 24.0 * ((double)i / 8191.0);
            double p = 1.0 / (1.0 + std::exp(-z));
            sig_f[i] = (float)p;
            int v = (int)(p * 65536.0 + 0.5);
            sig_u16[i] = (uint16_t)(v < 1 ? 1 : (v >= 65535 ? 65535 : v));
        }
        for (int i = 0; i < 65536; ++i) {
            double p = (double)(i < 1 ? 1 : (i > 65535 ? 65535 : i)) / 65536.0;
            double lg = std::log(p / (1.0 - p));
            logit_u16[i] = (float)lg;
            double t = (lg + 10.0) / 20.0;
            t = std::max(0.0, std::min(1.0, t));
            recal_pos[i] = (uint16_t)(t * 64.0 * 256.0 + 0.5);
            if (recal_pos[i] > 64 * 256) recal_pos[i] = 64 * 256;
        }
    }

    inline float exp_neg(double dl) const {
        if (dl <= 0.0) return 1.0f;
        if (dl >= 4.0) return 0.0f;
        return exp_lut[(int)(dl * ((EXP_N - 1) / 4.0))];
    }
    inline uint16_t sigmoid_u16(float z) const {
        if (z <= -12.0f) return 1;
        if (z >=  12.0f) return 65535;
        return sig_u16[(int)((z + 12.0f) * (8191.0f / 24.0f) + 0.5f)];
    }
    inline float sigmoid_f(float z) const {
        if (z <= -12.0f) return 1.5e-5f;
        if (z >=  12.0f) return 1.0f - 1.5e-5f;
        return sig_f[(int)((z + 12.0f) * (8191.0f / 24.0f) + 0.5f)];
    }
};

static inline const FastLuts& get_fluts() {
    static const FastLuts fl(0.09);
    return fl;
}

// Fast pure-count Beta-Bernoulli recalibration (zero std::log / std::exp in inner loop!)
struct FastSSE {
    static constexpr int NBINS = 65;
    std::vector<uint16_t> n0, n1;
    int n_ctx = 0;
    uint16_t max_tot = 1024;
    float prior_w = 16.0f;

    void init(int n_ctx_, uint16_t max_t = 1024, float pw = 16.0f) {
        n_ctx = n_ctx_; max_tot = max_t; prior_w = pw;
        n0.assign((size_t)n_ctx * NBINS, 0);
        n1.assign((size_t)n_ctx * NBINS, 0);
    }

    inline uint32_t query(int ctx, uint32_t p, int& ob, int& of) const {
        const auto& fl = get_fluts();
        uint16_t v = fl.recal_pos[p > 65535 ? 65535 : p];
        ob = v >> 8; of = v & 255;
        if (ob >= NBINS - 1) { ob = NBINS - 2; of = 256; }
        size_t base = (size_t)ctx * NBINS + ob;
        float pf = (float)p * (1.0f / 65536.0f);
        float pr1 = prior_w * pf;
        float q0 = ((float)n1[base] + pr1) / ((float)(n0[base] + n1[base]) + prior_w);
        float q1 = ((float)n1[base + 1] + pr1) / ((float)(n0[base + 1] + n1[base + 1]) + prior_w);
        float q = q0 + (q1 - q0) * ((float)of * (1.0f / 256.0f));
        int32_t r = (int32_t)(q * 65536.0f + 0.5f);
        return (uint32_t)(r < 1 ? 1 : (r >= 65535 ? 65535 : r));
    }

    inline void update(int ctx, int ob, int of, int bit) {
        size_t idx = (size_t)ctx * NBINS + (of < 128 ? ob : ob + 1);
        if (bit) n1[idx]++; else n0[idx]++;
        if ((uint32_t)n0[idx] + n1[idx] > max_tot) {
            n0[idx] = (uint16_t)((n0[idx] + (n0[idx] > 0)) >> 1);
            n1[idx] = (uint16_t)((n1[idx] + (n1[idx] > 0)) >> 1);
        }
    }
};

struct FastScoreCal {
    static constexpr int NBINS = 129;
    std::vector<uint16_t> n0, n1;
    int n_ctx = 0;
    uint16_t max_tot = 1024;
    float scale = 1.0f;

    void init(int n_ctx_, uint16_t max_t = 1024, float z_max = 8.0f) {
        n_ctx = n_ctx_; max_tot = max_t;
        scale = (float)(NBINS - 1) / (2.0f * z_max);
        n0.assign((size_t)n_ctx * NBINS, 0);
        n1.assign((size_t)n_ctx * NBINS, 0);
    }

    inline uint32_t query(int ctx, float z, int& ob, int& of) const {
        const auto& fl = get_fluts();
        float pos = z * scale + (float)(NBINS - 1) * 0.5f;
        if (pos < 0.0f) pos = 0.0f;
        if (pos > (float)(NBINS - 1)) pos = (float)(NBINS - 1);
        ob = (int)pos;
        if (ob >= NBINS - 1) { ob = NBINS - 2; of = 256; }
        else of = (int)((pos - (float)ob) * 256.0f + 0.5f);
        size_t base = (size_t)ctx * NBINS + ob;
        float p0 = fl.sigmoid_f(z);
        float pr1 = 8.0f * p0;
        float q0 = ((float)n1[base] + pr1) / ((float)(n0[base] + n1[base]) + 8.0f);
        float q1 = ((float)n1[base + 1] + pr1) / ((float)(n0[base + 1] + n1[base + 1]) + 8.0f);
        float q = q0 + (q1 - q0) * ((float)of * (1.0f / 256.0f));
        int32_t r = (int32_t)(q * 65536.0f + 0.5f);
        return (uint32_t)(r < 1 ? 1 : (r >= 65535 ? 65535 : r));
    }

    inline void update(int ctx, int ob, int of, int bit) {
        size_t idx = (size_t)ctx * NBINS + (of < 128 ? ob : ob + 1);
        if (bit) n1[idx]++; else n0[idx]++;
        if ((uint32_t)n0[idx] + n1[idx] > max_tot) {
            n0[idx] = (uint16_t)((n0[idx] + (n0[idx] > 0)) >> 1);
            n1[idx] = (uint16_t)((n1[idx] + (n1[idx] > 0)) >> 1);
        }
    }
};

// ============================================================================
// 64-byte Cache-Line-Aligned 3-Way Nibble Hash Table!
// Stores 15 bit-history states (4 bits = 1 nibble) per context in ONE node!
// => 4x FEWER DRAM cache misses than bit-by-bit hash tables!
// ============================================================================
struct alignas(64) NibbleBucket {
    uint32_t tag[3];      // 12 bytes (tag >= 1, collision prob < 2^-32!)
    uint8_t  st[3][15];   // 45 bytes (sub_c0 in 1..15 -> st[sub_c0 - 1])
    uint8_t  age[3];      // 3 bytes (simple usage counter for eviction)
    uint8_t  pad[4];      // 4 bytes => total 64 bytes exact!
};

struct NibbleHash {
    std::vector<NibbleBucket> tab;
    uint32_t mask = 0;
    CtxEmpStateMap sm;
    uint8_t* cur_st = nullptr; // L1-cached pointer for bpos 1..3 and 5..7!
    uint8_t last_state = 0;
    int last_idx = 0;

    void init(int log2_buckets, int sm_ctx = 2, uint32_t sm_cap = 8192) {
        size_t sz = (size_t)1 << log2_buckets;
        tab.assign(sz, NibbleBucket{});
        mask = (uint32_t)(sz - 1);
        sm.init(sm_ctx, sm_cap);
    }

    // Call ONLY at bpos == 0 (nib_id = 0) and bpos == 4 (nib_id = 1 + upper_nibble)!
    inline void seek(uint64_t h, uint32_t nib_id) {
        uint64_t hk = hash64(mix_c(h, (uint64_t)nib_id));
        uint32_t idx = (uint32_t)hk & mask;
        uint32_t tag = (uint32_t)(hk >> 32) | 1u;
        NibbleBucket& b = tab[idx];
        if (b.tag[0] == tag) {
            if (b.age[0] < 255) b.age[0]++;
            cur_st = b.st[0]; return;
        }
        if (b.tag[1] == tag) {
            if (b.age[1] < 255) b.age[1]++;
            cur_st = b.st[1]; return;
        }
        if (b.tag[2] == tag) {
            if (b.age[2] < 255) b.age[2]++;
            cur_st = b.st[2]; return;
        }
        // Evict empty or lowest-age slot
        int ev = 0;
        if (b.tag[0] == 0) ev = 0;
        else if (b.tag[1] == 0) ev = 1;
        else if (b.tag[2] == 0) ev = 2;
        else {
            if (b.age[1] < b.age[ev]) ev = 1;
            if (b.age[2] < b.age[ev]) ev = 2;
        }
        b.tag[ev] = tag;
        b.age[ev] = 1;
        std::memset(b.st[ev], 0, 15);
        cur_st = b.st[ev];
    }

    inline uint32_t query(int sub_c0, int sm_c, uint8_t& out_s) {
        last_idx = sub_c0 - 1;
        out_s = last_state = cur_st[last_idx];
        return sm.prob(sm_c, last_state);
    }

    inline void update(int sm_c, int bit) {
        const auto& st = get_st();
        sm.update(sm_c, last_state, bit);
        cur_st[last_idx] = bit ? st.next1[last_state] : st.next0[last_state];
    }
};

// Direct flat Order-0/1/2 (ZERO hashing, ZERO collisions!)
struct DirectO2 {
    std::vector<uint8_t> st_arr; // 256 * 256 * 256 = 16 MB!
    CtxEmpStateMap sm;
    void init() {
        st_arr.assign(256 * 256 * 256, 0);
        sm.init(8, 4096);
    }
    inline uint32_t query(uint32_t h2, int c0, int bpos, uint8_t& out_s) const {
        out_s = st_arr[(h2 << 8) | c0];
        return sm.prob(bpos, out_s);
    }
    inline void update(uint32_t h2, int c0, int bpos, uint8_t s, int bit) {
        const auto& st = get_st();
        sm.update(bpos, s, bit);
        st_arr[(h2 << 8) | c0] = bit ? st.next1[s] : st.next0[s];
    }
};

// Direct closed-form Ridge / WLS solver (fast float accumulation, double exact solve!)
template <int K>
struct FastRidge {
    static constexpr int D = K + 1;
    double A[D][D];
    double b[D];
    float  wf[D];
    double w[D];
    int n_acc = 0;
    int solve_every = 8192;
    int sample_stride = 1;
    int step = 0;
    double lam = 60.0;
    double decay = 0.80;

    void init(int solve_every_ = 8192, double lam_ = 60.0, double decay_ = 0.80, int stride_ = 2) {
        std::memset(A, 0, sizeof(A));
        std::memset(b, 0, sizeof(b));
        std::memset(w, 0, sizeof(w));
        std::memset(wf, 0, sizeof(wf));
        for (int k = 0; k < K; ++k) { w[k] = 1.0 / (double)K; wf[k] = (float)w[k]; }
        solve_every = solve_every_; lam = lam_; decay = decay_; sample_stride = stride_;
        n_acc = 0; step = 0;
    }

    inline float pred(const float x[K]) const {
        float s = wf[K];
        for (int i = 0; i < K; ++i) s += wf[i] * x[i];
        return s;
    }

    inline void add(const float x[K], float y, float wt) {
        step++;
        // Always update every bit during early warmup (first 2000 samples), then deterministic stride!
        if (n_acc > 0 && step >= 2000 && (step % sample_stride) != 0) return;
        double dw = wt, dy = y;
        for (int i = 0; i < K; ++i) {
            float xi = x[i];
            if (xi == 0.0f) continue;
            double wxi = dw * (double)xi;
            b[i] += wxi * dy;
            double* row = A[i];
            for (int j = i; j < K; ++j) {
                float xj = x[j];
                if (xj != 0.0f) row[j] += wxi * (double)xj;
            }
            row[K] += wxi;
        }
        b[K] += dw * dy;
        A[K][K] += dw;
        n_acc++;
        if (n_acc >= solve_every) {
            solve();
            for (int i = 0; i < D; ++i) {
                b[i] *= decay;
                for (int j = i; j < D; ++j) A[i][j] *= decay;
            }
            n_acc = 0;
        }
    }

    void solve() {
        double M[D][D + 1];
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) M[i][j] = (i <= j) ? A[i][j] : A[j][i];
            M[i][i] += (i < K) ? lam : 1e-2;
            M[i][D] = b[i];
        }
        for (int col = 0; col < D; ++col) {
            int piv = col; double best = std::abs(M[col][col]);
            for (int r = col + 1; r < D; ++r) {
                double v = std::abs(M[r][col]);
                if (v > best) { best = v; piv = r; }
            }
            if (best < 1e-12) continue;
            if (piv != col) for (int j = col; j <= D; ++j) std::swap(M[col][j], M[piv][j]);
            double inv = 1.0 / M[col][col];
            for (int r = col + 1; r < D; ++r) {
                double f = M[r][col] * inv;
                if (f == 0.0) continue;
                for (int j = col; j <= D; ++j) M[r][j] -= f * M[col][j];
            }
        }
        for (int i = D - 1; i >= 0; --i) {
            double s = M[i][D];
            for (int j = i + 1; j < D; ++j) s -= M[i][j] * w[j];
            w[i] = (std::abs(M[i][i]) > 1e-12) ? (s / M[i][i]) : 0.0;
            wf[i] = (float)w[i];
        }
    }
};

// Fast 4-order Exact Match Model (orders 4, 8, 12, 16) with 3-candidate tracking!
struct MatchModelV4 {
    std::vector<int32_t> ht4, ht8, ht12;
    uint32_t m4 = 0, m8 = 0, m12 = 0;
    int32_t mp = -1, ml = 0;
    int32_t mp2 = -1, ml2 = 0;
    int32_t mp3 = -1, ml3 = 0;
    std::vector<FastBinCnt> cnt1, cnt2, cnt3;

    void init(int mem_level = 0) {
        int d = mem_level;
        ht4.assign((size_t)1 << (21 + d), -1);  m4  = (((uint32_t)1 << (21 + d)) - 1u) & ~7u; // 8-way
        ht8.assign((size_t)1 << (20 + d), -1);  m8  = (((uint32_t)1 << (20 + d)) - 1u) & ~3u; // 4-way
        ht12.assign((size_t)1 << (19 + d), -1); m12 = (((uint32_t)1 << (19 + d)) - 1u) & ~3u; // 4-way
        cnt1.resize(16 * 8 * 2 * 4);
        cnt2.resize(16 * 4 * 8 * 2);
        cnt3.resize(16 * 4 * 8 * 2);
        mp = mp2 = mp3 = -1; ml = ml2 = ml3 = 0;
    }

    inline void add_cand(int32_t p, int l) {
        if (p == mp || p == mp2 || p == mp3) return;
        if (l > ml) { mp3 = mp2; ml3 = ml2; mp2 = mp; ml2 = ml; mp = p; ml = l; }
        else if (l > ml2) { mp3 = mp2; ml3 = ml2; mp2 = p; ml2 = l; }
        else if (l > ml3) { mp3 = p; ml3 = l; }
    }

    inline void start_byte(const uint8_t* data, size_t pos) {
        if (mp >= 0) { if (pos > 0 && data[mp] == data[pos - 1]) { mp++; ml++; } else { mp = -1; ml = 0; } }
        if (mp2 >= 0) { if (pos > 0 && data[mp2] == data[pos - 1]) { mp2++; ml2++; } else { mp2 = -1; ml2 = 0; } }
        if (mp3 >= 0) { if (pos > 0 && data[mp3] == data[pos - 1]) { mp3++; ml3++; } else { mp3 = -1; ml3 = 0; } }
        if (mp < 0 && mp2 >= 0) { mp = mp2; ml = ml2; mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }
        if (mp2 < 0 && mp3 >= 0) { mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }

        uint64_t h = 0xcbf29ce484222325ULL;
        auto probe_step = [&](std::vector<int32_t>& ht, uint32_t mask, int ord, int ways, uint64_t hv) {
            uint32_t b = (uint32_t)hash64(hv) & mask;
            if (ml < 64) {
                for (int k = 0; k < ways; ++k) {
                    int32_t p = ht[b + k];
                    if (p < 0 || (size_t)p >= pos || p < ord) continue;
                    if (data[p - 1] != data[pos - 1] || data[p - 2] != data[pos - 2]) continue;
                    int l = 2;
                    while (l < 256 && l < p && (size_t)l < pos && data[p - 1 - l] == data[pos - 1 - l]) l++;
                    if (l >= 4) add_cand(p, l);
                }
            }
            for (int k = ways - 1; k > 0; --k) ht[b + k] = ht[b + k - 1];
            ht[b] = (int32_t)pos;
        };
        if (pos >= 4) {
            for (int k = 1; k <= 4; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL;
            probe_step(ht4, m4, 4, 8, h);
        }
        if (pos >= 8) {
            for (int k = 5; k <= 8; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL;
            probe_step(ht8, m8, 8, 4, h);
        }
        if (pos >= 12) {
            for (int k = 9; k <= 12; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL;
            probe_step(ht12, m12, 12, 4, h);
        }
    }

    static inline int lb16(int l) {
        return l == 0 ? 0 : l < 4 ? 1 : l < 5 ? 2 : l < 6 ? 3 : l < 8 ? 4 : l < 10 ? 5 :
               l < 13 ? 6 : l < 16 ? 7 : l < 21 ? 8 : l < 28 ? 9 : l < 38 ? 10 : l < 52 ? 11 :
               l < 72 ? 12 : l < 100 ? 13 : l < 150 ? 14 : 15;
    }

    inline void get_probs(const uint8_t* data, size_t pos, int c0, int bpos,
                          uint32_t& p1, uint32_t& p2, uint8_t& act1, uint8_t& act2,
                          int& out_mlb, int& ci1, int& ci2, int& ci3) const {
        out_mlb = lb16(ml); act1 = 0; act2 = 0; ci1 = ci2 = ci3 = 0;
        p1 = 32768u; p2 = 32768u;
        int sh = 8 - bpos, pmask = (1 << bpos) - 1;
        if (mp >= 0 && ml >= 4) {
            uint8_t mb = data[mp];
            if (bpos == 0 || (mb >> sh) == (c0 & pmask)) {
                int pbit = (mb >> (7 - bpos)) & 1;
                int agree = 0;
                bool m2_pref = (mp2 >= 0 && ml2 >= 4 && (bpos == 0 || (data[mp2] >> sh) == (c0 & pmask)));
                bool m3_pref = (mp3 >= 0 && ml3 >= 4 && (bpos == 0 || (data[mp3] >> sh) == (c0 & pmask)));
                if (m2_pref) {
                    if (((data[mp2] >> (7 - bpos)) & 1) == pbit) agree++;
                    else agree = 3;
                }
                if (m3_pref && agree < 3 && ((data[mp3] >> (7 - bpos)) & 1) == pbit) agree++;
                ci1 = ((out_mlb * 8 + bpos) * 2 + pbit) * 4 + agree;
                uint8_t prev = pos > 0 ? data[pos - 1] : 0;
                int pcls = (prev == ' ' || prev == '\n') ? 0 : (prev >= 'a' && prev <= 'z') ? 1 : (prev >= 'A' && prev <= 'Z') ? 2 : 3;
                ci2 = ((out_mlb * 4 + pcls) * 8 + bpos) * 2 + pbit;
                size_t dist = pos - (size_t)mp;
                int db4 = dist < 256 ? 0 : dist < 4096 ? 1 : dist < 65536 ? 2 : 3;
                ci3 = ((out_mlb * 4 + db4) * 8 + bpos) * 2 + pbit;
                act1 = 1;
                p1 = (cnt1[ci1].prob1() * 2u + cnt2[ci2].prob1() + cnt3[ci3].prob1()) >> 2;
            }
        }
        if (mp2 >= 0 && ml2 >= 4) {
            uint8_t mb2 = data[mp2];
            if (bpos == 0 || (mb2 >> sh) == (c0 & pmask)) {
                int pbit = (mb2 >> (7 - bpos)) & 1;
                int l2b = lb16(ml2);
                p2 = cnt2[((l2b * 4) * 8 + bpos) * 2 + pbit].prob1();
                act2 = 1;
            }
        }
    }

    inline void update(int bit, int ci1, int ci2, int ci3, uint8_t act1) {
        if (act1) {
            cnt1[ci1].update(bit, 4096);
            cnt2[ci2].update(bit, 4096);
            cnt3[ci3].update(bit, 4096);
        }
    }
};

// Fast Word-level Match Model? Keep generic doc word-prefix cache (fast L1/L2)!
struct FastDocCache {
    static constexpr int HBITS = 18;
    std::vector<uint32_t> last_pos;
    std::vector<FastBinCnt> cnt;
    uint32_t mask = (1u << HBITS) - 1u;

    void init() {
        last_pos.assign(1u << HBITS, 0);
        cnt.resize(6 * 2 * 2 * 8 * 2);
    }
    inline uint32_t query(uint64_t wh, int wlen, int c0, int bpos, size_t pos, int& ci, uint8_t& act) const {
        if (wlen < 2 || bpos == 0) { act = 0; ci = 0; return 32768u; }
        uint32_t h0 = (uint32_t)hash64(mix_c(wh, (uint64_t)(c0 << 1))) & mask;
        uint32_t h1 = (uint32_t)hash64(mix_c(wh, (uint64_t)((c0 << 1) | 1))) & mask;
        uint32_t p0 = last_pos[h0], p1 = last_pos[h1];
        if (!p0 && !p1) { act = 0; ci = 0; return 32768u; }
        int d0 = p0 ? (int)(pos - p0) : 100000000;
        int d1 = p1 ? (int)(pos - p1) : 100000000;
        int bd = std::min(d0, d1);
        if (bd > 65536) { act = 0; ci = 0; return 32768u; }
        int db = bd < 64 ? 0 : bd < 256 ? 1 : bd < 1024 ? 2 : bd < 4096 ? 3 : bd < 16384 ? 4 : 5;
        int wb = wlen < 4 ? 0 : 1;
        int pred = p1 > p0 ? 1 : 0;
        int both = (p0 && p1 && std::abs(d0 - d1) < 8192) ? 1 : 0;
        ci = (((db * 2 + wb) * 2 + both) * 8 + bpos) * 2 + pred;
        act = 1;
        return cnt[ci].prob1();
    }
    inline void update(uint64_t wh, int c0, int bit, int ci, uint8_t act, size_t pos) {
        if (act) cnt[ci].update(bit, 4096);
        last_pos[(uint32_t)hash64(mix_c(wh, (uint64_t)((c0 << 1) | bit))) & mask] = (uint32_t)pos;
    }
};

// ============================================================================
// CM-V4: Ultra-fast 3-way NibbleHash (4x fewer DRAM misses!) + Direct O0/O1/O2
//        + 32 diverse empirical models + Gibbs LUT + Closed-Form Ridge/WLS
//        + 3-stage FastSSE Beta-Bernoulli recalibration!
//        100% ZERO neural networks, ZERO gradient descent!
// ============================================================================
struct Model {
    static constexpr int K = 32;
    // Direct (zero hash!): o0, o1, o2!
    cm_bma_v2::DirectState o0, o1;
    DirectO2 o2;
    // 26 NibbleHash models (log2_buckets: each bucket = 64 bytes holding 3 contexts x 15 states!)
    NibbleHash t3, t4, t5, t6, t7, t9, t12, t16;
    NibbleHash tl2, tl3, tl4, tl6;
    NibbleHash ts2, ts31, ts42, ts32, ts41, ts421;
    NibbleHash tw0, tw1, tw2, twe, tw3, twd, twb, tstr;
    // Match (primary + secondary) + DocCache
    MatchModelV4 mm;
    FastDocCache dc;

    // 16 regimes: (match_active * 8) + bpos
    static constexpr int N_REG = 16;
    double L_ema[N_REG][K];
    FastRidge<K> ridge[N_REG];
    FastSSE sse_g1, sse_g2, sse_g3;
    FastScoreCal cal_r1;
    FastSSE sse_r2;
    HmmBma<2> bma_final[N_REG];

    uint64_t w_cur = 0, w_prev = 0, w_prev2 = 0;
    uint64_t we_cur = 0, we_prev = 0;
    uint64_t delim_cur = 0, delim_last = 0;
    uint32_t cls_hist = 0, col = 0;
    int w_len = 0;
    bool in_word = false, in_delim = false;

    void init(int mem_level = 0) {
        // mem_level=0: ~190MB (fast on 10MB), mem_level=1: ~550MB, mem_level=2: ~1.8GB (100MB!)
        int d = mem_level;
        o0.init(256, 1, 8192);
        o1.init(256 * 256, 8, 4096);
        o2.init();
        // NibbleBucket = 64 bytes (3 contexts per bucket)
        // 2^17 = 131K buckets = 8 MB (393K nibble contexts!)
        // 2^18 = 262K buckets = 16 MB (786K nibble contexts!)
        // 2^19 = 524K buckets = 32 MB (1.57M nibble contexts!)
        int b16 = 16 + d, b17 = 17 + d, b18 = 18 + d, b19 = 19 + d;
        t3.init(b17, 2);   t4.init(b18, 2);   t5.init(b18, 2);   t6.init(b18, 2);
        t7.init(b18, 2);   t9.init(b17, 2);   t12.init(b17, 2);  t16.init(b17, 2);
        tl2.init(b16, 2);  tl3.init(b17, 2);  tl4.init(b17, 2);  tl6.init(b17, 2);
        ts2.init(b16, 2);  ts31.init(b16, 2); ts42.init(b16, 2); ts32.init(b16, 2); ts41.init(b16, 2); ts421.init(b17, 2);
        tw0.init(b17, 2);  tw1.init(b18, 2);  tw2.init(b17, 2);  twe.init(b17, 2);
        tw3.init(b17, 2);  twd.init(b17, 2);  twb.init(b17, 2);  tstr.init(b17, 2);
        mm.init(mem_level);
        dc.init();

        for (int r = 0; r < N_REG; ++r) {
            for (int k = 0; k < K; ++k) L_ema[r][k] = 0.35;
            ridge[r].init(8192, 60.0, 0.80, 2);
            bma_final[r] = HmmBma<2>(0.002);
        }
        sse_g1.init(256, 1024, 16.0f);
        sse_g2.init(512, 1024, 24.0f);
        sse_g3.init(256, 2048, 32.0f);
        cal_r1.init(128, 1024, 8.0f);
        sse_r2.init(512, 1024, 24.0f);
        w_cur = w_prev = w_prev2 = we_cur = we_prev = delim_cur = delim_last = 0;
        cls_hist = 0; col = 0; w_len = 0; in_word = false; in_delim = false;
    }

    static inline uint8_t low(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }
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
            w_cur = w_cur * 131u + low(c);
            we_cur = we_cur * 131u + c;
            if (w_len < 64) w_len++;
            in_word = true;
            if (in_delim) delim_cur = delim_cur * 131u + low(c);
        } else {
            if (in_word) {
                w_prev2 = w_prev; w_prev = w_cur; w_cur = 0;
                we_prev = we_cur; we_cur = 0;
                w_len = 0; in_word = false;
            }
            bool is_ws = (c == ' ' || c == '\n' || c == '\t');
            bool is_d = !is_ws && !(c >= '0' && c <= '9');
            if (is_d) {
                if (!in_delim) { delim_cur = c; in_delim = true; }
                else {
                    delim_cur = delim_cur * 131u + c;
                    if (c == '>' || c == ';' || c == ']' || c == '}' || c == ')' || c == ':') {
                        delim_last = delim_cur; delim_cur = 0; in_delim = false;
                    }
                }
            } else if (is_ws && in_delim) { in_delim = false; delim_cur = 0; }
            w_cur = mix_c((uint64_t)c, delim_last);
            we_cur = w_cur;
        }
    }

    template <bool ENC>
    inline uint8_t code_byte(RangeEnc* enc, RangeDec* dec, const uint8_t* data, size_t pos, uint8_t target = 0) {
        const auto& fl = get_fluts();
        mm.start_byte(data, pos);

        auto gb = [&](int k) -> uint8_t { return pos >= (size_t)k ? data[pos - k] : 0; };
        uint8_t b1=gb(1), b2=gb(2), b3=gb(3), b4=gb(4), b5=gb(5), b6=gb(6), b7=gb(7), b8=gb(8), b9=gb(9);

        uint64_t h2 = ((uint64_t)b2 << 8) | b1;
        uint64_t h3 = (h2 << 8) | b3;
        uint64_t h4 = (h3 << 8) | b4;
        uint64_t h5 = (h4 << 8) | b5;
        uint64_t h6 = (h5 << 8) | b6;
        uint64_t h7 = (h6 << 8) | b7;
        uint64_t h9 = mix_c(h7, ((uint64_t)b8 << 8) | b9);
        uint64_t h12 = mix_c(h9, ((uint64_t)gb(10) << 16) | ((uint64_t)gb(11) << 8) | gb(12));
        uint64_t h16 = mix_c(h12, ((uint64_t)gb(13) << 24) | ((uint64_t)gb(14) << 16) | ((uint64_t)gb(15) << 8) | gb(16));

        uint64_t hl2 = ((uint64_t)low(b2) << 8) | low(b1);
        uint64_t hl3 = (hl2 << 8) | low(b3);
        uint64_t hl4 = (hl3 << 8) | low(b4);
        uint64_t hl6 = (hl4 << 16) | ((uint64_t)low(b5) << 8) | low(b6);

        uint64_t hs2 = b2, hs31 = ((uint64_t)b3<<8)|b1, hs42 = ((uint64_t)b4<<8)|b2;
        uint64_t hs32 = ((uint64_t)b3<<8)|b2, hs41 = ((uint64_t)b4<<8)|b1;
        uint64_t hs421 = ((uint64_t)b4<<16)|((uint64_t)b2<<8)|b1;

        uint64_t hw0 = mix_c(w_cur, (uint64_t)in_word);
        uint64_t hw1 = mix_c(w_prev, w_cur);
        uint64_t hw2 = mix_c(w_prev2, w_cur);
        uint64_t hwe = mix_c(we_prev, we_cur);
        uint64_t hw3 = mix_c(mix_c(w_prev2, w_prev), w_cur);
        uint64_t hwd = mix_c(delim_last, w_cur);
        uint64_t hwb = mix_c(w_prev, ((uint64_t)b1 << 2) | (in_word ? 1 : 0));
        uint64_t hstr = mix_c(((uint64_t)(cls_hist & 0xFFFFFFu) << 8) | b1, col < 4 ? col : (col < 16 ? 4 : (col < 64 ? 5 : 6)));

        int cls = std::min(3, byte_cls(b1));
        int c0 = 1;
        int sub_c0 = 1;
        for (int bpos = 0; bpos < 8; ++bpos) {
            int sm_c = (bpos >> 2); // 0 = upper nibble (bpos 0..3), 1 = lower nibble (bpos 4..7)!
            if (bpos == 0 || bpos == 4) {
                uint32_t nid = (bpos == 0) ? 0u : (uint32_t)(1u + (c0 & 15));
                sub_c0 = 1;
                t3.seek(h3, nid); t4.seek(h4, nid); t5.seek(h5, nid); t6.seek(h6, nid);
                t7.seek(h7, nid); t9.seek(h9, nid); t12.seek(h12, nid); t16.seek(h16, nid);
                tl2.seek(hl2, nid); tl3.seek(hl3, nid); tl4.seek(hl4, nid); tl6.seek(hl6, nid);
                ts2.seek(hs2, nid); ts31.seek(hs31, nid); ts42.seek(hs42, nid);
                ts32.seek(hs32, nid); ts41.seek(hs41, nid); ts421.seek(hs421, nid);
                tw0.seek(hw0, nid); tw1.seek(hw1, nid); tw2.seek(hw2, nid); twe.seek(hwe, nid);
                tw3.seek(hw3, nid); twd.seek(hwd, nid); twb.seek(hwb, nid); tstr.seek(hstr, nid);
            }

            uint32_t ps[K]; uint8_t st[K];
            ps[0]  = o0.query(c0, 0, st[0]);
            ps[1]  = o1.query((b1 << 8) | c0, bpos, st[1]);
            ps[2]  = o2.query((uint32_t)h2, c0, bpos, st[2]);
            ps[3]  = t3.query(sub_c0, sm_c, st[3]);
            ps[4]  = t4.query(sub_c0, sm_c, st[4]);
            ps[5]  = t5.query(sub_c0, sm_c, st[5]);
            ps[6]  = t6.query(sub_c0, sm_c, st[6]);
            ps[7]  = t7.query(sub_c0, sm_c, st[7]);
            ps[8]  = t9.query(sub_c0, sm_c, st[8]);
            ps[9]  = t12.query(sub_c0, sm_c, st[9]);
            ps[10] = t16.query(sub_c0, sm_c, st[10]);
            ps[11] = tl2.query(sub_c0, sm_c, st[11]);
            ps[12] = tl3.query(sub_c0, sm_c, st[12]);
            ps[13] = tl4.query(sub_c0, sm_c, st[13]);
            ps[14] = tl6.query(sub_c0, sm_c, st[14]);
            ps[15] = ts2.query(sub_c0, sm_c, st[15]);
            ps[16] = ts31.query(sub_c0, sm_c, st[16]);
            ps[17] = ts42.query(sub_c0, sm_c, st[17]);
            ps[18] = ts32.query(sub_c0, sm_c, st[18]);
            ps[19] = ts41.query(sub_c0, sm_c, st[19]);
            ps[20] = ts421.query(sub_c0, sm_c, st[20]);
            ps[21] = tw0.query(sub_c0, sm_c, st[21]);
            ps[22] = tw1.query(sub_c0, sm_c, st[22]);
            ps[23] = tw2.query(sub_c0, sm_c, st[23]);
            ps[24] = twe.query(sub_c0, sm_c, st[24]);
            ps[25] = tw3.query(sub_c0, sm_c, st[25]);
            ps[26] = twd.query(sub_c0, sm_c, st[26]);
            ps[27] = twb.query(sub_c0, sm_c, st[27]);
            ps[28] = tstr.query(sub_c0, sm_c, st[28]);
            int ml_b, mci1, mci2, mci3; uint8_t act1, act2;
            mm.get_probs(data, pos, c0, bpos, ps[29], ps[30], act1, act2, ml_b, mci1, mci2, mci3);
            st[29] = act1; st[30] = act2;
            int dci; uint8_t dc_act;
            ps[31] = dc.query(w_cur, w_len, c0, bpos, pos, dci, dc_act);
            st[31] = dc_act;

            float lg[K];
            for (int k = 0; k < K; ++k) lg[k] = st[k] ? fl.logit_u16[ps[k]] : 0.0f;

            int reg = (act1 ? 8 : 0) + bpos;
            int max_ord = st[10] ? 3 : st[8] ? 2 : st[5] ? 1 : 0;
            int ml_b4 = ml_b == 0 ? 0 : ml_b <= 3 ? 1 : ml_b <= 7 ? 2 : 3;

            // --- Combiner 1: Gibbs log-evidence posterior (fast LUT!) ---
            double mn = 1e9;
            for (int k = 0; k < K; ++k) if (st[k] && L_ema[reg][k] < mn) mn = L_ema[reg][k];
            float gsum = 0.0f, gw = 0.0f;
            for (int k = 0; k < K; ++k) if (st[k]) {
                float wk = fl.exp_neg(L_ema[reg][k] - mn);
                gsum += wk * lg[k];
                gw += wk;
            }
            uint32_t p_g0 = fl.sigmoid_u16(gw > 0.0f ? (gsum / gw) : 0.0f);

            int sg1 = (bpos * 4 + ml_b4) * 8 + (max_ord * 2 + (cls & 1));
            int bg1, fg1; uint32_t p_g1 = sse_g1.query(sg1, p_g0, bg1, fg1);
            int sg2 = (bpos * 64) + ((b1 >> 2) & 63);
            int bg2, fg2; uint32_t p_g2 = sse_g2.query(sg2, p_g1, bg2, fg2);
            int sg3 = (bpos * 4 + cls) * 8 + (cls_hist & 7);
            int bg3, fg3; uint32_t p_g3 = sse_g3.query(sg3, p_g2, bg3, fg3);

            // --- Combiner 2: Closed-form Ridge/WLS direct linear solve -> ScoreCal -> SSE ---
            float zr = ridge[reg].pred(lg);
            int sr1 = (bpos * 4 + ml_b4) * 4 + max_ord;
            int br1, fr1; uint32_t p_r1 = cal_r1.query(sr1, zr, br1, fr1);
            int sr2 = (bpos * 64) + ((b1 >> 2) & 63);
            int br2, fr2; uint32_t p_r2 = sse_r2.query(sr2, p_r1, br2, fr2);

            uint32_t pf[2] = { p_g3, p_r2 };
            uint32_t p_out = bma_final[reg].mix(pf);

            int bit;
            if constexpr (ENC) { bit = (target >> (7 - bpos)) & 1; enc->enc_bit(bit, p_out); }
            else { bit = dec->dec_bit(p_out); }

            // Fast log2 LUT for L_ema update!
            for (int k = 0; k < K; ++k) if (st[k]) {
                double pr = (double)(bit ? ps[k] : (65536u - ps[k])) * (1.0 / 65536.0);
                double ls = -std::log2(pr > 1e-9 ? pr : 1e-9);
                L_ema[reg][k] = L_ema[reg][k] * 0.999 + ls * 0.001;
            }
            float pgf = (float)p_g0 * (1.0f / 65536.0f);
            float wt = 0.25f + 3.0f * pgf * (1.0f - pgf);
            ridge[reg].add(lg, bit ? 1.0f : -1.0f, wt);

            bma_final[reg].update(bit, pf);
            sse_g1.update(sg1, bg1, fg1, bit);
            sse_g2.update(sg2, bg2, fg2, bit);
            sse_g3.update(sg3, bg3, fg3, bit);
            cal_r1.update(sr1, br1, fr1, bit);
            sse_r2.update(sr2, br2, fr2, bit);

            o0.update(c0, 0, st[0], bit);
            o1.update((b1 << 8) | c0, bpos, st[1], bit);
            o2.update((uint32_t)h2, c0, bpos, st[2], bit);
            t3.update(sm_c, bit); t4.update(sm_c, bit); t5.update(sm_c, bit); t6.update(sm_c, bit);
            t7.update(sm_c, bit); t9.update(sm_c, bit); t12.update(sm_c, bit); t16.update(sm_c, bit);
            tl2.update(sm_c, bit); tl3.update(sm_c, bit); tl4.update(sm_c, bit); tl6.update(sm_c, bit);
            ts2.update(sm_c, bit); ts31.update(sm_c, bit); ts42.update(sm_c, bit);
            ts32.update(sm_c, bit); ts41.update(sm_c, bit); ts421.update(sm_c, bit);
            tw0.update(sm_c, bit); tw1.update(sm_c, bit); tw2.update(sm_c, bit); twe.update(sm_c, bit);
            tw3.update(sm_c, bit); twd.update(sm_c, bit); twb.update(sm_c, bit); tstr.update(sm_c, bit);
            mm.update(bit, mci1, mci2, mci3, act1);
            dc.update(w_cur, c0, bit, dci, dc_act, pos);

            c0 = (c0 << 1) | bit;
            sub_c0 = (sub_c0 << 1) | bit;
        }
        uint8_t byte_val = (uint8_t)(c0 & 255);
        finish_byte(byte_val);
        return byte_val;
    }
};

inline std::vector<uint8_t> encode(const std::vector<uint8_t>& input, int mem_level = 0) {
    RangeEnc rc; rc.enc_u32((uint32_t)input.size());
    rc.enc_raw_bits((uint32_t)mem_level, 4);
    if (!input.empty()) {
        auto m = std::make_unique<Model>(); m->init(mem_level);
        for (size_t i = 0; i < input.size(); ++i) m->code_byte<true>(&rc, nullptr, input.data(), i, input[i]);
    }
    rc.finish(); return rc.out;
}
inline std::vector<uint8_t> decode(const uint8_t* data, size_t sz) {
    RangeDec rc; rc.init(data, sz); uint32_t n = rc.dec_u32();
    int mem_level = (int)rc.dec_raw_bits(4);
    std::vector<uint8_t> out(n);
    if (n > 0) {
        auto m = std::make_unique<Model>(); m->init(mem_level);
        for (size_t i = 0; i < n; ++i) out[i] = m->code_byte<false>(nullptr, &rc, out.data(), i, 0);
    }
    return out;
}

} // namespace cm_v4
