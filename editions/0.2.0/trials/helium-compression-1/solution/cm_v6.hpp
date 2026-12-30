#pragma once
#include "common.hpp"
#include "cm_bma_v2.hpp"
#include "cm_v4.hpp"
#include "ppm_v2.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <memory>

namespace cm_v6 {

using cm_bma_v2::get_st;
using cm_bma_v2::hash64;
using cm_bma_v2::mix_c;
using cm_v4::NibbleHash;
using cm_v4::DirectO2;
using cm_v4::FastSSE;
using cm_v4::FastScoreCal;

// Multi-temperature Gibbs LUTs (T=0.10, T=0.22, T=0.40) + fast log2/logit/asinh/sigmoid!
struct V6Luts {
    static constexpr int EXP_N = 4096;
    float exp_t1[EXP_N]; // T=0.10
    float exp_t2[EXP_N]; // T=0.20
    float exp_t3[EXP_N]; // T=0.40
    float log2_u16[65536];
    float logit_u16[65536];
    float asinh_u16[65536];
    float sig_f[8192];
    uint16_t sig_u16[8192];

    V6Luts() {
        for (int i = 0; i < EXP_N; ++i) {
            double dl = (double)i * (4.0 / (EXP_N - 1));
            exp_t1[i] = (float)std::exp(-dl / 0.10);
            exp_t2[i] = (float)std::exp(-dl / 0.20);
            exp_t3[i] = (float)std::exp(-dl / 0.40);
        }
        for (int i = 0; i < 65536; ++i) {
            double p = (double)(i < 1 ? 1 : (i > 65535 ? 65535 : i)) / 65536.0;
            log2_u16[i] = (float)(-std::log2(p));
            double lg = std::log(p / (1.0 - p));
            logit_u16[i] = (float)lg;
            asinh_u16[i] = (float)(std::asinh(lg * 0.5));
        }
        for (int i = 0; i < 8192; ++i) {
            double z = -12.0 + 24.0 * ((double)i / 8191.0);
            double p = 1.0 / (1.0 + std::exp(-z));
            sig_f[i] = (float)p;
            int v = (int)(p * 65536.0 + 0.5);
            sig_u16[i] = (uint16_t)(v < 1 ? 1 : (v >= 65535 ? 65535 : v));
        }
    }
    inline float e1(double dl) const { return dl <= 0 ? 1.f : (dl >= 4 ? 0.f : exp_t1[(int)(dl * ((EXP_N - 1) / 4.0))]); }
    inline float e2(double dl) const { return dl <= 0 ? 1.f : (dl >= 4 ? 0.f : exp_t2[(int)(dl * ((EXP_N - 1) / 4.0))]); }
    inline float e3(double dl) const { return dl <= 0 ? 1.f : (dl >= 4 ? 0.f : exp_t3[(int)(dl * ((EXP_N - 1) / 4.0))]); }
    inline uint16_t sig(float z) const {
        if (z <= -12.0f) return 1; if (z >= 12.0f) return 65535;
        return sig_u16[(int)((z + 12.0f) * (8191.0f / 24.0f) + 0.5f)];
    }
    inline float sig_fl(float z) const {
        if (z <= -12.0f) return 1.5e-5f; if (z >= 12.0f) return 1.0f - 1.5e-5f;
        return sig_f[(int)((z + 12.0f) * (8191.0f / 24.0f) + 0.5f)];
    }
};

static inline const V6Luts& get_v6luts() { static const V6Luts l; return l; }

// Improved MatchModelV6: case-sensitive (orders 4, 8, 12) + case-insensitive (order 6) with clean case context!
struct MatchModelV6 {
    std::vector<int32_t> ht4, ht8, ht12, htl6;
    uint32_t m4 = 0, m8 = 0, m12 = 0, ml6 = 0;
    int32_t mp = -1, ml = 0, mp2 = -1, ml2 = 0, mp3 = -1, ml3 = 0;
    int32_t mlp = -1, mll = 0;
    std::vector<FastBinCnt> cnt1, cnt2, cnt3, cnt_ci;

    static inline uint8_t low(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }

    void init(int mem_level = 0) {
        int d = mem_level;
        ht4.assign((size_t)1 << (21 + d), -1);  m4  = (((uint32_t)1 << (21 + d)) - 1u) & ~7u;
        ht8.assign((size_t)1 << (20 + d), -1);  m8  = (((uint32_t)1 << (20 + d)) - 1u) & ~3u;
        ht12.assign((size_t)1 << (19 + d), -1); m12 = (((uint32_t)1 << (19 + d)) - 1u) & ~3u;
        htl6.assign((size_t)1 << (20 + d), -1); ml6 = (((uint32_t)1 << (20 + d)) - 1u) & ~3u;
        cnt1.resize(16 * 8 * 2 * 4);
        cnt2.resize(16 * 4 * 8 * 2);
        cnt3.resize(16 * 4 * 8 * 2);
        cnt_ci.resize(16 * 4 * 8 * 2); // (lb16, pcls4, bpos, pbit)
        mp = mp2 = mp3 = mlp = -1; ml = ml2 = ml3 = mll = 0;
    }

    inline void add_cand(int32_t p, int l) {
        if (p == mp || p == mp2 || p == mp3) return;
        if (l > ml) { mp3 = mp2; ml3 = ml2; mp2 = mp; ml2 = ml; mp = p; ml = l; }
        else if (l > ml2) { mp3 = mp2; ml3 = ml2; mp2 = p; ml2 = l; }
        else if (l > ml3) { mp3 = p; ml3 = l; }
    }

    inline void start_byte(const uint8_t* data, size_t pos) {
        if (mp >= 0)  { if (pos > 0 && data[mp] == data[pos - 1])  { mp++;  ml++;  } else { mp = -1;  ml = 0;  } }
        if (mp2 >= 0) { if (pos > 0 && data[mp2] == data[pos - 1]) { mp2++; ml2++; } else { mp2 = -1; ml2 = 0; } }
        if (mp3 >= 0) { if (pos > 0 && data[mp3] == data[pos - 1]) { mp3++; ml3++; } else { mp3 = -1; ml3 = 0; } }
        if (mlp >= 0) { if (pos > 0 && low(data[mlp]) == low(data[pos - 1])) { mlp++; mll++; } else { mlp = -1; mll = 0; } }
        if (mp < 0 && mp2 >= 0)  { mp = mp2; ml = ml2; mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }
        if (mp2 < 0 && mp3 >= 0) { mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }

        uint64_t h = 0xcbf29ce484222325ULL;
        auto probe = [&](std::vector<int32_t>& ht, uint32_t mask, int ord, int ways, uint64_t hv) {
            uint32_t b = (uint32_t)hash64(hv) & mask;
            if (ml < 64) {
                for (int k = 0; k < ways; ++k) {
                    int32_t p = ht[b + k];
                    if (p < 0 || (size_t)p >= pos || p < ord) continue;
                    if (data[p - 1] != data[pos - 1] || data[p - 2] != data[pos - 2]) continue;
                    int l = 2;
                    while (l < 512 && l < p && (size_t)l < pos && data[p - 1 - l] == data[pos - 1 - l]) l++;
                    if (l >= 4) add_cand(p, l);
                }
            }
            for (int k = ways - 1; k > 0; --k) ht[b + k] = ht[b + k - 1];
            ht[b] = (int32_t)pos;
        };
        if (pos >= 4) { for (int k = 1; k <= 4; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht4, m4, 4, 8, h); }
        if (pos >= 8) { for (int k = 5; k <= 8; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht8, m8, 8, 4, h); }
        if (pos >= 12){ for (int k = 9; k <= 12;++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht12, m12, 12, 4, h); }
        if (pos >= 6) {
            uint64_t hl = 0xcbf29ce484222325ULL;
            for (int k = 1; k <= 6; ++k) hl = (hl ^ low(data[pos - k])) * 0x100000001b3ULL;
            uint32_t b = (uint32_t)hash64(hl) & ml6;
            if (mll < 48) {
                for (int k = 0; k < 4; ++k) {
                    int32_t p = htl6[b + k];
                    if (p < 0 || (size_t)p >= pos || p < 6 || p == mp) continue;
                    if (low(data[p - 1]) != low(data[pos - 1]) || low(data[p - 2]) != low(data[pos - 2])) continue;
                    int l = 2;
                    while (l < 128 && l < p && (size_t)l < pos && low(data[p - 1 - l]) == low(data[pos - 1 - l])) l++;
                    if (l >= 6 && l > mll) { mlp = p; mll = l; }
                }
            }
            for (int k = 3; k > 0; --k) htl6[b + k] = htl6[b + k - 1];
            htl6[b] = (int32_t)pos;
        }
    }

    static inline int lb16(int l) {
        return l == 0 ? 0 : l < 4 ? 1 : l < 5 ? 2 : l < 6 ? 3 : l < 8 ? 4 : l < 10 ? 5 :
               l < 13 ? 6 : l < 16 ? 7 : l < 21 ? 8 : l < 28 ? 9 : l < 38 ? 10 : l < 52 ? 11 :
               l < 72 ? 12 : l < 100 ? 13 : l < 150 ? 14 : 15;
    }

    inline void get_probs(const uint8_t* data, size_t pos, int c0, int bpos,
                          uint32_t& p1, uint32_t& p2, uint32_t& pci,
                          uint8_t& act1, uint8_t& act2, uint8_t& act_ci,
                          int& out_mlb, int& ci1, int& ci2, int& ci3, int& cici) const {
        out_mlb = lb16(ml); act1 = act2 = act_ci = 0; ci1 = ci2 = ci3 = cici = 0;
        p1 = p2 = pci = 32768u;
        int sh = 8 - bpos, pmask = (1 << bpos) - 1;
        uint8_t prev = pos > 0 ? data[pos - 1] : 0;
        int pcls = (prev == ' ' || prev == '\n') ? 0 : (prev >= 'a' && prev <= 'z') ? 1 : (prev >= 'A' && prev <= 'Z') ? 2 : 3;
        if (mp >= 0 && ml >= 4) {
            uint8_t mb = data[mp];
            if (bpos == 0 || (mb >> sh) == (c0 & pmask)) {
                int pbit = (mb >> (7 - bpos)) & 1;
                int agree = 0;
                bool m2p = (mp2 >= 0 && ml2 >= 4 && (bpos == 0 || (data[mp2] >> sh) == (c0 & pmask)));
                bool m3p = (mp3 >= 0 && ml3 >= 4 && (bpos == 0 || (data[mp3] >> sh) == (c0 & pmask)));
                if (m2p) { if (((data[mp2] >> (7 - bpos)) & 1) == pbit) agree++; else agree = 3; }
                if (m3p && agree < 3 && ((data[mp3] >> (7 - bpos)) & 1) == pbit) agree++;
                ci1 = ((out_mlb * 8 + bpos) * 2 + pbit) * 4 + agree;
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
                p2 = cnt2[((lb16(ml2) * 4) * 8 + bpos) * 2 + pbit].prob1();
                act2 = 1;
            }
        }
        if (mlp >= 0 && mll >= 6) {
            uint8_t mbc = data[mlp];
            // For bpos != 2 (case bit), compare lowercase prefix; for bpos == 2, still track conditioned on pcls!
            if (bpos == 0 || (mbc >> sh) == (c0 & pmask)) {
                int pbit = (mbc >> (7 - bpos)) & 1;
                cici = ((lb16(mll) * 4 + pcls) * 8 + bpos) * 2 + pbit;
                pci = cnt_ci[cici].prob1();
                act_ci = 1;
            }
        }
    }

    inline void update(int bit, int ci1, int ci2, int ci3, int cici, uint8_t act1, uint8_t act_ci) {
        if (act1) { cnt1[ci1].update(bit, 4096); cnt2[ci2].update(bit, 4096); cnt3[ci3].update(bit, 4096); }
        if (act_ci) cnt_ci[cici].update(bit, 4096);
    }
};

// ============================================================================
// CM-V6: Faster & Sharper!
//   - Byte-level PPM-D Order 0..8 (full exclusion + update exclusion!)
//   - Multi-temp Gibbs (T=0.10, 0.20, 0.40) ALL calibrated with FastSSE!
//   - Single fast Closed-Form Ridge on asinh(logit/2) (stride=4 after warmup!)
//   - Fixed Case-insensitive Match + Pure Word + Delim + Prev-Line-Col + Cache
//   - 100% ZERO neural networks, ZERO gradient descent, ZERO hardcoded data!
// ============================================================================
struct Model {
    static constexpr int K = 32;

    cm_bma_v2::DirectState o0, o1;
    DirectO2 o2;
    NibbleHash t3, t4, t5, t6, t7, t9, t12, t16;
    NibbleHash tl2, tl3, tl4, tl6;
    NibbleHash ts31, ts42, ts421;
    NibbleHash tw0, tw1, tw2, twe, tw3, twd, twpd;
    NibbleHash trec, tstr;
    ppm_v2::PpmByteExpert ppm;
    MatchModelV6 mm;
    cm_v4::FastDocCache dc;

    static constexpr int N_REG = 32; // ml_b4 * 8 + bpos
    double L_ema[N_REG][K];
    cm_v4::FastRidge<K> ridge_as[N_REG];

    // Separate calibrated heads for T1(0.10), T2(0.20), T3(0.40), and Ridge!
    FastSSE sse_t1, sse_t2a, sse_t2b, sse_t2c, sse_t3;
    FastScoreCal cal_ra;
    FastSSE sse_ra;
    HmmBma<4> bma_final[N_REG];

    uint64_t w_cur = 0, w_prev = 0, w_prev2 = 0;
    uint64_t we_cur = 0, we_prev = 0;
    uint64_t delim_cur = 0, delim_last = 0;
    uint32_t cls_hist = 0, col = 0;
    int32_t prev_nl_pos = -1, cur_nl_pos = -1;
    int w_len = 0;
    bool in_word = false, in_delim = false;
    uint8_t prev_b_for_word = 0;

    void init(int mem_level = 0) {
        int d = mem_level;
        o0.init(256, 1, 8192);
        o1.init(256 * 256, 8, 4096);
        o2.init();
        int b16 = 16 + d, b17 = 17 + d, b18 = 18 + d;
        t3.init(b17, 2);  t4.init(b18, 2);  t5.init(b18, 2);  t6.init(b18, 2);
        t7.init(b18, 2);  t9.init(b17, 2);  t12.init(b17, 2); t16.init(b17, 2);
        tl2.init(b16, 2); tl3.init(b17, 2); tl4.init(b17, 2); tl6.init(b17, 2);
        ts31.init(b16, 2); ts42.init(b16, 2); ts421.init(b17, 2);
        tw0.init(b17, 2); tw1.init(b18, 2); tw2.init(b17, 2); twe.init(b17, 2);
        tw3.init(b17, 2); twd.init(b17, 2); twpd.init(b17, 2);
        trec.init(b16, 2); tstr.init(b17, 2);
        ppm.init(mem_level);
        mm.init(mem_level);
        dc.init();

        for (int r = 0; r < N_REG; ++r) {
            for (int k = 0; k < K; ++k) L_ema[r][k] = 0.35;
            ridge_as[r].init(8192, 45.0, 0.80, 4); // stride 4 => 2x faster Ridge!
            bma_final[r] = HmmBma<4>(0.002);
        }
        sse_t1.init(512, 1024, 20.0f);
        sse_t2a.init(256, 1024, 16.0f);
        sse_t2b.init(512, 1024, 24.0f);
        sse_t2c.init(256, 2048, 32.0f);
        sse_t3.init(512, 1024, 20.0f);
        cal_ra.init(128, 1024, 6.0f);
        sse_ra.init(512, 1024, 24.0f);

        w_cur = w_prev = w_prev2 = we_cur = we_prev = delim_cur = delim_last = 0;
        cls_hist = 0; col = 0; prev_nl_pos = cur_nl_pos = -1; w_len = 0;
        in_word = false; in_delim = false; prev_b_for_word = 0;
    }

    static inline uint8_t low(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }
    static inline int byte_cls(uint8_t c) {
        if (c == ' ' || c == '\n' || c == '\t') return 0;
        if (c >= 'a' && c <= 'z') return 1;
        if (c >= 'A' && c <= 'Z') return 2;
        if (c >= '0' && c <= '9') return 3;
        return 4;
    }

    inline void finish_byte(uint8_t c, size_t pos) {
        if (c == '\n') { prev_nl_pos = cur_nl_pos; cur_nl_pos = (int32_t)pos; col = 0; }
        else if (col < 255) col++;
        cls_hist = (cls_hist << 3) | (uint32_t)byte_cls(c);
        bool is_a = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (is_a) {
            if (!in_word) { w_cur = 0; we_cur = 0; w_len = 0; in_word = true; }
            w_cur = w_cur * 131u + low(c);
            we_cur = we_cur * 131u + c;
            if (w_len < 64) w_len++;
            if (in_delim) delim_cur = delim_cur * 131u + low(c);
        } else {
            if (in_word) {
                w_prev2 = w_prev; w_prev = w_cur; w_cur = 0;
                we_prev = we_cur; we_cur = 0;
                w_len = 0; in_word = false;
            }
            prev_b_for_word = c;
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
        }
    }

    template <bool ENC>
    inline uint8_t code_byte(RangeEnc* enc, RangeDec* dec, const uint8_t* data, size_t pos, uint8_t target = 0) {
        const auto& fl = get_v6luts();
        mm.start_byte(data, pos);
        int ppm_bo = 0;
        ppm.prepare_byte(data, pos, ppm_bo);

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

        uint64_t hs31 = ((uint64_t)b3<<8)|b1;
        uint64_t hs42 = ((uint64_t)b4<<8)|b2;
        uint64_t hs421 = ((uint64_t)b4<<16)|((uint64_t)b2<<8)|b1;

        uint64_t wtok = in_word ? w_cur : ((uint64_t)prev_b_for_word ^ 0xA5A5A5A5u);
        uint64_t hw0 = mix_c(wtok, (uint64_t)(in_word ? (1 + (w_len < 8 ? w_len : 8)) : 0));
        uint64_t hw1 = mix_c(w_prev, wtok);
        uint64_t hw2 = mix_c(w_prev2, wtok);
        uint64_t hwe = mix_c(we_prev, in_word ? we_cur : (uint64_t)prev_b_for_word);
        uint64_t hw3 = mix_c(mix_c(w_prev2, w_prev), wtok);
        uint64_t hwd = mix_c(delim_last, wtok);
        int col_b = col < 4 ? (int)col : (col < 16 ? 4 : (col < 64 ? 5 : 6));
        uint64_t hwpd = mix_c(delim_last, ((uint64_t)b1 << 4) | (uint64_t)col_b);
        uint8_t pl_b = 0;
        if (prev_nl_pos >= 0 && prev_nl_pos + 1 + (int32_t)col < cur_nl_pos) pl_b = data[prev_nl_pos + 1 + (int32_t)col];
        uint64_t hrec = mix_c(((uint64_t)pl_b << 8) | b1, (uint64_t)col_b);
        uint64_t hstr = mix_c(((uint64_t)(cls_hist & 0xFFFFFFu) << 8) | b1, (uint64_t)col_b);

        int cls = std::min(3, byte_cls(b1));
        int c0 = 1, sub_c0 = 1;
        for (int bpos = 0; bpos < 8; ++bpos) {
            int sm_c = (bpos >> 2);
            if (bpos == 0 || bpos == 4) {
                uint32_t nid = (bpos == 0) ? 0u : (uint32_t)(1u + (c0 & 15));
                sub_c0 = 1;
                t3.seek(h3, nid); t4.seek(h4, nid); t5.seek(h5, nid); t6.seek(h6, nid);
                t7.seek(h7, nid); t9.seek(h9, nid); t12.seek(h12, nid); t16.seek(h16, nid);
                tl2.seek(hl2, nid); tl3.seek(hl3, nid); tl4.seek(hl4, nid); tl6.seek(hl6, nid);
                ts31.seek(hs31, nid); ts42.seek(hs42, nid); ts421.seek(hs421, nid);
                tw0.seek(hw0, nid); tw1.seek(hw1, nid); tw2.seek(hw2, nid); twe.seek(hwe, nid);
                tw3.seek(hw3, nid); twd.seek(hwd, nid); twpd.seek(hwpd, nid);
                trec.seek(hrec, nid); tstr.seek(hstr, nid);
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
            ps[15] = ts31.query(sub_c0, sm_c, st[15]);
            ps[16] = ts42.query(sub_c0, sm_c, st[16]);
            ps[17] = ts421.query(sub_c0, sm_c, st[17]);
            ps[18] = tw0.query(sub_c0, sm_c, st[18]);
            ps[19] = tw1.query(sub_c0, sm_c, st[19]);
            ps[20] = tw2.query(sub_c0, sm_c, st[20]);
            ps[21] = twe.query(sub_c0, sm_c, st[21]);
            ps[22] = tw3.query(sub_c0, sm_c, st[22]);
            ps[23] = twd.query(sub_c0, sm_c, st[23]);
            ps[24] = twpd.query(sub_c0, sm_c, st[24]);
            ps[25] = trec.query(sub_c0, sm_c, st[25]);
            ps[26] = tstr.query(sub_c0, sm_c, st[26]);
            ps[27] = ppm.get_bit_prob(c0, bpos); st[27] = (pos > 0) ? 1 : 0;
            int ml_b, mci1, mci2, mci3, cici; uint8_t act1, act2, act_ci;
            mm.get_probs(data, pos, c0, bpos, ps[28], ps[29], ps[30], act1, act2, act_ci, ml_b, mci1, mci2, mci3, cici);
            st[28] = act1; st[29] = act2; st[30] = act_ci;
            int dci; uint8_t dca;
            ps[31] = dc.query(w_cur, w_len, c0, bpos, pos, dci, dca);
            st[31] = dca;

            float lg[K], xa[K];
            for (int k = 0; k < K; ++k) {
                if (st[k]) { lg[k] = fl.logit_u16[ps[k]]; xa[k] = fl.asinh_u16[ps[k]]; }
                else { lg[k] = xa[k] = 0.0f; }
            }

            int ml_b4 = !act1 ? 0 : (ml_b <= 3 ? 1 : (ml_b <= 7 ? 2 : 3));
            int reg = (ml_b4 << 3) | bpos;
            int max_ord = st[10] ? 3 : st[8] ? 2 : st[5] ? 1 : 0;

            double mn = 1e9;
            for (int k = 0; k < K; ++k) if (st[k] && L_ema[reg][k] < mn) mn = L_ema[reg][k];
            float gs1 = 0, gw1 = 0, gs2 = 0, gw2 = 0, gs3 = 0, gw3 = 0;
            for (int k = 0; k < K; ++k) if (st[k]) {
                double dl = L_ema[reg][k] - mn;
                float w1 = fl.e1(dl), w2 = fl.e2(dl), w3 = fl.e3(dl);
                gs1 += w1 * lg[k]; gw1 += w1;
                gs2 += w2 * lg[k]; gw2 += w2;
                gs3 += w3 * lg[k]; gw3 += w3;
            }
            uint32_t pt1_0 = fl.sig(gw1 > 0 ? gs1 / gw1 : 0);
            uint32_t pt2_0 = fl.sig(gw2 > 0 ? gs2 / gw2 : 0);
            uint32_t pt3_0 = fl.sig(gw3 > 0 ? gs3 / gw3 : 0);

            int so1 = (bpos * 64) + ((b1 >> 2) & 63);
            int bt1, ft1; uint32_t pt1 = sse_t1.query(so1, pt1_0, bt1, ft1);
            int sg1 = (bpos * 4 + ml_b4) * 8 + (ppm_bo >= 6 ? 6 : ppm_bo >= 4 ? 4 : ppm_bo >= 2 ? 2 : 0) + (cls & 1);
            int b2a, f2a; uint32_t pt2a = sse_t2a.query(sg1, pt2_0, b2a, f2a);
            int b2b, f2b; uint32_t pt2b = sse_t2b.query(so1, pt2a, b2b, f2b);
            int sg3 = (bpos * 4 + cls) * 8 + (cls_hist & 7);
            int b2c, f2c; uint32_t pt2c = sse_t2c.query(sg3, pt2b, b2c, f2c);
            int bt3, ft3; uint32_t pt3 = sse_t3.query(so1, pt3_0, bt3, ft3);

            float za = ridge_as[reg].pred(xa);
            int sra = (bpos * 4 + ml_b4) * 4 + max_ord;
            int bra, fra; uint32_t pra1 = cal_ra.query(sra, za, bra, fra);
            int bra2, fra2; uint32_t pra2 = sse_ra.query(so1, pra1, bra2, fra2);

            uint32_t pf[4] = { pt1, pt2c, pt3, pra2 };
            uint32_t p_out = bma_final[reg].mix(pf);

            int bit;
            if constexpr (ENC) { bit = (target >> (7 - bpos)) & 1; enc->enc_bit(bit, p_out); }
            else { bit = dec->dec_bit(p_out); }

            for (int k = 0; k < K; ++k) if (st[k]) {
                uint32_t pk = bit ? ps[k] : (65536u - ps[k]);
                double ls = (double)fl.log2_u16[pk > 65535 ? 65535 : pk];
                L_ema[reg][k] = L_ema[reg][k] * 0.999 + ls * 0.001;
            }
            float pgf = (float)pt2_0 * (1.0f / 65536.0f);
            ridge_as[reg].add(xa, bit ? 1.0f : -1.0f, 0.25f + 3.0f * pgf * (1.0f - pgf));

            bma_final[reg].update(bit, pf);
            sse_t1.update(so1, bt1, ft1, bit);
            sse_t2a.update(sg1, b2a, f2a, bit);
            sse_t2b.update(so1, b2b, f2b, bit);
            sse_t2c.update(sg3, b2c, f2c, bit);
            sse_t3.update(so1, bt3, ft3, bit);
            cal_ra.update(sra, bra, fra, bit);
            sse_ra.update(so1, bra2, fra2, bit);

            o0.update(c0, 0, st[0], bit);
            o1.update((b1 << 8) | c0, bpos, st[1], bit);
            o2.update((uint32_t)h2, c0, bpos, st[2], bit);
            t3.update(sm_c, bit); t4.update(sm_c, bit); t5.update(sm_c, bit); t6.update(sm_c, bit);
            t7.update(sm_c, bit); t9.update(sm_c, bit); t12.update(sm_c, bit); t16.update(sm_c, bit);
            tl2.update(sm_c, bit); tl3.update(sm_c, bit); tl4.update(sm_c, bit); tl6.update(sm_c, bit);
            ts31.update(sm_c, bit); ts42.update(sm_c, bit); ts421.update(sm_c, bit);
            tw0.update(sm_c, bit); tw1.update(sm_c, bit); tw2.update(sm_c, bit); twe.update(sm_c, bit);
            tw3.update(sm_c, bit); twd.update(sm_c, bit); twpd.update(sm_c, bit);
            trec.update(sm_c, bit); tstr.update(sm_c, bit);
            mm.update(bit, mci1, mci2, mci3, cici, act1, act_ci);
            dc.update(w_cur, c0, bit, dci, dca, pos);

            c0 = (c0 << 1) | bit;
            sub_c0 = (sub_c0 << 1) | bit;
        }
        uint8_t byte_val = (uint8_t)(c0 & 255);
        ppm.update_byte(data, pos, byte_val);
        finish_byte(byte_val, pos);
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

} // namespace cm_v6
