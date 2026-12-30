#pragma once
#include "common.hpp"
#include "cm_bma_v2.hpp"
#include "cm_v4.hpp"
#include "cm_v6.hpp"
#include "ppm_v2.hpp"
#include "tok_experts.hpp"
#include "xwrt_cm.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <memory>

namespace cm_v8 {

using cm_bma_v2::get_st;
using cm_bma_v2::hash64;
using cm_bma_v2::mix_c;
using cm_v4::NibbleHash;
using cm_v4::DirectO2;
using cm_v4::FastSSE;
using cm_v4::FastScoreCal;
using cm_v6::get_v6luts;

// Lowered min_len (2 bytes in XWRT mode!) MatchModelV8!
// Because 2 bytes in XWRT = 4-12 raw characters (1-2 full words!).
struct MatchModelV8 {
    std::vector<int32_t> ht2, ht4, ht8, ht12;
    uint32_t m2 = 0, m4 = 0, m8 = 0, m12 = 0;
    int32_t mp = -1, ml = 0, mp2 = -1, ml2 = 0, mp3 = -1, ml3 = 0;
    std::vector<FastBinCnt> cnt1, cnt2, cnt3;
    int min_ml = 2;

    void init(bool xwrt_mode, int mem_level = 0) {
        min_ml = xwrt_mode ? 2 : 4;
        int d = mem_level;
        ht2.assign((size_t)1 << (18 + d), -1);  m2  = (((uint32_t)1 << (18 + d)) - 1u) & ~7u; // 8-way 2-byte/3-byte match!
        ht4.assign((size_t)1 << (21 + d), -1);  m4  = (((uint32_t)1 << (21 + d)) - 1u) & ~7u;
        ht8.assign((size_t)1 << (20 + d), -1);  m8  = (((uint32_t)1 << (20 + d)) - 1u) & ~3u;
        ht12.assign((size_t)1 << (19 + d), -1); m12 = (((uint32_t)1 << (19 + d)) - 1u) & ~3u;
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
        if (mp >= 0)  { if (pos > 0 && data[mp] == data[pos - 1])  { mp++;  ml++;  } else { mp = -1;  ml = 0;  } }
        if (mp2 >= 0) { if (pos > 0 && data[mp2] == data[pos - 1]) { mp2++; ml2++; } else { mp2 = -1; ml2 = 0; } }
        if (mp3 >= 0) { if (pos > 0 && data[mp3] == data[pos - 1]) { mp3++; ml3++; } else { mp3 = -1; ml3 = 0; } }
        if (mp < 0 && mp2 >= 0)  { mp = mp2; ml = ml2; mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }
        if (mp2 < 0 && mp3 >= 0) { mp2 = mp3; ml2 = ml3; mp3 = -1; ml3 = 0; }

        uint64_t h = 0xcbf29ce484222325ULL;
        auto probe = [&](std::vector<int32_t>& ht, uint32_t mask, int ord, int ways, uint64_t hv, int req) {
            uint32_t b = (uint32_t)hash64(hv) & mask;
            if (ml < 64) {
                for (int k = 0; k < ways; ++k) {
                    int32_t p = ht[b + k];
                    if (p < 0 || (size_t)p >= pos || p < ord) continue;
                    if (data[p - 1] != data[pos - 1] || data[p - 2] != data[pos - 2]) continue;
                    int l = 2;
                    while (l < 512 && l < p && (size_t)l < pos && data[p - 1 - l] == data[pos - 1 - l]) l++;
                    if (l >= req) add_cand(p, l);
                }
            }
            for (int k = ways - 1; k > 0; --k) ht[b + k] = ht[b + k - 1];
            ht[b] = (int32_t)pos;
        };
        if (pos >= 2) {
            uint64_t h2 = ((uint64_t)data[pos - 2] << 8) | data[pos - 1];
            if (min_ml <= 2) probe(ht2, m2, 2, 8, h2 + 0x9e3779b9u, 3); // catch >=3B XWRT matches!
        }
        if (pos >= 4) { for (int k = 1; k <= 4; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht4, m4, 4, 8, h, min_ml == 2 ? 3 : 4); }
        if (pos >= 8) { for (int k = 5; k <= 8; ++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht8, m8, 8, 4, h, 4); }
        if (pos >= 12){ for (int k = 9; k <= 12;++k) h = (h ^ data[pos - k]) * 0x100000001b3ULL; probe(ht12, m12, 12, 4, h, 4); }
    }

    static inline int lb16(int l) {
        return l == 0 ? 0 : l < 3 ? 1 : l < 4 ? 2 : l < 5 ? 3 : l < 6 ? 4 : l < 8 ? 5 :
               l < 10 ? 6 : l < 13 ? 7 : l < 16 ? 8 : l < 21 ? 9 : l < 28 ? 10 : l < 38 ? 11 :
               l < 52 ? 12 : l < 72 ? 13 : l < 100 ? 14 : 15;
    }

    inline void get_probs(const uint8_t* data, size_t pos, int c0, int bpos,
                          uint32_t& p1, uint32_t& p2, uint8_t& act1, uint8_t& act2,
                          int& out_mlb, int& ci1, int& ci2, int& ci3) const {
        out_mlb = lb16(ml); act1 = act2 = 0; ci1 = ci2 = ci3 = 0;
        p1 = p2 = 32768u;
        int sh = 8 - bpos, pmask = (1 << bpos) - 1;
        uint8_t prev = pos > 0 ? data[pos - 1] : 0;
        int pcls = (prev == ' ' || prev == '\n') ? 0 : (prev >= 'a' && prev <= 'z') ? 1 : (prev >= 0x80) ? 2 : 3;
        if (mp >= 0 && ml >= min_ml) {
            uint8_t mb = data[mp];
            if (bpos == 0 || (mb >> sh) == (c0 & pmask)) {
                int pbit = (mb >> (7 - bpos)) & 1;
                int agree = 0;
                bool m2p = (mp2 >= 0 && ml2 >= min_ml && (bpos == 0 || (data[mp2] >> sh) == (c0 & pmask)));
                bool m3p = (mp3 >= 0 && ml3 >= min_ml && (bpos == 0 || (data[mp3] >> sh) == (c0 & pmask)));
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
        if (mp2 >= 0 && ml2 >= min_ml) {
            uint8_t mb2 = data[mp2];
            if (bpos == 0 || (mb2 >> sh) == (c0 & pmask)) {
                int pbit = (mb2 >> (7 - bpos)) & 1;
                p2 = cnt2[((lb16(ml2) * 4) * 8 + bpos) * 2 + pbit].prob1();
                act2 = 1;
            }
        }
    }

    inline void update(int bit, int ci1, int ci2, int ci3, uint8_t act1) {
        if (act1) { cnt1[ci1].update(bit, 4096); cnt2[ci2].update(bit, 4096); cnt3[ci3].update(bit, 4096); }
    }
};

// ============================================================================
// CM-V8: XWRT Super-Compressor!
//   Adds ON TOP of cm_v7:
//     1. Exact 56x256 L1-cache 2B-word Global Freq + Article-Local Recency Cache!
//     2. Exact Token-Level Byte PPM-D (O1: nw_p1 -> b0/b1, O2: (nw_p2,nw_p1) -> b0/b1)
//        with TRUE Method-D exclusion smoothed over global/article-cache prior!
//     3. 4-way Word-Level Match Model (matches last 2-3 tokens with byte-match tiebreak!)
//     4. Lowered MatchModelV8 min_len=3 bytes in XWRT mode (= 1.5-2 words!)
//     5. Drops broken dc (was 0.7687!) & trims weak ridge stride (stride=8 => faster!)
//     6. Adds Gibbs T=0.14, 0.24, 0.45 + Ridge_asinh + 3-stage FastSSE!
// 100% ZERO neural networks, ZERO gradient descent, ZERO hardcoded data!
// ============================================================================
struct Model {
    // 32 power-packed experts:
    //  0..2:  o0, o1, o2 (direct)
    //  3..9:  o3, o4, o5, o6, o7, o9, o12
    // 10..12: sparse (b3,b1), (b4,b2), (b4,b2,b1)
    // 13..15: masked tm2, tm3, tm4
    // 16..23: atomic word models (tw1, tw2, tw12, tw123, tw13, twr1, twc, twd)
    // 24:     prev-line-same-col / class-hist struct (tstr)
    // 25:     Byte-level PPM-D Order 0..8 (full exclusion + update exclusion!)
    // 26:     Exact L1-cache 2B Global Word Freq (pref_g on b0/b1!)
    // 27:     Exact L1-cache 2B Article-Local Recency Cache (pref_rec / pref_mix!)
    // 28:     Exact Token-level PPM O1 (nw_p1 -> byte, smoothed over cache/PPM!)
    // 29:     Exact Token-level PPM O2 (nw_p2,nw_p1 -> byte, smoothed over O1!)
    // 30:     Match primary (min_ml=2..3, 4-order, 3-cand!)
    // 31:     4-way Word-Level Match Model (last 2-3 tokens!)
    static constexpr int K = 32;

    cm_bma_v2::DirectState o0, o1;
    DirectO2 o2;
    NibbleHash t3, t4, t5, t6, t7, t9, t12;
    NibbleHash ts31, ts42, ts421;
    NibbleHash tm2, tm3, tm4;
    NibbleHash tw1, tw2, tw12, tw123, tw13, twr1, twc, twd;
    NibbleHash tstr;
    ppm_v2::PpmByteExpert ppm;
    tok_exp::TokCacheAndFreq tcf;
    tok_exp::TokBytePpm tppm1, tppm2;
    MatchModelV8 mm;
    tok_exp::XwrtWordMatchV2 wm;

    static constexpr int N_REG = 32; // ml_b4 * 8 + bpos
    double L_ema[N_REG][K];
    cm_v4::FastRidge<K> ridge_as[N_REG];

    FastSSE sse_t1, sse_t2a, sse_t2b, sse_t2c, sse_t3;
    FastScoreCal cal_ra;
    FastSSE sse_ra;
    HmmBma<4> bma_final[N_REG];

    // Extra LUT for T=0.14, 0.24, 0.45
    float exp_t1[4096], exp_t2[4096], exp_t3[4096];

    // XWRT FSM state
    bool xwrt_mode = false;
    enum FsmState : uint8_t { FS_NORM = 0, FS_2B = 1, FS_3B1 = 2, FS_3B2 = 3, FS_ESC = 4 };
    FsmState fsm = FS_NORM;
    uint32_t tok_acc = 0;
    uint64_t inline_w = 0;
    bool in_inline_w = false;
    uint8_t cur_case_flag = 0;
    uint8_t last_byte_role = 0;
    uint8_t cur_tok_lead = 0;
    int cur_tok_byte_idx = 0;

    uint64_t nw_p1 = 0, nw_p2 = 0, nw_p3 = 0, nw_p4 = 0;
    uint64_t raw_p1 = 0, delim_last = 0;
    uint8_t nw_p1_case = 0;
    uint8_t last_tok_case[65536];
    int since_nl_tok = 0, since_sent_tok = 10;
    uint32_t cls_hist = 0, col = 0;
    int32_t prev_nl_pos = -1, cur_nl_pos = -1;

    void init(bool xwrt = false, int mem_level = 0) {
        xwrt_mode = xwrt;
        int d = mem_level;
        for (int i = 0; i < 4096; ++i) {
            double dl = (double)i * (4.0 / 4095.0);
            exp_t1[i] = (float)std::exp(-dl / 0.14);
            exp_t2[i] = (float)std::exp(-dl / 0.24);
            exp_t3[i] = (float)std::exp(-dl / 0.45);
        }
        o0.init(256, 1, 8192);
        o1.init(256 * 256, 8, 4096);
        o2.init();
        int b16 = 16 + d, b17 = 17 + d, b18 = 18 + d;
        t3.init(b17, 2);  t4.init(b18, 2);  t5.init(b18, 2);  t6.init(b18, 2);
        t7.init(b18, 2);  t9.init(b17, 2);  t12.init(b17, 2);
        ts31.init(b16, 2); ts42.init(b16, 2); ts421.init(b17, 2);
        tm2.init(b16, 2); tm3.init(b17, 2); tm4.init(b17, 2);
        tw1.init(b18, 2); tw2.init(b17, 2); tw12.init(b18, 2); tw123.init(b17, 2);
        tw13.init(b17, 2); twr1.init(b17, 2); twc.init(b17, 2); twd.init(b17, 2);
        tstr.init(b17, 2);
        ppm.init(mem_level);
        tcf.init();
        tppm1.init(19 + d);
        tppm2.init(19 + d);
        mm.init(xwrt_mode, mem_level);
        wm.init(mem_level);

        for (int r = 0; r < N_REG; ++r) {
            for (int k = 0; k < K; ++k) L_ema[r][k] = 0.35;
            ridge_as[r].init(8192, 45.0, 0.80, 8); // stride=8 => ultra-fast Ridge!
            bma_final[r] = HmmBma<4>(0.002);
        }
        sse_t1.init(512, 1024, 20.0f);
        sse_t2a.init(256, 1024, 16.0f);
        sse_t2b.init(512, 1024, 24.0f);
        sse_t2c.init(256, 2048, 32.0f);
        sse_t3.init(512, 1024, 20.0f);
        cal_ra.init(128, 1024, 6.0f);
        sse_ra.init(512, 1024, 24.0f);

        fsm = FS_NORM; tok_acc = 0; inline_w = 0; in_inline_w = false;
        cur_case_flag = 0; last_byte_role = 0; cur_tok_lead = 0; cur_tok_byte_idx = 0;
        nw_p1 = nw_p2 = nw_p3 = nw_p4 = raw_p1 = delim_last = 0;
        nw_p1_case = 0; std::memset(last_tok_case, 0, sizeof(last_tok_case));
        since_nl_tok = 0; since_sent_tok = 10;
        cls_hist = 0; col = 0; prev_nl_pos = cur_nl_pos = -1;
    }

    static inline uint8_t low(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }

    inline int role_of(uint8_t c) const {
        if (xwrt_mode) {
            if (fsm == FS_2B || fsm == FS_3B1 || fsm == FS_3B2) return 5;
            if (fsm == FS_ESC) return 3;
            if (c >= xwrt_cm::C_1B_START && c < xwrt_cm::C_2B_START) return 1;
            if (c >= xwrt_cm::C_2B_START && c < xwrt_cm::C_NOSP) return 4;
            if (c >= xwrt_cm::C_NOSP) return 6;
        }
        if (c == ' ' || c == '\n' || c == '\t') return 0;
        if (c >= 'a' && c <= 'z') return 1;
        if (c >= 'A' && c <= 'Z') return 2;
        if (c >= '0' && c <= '9') return 2;
        return 3;
    }

    inline uint8_t mask_b(uint8_t c) const {
        if (!xwrt_mode) return low(c);
        if (c >= xwrt_cm::C_1B_START && c < xwrt_cm::C_2B_START) return 0x80;
        if (c >= xwrt_cm::C_2B_START && c < xwrt_cm::C_3B_START) return 0xC0 | ((c - 0xC0) >> 3);
        if (c >= xwrt_cm::C_3B_START && c < xwrt_cm::C_NOSP) return 0xF8;
        if (c >= xwrt_cm::C_NOSP) return c;
        if (c >= 'a' && c <= 'z') return 'a';
        if (c >= '0' && c <= '9') return '0';
        return c;
    }

    inline void push_token(const uint8_t* data, uint64_t tok_id, bool is_ws, bool is_nl,
                           bool is_delim, bool is_sent, size_t next_pos) {
        if (is_nl) { prev_nl_pos = cur_nl_pos; cur_nl_pos = (int32_t)(next_pos - 1); col = 0; since_nl_tok = 0; }
        raw_p1 = tok_id;
        if (is_ws) return;
        since_nl_tok = std::min(63, since_nl_tok + 1);
        if (is_sent) since_sent_tok = 0; else since_sent_tok = std::min(15, since_sent_tok + 1);
        if (is_delim) delim_last = tok_id;
        else last_tok_case[tok_id & 65535u] = cur_case_flag;
        nw_p4 = nw_p3; nw_p3 = nw_p2; nw_p2 = nw_p1; nw_p1 = tok_id;
        nw_p1_case = cur_case_flag;
        cur_case_flag = 0;
        if (xwrt_mode) wm.on_token_boundary(data, nw_p1, nw_p2, nw_p3, next_pos);
    }

    inline void finish_byte(const uint8_t* data, uint8_t c, size_t pos) {
        if (xwrt_mode) wm.finish_byte(data, c);
        if (!xwrt_mode) {
            if (c == '\n') { prev_nl_pos = cur_nl_pos; cur_nl_pos = (int32_t)pos; col = 0; since_nl_tok = 0; }
            else if (col < 255) col++;
            cls_hist = (cls_hist << 3) | (uint32_t)std::min(7, role_of(c));
            bool is_a = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            if (is_a) {
                if (!in_inline_w) { inline_w = 0; in_inline_w = true; cur_case_flag = (c >= 'A' && c <= 'Z') ? 1 : 0; }
                inline_w = inline_w * 131u + low(c);
            } else {
                if (in_inline_w) { in_inline_w = false; push_token(data, inline_w | (1ULL << 62), false, false, false, false, pos + 1); }
                bool is_ws = (c == ' ' || c == '\n' || c == '\t');
                bool is_sent = (c == '.' || c == '!' || c == '?' || c == '\n');
                if (c != ' ') push_token(data, (uint64_t)c | (2ULL << 62), is_ws, c == '\n', !is_ws && !(c >= '0' && c <= '9'), is_sent, pos + 1);
                else raw_p1 = ' ' | (2ULL << 62);
            }
            return;
        }

        if (col < 255) col++;
        int r = role_of(c);
        cls_hist = (cls_hist << 3) | (uint32_t)(r & 7);
        last_byte_role = (uint8_t)r;

        if (fsm == FS_ESC) {
            fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0; tcf.observe_other();
            push_token(data, 0x30000000ULL | c, false, false, true, false, pos + 1);
            return;
        }
        if (fsm == FS_2B) {
            uint8_t lead = (uint8_t)tok_acc;
            uint64_t tid = 0x10000000ULL | ((uint64_t)lead << 8) | c;
            fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0;
            tcf.observe_2b(lead, c);
            push_token(data, tid, false, false, false, false, pos + 1);
            return;
        }
        if (fsm == FS_3B1) { tok_acc = (tok_acc << 8) | c; fsm = FS_3B2; cur_tok_byte_idx = 2; return; }
        if (fsm == FS_3B2) {
            uint64_t tid = 0x20000000ULL | ((uint64_t)tok_acc << 8) | c;
            fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0;
            tcf.observe_other();
            push_token(data, tid, false, false, false, false, pos + 1);
            return;
        }
        bool is_a = (c >= 'a' && c <= 'z');
        if (in_inline_w && !is_a) {
            in_inline_w = false; tcf.observe_other();
            push_token(data, inline_w | (1ULL << 62), false, false, false, false, pos);
        }
        if (c == xwrt_cm::C_ESC) { fsm = FS_ESC; cur_tok_byte_idx = 1; cur_tok_lead = c; return; }
        if (c == xwrt_cm::C_CAP) { cur_case_flag = 1; return; }
        if (c == xwrt_cm::C_ALL) { cur_case_flag = 2; return; }
        if (c == xwrt_cm::C_MIX) { cur_case_flag = 3; return; }
        if (c == xwrt_cm::C_NOSP){ return; }
        if (c >= xwrt_cm::C_1B_START && c < xwrt_cm::C_2B_START) {
            tcf.observe_1b(c);
            push_token(data, 0x08000000ULL | c, false, false, false, false, pos + 1);
            return;
        }
        if (c >= xwrt_cm::C_2B_START && c < xwrt_cm::C_3B_START) { tok_acc = c; fsm = FS_2B; cur_tok_lead = c; cur_tok_byte_idx = 1; return; }
        if (c >= xwrt_cm::C_3B_START && c < xwrt_cm::C_NOSP) { tok_acc = c; fsm = FS_3B1; cur_tok_lead = c; cur_tok_byte_idx = 1; return; }
        if (is_a) {
            if (!in_inline_w) { inline_w = 0; in_inline_w = true; }
            inline_w = inline_w * 131u + c;
            return;
        }
        bool is_ws = (c == ' ' || c == '\n' || c == '\t');
        bool is_sent = (c == '.' || c == '!' || c == '?' || c == '\n');
        if (c == ' ') raw_p1 = ' ' | (2ULL << 62);
        else { tcf.observe_other(); push_token(data, (uint64_t)c | (2ULL << 62), is_ws, c == '\n', !is_ws && !(c >= '0' && c <= '9'), is_sent, pos + 1); }
    }

    template <bool ENC>
    inline uint8_t code_byte(RangeEnc* enc, RangeDec* dec, const uint8_t* data, size_t pos, uint8_t target = 0) {
        const auto& fl = get_v6luts();
        mm.start_byte(data, pos);
        int ppm_bo = 0;
        ppm.prepare_byte(data, pos, ppm_bo);

        // Prepare L1-cache exact word global freq + article recency cache + Token-PPM!
        bool is_2b_trail = (xwrt_mode && fsm == FS_2B);
        bool is_tok_start = (xwrt_mode && fsm == FS_NORM && !in_inline_w);
        if (is_2b_trail) tcf.prepare_2b_trail((uint8_t)tok_acc);
        else if (is_tok_start) tcf.prepare_lead_b0();

        uint64_t tp_key1 = mix_c(nw_p1, ((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) | ((uint64_t)cur_case_flag << 4) | (in_inline_w ? 1ULL : 0ULL));
        uint64_t tp_key2 = mix_c(mix_c(nw_p2, nw_p1), ((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) | ((uint64_t)cur_case_flag << 4) | (in_inline_w ? 1ULL : 0ULL));
        if (cur_tok_byte_idx == 2) { tp_key1 = mix_c(tp_key1, tok_acc); tp_key2 = mix_c(tp_key2, tok_acc); }
        const float* base_prior = (is_2b_trail) ? tcf.pref_mix : ppm.pref;
        tppm1.prepare(tp_key1, base_prior);
        tppm2.prepare(tp_key2, tppm1.active ? tppm1.pref : base_prior);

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

        uint64_t hs31 = ((uint64_t)b3<<8)|b1;
        uint64_t hs42 = ((uint64_t)b4<<8)|b2;
        uint64_t hs421 = ((uint64_t)b4<<16)|((uint64_t)b2<<8)|b1;

        uint64_t hm2 = ((uint64_t)mask_b(b2) << 8) | mask_b(b1);
        uint64_t hm3 = (hm2 << 8) | mask_b(b3);
        uint64_t hm4 = (hm3 << 8) | mask_b(b4);

        uint64_t tstate = ((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) |
                          ((uint64_t)cur_case_flag << 4) | (uint64_t)(in_inline_w ? 1 : 0);
        if (in_inline_w) tstate = mix_c(tstate, inline_w);
        if (cur_tok_byte_idx == 2) tstate = mix_c(tstate, (uint64_t)tok_acc);
        uint64_t raw_sp = (raw_p1 == (' ' | (2ULL << 62))) ? 1ULL : 0ULL;
        uint64_t ts_sp = mix_c(tstate, raw_sp);

        uint64_t hw1   = mix_c(nw_p1, ts_sp);
        uint64_t hw2   = mix_c(nw_p2, ts_sp);
        uint64_t hw12  = mix_c(mix_c(nw_p2, nw_p1), ts_sp);
        uint64_t hw123 = mix_c(mix_c(mix_c(nw_p3, nw_p2), nw_p1), tstate);
        uint64_t hw13  = mix_c(mix_c(nw_p3, nw_p1), tstate);
        uint64_t hwr1  = mix_c(raw_p1, tstate);
        int sent_b = since_sent_tok == 0 ? 0 : (since_sent_tok == 1 ? 1 : (since_sent_tok <= 3 ? 2 : 3));
        int nl_b = since_nl_tok == 0 ? 0 : (since_nl_tok <= 2 ? 1 : 2);
        uint64_t hwc   = mix_c(nw_p1, ((uint64_t)nw_p1_case << 16) | ((uint64_t)sent_b << 12) | ((uint64_t)nl_b << 9) |
                                      ((uint64_t)last_tok_case[nw_p1 & 65535u] << 6) | (cur_tok_byte_idx << 2) | (raw_sp ? 1 : 0));
        uint64_t hwd   = mix_c(mix_c(delim_last, nw_p1), tstate);
        int col_b = col < 4 ? (int)col : (col < 16 ? 4 : (col < 64 ? 5 : 6));
        uint64_t hstr  = mix_c(((uint64_t)(cls_hist & 0xFFFFFFu) << 8) | b1, (uint64_t)((col_b << 2) | cur_tok_byte_idx));

        int cls = std::min(3, (int)last_byte_role);
        int c0 = 1, sub_c0 = 1;
        for (int bpos = 0; bpos < 8; ++bpos) {
            int sm_c = (bpos >> 2);
            if (bpos == 0 || bpos == 4) {
                uint32_t nid = (bpos == 0) ? 0u : (uint32_t)(1u + (c0 & 15));
                sub_c0 = 1;
                t3.seek(h3, nid); t4.seek(h4, nid); t5.seek(h5, nid); t6.seek(h6, nid);
                t7.seek(h7, nid); t9.seek(h9, nid); t12.seek(h12, nid);
                ts31.seek(hs31, nid); ts42.seek(hs42, nid); ts421.seek(hs421, nid);
                tm2.seek(hm2, nid); tm3.seek(hm3, nid); tm4.seek(hm4, nid);
                tw1.seek(hw1, nid); tw2.seek(hw2, nid); tw12.seek(hw12, nid); tw123.seek(hw123, nid);
                tw13.seek(hw13, nid); twr1.seek(hwr1, nid); twc.seek(hwc, nid); twd.seek(hwd, nid);
                tstr.seek(hstr, nid);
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
            ps[10] = ts31.query(sub_c0, sm_c, st[10]);
            ps[11] = ts42.query(sub_c0, sm_c, st[11]);
            ps[12] = ts421.query(sub_c0, sm_c, st[12]);
            ps[13] = tm2.query(sub_c0, sm_c, st[13]);
            ps[14] = tm3.query(sub_c0, sm_c, st[14]);
            ps[15] = tm4.query(sub_c0, sm_c, st[15]);
            ps[16] = tw1.query(sub_c0, sm_c, st[16]);
            ps[17] = tw2.query(sub_c0, sm_c, st[17]);
            ps[18] = tw12.query(sub_c0, sm_c, st[18]);
            ps[19] = tw123.query(sub_c0, sm_c, st[19]);
            ps[20] = tw13.query(sub_c0, sm_c, st[20]);
            ps[21] = twr1.query(sub_c0, sm_c, st[21]);
            ps[22] = twc.query(sub_c0, sm_c, st[22]);
            ps[23] = twd.query(sub_c0, sm_c, st[23]);
            ps[24] = tstr.query(sub_c0, sm_c, st[24]);
            ps[25] = ppm.get_bit_prob(c0, bpos); st[25] = (pos > 0) ? 1 : 0;

            if (is_2b_trail) {
                ps[26] = tok_exp::TokCacheAndFreq::pref_prob(tcf.pref_g, c0, bpos); st[26] = tcf.has_g ? 1 : 0;
                ps[27] = tok_exp::TokCacheAndFreq::pref_prob(tcf.pref_rec, c0, bpos); st[27] = tcf.has_rec ? 1 : 0;
            } else if (is_tok_start) {
                ps[26] = tok_exp::TokCacheAndFreq::pref_prob(tcf.pref_g, c0, bpos); st[26] = 0; // soft hint only at trail
                ps[27] = 32768u; st[27] = 0;
            } else {
                ps[26] = ps[27] = 32768u; st[26] = st[27] = 0;
            }
            if (tppm1.active) { ps[28] = tppm1.get_bit_prob(c0, bpos); st[28] = 1; } else { ps[28] = 32768u; st[28] = 0; }
            if (tppm2.active) { ps[29] = tppm2.get_bit_prob(c0, bpos); st[29] = 1; } else { ps[29] = 32768u; st[29] = 0; }

            int ml_b, mci1, mci2, mci3; uint8_t act1, act2;
            uint32_t pm2_dummy;
            mm.get_probs(data, pos, c0, bpos, ps[30], pm2_dummy, act1, act2, ml_b, mci1, mci2, mci3);
            st[30] = act1;
            int wci = 0; uint8_t wact = 0;
            if (xwrt_mode) { ps[31] = wm.query(data, c0, bpos, wci, wact); st[31] = wact; }
            else { ps[31] = pm2_dummy; st[31] = act2; }

            float lg[K], xa[K];
            for (int k = 0; k < K; ++k) {
                if (st[k]) { lg[k] = fl.logit_u16[ps[k]]; xa[k] = fl.asinh_u16[ps[k]]; }
                else { lg[k] = xa[k] = 0.0f; }
            }

            int ml_b4 = !act1 ? 0 : (ml_b <= 3 ? 1 : (ml_b <= 7 ? 2 : 3));
            int reg = (ml_b4 << 3) | bpos;
            int max_ord = st[9] ? 3 : st[7] ? 2 : st[5] ? 1 : 0;

            double mn = 1e9;
            for (int k = 0; k < K; ++k) if (st[k] && L_ema[reg][k] < mn) mn = L_ema[reg][k];
            float gs1 = 0, gw1 = 0, gs2 = 0, gw2 = 0, gs3 = 0, gw3 = 0;
            for (int k = 0; k < K; ++k) if (st[k]) {
                double dl = L_ema[reg][k] - mn;
                int ei = dl <= 0 ? 0 : (dl >= 4.0 ? 4095 : (int)(dl * (4095.0 / 4.0)));
                float w1 = exp_t1[ei], w2 = exp_t2[ei], w3 = exp_t3[ei];
                gs1 += w1 * lg[k]; gw1 += w1;
                gs2 += w2 * lg[k]; gw2 += w2;
                gs3 += w3 * lg[k]; gw3 += w3;
            }
            uint32_t pt1_0 = fl.sig(gw1 > 0 ? gs1 / gw1 : 0);
            uint32_t pt2_0 = fl.sig(gw2 > 0 ? gs2 / gw2 : 0);
            uint32_t pt3_0 = fl.sig(gw3 > 0 ? gs3 / gw3 : 0);

            int so1 = (bpos * 64) + ((b1 >> 2) & 63);
            int bt1, ft1; uint32_t pt1 = sse_t1.query(so1, pt1_0, bt1, ft1);
            int sg1 = (bpos * 4 + ml_b4) * 8 + (cur_tok_byte_idx & 1) * 4 + (ppm_bo >= 5 ? 2 : 0) + (cls & 1);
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
            t7.update(sm_c, bit); t9.update(sm_c, bit); t12.update(sm_c, bit);
            ts31.update(sm_c, bit); ts42.update(sm_c, bit); ts421.update(sm_c, bit);
            tm2.update(sm_c, bit); tm3.update(sm_c, bit); tm4.update(sm_c, bit);
            tw1.update(sm_c, bit); tw2.update(sm_c, bit); tw12.update(sm_c, bit); tw123.update(sm_c, bit);
            tw13.update(sm_c, bit); twr1.update(sm_c, bit); twc.update(sm_c, bit); twd.update(sm_c, bit);
            tstr.update(sm_c, bit);
            mm.update(bit, mci1, mci2, mci3, act1);
            if (xwrt_mode) wm.update(bit, wci, wact);

            c0 = (c0 << 1) | bit;
            sub_c0 = (sub_c0 << 1) | bit;
        }
        uint8_t byte_val = (uint8_t)(c0 & 255);
        if constexpr (!ENC) const_cast<uint8_t*>(data)[pos] = byte_val;
        tppm1.update(byte_val);
        tppm2.update(byte_val);
        ppm.update_byte(data, pos, byte_val);
        finish_byte(data, byte_val, pos);
        return byte_val;
    }
};

inline std::vector<uint8_t> encode(const std::vector<uint8_t>& input, bool xwrt_mode = false, int mem_level = 0) {
    RangeEnc rc; rc.enc_u32((uint32_t)input.size());
    rc.enc_raw_bit(xwrt_mode ? 1 : 0);
    rc.enc_raw_bits((uint32_t)mem_level, 4);
    if (!input.empty()) {
        auto m = std::make_unique<Model>(); m->init(xwrt_mode, mem_level);
        for (size_t i = 0; i < input.size(); ++i) m->code_byte<true>(&rc, nullptr, input.data(), i, input[i]);
    }
    rc.finish(); return rc.out;
}
inline std::vector<uint8_t> decode(const uint8_t* data, size_t sz) {
    RangeDec rc; rc.init(data, sz); uint32_t n = rc.dec_u32();
    bool xwrt_mode = rc.dec_raw_bit() != 0;
    int mem_level = (int)rc.dec_raw_bits(4);
    std::vector<uint8_t> out(n);
    if (n > 0) {
        auto m = std::make_unique<Model>(); m->init(xwrt_mode, mem_level);
        for (size_t i = 0; i < n; ++i) out[i] = m->code_byte<false>(nullptr, &rc, out.data(), i, 0);
    }
    return out;
}

} // namespace cm_v8
