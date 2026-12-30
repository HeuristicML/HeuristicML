#pragma once
#include "common.hpp"
#include "cm_bma_v2.hpp"
#include "cm_v4.hpp"
#include "cm_v6.hpp"
#include "ppm_v2.hpp"
#include "tok_experts.hpp"
#include "cm_v8.hpp"
#include "xwrt_cm.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <memory>

namespace cm_v9 {

using cm_bma_v2::get_st;
using cm_bma_v2::hash64;
using cm_bma_v2::mix_c;
using cm_v4::NibbleHash;
using cm_v4::DirectO2;
using cm_v4::FastScoreCal;
using cm_v6::get_v6luts;
using cm_v8::MatchModelV8;

// PAQ-style Big Empirical APM (pure (n0, n1) Beta-Bernoulli counts, ZERO GD, ZERO NN!)
struct BigAPM {
    static constexpr int NB = 33;
    std::vector<uint16_t> n0, n1;
    uint32_t mask = 0;
    uint16_t max_tot = 1024;
    float prior_w = 14.0f;

    void init(int log2_ctx, uint16_t max_t = 1024, float pw = 14.0f) {
        size_t sz = (size_t)1 << log2_ctx;
        mask = (uint32_t)(sz - 1);
        max_tot = max_t;
        prior_w = pw;
        n0.assign(sz * NB, 0);
        n1.assign(sz * NB, 0);
    }

    inline uint32_t query(uint32_t ctx, uint32_t p_in, float lg_in, float& of, size_t& base_out) const {
        float pos = (lg_in + 8.5f) * ((float)(NB - 1) / 17.0f);
        if (pos < 0.0f) pos = 0.0f;
        if (pos > (float)(NB - 1)) pos = (float)(NB - 1);
        int ob = (int)pos;
        if (ob >= NB - 1) { ob = NB - 2; of = 1.0f; }
        else of = pos - (float)ob;
        base_out = (size_t)(ctx & mask) * NB + ob;
        static float inv_pw[4200];
        static bool init_done = false;
        if (__builtin_expect(!init_done, 0)) {
            for (int i = 0; i < 4200; ++i) inv_pw[i] = 1.0f / (float)(i == 0 ? 1 : i);
            init_done = true;
        }
        float pf = (float)p_in * (1.0f / 65536.0f);
        float pr1 = prior_w * pf;
        int d0 = (int)(n0[base_out] + n1[base_out] + (uint16_t)prior_w);
        int d1 = (int)(n0[base_out + 1] + n1[base_out + 1] + (uint16_t)prior_w);
        float q0 = ((float)n1[base_out] + pr1) * (d0 < 4200 ? inv_pw[d0] : (1.0f / (float)d0));
        float q1 = ((float)n1[base_out + 1] + pr1) * (d1 < 4200 ? inv_pw[d1] : (1.0f / (float)d1));
        float q = q0 + (q1 - q0) * of;
        int32_t r = (int32_t)(q * 65536.0f + 0.5f);
        return (uint32_t)(r < 1 ? 1 : (r >= 65535 ? 65535 : r));
    }

    inline void update(size_t base, float of, int bit) {
        size_t idx = base + (of >= 0.5f ? 1u : 0u);
        if (bit) n1[idx]++; else n0[idx]++;
        if ((uint32_t)n0[idx] + n1[idx] > max_tot) {
            n0[idx] = (uint16_t)((n0[idx] + (n0[idx] > 0)) >> 1);
            n1[idx] = (uint16_t)((n1[idx] + (n1[idx] > 0)) >> 1);
        }
    }
};

// CM-V9:
//   - Role-split L_ema[64][32] (is_2b_trail x ml_b4 x bpos)
//   - Multi-scale Bayesian logit de-shrinkage (1.0, 1.25, 1.50, 1.80) via HmmBma!
//   - 5 orthogonal Stage-1 BigAPMs (o1, o2, tok, mm, cls) -> HmmBma -> Stage-2 BigAPM!
//   - Extra BigAPM heads for T1(0.12) & T3(0.42) + closed-form Ridge_asinh!
//   - tcfMix (global * article recency!) + tcfRec + TokBytePpm O1/O2 + WordMatchV2 + MatchV8 + PPM-D O0..8!
// 100% ZERO neural networks, ZERO gradient descent, ZERO hardcoded data!
struct Model {
    static constexpr int K = 32;

    cm_bma_v2::DirectState o0, o1;
    DirectO2 o2;
    NibbleHash t3, t4, t5, t6, t7, t9, t12, t16_or_rec;
    NibbleHash ts31, ts42, ts421;
    NibbleHash tm2, tm3, tm4;
    NibbleHash tw1, tw2, tw12, tw123, tw13, twr1, twc, twd;
    NibbleHash tstr;
    ppm_v2::PpmByteExpert ppm;
    tok_exp::TokCacheAndFreq tcf;
    tok_exp::TokBytePpm tppm1, tppm2;
    MatchModelV8 mm;
    tok_exp::XwrtWordMatchV2 wm;

    static constexpr int N_REG = 64;
    double L_ema[N_REG][K];
    cm_v4::FastRidge<K> ridge_as[32];

    HmmBma<4> bma_sc[N_REG];
    BigAPM apm_o1, apm_o2, apm_tok, apm_mm, apm_cls, apm_f;
    BigAPM apm_sc1, apm_sc3;
    FastScoreCal cal_ra;
    HmmBma<5> bma_s1[N_REG];
    HmmBma<4> bma_final[N_REG];

    float exp_t1[4096], exp_t2[4096], exp_t3[4096];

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
            exp_t1[i] = (float)std::exp(-dl / 0.12);
            exp_t2[i] = (float)std::exp(-dl / 0.22);
            exp_t3[i] = (float)std::exp(-dl / 0.42);
        }
        o0.init(256, 1, 8192);
        o1.init(256 * 256, 8, 4096);
        o2.init();
        int b16 = 16 + d, b17 = 17 + d, b18 = 18 + d;
        t3.init(b17, 2);  t4.init(b18, 2);  t5.init(b18, 2);  t6.init(b18, 2);
        t7.init(b18, 2);  t9.init(b17, 2);  t12.init(b17, 2); t16_or_rec.init(b16, 2);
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
            bma_sc[r] = HmmBma<4>(0.002);
            bma_s1[r] = HmmBma<5>(0.002);
            bma_final[r] = HmmBma<4>(0.002);
        }
        for (int r = 0; r < 32; ++r) ridge_as[r].init(8192, 45.0, 0.80, 8);

        apm_o1.init(16, 1024, 16.0f);
        apm_o2.init(16, 1024, 20.0f);
        apm_tok.init(16, 1024, 16.0f);
        apm_mm.init(15, 1024, 16.0f);
        apm_cls.init(14, 1024, 18.0f);
        apm_f.init(16, 2048, 20.0f);
        apm_sc1.init(14, 1024, 18.0f);
        apm_sc3.init(14, 1024, 18.0f);
        cal_ra.init(128, 1024, 6.0f);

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
        if (fsm == FS_ESC) { fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0; tcf.observe_other(); push_token(data, 0x30000000ULL | c, false, false, true, false, pos + 1); return; }
        if (fsm == FS_2B) { uint8_t lead = (uint8_t)tok_acc; fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0; tcf.observe_2b(lead, c); push_token(data, 0x10000000ULL | ((uint64_t)lead << 8) | c, false, false, false, false, pos + 1); return; }
        if (fsm == FS_3B1) { tok_acc = (tok_acc << 8) | c; fsm = FS_3B2; cur_tok_byte_idx = 2; return; }
        if (fsm == FS_3B2) { fsm = FS_NORM; cur_tok_byte_idx = 0; cur_tok_lead = 0; tcf.observe_other(); push_token(data, 0x20000000ULL | ((uint64_t)tok_acc << 8) | c, false, false, false, false, pos + 1); return; }
        bool is_a = (c >= 'a' && c <= 'z');
        if (in_inline_w && !is_a) { in_inline_w = false; tcf.observe_other(); push_token(data, inline_w | (1ULL << 62), false, false, false, false, pos); }
        if (c == xwrt_cm::C_ESC) { fsm = FS_ESC; cur_tok_byte_idx = 1; cur_tok_lead = c; return; }
        if (c == xwrt_cm::C_CAP) { cur_case_flag = 1; return; }
        if (c == xwrt_cm::C_ALL) { cur_case_flag = 2; return; }
        if (c == xwrt_cm::C_MIX) { cur_case_flag = 3; return; }
        if (c == xwrt_cm::C_NOSP){ return; }
        if (c >= xwrt_cm::C_1B_START && c < xwrt_cm::C_2B_START) { tcf.observe_1b(c); push_token(data, 0x08000000ULL | c, false, false, false, false, pos + 1); return; }
        if (c >= xwrt_cm::C_2B_START && c < xwrt_cm::C_3B_START) { tok_acc = c; fsm = FS_2B; cur_tok_lead = c; cur_tok_byte_idx = 1; return; }
        if (c >= xwrt_cm::C_3B_START && c < xwrt_cm::C_NOSP) { tok_acc = c; fsm = FS_3B1; cur_tok_lead = c; cur_tok_byte_idx = 1; return; }
        if (is_a) { if (!in_inline_w) { inline_w = 0; in_inline_w = true; } inline_w = inline_w * 131u + c; return; }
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

        bool is_2b_trail = (xwrt_mode && fsm == FS_2B);
        if (is_2b_trail) tcf.prepare_2b_trail((uint8_t)tok_acc);

        uint64_t tp_key1 = mix_c(nw_p1, ((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) | ((uint64_t)cur_case_flag << 4) | (in_inline_w ? 1ULL : 0ULL));
        uint64_t tp_key2 = mix_c(mix_c(nw_p2, nw_p1), ((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) | ((uint64_t)cur_case_flag << 4) | (in_inline_w ? 1ULL : 0ULL));
        if (cur_tok_byte_idx == 2) { tp_key1 = mix_c(tp_key1, tok_acc); tp_key2 = mix_c(tp_key2, tok_acc); }
        const float* base_prior = is_2b_trail ? tcf.pref_mix : ppm.pref;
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
        uint64_t h16_rec;
        if (xwrt_mode) {
            uint8_t pl_b = 0;
            if (prev_nl_pos >= 0 && prev_nl_pos + 1 + (int32_t)col < cur_nl_pos) pl_b = data[prev_nl_pos + 1 + (int32_t)col];
            h16_rec = mix_c(((uint64_t)pl_b << 8) | b1, col < 4 ? col : (col < 16 ? 4 : 5));
        } else {
            h16_rec = mix_c(h12, ((uint64_t)gb(13) << 24) | ((uint64_t)gb(14) << 16) | ((uint64_t)gb(15) << 8) | gb(16));
        }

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

        int c0 = 1, sub_c0 = 1;
        for (int bpos = 0; bpos < 8; ++bpos) {
            int sm_c = (bpos >> 2);
            if (bpos == 0 || bpos == 4) {
                uint32_t nid = (bpos == 0) ? 0u : (uint32_t)(1u + (c0 & 15));
                sub_c0 = 1;
                t3.seek(h3, nid); t4.seek(h4, nid); t5.seek(h5, nid); t6.seek(h6, nid);
                t7.seek(h7, nid); t9.seek(h9, nid); t12.seek(h12, nid); t16_or_rec.seek(h16_rec, nid);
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

            uint32_t dummy_h = t16_or_rec.query(sub_c0, sm_c, st[26]);
            if (is_2b_trail) {
                ps[26] = tok_exp::TokCacheAndFreq::pref_prob(tcf.pref_mix, c0, bpos); st[26] = tcf.has_g ? 1 : 0;
                ps[27] = tok_exp::TokCacheAndFreq::pref_prob(tcf.pref_rec, c0, bpos); st[27] = tcf.has_rec ? 1 : 0;
            } else {
                ps[26] = dummy_h;
                ps[27] = 32768u; st[27] = 0;
            }
            if (tppm1.active) { ps[28] = tppm1.get_bit_prob(c0, bpos); st[28] = 1; } else { ps[28] = 32768u; st[28] = 0; }
            if (tppm2.active) { ps[29] = tppm2.get_bit_prob(c0, bpos); st[29] = 1; } else { ps[29] = 32768u; st[29] = 0; }

            int ml_b, mci1, mci2, mci3; uint8_t act1, act2; uint32_t pm2_d;
            mm.get_probs(data, pos, c0, bpos, ps[30], pm2_d, act1, act2, ml_b, mci1, mci2, mci3);
            st[30] = act1;
            int wci = 0; uint8_t wact = 0;
            if (xwrt_mode) { ps[31] = wm.query(data, c0, bpos, wci, wact); st[31] = wact; }
            else { ps[31] = pm2_d; st[31] = act2; }

            float lg[K], xa[K];
            for (int k = 0; k < K; ++k) {
                if (st[k]) { lg[k] = fl.logit_u16[ps[k]]; xa[k] = fl.asinh_u16[ps[k]]; }
                else { lg[k] = xa[k] = 0.0f; }
            }

            int ml_b4 = !act1 ? 0 : (ml_b <= 3 ? 1 : (ml_b <= 7 ? 2 : 3));
            int reg32 = (ml_b4 << 3) | bpos;
            int reg = ((is_2b_trail ? 1 : 0) << 5) | reg32;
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
            float z1 = gw1 > 0 ? gs1 / gw1 : 0.0f;
            float z2 = gw2 > 0 ? gs2 / gw2 : 0.0f;
            float z3 = gw3 > 0 ? gs3 / gw3 : 0.0f;

            // Multi-scale Bayesian logit de-shrinkage!
            uint32_t ps_sc[4] = { fl.sig(z2), fl.sig(z2 * 1.25f), fl.sig(z2 * 1.50f), fl.sig(z2 * 1.80f) };
            uint32_t p_sc = bma_sc[reg].mix(ps_sc);
            float lg_sc = fl.logit_u16[p_sc];

            // Stage-1: 5 orthogonal PAQ-style BigAPMs!
            uint32_t c_o1  = ((uint32_t)b1 << 8) | (uint32_t)c0;
            uint32_t c_o2  = (uint32_t)hash64(((uint64_t)b2 << 16) | ((uint64_t)b1 << 8) | (uint64_t)c0);
            uint32_t c_tok = (uint32_t)hash64(((uint64_t)cur_tok_byte_idx << 16) | ((uint64_t)cur_tok_lead << 8) | (uint64_t)c0);
            uint32_t c_mm  = (uint32_t)hash64(((uint64_t)ml_b << 12) | ((uint64_t)(b1 >> 3) << 8) | ((uint64_t)act1 << 16) | (uint64_t)c0);
            uint32_t c_cls = (uint32_t)hash64(((uint64_t)(cls_hist & 63u) << 8) | (uint64_t)c0);
            float f_o1, f_o2, f_tok, f_mm, f_cls; size_t x_o1, x_o2, x_tok, x_mm, x_cls;
            uint32_t ps1[5] = {
                apm_o1.query(c_o1, p_sc, lg_sc, f_o1, x_o1),
                apm_o2.query(c_o2, p_sc, lg_sc, f_o2, x_o2),
                apm_tok.query(c_tok, p_sc, lg_sc, f_tok, x_tok),
                apm_mm.query(c_mm, p_sc, lg_sc, f_mm, x_mm),
                apm_cls.query(c_cls, p_sc, lg_sc, f_cls, x_cls)
            };
            uint32_t p_s1 = bma_s1[reg].mix(ps1);

            // Stage-2 final BigAPM conditioned on (is_2b_trail, b1, c0)!
            uint32_t c_f = ((uint32_t)(is_2b_trail ? 1 : 0) << 15) | ((uint32_t)(b1 >> 1) << 8) | (uint32_t)c0;
            float f_f; size_t x_f;
            uint32_t p_f2 = apm_f.query(c_f, p_s1, fl.logit_u16[p_s1], f_f, x_f);

            // Independent temperature heads T1(0.12) & T3(0.42) + closed-form Ridge_asinh!
            float z1s = z1 * 1.25f, z3s = z3 * 1.35f;
            uint32_t c_sc = ((uint32_t)(is_2b_trail ? 1 : 0) << 13) | ((uint32_t)(b1 >> 3) << 8) | (uint32_t)c0;
            float f_sc1, f_sc3; size_t x_sc1, x_sc3;
            uint32_t p_t1 = apm_sc1.query(c_sc, fl.sig(z1s), z1s, f_sc1, x_sc1);
            uint32_t p_t3 = apm_sc3.query(c_sc, fl.sig(z3s), z3s, f_sc3, x_sc3);

            float za = ridge_as[reg32].pred(xa);
            int sra = (bpos * 4 + ml_b4) * 4 + max_ord;
            int bra, fra; uint32_t pra = cal_ra.query(sra, za, bra, fra);

            uint32_t pf[4] = { p_f2, p_t1, p_t3, pra };
            uint32_t p_out = bma_final[reg].mix(pf);

            int bit;
            if constexpr (ENC) { bit = (target >> (7 - bpos)) & 1; enc->enc_bit(bit, p_out); }
            else { bit = dec->dec_bit(p_out); }

            // Exact updates (ZERO GD, ZERO NN!)
            for (int k = 0; k < K; ++k) if (st[k]) {
                uint32_t pk = bit ? ps[k] : (65536u - ps[k]);
                double ls = (double)fl.log2_u16[pk > 65535 ? 65535 : pk];
                L_ema[reg][k] = L_ema[reg][k] * 0.999 + ls * 0.001;
            }
            float pgf = (float)p_sc * (1.0f / 65536.0f);
            ridge_as[reg32].add(xa, bit ? 1.0f : -1.0f, 0.25f + 3.0f * pgf * (1.0f - pgf));

            bma_sc[reg].update(bit, ps_sc);
            bma_s1[reg].update(bit, ps1);
            bma_final[reg].update(bit, pf);
            apm_o1.update(x_o1, f_o1, bit);
            apm_o2.update(x_o2, f_o2, bit);
            apm_tok.update(x_tok, f_tok, bit);
            apm_mm.update(x_mm, f_mm, bit);
            apm_cls.update(x_cls, f_cls, bit);
            apm_f.update(x_f, f_f, bit);
            apm_sc1.update(x_sc1, f_sc1, bit);
            apm_sc3.update(x_sc3, f_sc3, bit);
            cal_ra.update(sra, bra, fra, bit);

            o0.update(c0, 0, st[0], bit);
            o1.update((b1 << 8) | c0, bpos, st[1], bit);
            o2.update((uint32_t)h2, c0, bpos, st[2], bit);
            t3.update(sm_c, bit); t4.update(sm_c, bit); t5.update(sm_c, bit); t6.update(sm_c, bit);
            t7.update(sm_c, bit); t9.update(sm_c, bit); t12.update(sm_c, bit); t16_or_rec.update(sm_c, bit);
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

} // namespace cm_v9
