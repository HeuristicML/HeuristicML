#pragma once
#include "biling_lm.hpp"
#include "compound.hpp"
#include "lm.hpp"
#include "osm.hpp"
#include "phrase_table.hpp"
#include "vocab.hpp"
#include "word_classes.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct NBestHyp {
    std::vector<uint32_t> words;
    std::vector<std::string> surface;
    std::array<float, NUM_FEATS> feats{};
    float model_score = 0.0f;
};

struct DecodeConfig {
    int beam_size = 38;
    int max_cands_per_span = 20;
    int reorder_window = 12;
    int max_jump_dist = 14;
    int nbest_size = 140;
    float beam_margin = 2.9f;
};

struct CovMask {
    uint64_t w[3] = {0ULL, 0ULL, 0ULL};

    inline bool get(int j) const {
        return (w[j >> 6] >> (j & 63)) & 1ULL;
    }
    inline void set_range(int j1, int j2) {
        for (int j = j1; j <= j2; ++j) {
            w[j >> 6] |= (1ULL << (j & 63));
        }
    }
    inline bool any_range(int j1, int j2) const {
        for (int j = j1; j <= j2; ++j) {
            if (get(j)) return true;
        }
        return false;
    }
    inline bool operator==(const CovMask& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2];
    }
};

struct RecombKey {
    CovMask cov;
    int16_t block_L = -1;
    int16_t block_R = -1;
    int16_t last_end = -1;
    uint32_t w_lm = 0;
    uint32_t c_lm = 0;

    bool operator==(const RecombKey& o) const {
        return cov == o.cov && block_L == o.block_L && block_R == o.block_R &&
               last_end == o.last_end && w_lm == o.w_lm && c_lm == o.c_lm;
    }
};

struct RecombKeyHasher {
    size_t operator()(const RecombKey& k) const noexcept {
        uint64_t h = k.cov.w[0] ^ (k.cov.w[1] * 0x9e3779b97f4a7c15ULL) ^ (k.cov.w[2] * 0xbf58476d1ce4e5b9ULL);
        uint64_t m = (static_cast<uint64_t>(static_cast<uint16_t>(k.block_L)) << 48) |
                     (static_cast<uint64_t>(static_cast<uint16_t>(k.block_R)) << 32) |
                     (static_cast<uint64_t>(static_cast<uint16_t>(k.last_end)) << 16);
        h ^= m + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        uint64_t l = (static_cast<uint64_t>(k.w_lm) << 32) | k.c_lm;
        h ^= l * 0x94d049bb133111ebULL;
        h ^= (h >> 31);
        return static_cast<size_t>(h);
    }
};

struct PBSMTDecoder {
    const PhraseTable& pt;
    const NgramLM& word_lm;
    const NgramLM& class_lm;
    const NgramLM& r2l_word_lm;
    const NgramLM& r2l_class_lm;
    const BilingualTupleModel& biling_model;
    const OperationSequenceModel& osm_model;
    const UnsupervisedMorphology& morph;
    const WordClusterer& cls_de;
    const WordClusterer& cls_en;
    const std::vector<float>& w_given_c;
    const Vocab& v_de;
    const Vocab& v_en;

    PBSMTDecoder(const PhraseTable& pt_,
                 const NgramLM& wlm_,
                 const NgramLM& clm_,
                 const NgramLM& rwlm_,
                 const NgramLM& rclm_,
                 const BilingualTupleModel& blm_,
                 const OperationSequenceModel& osm_,
                 const UnsupervisedMorphology& morph_,
                 const WordClusterer& clsd_,
                 const WordClusterer& clse_,
                 const std::vector<float>& wgc_,
                 const Vocab& vde_,
                 const Vocab& ven_)
        : pt(pt_), word_lm(wlm_), class_lm(clm_), r2l_word_lm(rwlm_), r2l_class_lm(rclm_),
          biling_model(blm_), osm_model(osm_), morph(morph_),
          cls_de(clsd_), cls_en(clse_), w_given_c(wgc_), v_de(vde_), v_en(ven_) {}

    struct SpanOption {
        PhraseCand cand;
        float static_score = 0.0f;
        float future_est   = 0.0f;
    };

    struct GappyMatch {
        int16_t b1 = 0;
        int16_t b2 = 0;
        int32_t opt_begin = 0;
        int32_t opt_end   = 0;
        float log_gap     = 0.0f;
    };

    struct LatticeArc {
        uint32_t from_node = 0;
        int32_t opt_idx = -1;
        float arc_score = 0.0f;
        std::array<float, NUM_FEATS> delta_feats{};
    };

    struct LatticeNode {
        RecombKey key;
        uint32_t win_b_lm  = 0;
        uint32_t win_o_lm  = 0;
        int16_t win_last_j = -1;
        float best_inside  = -1e30f;
        float est_total    = -1e30f;
        float win_next_msd[3] = {0.0f, 0.0f, 0.0f};
        bool has_prev_phrase = false;
        std::vector<uint32_t> in_arcs;
    };

    std::vector<NBestHyp> decode_sentence(
        const std::vector<std::string>& raw_src,
        const std::vector<uint32_t>& src_ids,
        const std::array<float, NUM_FEATS>& weights,
        const DecodeConfig& cfg) const
    {
        if (raw_src.empty()) {
            NBestHyp empty_h;
            empty_h.words = {v_en.lookup(".")};
            empty_h.surface = {"."};
            return {empty_h};
        }
        if (raw_src.size() > 190) {
            size_t mid = raw_src.size() / 2;
            std::vector<std::string> r1(raw_src.begin(), raw_src.begin() + mid);
            std::vector<uint32_t> i1(src_ids.begin(), src_ids.begin() + mid);
            std::vector<std::string> r2(raw_src.begin() + mid, raw_src.end());
            std::vector<uint32_t> i2(src_ids.begin() + mid, src_ids.end());
            DecodeConfig sub_cfg = cfg;
            sub_cfg.nbest_size = 1;
            auto h1 = decode_sentence(r1, i1, weights, sub_cfg);
            auto h2 = decode_sentence(r2, i2, weights, sub_cfg);
            NBestHyp comb = h1[0];
            comb.words.insert(comb.words.end(), h2[0].words.begin(), h2[0].words.end());
            comb.surface.insert(comb.surface.end(), h2[0].surface.begin(), h2[0].surface.end());
            for (int f = 0; f < NUM_FEATS; ++f) comb.feats[f] += h2[0].feats[f];
            comb.model_score += h2[0].model_score;
            return {comb};
        }

        const int J = static_cast<int>(raw_src.size());
        const uint32_t V_de = static_cast<uint32_t>(v_de.size());
        const uint32_t V_en = static_cast<uint32_t>(v_en.size());
        const uint32_t unk_cls_de = WordClusterer::CLS_OFFSET + cls_de.num_classes - 1;
        const uint32_t unk_cls_en = WordClusterer::CLS_OFFSET + cls_en.num_classes - 1;

        std::vector<uint32_t> src_cls(J);
        for (int j = 0; j < J; ++j) {
            src_cls[j] = (src_ids[j] < V_de) ? cls_de.word2class[src_ids[j]] : unk_cls_de;
        }

        std::vector<std::string> local_oov_strs;

        std::vector<SpanOption> opt_pool;
        opt_pool.reserve(J * 32);
        std::vector<int32_t> span_begin(J * J, 0), span_end(J * J, 0);
        std::vector<float> best_span_est(J * J, -1e20f);

        auto score_static = [&](const PhraseCand& pc) -> float {
            return weights[3] * pc.p_kn_ef +
                   weights[4] * pc.p_kn_fe +
                   weights[5] * pc.lex_ef +
                   weights[6] * pc.lex_fe +
                   weights[7] * pc.log_cnt +
                   weights[8] * static_cast<float>(pc.tgt.size()) +
                   weights[9] * 1.0f +
                   weights[10] * pc.is_singleton +
                   weights[19] * pc.is_oov +
                   weights[20] * pc.is_morph +
                   weights[21] * pc.is_gappy;
        };

        auto est_isolated_lm = [&](const PhraseCand& pc, int j1, int gappy_b1) -> float {
            uint32_t ws = 0, cs = 0, bs = 0, os = 0;
            float w_ll = 0.0f, c_ll = 0.0f, b_ll = 0.0f, o_ll = 0.0f;
            int cur_pj = j1 - 1;
            for (size_t k = 0; k < pc.tgt.size(); ++k) {
                uint32_t w = pc.tgt[k];
                uint32_t wid = (w < V_en) ? w : Vocab::ID_UNK;
                uint32_t cid = (w < V_en) ? cls_en.word2class[w] : unk_cls_en;
                uint32_t bid = (k < pc.btoks.size()) ? pc.btoks[k] : BilingualTupleModel::BI_UNK;
                int8_t rj = (k < pc.rel_j.size()) ? pc.rel_j[k] : static_cast<int8_t>(0);
                int abs_j = -1;
                if (rj >= 0) {
                    abs_j = (gappy_b1 >= 0 && rj >= 4) ? (gappy_b1 + (rj - 4)) : (j1 + rj);
                }
                uint32_t cf = (abs_j >= 0 && abs_j < J) ? src_cls[abs_j] : WordClusterer::CLS_NULL;
                uint32_t jb = OperationSequenceModel::jump_bucket(abs_j, cur_pj);
                if (abs_j >= 0) cur_pj = abs_j;

                w_ll += word_lm.step(ws, wid);
                c_ll += class_lm.step(cs, cid) + w_given_c[wid];
                b_ll += biling_model.lm.step(bs, bid);
                o_ll += osm_model.lm.step(os, osm_model.pack_op(cf, cid, jb));
            }
            return weights[0] * w_ll + weights[1] * c_ll + weights[2] * b_ll + weights[23] * o_ll;
        };

        float def_prev_msd[3], def_next_msd[3];
        for (int k = 0; k < 3; ++k) {
            def_prev_msd[k] = static_cast<float>(std::log(pt.global_prior_prev[k]));
            def_next_msd[k] = static_cast<float>(std::log(pt.global_prior_next[k]));
        }

        // 1. Contiguous spans + Unsupervised Compound Splitting & Morphological Backoff
        for (int j1 = 0; j1 < J; ++j1) {
            int32_t tnode = 0;
            int j_lim = std::min(J, j1 + PhraseTable::MAX_SRC_LEN);
            for (int j2 = j1; j2 < j_lim; ++j2) {
                if (tnode >= 0) tnode = pt.step_trie(tnode, src_ids[j2]);
                int32_t pid = (tnode >= 0) ? pt.trie[tnode].phrase_id : -1;

                std::vector<SpanOption> local;
                if (pid >= 0 && !pt.cands[pid].empty()) {
                    local.reserve(pt.cands[pid].size());
                    for (const auto& pc : pt.cands[pid]) {
                        SpanOption so;
                        so.cand = pc;
                        so.static_score = score_static(pc);
                        float reord_est = weights[13] * pc.prev_msd[0] + weights[16] * pc.next_msd[0];
                        so.future_est = so.static_score + reord_est + est_isolated_lm(pc, j1, -1);
                        local.push_back(std::move(so));
                    }
                }

                bool rare_long_compound = (j1 == j2 && raw_src[j1].size() >= 10 && (src_ids[j1] == Vocab::ID_UNK || v_de.counts[src_ids[j1]] <= 1));
                if (j1 == j2 && (local.empty() || rare_long_compound)) {
                    uint32_t p1 = Vocab::ID_UNK, p2 = Vocab::ID_UNK;
                    char delim = 0;
                    if (morph.split_2part(raw_src[j1], v_de, p1, p2, delim) &&
                        p1 < pt.word_top3.size() && p2 < pt.word_top3.size() &&
                        !pt.word_top3[p1].empty() && !pt.word_top3[p2].empty())
                    {
                        const auto& v1 = pt.word_top3[p1];
                        const auto& v2 = pt.word_top3[p2];
                        size_t n1 = std::min<size_t>(2, v1.size());
                        size_t n2 = std::min<size_t>(2, v2.size());
                        for (size_t a = 0; a < n1; ++a) {
                            for (size_t b = 0; b < n2; ++b) {
                                {
                                    PhraseCand pc;
                                    pc.tgt = v1[a].tgt;
                                    pc.tgt.insert(pc.tgt.end(), v2[b].tgt.begin(), v2[b].tgt.end());
                                    pc.btoks = v1[a].btoks;
                                    pc.btoks.insert(pc.btoks.end(), v2[b].btoks.begin(), v2[b].btoks.end());
                                    pc.rel_j = v1[a].rel_j;
                                    pc.rel_j.insert(pc.rel_j.end(), v2[b].rel_j.begin(), v2[b].rel_j.end());
                                    pc.p_kn_ef = 0.6f * (v1[a].p_ef + v2[b].p_ef);
                                    pc.p_kn_fe = 0.6f * (v1[a].p_fe + v2[b].p_fe);
                                    pc.lex_ef  = pc.p_kn_ef;
                                    pc.lex_fe  = pc.p_kn_fe;
                                    pc.log_cnt = 0.5f;
                                    pc.is_morph = 1.0f;
                                    for (int k = 0; k < 3; ++k) { pc.prev_msd[k] = def_prev_msd[k]; pc.next_msd[k] = def_next_msd[k]; }
                                    SpanOption so{pc, score_static(pc), 0.0f};
                                    so.future_est = so.static_score + weights[13]*pc.prev_msd[0] + weights[16]*pc.next_msd[0] + est_isolated_lm(pc, j1, -1);
                                    local.push_back(std::move(so));
                                }
                                if (delim != 0 && v1[a].tgt.size() == 1 && v2[b].tgt.size() == 1) {
                                    std::string joined = v_en.id2str[v1[a].tgt[0]] + std::string(1, delim) + v_en.id2str[v2[b].tgt[0]];
                                    uint32_t jid = v_en.lookup(joined);
                                    if (jid != Vocab::ID_UNK) {
                                        PhraseCand pc;
                                        pc.tgt = {jid};
                                        pc.btoks = {biling_model.lookup_pair(Vocab::ID_NULL, jid)};
                                        pc.rel_j = {0};
                                        pc.p_kn_ef = 0.5f * (v1[a].p_ef + v2[b].p_ef);
                                        pc.p_kn_fe = 0.5f * (v1[a].p_fe + v2[b].p_fe);
                                        pc.lex_ef = pc.p_kn_ef; pc.lex_fe = pc.p_kn_fe;
                                        pc.log_cnt = 0.7f;
                                        pc.is_morph = 1.0f;
                                        for (int k = 0; k < 3; ++k) { pc.prev_msd[k] = def_prev_msd[k]; pc.next_msd[k] = def_next_msd[k]; }
                                        SpanOption so{pc, score_static(pc), 0.0f};
                                        so.future_est = so.static_score + weights[13]*pc.prev_msd[0] + weights[16]*pc.next_msd[0] + est_isolated_lm(pc, j1, -1);
                                        local.push_back(std::move(so));
                                    }
                                }
                            }
                        }
                        {
                            PhraseCand pc;
                            pc.tgt = v2[0].tgt;
                            pc.tgt.insert(pc.tgt.end(), v1[0].tgt.begin(), v1[0].tgt.end());
                            pc.btoks = v2[0].btoks;
                            pc.btoks.insert(pc.btoks.end(), v1[0].btoks.begin(), v1[0].btoks.end());
                            pc.rel_j = v2[0].rel_j;
                            pc.rel_j.insert(pc.rel_j.end(), v1[0].rel_j.begin(), v1[0].rel_j.end());
                            pc.p_kn_ef = 0.6f * (v1[0].p_ef + v2[0].p_ef) - 0.35f;
                            pc.p_kn_fe = 0.6f * (v1[0].p_fe + v2[0].p_fe) - 0.35f;
                            pc.lex_ef = pc.p_kn_ef; pc.lex_fe = pc.p_kn_fe;
                            pc.log_cnt = 0.3f;
                            pc.is_morph = 1.0f;
                            for (int k = 0; k < 3; ++k) { pc.prev_msd[k] = def_prev_msd[k]; pc.next_msd[k] = def_next_msd[k]; }
                            SpanOption so{pc, score_static(pc), 0.0f};
                            so.future_est = so.static_score + weights[13]*pc.prev_msd[0] + weights[16]*pc.next_msd[0] + est_isolated_lm(pc, j1, -1);
                            local.push_back(std::move(so));
                        }
                    } else if (local.empty()) {
                        uint32_t peer = morph.find_inflectional_stem_peer(raw_src[j1], v_de);
                        if (peer != Vocab::ID_UNK && peer < pt.word_top3.size() && !pt.word_top3[peer].empty()) {
                            for (const auto& wt : pt.word_top3[peer]) {
                                PhraseCand pc;
                                pc.tgt = wt.tgt;
                                pc.btoks = wt.btoks;
                                pc.rel_j = wt.rel_j;
                                pc.p_kn_ef = wt.p_ef - 0.3f;
                                pc.p_kn_fe = wt.p_fe - 0.3f;
                                pc.lex_ef  = pc.p_kn_ef;
                                pc.lex_fe  = pc.p_kn_fe;
                                pc.log_cnt = 0.4f;
                                pc.is_morph = 1.0f;
                                for (int k = 0; k < 3; ++k) { pc.prev_msd[k] = def_prev_msd[k]; pc.next_msd[k] = def_next_msd[k]; }
                                SpanOption so{pc, score_static(pc), 0.0f};
                                so.future_est = so.static_score + weights[13]*pc.prev_msd[0] + weights[16]*pc.next_msd[0] + est_isolated_lm(pc, j1, -1);
                                local.push_back(std::move(so));
                            }
                        }
                    }
                }

                bool has_digit = false;
                if (j1 == j2) {
                    for (char ch : raw_src[j1]) if (ch >= '0' && ch <= '9') { has_digit = true; break; }
                }
                bool had_standard_phrase = (pid >= 0 && !pt.cands[pid].empty());
                if (j1 == j2 && (!had_standard_phrase || (has_digit && local.size() < 3))) {
                    uint32_t eid = v_en.lookup(raw_src[j1]);
                    bool already_present = false;
                    if (eid != Vocab::ID_UNK) {
                        for (const auto& ex : local) {
                            if (ex.cand.tgt.size() == 1 && ex.cand.tgt[0] == eid) { already_present = true; break; }
                        }
                    }
                    if (!already_present) {
                        uint32_t out_id = eid;
                        if (eid == Vocab::ID_UNK) {
                            out_id = V_en + static_cast<uint32_t>(local_oov_strs.size());
                            local_oov_strs.push_back(raw_src[j1]);
                        }
                        PhraseCand pc;
                        pc.tgt = {out_id};
                        pc.btoks = {(eid != Vocab::ID_UNK) ? biling_model.lookup_pair(Vocab::ID_NULL, eid) : BilingualTupleModel::BI_UNK};
                        pc.rel_j = {0};
                        pc.p_kn_ef = -5.5f; pc.p_kn_fe = -5.5f;
                        pc.lex_ef  = -5.5f; pc.lex_fe  = -5.5f;
                        pc.log_cnt = 0.0f;
                        pc.is_oov = (!had_standard_phrase) ? 1.0f : 0.5f;
                        for (int k = 0; k < 3; ++k) { pc.prev_msd[k] = def_prev_msd[k]; pc.next_msd[k] = def_next_msd[k]; }

                        SpanOption so{pc, score_static(pc), 0.0f};
                        so.future_est = so.static_score + weights[13]*pc.prev_msd[0] + weights[16]*pc.next_msd[0] + est_isolated_lm(pc, j1, -1);
                        local.push_back(std::move(so));
                    }
                }

                if (!local.empty()) {
                    std::sort(local.begin(), local.end(),
                        [](const SpanOption& a, const SpanOption& b) { return a.future_est > b.future_est; });
                    if (static_cast<int>(local.size()) > cfg.max_cands_per_span) {
                        local.resize(cfg.max_cands_per_span);
                    }
                    int idx_span = j1 * J + j2;
                    span_begin[idx_span] = static_cast<int32_t>(opt_pool.size());
                    best_span_est[idx_span] = local[0].future_est;
                    for (auto& so : local) opt_pool.push_back(std::move(so));
                    span_end[idx_span] = static_cast<int32_t>(opt_pool.size());
                }
            }
        }

        // 1b. Pre-collect matching Discontinuous 2-span Gappy Phrases ([a1..a2] ~ [b1..b2] -> E)
        std::vector<std::vector<GappyMatch>> gappy_at_left(J * 2);
        if (!pt.gappy_cands.empty()) {
            for (int a1 = 0; a1 < J; ++a1) {
                if (src_ids[a1] == Vocab::ID_UNK) continue;
                for (int alen = 1; alen <= 2 && a1 + alen <= J; ++alen) {
                    int a2 = a1 + alen - 1;
                    if (src_ids[a2] == Vocab::ID_UNK) break;
                    uint32_t ka0 = src_ids[a1];
                    uint32_t ka1 = (alen == 2) ? src_ids[a2] : 0U;
                    int b1_max = std::min(J - 1, a2 + 1 + PhraseTable::MAX_GAP_DIST);
                    for (int b1 = a2 + 2; b1 <= b1_max; ++b1) {
                        if (src_ids[b1] == Vocab::ID_UNK) continue;
                        for (int blen = 1; blen <= 2 && b1 + blen <= J; ++blen) {
                            int b2 = b1 + blen - 1;
                            if (src_ids[b2] == Vocab::ID_UNK) break;
                            GappyKey gk{ka0, ka1, src_ids[b1], (blen == 2) ? src_ids[b2] : 0U};
                            auto it = pt.gappy_cands.find(gk);
                            if (it == pt.gappy_cands.end()) continue;

                            float lgap = std::log(1.0f + static_cast<float>(b1 - a2 - 1));
                            std::vector<SpanOption> gloc;
                            gloc.reserve(it->second.size());
                            for (const auto& pc : it->second) {
                                SpanOption so;
                                so.cand = pc;
                                so.static_score = score_static(pc) + weights[22] * lgap;
                                float reord_est = weights[13] * pc.prev_msd[0] + weights[16] * pc.next_msd[0];
                                so.future_est = so.static_score + reord_est + est_isolated_lm(pc, a1, b1);
                                gloc.push_back(std::move(so));
                            }
                            std::sort(gloc.begin(), gloc.end(),
                                [](const SpanOption& x, const SpanOption& y) { return x.future_est > y.future_est; });
                            if (gloc.size() > 6) gloc.resize(6);

                            GappyMatch gm;
                            gm.b1 = static_cast<int16_t>(b1);
                            gm.b2 = static_cast<int16_t>(b2);
                            gm.log_gap = lgap;
                            gm.opt_begin = static_cast<int32_t>(opt_pool.size());
                            for (auto& so : gloc) opt_pool.push_back(std::move(so));
                            gm.opt_end = static_cast<int32_t>(opt_pool.size());
                            gappy_at_left[a1 * 2 + (alen - 1)].push_back(gm);
                        }
                    }
                }
            }
        }

        // 2. Future cost DP over all contiguous intervals [a, b]
        std::vector<float> future_dp(J * J, -1e20f);
        for (int len = 1; len <= J; ++len) {
            for (int a = 0; a + len <= J; ++a) {
                int b = a + len - 1;
                float best = best_span_est[a * J + b];
                int k_lim = std::min(b - 1, a + PhraseTable::MAX_SRC_LEN - 1);
                for (int k = a; k <= k_lim; ++k) {
                    float lhs = best_span_est[a * J + k];
                    if (lhs > -1e19f) {
                        float cand = lhs + future_dp[(k + 1) * J + b];
                        if (cand > best) best = cand;
                    }
                }
                future_dp[a * J + b] = best;
            }
        }

        auto compute_future_cost = [&](const CovMask& cov) -> float {
            float tot = 0.0f;
            int j = 0;
            while (j < J) {
                if (cov.get(j)) ++j;
                else {
                    int start = j;
                    while (j < J && !cov.get(j)) ++j;
                    tot += future_dp[start * J + (j - 1)];
                }
            }
            return tot;
        };

        // 3. Stack beam search with per-stack recombination
        std::vector<LatticeNode> nodes;
        std::vector<LatticeArc> arcs;
        nodes.reserve((J + 2) * cfg.beam_size * 2);
        arcs.reserve((J + 2) * cfg.beam_size * 7);

        LatticeNode start_node;
        start_node.key.block_L = -1;
        start_node.key.block_R = -1;
        start_node.key.last_end = -1;
        start_node.key.w_lm = word_lm.bos_state;
        start_node.key.c_lm = class_lm.bos_state;
        start_node.win_b_lm = biling_model.lm.bos_state;
        start_node.win_o_lm = osm_model.lm.bos_state;
        start_node.win_last_j = -1;
        start_node.best_inside = 0.0f;
        start_node.est_total = future_dp[0 * J + (J - 1)];
        start_node.has_prev_phrase = false;
        nodes.push_back(start_node);

        std::vector<std::vector<uint32_t>> stacks(J + 1);
        std::vector<float> stack_best_est(J + 1, -1e30f);
        std::vector<std::unordered_map<RecombKey, uint32_t, RecombKeyHasher>> stack_maps(J + 1);

        stacks[0].push_back(0);
        stack_best_est[0] = start_node.est_total;

        static constexpr float PRUNE_SLACK = 2.4f;

        auto push_options = [&](
            uint32_t u_id, const RecombKey& u_key, uint32_t u_blm, uint32_t u_olm, int16_t u_last_j,
            float u_inside, bool u_has_prev, const float u_prev_next_msd[3],
            int j1, int j2_anchor, int gappy_b1, int new_cov_cnt, const CovMask& ncov, float fut,
            float fwd_dist, float bwd_dist, float dist_pen,
            int32_t ob, int32_t oe, float log_gap_val)
        {
            float span_optimistic_floor = stack_best_est[new_cov_cnt] - (cfg.beam_margin + PRUNE_SLACK);
            if (static_cast<int>(stacks[new_cov_cnt].size()) >= cfg.beam_size &&
                u_inside + dist_pen + opt_pool[ob].future_est + fut < span_optimistic_floor) {
                return;
            }

            int nbL = j1;
            while (nbL > 0 && ncov.get(nbL - 1)) --nbL;
            int nbR = j2_anchor;
            while (nbR + 1 < J && ncov.get(nbR + 1)) ++nbR;

            uint8_t orient = 2;
            if (!u_has_prev) {
                orient = (j1 == 0) ? 0 : 2;
            } else {
                if (j1 == u_key.block_R + 1) orient = 0;
                else if (j2_anchor == u_key.block_L - 1) orient = 1;
                else orient = 2;
            }

            auto& dst_map = stack_maps[new_cov_cnt];
            auto& dst_stk = stacks[new_cov_cnt];
            float prev_next_bonus = u_has_prev ? (weights[16 + orient] * u_prev_next_msd[orient]) : 0.0f;

            for (int32_t oi = ob; oi < oe; ++oi) {
                const SpanOption& so = opt_pool[oi];
                if (oi >= ob + 3 && static_cast<int>(dst_stk.size()) >= cfg.beam_size &&
                    u_inside + dist_pen + so.future_est + fut < stack_best_est[new_cov_cnt] - (cfg.beam_margin + PRUNE_SLACK)) {
                    break;
                }
                const PhraseCand& pc = so.cand;

                uint32_t w_st = u_key.w_lm;
                uint32_t c_st = u_key.c_lm;
                uint32_t b_st = u_blm;
                uint32_t o_st = u_olm;
                int cur_pj = static_cast<int>(u_last_j);
                float w_ll = 0.0f, c_ll = 0.0f, b_ll = 0.0f, o_ll = 0.0f;

                for (size_t k = 0; k < pc.tgt.size(); ++k) {
                    uint32_t tw = pc.tgt[k];
                    uint32_t wid = (tw < V_en) ? tw : Vocab::ID_UNK;
                    uint32_t cid = (tw < V_en) ? cls_en.word2class[tw] : unk_cls_en;
                    uint32_t bid = (k < pc.btoks.size()) ? pc.btoks[k] : BilingualTupleModel::BI_UNK;
                    int8_t rj = (k < pc.rel_j.size()) ? pc.rel_j[k] : static_cast<int8_t>(0);
                    int abs_j = -1;
                    if (rj >= 0) {
                        abs_j = (gappy_b1 >= 0 && rj >= 4) ? (gappy_b1 + (rj - 4)) : (j1 + rj);
                    }
                    uint32_t cf = (abs_j >= 0 && abs_j < J) ? src_cls[abs_j] : WordClusterer::CLS_NULL;
                    uint32_t jb = OperationSequenceModel::jump_bucket(abs_j, cur_pj);
                    if (abs_j >= 0) cur_pj = abs_j;

                    w_ll += word_lm.step(w_st, wid);
                    c_ll += class_lm.step(c_st, cid) + w_given_c[wid];
                    b_ll += biling_model.lm.step(b_st, bid);
                    o_ll += osm_model.lm.step(o_st, osm_model.pack_op(cf, cid, jb));
                }

                float ascore = so.static_score +
                               weights[0]  * w_ll +
                               weights[1]  * c_ll +
                               weights[2]  * b_ll +
                               weights[23] * o_ll +
                               dist_pen +
                               weights[13 + orient] * pc.prev_msd[orient] +
                               prev_next_bonus;

                float new_inside = u_inside + ascore;
                float new_total  = new_inside + fut;

                if (static_cast<int>(dst_stk.size()) >= cfg.beam_size &&
                    new_total < stack_best_est[new_cov_cnt] - cfg.beam_margin) {
                    continue;
                }
                if (new_total > stack_best_est[new_cov_cnt]) {
                    stack_best_est[new_cov_cnt] = new_total;
                }

                LatticeArc arc;
                arc.from_node = u_id;
                arc.opt_idx = oi;
                arc.arc_score = ascore;

                auto& df = arc.delta_feats;
                df[0]  = w_ll;
                df[1]  = c_ll;
                df[2]  = b_ll;
                df[3]  = pc.p_kn_ef;
                df[4]  = pc.p_kn_fe;
                df[5]  = pc.lex_ef;
                df[6]  = pc.lex_fe;
                df[7]  = pc.log_cnt;
                df[8]  = static_cast<float>(pc.tgt.size());
                df[9]  = 1.0f;
                df[10] = pc.is_singleton;
                df[11] = fwd_dist;
                df[12] = bwd_dist;
                df[13 + orient] = pc.prev_msd[orient];
                if (u_has_prev) df[16 + orient] = u_prev_next_msd[orient];
                df[19] = pc.is_oov;
                df[20] = pc.is_morph;
                df[21] = pc.is_gappy;
                df[22] = log_gap_val;
                df[23] = o_ll;

                RecombKey nkey;
                nkey.cov = ncov;
                nkey.block_L = static_cast<int16_t>(nbL);
                nkey.block_R = static_cast<int16_t>(nbR);
                nkey.last_end = static_cast<int16_t>(j2_anchor);
                nkey.w_lm = w_st;
                nkey.c_lm = c_st;

                uint32_t arc_id = static_cast<uint32_t>(arcs.size());
                arcs.push_back(arc);

                auto it = dst_map.find(nkey);
                if (it == dst_map.end()) {
                    uint32_t v_id = static_cast<uint32_t>(nodes.size());
                    LatticeNode vn;
                    vn.key = nkey;
                    vn.win_b_lm = b_st;
                    vn.win_o_lm = o_st;
                    vn.win_last_j = static_cast<int16_t>(cur_pj);
                    vn.best_inside = new_inside;
                    vn.est_total = new_total;
                    vn.has_prev_phrase = true;
                    vn.win_next_msd[0] = pc.next_msd[0];
                    vn.win_next_msd[1] = pc.next_msd[1];
                    vn.win_next_msd[2] = pc.next_msd[2];
                    vn.in_arcs.push_back(arc_id);
                    nodes.push_back(std::move(vn));
                    dst_map.emplace(nkey, v_id);
                    dst_stk.push_back(v_id);
                } else {
                    uint32_t v_id = it->second;
                    auto& vn = nodes[v_id];
                    vn.in_arcs.push_back(arc_id);
                    if (new_inside > vn.best_inside) {
                        vn.best_inside = new_inside;
                        vn.est_total = new_total;
                        vn.win_b_lm = b_st;
                        vn.win_o_lm = o_st;
                        vn.win_last_j = static_cast<int16_t>(cur_pj);
                        vn.win_next_msd[0] = pc.next_msd[0];
                        vn.win_next_msd[1] = pc.next_msd[1];
                        vn.win_next_msd[2] = pc.next_msd[2];
                    }
                }
            }
        };

        for (int cov_cnt = 0; cov_cnt < J; ++cov_cnt) {
            std::unordered_map<RecombKey, uint32_t, RecombKeyHasher>().swap(stack_maps[cov_cnt]);

            auto& stk = stacks[cov_cnt];
            if (stk.empty()) continue;

            std::sort(stk.begin(), stk.end(), [&](uint32_t a, uint32_t b) {
                return nodes[a].est_total > nodes[b].est_total;
            });
            float best_est = nodes[stk[0]].est_total;
            size_t keep = 0;
            for (; keep < stk.size() && static_cast<int>(keep) < cfg.beam_size; ++keep) {
                if (nodes[stk[keep]].est_total < best_est - cfg.beam_margin) break;
            }
            if (keep == 0) keep = 1;
            stk.resize(keep);

            for (uint32_t u_id : stk) {
                const RecombKey u_key   = nodes[u_id].key;
                const uint32_t u_blm    = nodes[u_id].win_b_lm;
                const uint32_t u_olm    = nodes[u_id].win_o_lm;
                const int16_t u_last_j  = nodes[u_id].win_last_j;
                const float u_inside    = nodes[u_id].best_inside;
                const bool u_has_prev   = nodes[u_id].has_prev_phrase;
                float u_prev_next_msd[3] = {
                    nodes[u_id].win_next_msd[0],
                    nodes[u_id].win_next_msd[1],
                    nodes[u_id].win_next_msd[2]
                };

                int first_uncov = 0;
                while (first_uncov < J && u_key.cov.get(first_uncov)) ++first_uncov;
                if (first_uncov >= J) continue;

                int j1_lim = std::min(J - 1, first_uncov + cfg.reorder_window);
                for (int j1 = first_uncov; j1 <= j1_lim; ++j1) {
                    if (u_key.cov.get(j1)) continue;
                    int jump_diff = j1 - (static_cast<int>(u_key.last_end) + 1);
                    if (std::abs(jump_diff) > cfg.max_jump_dist && j1 != first_uncov) continue;

                    float fwd_dist = (jump_diff > 0) ? static_cast<float>(jump_diff) : 0.0f;
                    float bwd_dist = (jump_diff < 0) ? static_cast<float>(-jump_diff) : 0.0f;
                    float dist_pen = weights[11] * fwd_dist + weights[12] * bwd_dist;

                    int j2_max = std::min(J - 1, j1 + PhraseTable::MAX_SRC_LEN - 1);
                    for (int j2 = j1; j2 <= j2_max; ++j2) {
                        if (u_key.cov.get(j2)) break;

                        int alen = j2 - j1 + 1;
                        int sp_idx = j1 * J + j2;
                        int32_t ob = span_begin[sp_idx], oe = span_end[sp_idx];
                        if (ob < oe) {
                            int new_cov_cnt = cov_cnt + alen;
                            CovMask ncov = u_key.cov;
                            ncov.set_range(j1, j2);
                            float fut = (new_cov_cnt == J) ? 0.0f : compute_future_cost(ncov);
                            push_options(u_id, u_key, u_blm, u_olm, u_last_j, u_inside, u_has_prev, u_prev_next_msd,
                                         j1, j2, -1, new_cov_cnt, ncov, fut, fwd_dist, bwd_dist, dist_pen,
                                         ob, oe, 0.0f);
                        }

                        if (alen <= 2 && !gappy_at_left[j1 * 2 + (alen - 1)].empty()) {
                            for (const auto& gm : gappy_at_left[j1 * 2 + (alen - 1)]) {
                                if (u_key.cov.any_range(gm.b1, gm.b2)) continue;
                                int blen = gm.b2 - gm.b1 + 1;
                                int new_cov_cnt = cov_cnt + alen + blen;
                                CovMask ncov = u_key.cov;
                                ncov.set_range(j1, j2);
                                ncov.set_range(gm.b1, gm.b2);
                                float fut = (new_cov_cnt == J) ? 0.0f : compute_future_cost(ncov);
                                push_options(u_id, u_key, u_blm, u_olm, u_last_j, u_inside, u_has_prev, u_prev_next_msd,
                                             j1, j2, gm.b1, new_cov_cnt, ncov, fut, fwd_dist, bwd_dist, dist_pen,
                                             gm.opt_begin, gm.opt_end, gm.log_gap);
                            }
                        }
                    }
                }
            }
        }
        stack_maps.clear();

        if (stacks[J].empty()) {
            NBestHyp fb;
            for (int j = 0; j < J; ++j) {
                fb.surface.push_back(raw_src[j]);
                fb.words.push_back(v_en.lookup(raw_src[j]));
            }
            return {fb};
        }

        {
            auto& stkJ = stacks[J];
            std::sort(stkJ.begin(), stkJ.end(), [&](uint32_t a, uint32_t b) {
                return nodes[a].best_inside > nodes[b].best_inside;
            });
            if (static_cast<int>(stkJ.size()) > cfg.beam_size * 2) stkJ.resize(cfg.beam_size * 2);
        }

        uint32_t goal_id = static_cast<uint32_t>(nodes.size());
        LatticeNode goal_node;
        for (uint32_t u_id : stacks[J]) {
            const auto& un = nodes[u_id];
            uint32_t w_st = un.key.w_lm;
            uint32_t c_st = un.key.c_lm;
            uint32_t b_st = un.win_b_lm;
            uint32_t o_st = un.win_o_lm;

            float w_eos = word_lm.step(w_st, Vocab::ID_EOS);
            float c_eos = class_lm.step(c_st, WordClusterer::CLS_EOS);
            float b_eos = biling_model.lm.step(b_st, BilingualTupleModel::BI_EOS);
            float o_eos = osm_model.lm.step(o_st, osm_model.pack_op(
                WordClusterer::CLS_EOS, WordClusterer::CLS_EOS,
                OperationSequenceModel::jump_bucket(J, static_cast<int>(un.win_last_j))));
            o_eos += osm_model.lm.step(o_st, OperationSequenceModel::OP_EOS);

            uint8_t eos_orient = (un.key.block_R == J - 1) ? 0 : 2;
            LatticeArc arc;
            arc.from_node = u_id;
            arc.opt_idx = -1;
            arc.delta_feats[0]  = w_eos;
            arc.delta_feats[1]  = c_eos;
            arc.delta_feats[2]  = b_eos;
            arc.delta_feats[23] = o_eos;
            if (un.has_prev_phrase) {
                arc.delta_feats[16 + eos_orient] = un.win_next_msd[eos_orient];
            }
            arc.arc_score = weights[0] * w_eos + weights[1] * c_eos +
                            weights[2] * b_eos + weights[23] * o_eos +
                            (un.has_prev_phrase ? (weights[16 + eos_orient] * un.win_next_msd[eos_orient]) : 0.0f);

            uint32_t aid = static_cast<uint32_t>(arcs.size());
            arcs.push_back(arc);
            goal_node.in_arcs.push_back(aid);
            if (un.best_inside + arc.arc_score > goal_node.best_inside) {
                goal_node.best_inside = un.best_inside + arc.arc_score;
            }
        }
        nodes.push_back(std::move(goal_node));

        // Always extract at least 120 unique lattice hypotheses to evaluate exact R2L Word & Class MKN residuals
        const int extract_k = std::max(cfg.nbest_size, 120);

        for (auto& nd : nodes) {
            if (nd.in_arcs.size() > 1) {
                std::sort(nd.in_arcs.begin(), nd.in_arcs.end(), [&](uint32_t a, uint32_t b) {
                    float va = nodes[arcs[a].from_node].best_inside + arcs[a].arc_score;
                    float vb = nodes[arcs[b].from_node].best_inside + arcs[b].arc_score;
                    return va > vb;
                });
                if (nd.in_arcs.size() > 12) nd.in_arcs.resize(12);
            }
        }

        struct SearchStep {
            uint32_t arc_id;
            int32_t next_step;
            float suffix_score;
        };
        std::vector<SearchStep> steps;
        steps.reserve(extract_k * 20);

        struct PQItem {
            float total_est;
            uint32_t node_id;
            int32_t step_idx;
            float suffix_score;
            bool operator<(const PQItem& o) const { return total_est < o.total_est; }
        };

        std::priority_queue<PQItem> pq;
        pq.push({nodes[goal_id].best_inside, goal_id, -1, 0.0f});

        std::vector<NBestHyp> results;
        results.reserve(extract_k);
        std::unordered_set<uint64_t> seen_hashes;

        int max_pops = std::max(500, extract_k * 22);
        int pops = 0;

        while (!pq.empty() && static_cast<int>(results.size()) < extract_k && pops < max_pops) {
            PQItem cur = pq.top();
            pq.pop();
            pops++;

            if (cur.node_id == 0) {
                NBestHyp hyp;
                int32_t s_idx = cur.step_idx;
                while (s_idx >= 0) {
                    const auto& st = steps[s_idx];
                    const auto& arc = arcs[st.arc_id];
                    for (int f = 0; f < NUM_FEATS; ++f) hyp.feats[f] += arc.delta_feats[f];
                    if (arc.opt_idx >= 0) {
                        for (uint32_t tw : opt_pool[arc.opt_idx].cand.tgt) hyp.words.push_back(tw);
                    }
                    s_idx = st.next_step;
                }
                if (hyp.words.empty()) continue;

                uint64_t h = hash_uint32_span(hyp.words.data(), hyp.words.size());
                if (!seen_hashes.insert(h).second) continue;

                // Score exact Right-to-Left 5-gram Word MKN LM & 6-gram Class MKN LM residuals
                uint32_t rw_st = r2l_word_lm.bos_state;
                uint32_t rc_st = r2l_class_lm.bos_state;
                float r2l_w = 0.0f, r2l_c = 0.0f;
                for (int idx = static_cast<int>(hyp.words.size()) - 1; idx >= 0; --idx) {
                    uint32_t tw  = hyp.words[idx];
                    uint32_t wid = (tw < V_en) ? tw : Vocab::ID_UNK;
                    uint32_t cid = (tw < V_en) ? cls_en.word2class[tw] : unk_cls_en;
                    r2l_w += r2l_word_lm.step(rw_st, wid);
                    r2l_c += r2l_class_lm.step(rc_st, cid) + w_given_c[wid];
                }
                r2l_w += r2l_word_lm.step(rw_st, Vocab::ID_EOS);
                r2l_c += r2l_class_lm.step(rc_st, WordClusterer::CLS_EOS);

                hyp.feats[24] = r2l_w - hyp.feats[0];
                hyp.feats[25] = r2l_c - hyp.feats[1];

                float dot_sc = 0.0f;
                for (int f = 0; f < NUM_FEATS; ++f) dot_sc += weights[f] * hyp.feats[f];
                hyp.model_score = dot_sc;

                hyp.surface.reserve(hyp.words.size());
                for (uint32_t tw : hyp.words) {
                    hyp.surface.push_back((tw < V_en) ? v_en.id2str[tw] : local_oov_strs[tw - V_en]);
                }
                results.push_back(std::move(hyp));
                continue;
            }

            const auto& nd = nodes[cur.node_id];
            for (uint32_t aid : nd.in_arcs) {
                const auto& arc = arcs[aid];
                float nsuf = cur.suffix_score + arc.arc_score;
                float tot = nodes[arc.from_node].best_inside + nsuf;
                int32_t nstep = static_cast<int32_t>(steps.size());
                steps.push_back({aid, cur.step_idx, nsuf});
                pq.push({tot, arc.from_node, nstep, nsuf});
            }
        }

        std::sort(results.begin(), results.end(), [](const NBestHyp& a, const NBestHyp& b) {
            return a.model_score > b.model_score;
        });
        if (static_cast<int>(results.size()) > cfg.nbest_size) {
            results.resize(cfg.nbest_size);
        }
        return results;
    }

    std::vector<std::vector<NBestHyp>> decode_corpus(
        const std::vector<std::vector<std::string>>& raw_sents,
        const std::vector<std::vector<uint32_t>>& id_sents,
        const std::array<float, NUM_FEATS>& weights,
        const DecodeConfig& cfg,
        int n_threads = 4) const
    {
        omp_set_num_threads(n_threads);
        const size_t N = raw_sents.size();
        std::vector<std::vector<NBestHyp>> out(N);
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t s = 0; s < N; ++s) {
            out[s] = decode_sentence(raw_sents[s], id_sents[s], weights, cfg);
        }
        return out;
    }
};
