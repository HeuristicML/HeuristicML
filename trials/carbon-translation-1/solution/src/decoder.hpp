#pragma once
#include "common.hpp"
#include "bilingual_lm.hpp"
#include "lm.hpp"
#include "phrasetable.hpp"
#include "word_classes.hpp"
#include <queue>

namespace smt {

struct HierSpanStack {
    static constexpr int MAX_SPANS = 8;
    struct Span {
        uint8_t l = 0, r = 0;
        bool operator==(const Span& o) const { return l == o.l && r == o.r; }
    };
    std::array<Span, MAX_SPANS> s{};
    uint8_t sz = 0;

    bool operator==(const HierSpanStack& o) const {
        if (sz != o.sz) return false;
        for (uint8_t i = 0; i < sz; ++i) {
            if (!(s[i] == o.s[i])) return false;
        }
        return true;
    }

    int classify(int i1, int i2) const {
        if (sz == 0) return (i1 == 0) ? ORI_M : ORI_DR;
        const Span& top = s[sz - 1];
        if (i1 == static_cast<int>(top.r) + 1) return ORI_M;
        if (i2 + 1 == static_cast<int>(top.l)) return ORI_S;
        if (i1 > static_cast<int>(top.r)) return ORI_DR;
        return ORI_DL;
    }

    void push_and_reduce(int i1, int i2) {
        Span cur{static_cast<uint8_t>(i1), static_cast<uint8_t>(i2)};
        if (sz == MAX_SPANS) {
            for (int k = 1; k < MAX_SPANS; ++k) s[k - 1] = s[k];
            sz = MAX_SPANS - 1;
        }
        s[sz++] = cur;
        while (sz >= 2) {
            Span& a = s[sz - 2];
            Span& b = s[sz - 1];
            if (static_cast<int>(a.r) + 1 == static_cast<int>(b.l)) {
                a.r = b.r;
                --sz;
            } else if (static_cast<int>(b.r) + 1 == static_cast<int>(a.l)) {
                a.l = b.l;
                --sz;
            } else {
                break;
            }
        }
    }

    uint64_t full_hash() const {
        uint64_t h = mix64(0x9e3779b97f4a7c15ULL ^ sz);
        for (uint8_t i = 0; i < sz; ++i) {
            h = hash_combine(h, (static_cast<uint64_t>(s[i].l) << 8) | s[i].r);
        }
        return h;
    }
};

struct DecodedCandidate {
    std::vector<WordId> words;
    FeatVec feats{};
    double score = 0.0;
};

struct DecoderConfig {
    int beam_size = 48;
    int distortion_limit = 9;
    int max_phrase_cands = 20;
    int max_gappy_cands = 8;
    int nbest_size = 150;
    bool use_mbr = true;
    double mbr_scale = 1.0;
};

class PhraseDecoder {
public:
    using WordLM = ModifiedKneserNeyLM<7>;
    using ClassLM = ModifiedKneserNeyLM<7>;

    PhraseDecoder(const PhraseTable& pt,
                  const WordLM& word_lm,
                  const ClassLM& class_lm,
                  const BilingualModelSuite& bi_suite,
                  const WordClusterer& src_cls,
                  const WordClusterer& tgt_cls,
                  const Vocab& src_vocab,
                  const Vocab& tgt_vocab)
        : pt_(pt),
          word_lm_(word_lm),
          class_lm_(class_lm),
          bi_suite_(bi_suite),
          src_cls_(src_cls),
          tgt_cls_(tgt_cls),
          src_vocab_(src_vocab),
          tgt_vocab_(tgt_vocab) {}

    std::vector<DecodedCandidate> decode_nbest(
        const std::vector<WordId>& src_sent,
        const std::array<double, NUM_FEATURES>& weights,
        const DecoderConfig& cfg,
        bool apply_mbr_to_top = false) const {

        if (src_sent.empty()) {
            DecodedCandidate empty_cand;
            WordId dot = tgt_vocab_.lookup(".");
            if (dot != UNK_ID) empty_cand.words.push_back(dot);
            return {empty_cand};
        }

        if (src_sent.size() > 220) {
            return decode_chunked(src_sent, weights, cfg, apply_mbr_to_top);
        }

        int L = static_cast<int>(src_sent.size());

        std::vector<TargetPhrase> oov_phrases(L);
        std::vector<uint8_t> has_oov_fallback(L, 0);
        for (int i = 0; i < L; ++i) {
            if (pt_.lookup_contig(&src_sent[i], 1) == nullptr) {
                has_oov_fallback[i] = 1;
                TargetPhrase& tp = oov_phrases[i];
                const std::string& sw = src_vocab_.str(src_sent[i]);
                WordId tw = tgt_vocab_.lookup(sw);
                if (tw == UNK_ID) tw = EOS_ID;
                tp.words = {tw};
                tp.bi_ids = {UNK_ID};
                tp.src_cls_ids = {static_cast<uint8_t>(std::clamp(src_cls_.cls(src_sent[i]), 0, 63))};
                tp.local_src_off = {0};
                tp.mkn_ef = -2.5f;
                tp.mkn_fe = -2.5f;
                tp.rf_ef = -2.5f;
                tp.rf_fe = -2.5f;
                tp.lex_ef = -2.5f;
                tp.lex_fe = -2.5f;
                tp.singleton = 0.0f;
                tp.gappy_ind = 0.0f;
                tp.oov_comp = 1.0f;
                tp.fwd_reord = {-0.3f, -1.0f, -1.2f, -1.2f};
                tp.bwd_reord = {-0.3f, -1.0f, -1.2f, -1.2f};
                tp.int_w_lm = word_lm_.query_raw(&tw, 1);
                WordId cw = static_cast<WordId>(tgt_cls_.cls(tw));
                tp.int_c_lm = class_lm_.query_raw(&cw, 1) + tgt_cls_.emit_log10(tw);
                WordId bw = UNK_ID;
                tp.int_bi_lm = bi_suite_.bi_lex_lm.query_raw(&bw, 1);
                WordId ow = bi_suite_.pack_osm(tgt_cls_.cls(tw), tp.src_cls_ids[0], 2);
                tp.int_osm_lm = bi_suite_.osm_cls_lm.query_raw(&ow, 1);
            }
        }

        static constexpr double NEG_INF = -1e18;
        static constexpr int MAX_P = PhraseTable::MAX_PHRASE_LEN;

        struct ScoredCand {
            const TargetPhrase* tp;
            double iso_score;
            float src_ctx_feat;
        };
        struct GappyMatch {
            int i2, i3, i4, cov_add, gap_len;
            std::vector<ScoredCand> cands;
        };

        std::vector<std::vector<ScoredCand>> sent_contig(L * (MAX_P + 1));
        std::vector<std::vector<GappyMatch>> sent_gappy(L);
        std::vector<double> span_best(L * L, NEG_INF);

        auto compute_upper_iso = [&](const TargetPhrase& tp, float ctx_feat) -> double {
            double sc = 0.0;
            sc += weights[F_PHR_MKN_EF] * tp.mkn_ef;
            sc += weights[F_PHR_MKN_FE] * tp.mkn_fe;
            sc += weights[F_PHR_RF_EF]  * tp.rf_ef;
            sc += weights[F_PHR_RF_FE]  * tp.rf_fe;
            sc += weights[F_LEX_EF]     * tp.lex_ef;
            sc += weights[F_LEX_FE]     * tp.lex_fe;
            sc += weights[F_WORD_PEN]   * static_cast<double>(tp.words.size());
            sc += weights[F_PHRASE_PEN] * 1.0;
            sc += weights[F_SINGLETON]  * tp.singleton;
            sc += weights[F_GAPPY_IND]  * tp.gappy_ind;
            sc += weights[F_OOV_COMP]   * tp.oov_comp;
            sc += weights[F_SRC_CTX]    * ctx_feat;

            double best_r = -1e9;
            for (int o = 0; o < 4; ++o) {
                best_r = std::max(best_r, weights[F_REORD_FWD_M + o] * tp.fwd_reord[o]);
            }
            sc += best_r;

            sc += weights[F_LM_WORD] * tp.int_w_lm +
                  weights[F_LM_CLASS] * tp.int_c_lm +
                  weights[F_LM_BI_LEX] * tp.int_bi_lm +
                  weights[F_LM_OSM_CLS] * tp.int_osm_lm;
            return sc;
        };

        for (int i = 0; i < L; ++i) {
            int lc = std::clamp((i > 0) ? src_cls_.cls(src_sent[i - 1]) : static_cast<int>(BOS_ID), 0, 63);
            int max_l = std::min(MAX_P, L - i);
            for (int len = 1; len <= max_l; ++len) {
                int rc = std::clamp((i + len < L) ? src_cls_.cls(src_sent[i + len]) : static_cast<int>(EOS_ID), 0, 63);
                const auto* raw = pt_.lookup_contig(&src_sent[i], len);
                auto& dest = sent_contig[i * (MAX_P + 1) + len];
                if (raw && !raw->empty()) {
                    dest.reserve(raw->size());
                    for (const auto& tp : *raw) {
                        float cf = 0.02f * static_cast<float>(tp.lctx_q[lc] + tp.rctx_q[rc]);
                        dest.push_back({&tp, compute_upper_iso(tp, cf), cf});
                    }
                    std::sort(dest.begin(), dest.end(), [](const ScoredCand& a, const ScoredCand& b) {
                        return a.iso_score > b.iso_score;
                    });
                    if (static_cast<int>(dest.size()) > cfg.max_phrase_cands) {
                        dest.resize(cfg.max_phrase_cands);
                    }
                    span_best[i * L + (i + len - 1)] = dest[0].iso_score;
                } else if (len == 1 && has_oov_fallback[i]) {
                    double sc = compute_upper_iso(oov_phrases[i], 0.0f);
                    dest.push_back({&oov_phrases[i], sc, 0.0f});
                    span_best[i * L + i] = sc;
                }
            }
            if (pt_.enable_gappy) {
                for (int l1 = 1; l1 <= PhraseTable::MAX_GAP_PART && i + l1 < L; ++l1) {
                    int i2 = i + l1 - 1;
                    int max_i3 = std::min(L - 1, i2 + 1 + PhraseTable::MAX_GAP_DIST);
                    for (int i3 = i2 + 2; i3 <= max_i3; ++i3) {
                        for (int l2 = 1; l2 <= PhraseTable::MAX_GAP_PART && i3 + l2 <= L; ++l2) {
                            const auto* gc = pt_.lookup_gappy(&src_sent[i], l1, &src_sent[i3], l2);
                            if (gc && !gc->empty()) {
                                GappyMatch gm{i2, i3, i3 + l2 - 1, l1 + l2, i3 - (i2 + 1), {}};
                                gm.cands.reserve(gc->size());
                                for (const auto& tp : *gc) {
                                    gm.cands.push_back({&tp, compute_upper_iso(tp, 0.0f), 0.0f});
                                }
                                std::sort(gm.cands.begin(), gm.cands.end(), [](const ScoredCand& a, const ScoredCand& b) {
                                    return a.iso_score > b.iso_score;
                                });
                                if (static_cast<int>(gm.cands.size()) > cfg.max_gappy_cands) {
                                    gm.cands.resize(cfg.max_gappy_cands);
                                }
                                sent_gappy[i].push_back(std::move(gm));
                            }
                        }
                    }
                }
            }
        }

        std::vector<double> future_cost = span_best;
        for (int len = 2; len <= L; ++len) {
            for (int i = 0; i + len - 1 < L; ++i) {
                int j = i + len - 1;
                double best = future_cost[i * L + j];
                for (int k = i; k < j; ++k) {
                    double v = future_cost[i * L + k] + future_cost[(k + 1) * L + j];
                    if (v > best) best = v;
                }
                future_cost[i * L + j] = best;
            }
        }

        auto calc_future_heuristic = [&](const BitSet256& cov) -> double {
            double h = 0.0;
            int i = 0;
            while (i < L) {
                while (i < L && cov.test(i)) ++i;
                if (i >= L) break;
                int j = i;
                while (j + 1 < L && !cov.test(j + 1)) ++j;
                h += future_cost[i * L + j];
                i = j + 1;
            }
            return h;
        };

        struct LatticeArc {
            int parent_node = -1;
            const std::vector<WordId>* phrase_words = nullptr;
            FeatVec step_feats{};
            double total_score = NEG_INF;
            double step_score = 0.0;
        };

        struct LatticeNode {
            BitSet256 cov;
            WordLM::State w_st;
            ClassLM::State c_st;
            WordLM::State bi_st;
            ClassLM::State osm_st;
            HierSpanStack hier;
            int next_exp_pos = 0;
            int last_aligned_src = -1;
            bool has_prev = false;
            std::array<float, 4> prev_bwd = {0, 0, 0, 0};

            double best_score = NEG_INF;
            double rank_score = NEG_INF;
            std::vector<LatticeArc> arcs;

            uint64_t state_hash() const {
                uint64_t h = cov.hash();
                h = hash_combine(h, w_st.hash());
                h = hash_combine(h, c_st.hash());
                h = hash_combine(h, hier.full_hash());
                h = hash_combine(h, static_cast<uint64_t>(next_exp_pos));
                return h == 0 ? 1ULL : h;
            }

            bool same_state(const LatticeNode& o) const {
                return next_exp_pos == o.next_exp_pos &&
                       cov == o.cov &&
                       w_st == o.w_st &&
                       c_st == o.c_st &&
                       hier == o.hier;
            }
        };

        std::vector<LatticeNode> nodes;
        nodes.reserve(static_cast<size_t>(L + 2) * cfg.beam_size * 3);

        std::vector<std::vector<int>> stacks(L + 1);
        std::vector<double> stack_best_rank(L + 1, NEG_INF);
        std::vector<FlatMap<int>> stack_maps(L + 1);
        for (int k = 1; k <= L; ++k) {
            stack_maps[k].reserve(static_cast<size_t>(cfg.beam_size * 4));
        }

        const double w_scale = std::max(1e-3,
            std::abs(weights[F_LM_WORD]) + 0.5 * std::abs(weights[F_LM_CLASS]) +
            0.5 * std::abs(weights[F_LM_BI_LEX]) + 0.5 * std::abs(weights[F_LM_OSM_CLS]) +
            0.5 * std::abs(weights[F_PHR_MKN_EF]) + 0.5 * std::abs(weights[F_PHR_MKN_FE]) +
            0.5 * std::abs(weights[F_PHR_RF_EF]));
        const double BEAM_MARGIN = 2.35 * w_scale;
        const double EARLY_ISO_SLACK = 1.10 * w_scale;

        LatticeNode root;
        root.w_st = word_lm_.initial_state();
        root.c_st = class_lm_.initial_state();
        root.bi_st = bi_suite_.bi_lex_lm.initial_state();
        root.osm_st = bi_suite_.osm_cls_lm.initial_state();
        root.next_exp_pos = 0;
        root.last_aligned_src = -1;
        root.has_prev = false;
        root.best_score = 0.0;
        root.rank_score = calc_future_heuristic(root.cov);
        stack_best_rank[0] = root.rank_score;
        nodes.push_back(std::move(root));
        stacks[0].push_back(0);

        auto expand_span_cands = [&](int u_idx,
                                     const std::vector<ScoredCand>& cands,
                                     const BitSet256& new_cov,
                                     int new_cov_cnt,
                                     double fut_h,
                                     int i1, int span_end,
                                     bool is_gappy, int gap_len,
                                     int i3, int i4) {
            double u_best = nodes[u_idx].best_score;
            int u_next_exp = nodes[u_idx].next_exp_pos;
            int u_last_src = nodes[u_idx].last_aligned_src;
            float dist_feat = -0.1f * static_cast<float>(std::abs(i1 - u_next_exp));
            double dist_sc = weights[F_DISTORTION] * dist_feat;
            float gap_span_feat = is_gappy ? std::log10(1.0f + static_cast<float>(gap_len)) : 0.0f;
            double gap_sc = is_gappy ? (weights[F_GAPPY_SPAN] * gap_span_feat) : 0.0;

            int nxt_pos = span_end + 1;
            while (nxt_pos < L && new_cov.test(nxt_pos)) ++nxt_pos;

            HierSpanStack base_next_hier = nodes[u_idx].hier;
            int ori = base_next_hier.classify(i1, span_end);
            if (is_gappy) {
                base_next_hier.push_and_reduce(i3, i4);
                base_next_hier.push_and_reduce(i1, span_end);
            } else {
                base_next_hier.push_and_reduce(i1, span_end);
            }

            bool u_has_prev = nodes[u_idx].has_prev;
            float prev_bwd_val = u_has_prev ? nodes[u_idx].prev_bwd[ori] : 0.0f;
            int l1_len = span_end - i1 + 1;

            for (const auto& sc_cand : cands) {
                double cur_floor = stack_best_rank[new_cov_cnt] - BEAM_MARGIN;
                if (static_cast<int>(stacks[new_cov_cnt].size()) >= cfg.beam_size &&
                    u_best + sc_cand.iso_score + dist_sc + gap_sc + fut_h + EARLY_ISO_SLACK < cur_floor) {
                    break;
                }

                const TargetPhrase& tp = *sc_cand.tp;
                WordLM::State next_w = nodes[u_idx].w_st;
                ClassLM::State next_c = nodes[u_idx].c_st;
                WordLM::State next_bi = nodes[u_idx].bi_st;
                ClassLM::State next_osm = nodes[u_idx].osm_st;
                int cur_last_src = u_last_src;

                float w_lm_sum = 0.0f;
                float c_lm_sum = 0.0f;
                float bi_lm_sum = 0.0f;
                float osm_lm_sum = 0.0f;

                size_t elen = tp.words.size();
                for (size_t k = 0; k < elen; ++k) {
                    WordId w = tp.words[k];
                    int tc = tgt_cls_.cls(w);
                    w_lm_sum += word_lm_.score_and_step(next_w, w, next_w);
                    c_lm_sum += class_lm_.score_and_step(next_c, static_cast<WordId>(tc), next_c) +
                                tgt_cls_.emit_log10(w);
                    bi_lm_sum += bi_suite_.bi_lex_lm.score_and_step(next_bi, tp.bi_ids[k], next_bi);

                    int8_t off = tp.local_src_off[k];
                    int actual_src = -1;
                    if (off >= 0) {
                        actual_src = (!is_gappy || off < l1_len) ? (i1 + off) : (i3 + (off - l1_len - 1));
                    }
                    int jb = BilingualModelSuite::osm_jump_bucket(actual_src, cur_last_src);
                    if (actual_src >= 0) cur_last_src = actual_src;
                    WordId osm_tok = bi_suite_.pack_osm(tc, tp.src_cls_ids[k], jb);
                    osm_lm_sum += bi_suite_.osm_cls_lm.score_and_step(next_osm, osm_tok, next_osm);
                }

                FeatVec df{};
                df[F_LM_WORD] = w_lm_sum;
                df[F_LM_CLASS] = c_lm_sum;
                df[F_PHR_MKN_EF] = tp.mkn_ef;
                df[F_PHR_MKN_FE] = tp.mkn_fe;
                df[F_PHR_RF_EF] = tp.rf_ef;
                df[F_PHR_RF_FE] = tp.rf_fe;
                df[F_LEX_EF] = tp.lex_ef;
                df[F_LEX_FE] = tp.lex_fe;
                df[F_WORD_PEN] = static_cast<float>(elen);
                df[F_PHRASE_PEN] = 1.0f;
                df[F_SINGLETON] = tp.singleton;
                df[F_DISTORTION] = dist_feat;
                df[F_REORD_FWD_M + ori] = tp.fwd_reord[ori];
                df[F_REORD_BWD] = prev_bwd_val;
                df[F_GAPPY_IND] = tp.gappy_ind;
                df[F_GAPPY_SPAN] = gap_span_feat;
                df[F_OOV_COMP] = tp.oov_comp;
                df[F_LM_BI_LEX] = bi_lm_sum;
                df[F_LM_OSM_CLS] = osm_lm_sum;
                df[F_SRC_CTX] = sc_cand.src_ctx_feat;

                if (new_cov_cnt == L) {
                    df[F_LM_WORD] += word_lm_.score_only(next_w, EOS_ID);
                    df[F_LM_CLASS] += class_lm_.score_only(next_c, static_cast<WordId>(tgt_cls_.cls(EOS_ID)));
                    df[F_LM_BI_LEX] += bi_suite_.bi_lex_lm.score_only(next_bi, EOS_ID);
                    df[F_LM_OSM_CLS] += bi_suite_.osm_cls_lm.score_only(next_osm, EOS_ID);
                    int eos_ori = (nxt_pos >= L) ? ORI_M : ORI_DL;
                    df[F_REORD_BWD] += tp.bwd_reord[eos_ori];
                }

                double step_sc = dot_feat(df, weights);
                double tot_sc = u_best + step_sc;
                double rnk_sc = tot_sc + fut_h;

                if (static_cast<int>(stacks[new_cov_cnt].size()) >= cfg.beam_size &&
                    rnk_sc < stack_best_rank[new_cov_cnt] - BEAM_MARGIN) {
                    continue;
                }

                if (rnk_sc > stack_best_rank[new_cov_cnt]) {
                    stack_best_rank[new_cov_cnt] = rnk_sc;
                }

                LatticeNode v;
                v.cov = new_cov;
                v.w_st = next_w;
                v.c_st = next_c;
                v.bi_st = next_bi;
                v.osm_st = next_osm;
                v.hier = base_next_hier;
                v.next_exp_pos = nxt_pos;
                v.last_aligned_src = cur_last_src;
                v.has_prev = true;
                v.prev_bwd = tp.bwd_reord;
                v.best_score = tot_sc;
                v.rank_score = rnk_sc;

                LatticeArc arc;
                arc.parent_node = u_idx;
                arc.phrase_words = &tp.words;
                arc.step_feats = df;
                arc.total_score = tot_sc;
                arc.step_score = step_sc;

                uint64_t sh = v.state_hash();
                FlatMap<int>& smap = stack_maps[new_cov_cnt];
                bool recombined = false;
                while (int* existing_idx = smap.find(sh)) {
                    LatticeNode& ex = nodes[*existing_idx];
                    if (ex.same_state(v)) {
                        if (arc.total_score > ex.best_score) {
                            ex.best_score = arc.total_score;
                            ex.rank_score = rnk_sc;
                            ex.prev_bwd = v.prev_bwd;
                            ex.bi_st = v.bi_st;
                            ex.osm_st = v.osm_st;
                            ex.last_aligned_src = v.last_aligned_src;
                        }
                        ex.arcs.push_back(arc);
                        recombined = true;
                        break;
                    }
                    sh = mix64(sh + 1);
                    if (sh == 0) sh = 1;
                }
                if (!recombined) {
                    int new_id = static_cast<int>(nodes.size());
                    v.arcs.push_back(arc);
                    nodes.push_back(std::move(v));
                    smap.insert(sh, new_id);
                    stacks[new_cov_cnt].push_back(new_id);
                }
            }
        };

        for (int cov_cnt = 0; cov_cnt < L; ++cov_cnt) {
            auto& stk = stacks[cov_cnt];
            if (stk.empty()) continue;

            if (static_cast<int>(stk.size()) > cfg.beam_size) {
                std::partial_sort(stk.begin(), stk.begin() + cfg.beam_size, stk.end(),
                                  [&](int a, int b) {
                                      return nodes[a].rank_score > nodes[b].rank_score;
                                  });
                stk.resize(cfg.beam_size);
            } else {
                std::sort(stk.begin(), stk.end(),
                          [&](int a, int b) {
                              return nodes[a].rank_score > nodes[b].rank_score;
                          });
            }

            stack_maps[cov_cnt] = FlatMap<int>();

            std::vector<int> active = stk;
            for (int u_idx : active) {
                auto& u_arcs = nodes[u_idx].arcs;
                if (u_arcs.size() > 1) {
                    std::sort(u_arcs.begin(), u_arcs.end(),
                              [](const LatticeArc& a, const LatticeArc& b) {
                                  return a.total_score > b.total_score;
                              });
                }

                BitSet256 u_cov = nodes[u_idx].cov;
                int first_u = u_cov.first_unset(L);
                if (first_u >= L) continue;
                int max_start = std::min(L - 1, first_u + cfg.distortion_limit);

                for (int i1 = first_u; i1 <= max_start; ++i1) {
                    if (u_cov.test(i1)) continue;

                    int max_l = std::min(MAX_P, L - i1);
                    for (int len = 1; len <= max_l; ++len) {
                        int i2 = i1 + len - 1;
                        if (u_cov.test(i2)) break;

                        const auto& cands = sent_contig[i1 * (MAX_P + 1) + len];
                        if (!cands.empty()) {
                            BitSet256 ncov = u_cov;
                            ncov.set_range(i1, i2 + 1);
                            int ncnt = cov_cnt + len;
                            double fh = (ncnt == L) ? 0.0 : calc_future_heuristic(ncov);
                            expand_span_cands(u_idx, cands, ncov, ncnt, fh, i1, i2, false, 0, 0, 0);
                        }
                    }

                    if (pt_.enable_gappy && i1 <= first_u + 3 && !sent_gappy[i1].empty()) {
                        for (const auto& gm : sent_gappy[i1]) {
                            if (u_cov.any_in_range(i1, gm.i2 + 1)) continue;
                            if (u_cov.any_in_range(gm.i3, gm.i4 + 1)) continue;
                            bool gap_has_uncov = false;
                            for (int g = gm.i2 + 1; g < gm.i3; ++g) {
                                if (!u_cov.test(g)) {
                                    gap_has_uncov = true;
                                    break;
                                }
                            }
                            if (!gap_has_uncov) continue;

                            BitSet256 ncov = u_cov;
                            ncov.set_range(i1, gm.i2 + 1);
                            ncov.set_range(gm.i3, gm.i4 + 1);
                            int ncnt = cov_cnt + gm.cov_add;
                            double fh = (ncnt == L) ? 0.0 : calc_future_heuristic(ncov);
                            expand_span_cands(u_idx, gm.cands, ncov, ncnt, fh,
                                              i1, gm.i2, true, gm.gap_len, gm.i3, gm.i4);
                        }
                    }
                }
            }
        }

        auto& goal_stk = stacks[L];
        if (goal_stk.empty()) {
            DecodedCandidate fb;
            for (WordId sw : src_sent) {
                WordId tw = tgt_vocab_.lookup(src_vocab_.str(sw));
                fb.words.push_back(tw != UNK_ID ? tw : EOS_ID);
            }
            return {fb};
        }

        for (int g_idx : goal_stk) {
            auto& g_arcs = nodes[g_idx].arcs;
            if (g_arcs.size() > 1) {
                std::sort(g_arcs.begin(), g_arcs.end(),
                          [](const LatticeArc& a, const LatticeArc& b) {
                              return a.total_score > b.total_score;
                          });
            }
        }
        std::sort(goal_stk.begin(), goal_stk.end(),
                  [&](int a, int b) { return nodes[a].best_score > nodes[b].best_score; });

        int V_GOAL = static_cast<int>(nodes.size());
        LatticeNode vgoal;
        for (int g_idx : goal_stk) {
            LatticeArc garc;
            garc.parent_node = g_idx;
            garc.phrase_words = nullptr;
            garc.step_score = 0.0;
            garc.total_score = nodes[g_idx].best_score;
            vgoal.arcs.push_back(garc);
        }
        vgoal.best_score = vgoal.arcs[0].total_score;
        nodes.push_back(std::move(vgoal));

        struct Deriv {
            double score;
            int arc_idx;
            int child_rank;
        };
        struct PQItem {
            double score;
            int arc_idx;
            int child_rank;
            bool operator<(const PQItem& o) const { return score < o.score; }
        };

        std::vector<std::vector<Deriv>> d_memo(nodes.size());
        std::vector<std::priority_queue<PQItem>> pqs(nodes.size());
        std::vector<uint8_t> pq_init(nodes.size(), 0);

        d_memo[0].push_back({0.0, -1, 0});
        pq_init[0] = 1;

        std::function<bool(int, int)> ensure_kth = [&](int v, int k) -> bool {
            if (k < static_cast<int>(d_memo[v].size())) return true;
            if (v == 0) return false;

            if (!pq_init[v]) {
                pq_init[v] = 1;
                const auto& varcs = nodes[v].arcs;
                for (int ai = 0; ai < static_cast<int>(varcs.size()); ++ai) {
                    int p = varcs[ai].parent_node;
                    if (ensure_kth(p, 0)) {
                        double sc = d_memo[p][0].score + varcs[ai].step_score;
                        pqs[v].push({sc, ai, 0});
                    }
                }
            }

            while (static_cast<int>(d_memo[v].size()) <= k && !pqs[v].empty()) {
                PQItem top = pqs[v].top();
                pqs[v].pop();
                d_memo[v].push_back({top.score, top.arc_idx, top.child_rank});

                int p = nodes[v].arcs[top.arc_idx].parent_node;
                int nxt_rk = top.child_rank + 1;
                if (ensure_kth(p, nxt_rk)) {
                    double sc = d_memo[p][nxt_rk].score + nodes[v].arcs[top.arc_idx].step_score;
                    pqs[v].push({sc, top.arc_idx, nxt_rk});
                }
            }
            return k < static_cast<int>(d_memo[v].size());
        };

        int target_unique = std::max(1, cfg.nbest_size);
        int max_raw_derivs = target_unique * 4;

        std::vector<DecodedCandidate> results;
        results.reserve(target_unique);
        FlatSet seen_trans(static_cast<size_t>(target_unique * 4));

        std::vector<const std::vector<WordId>*> seg_ptrs;
        for (int rk = 0; rk < max_raw_derivs && static_cast<int>(results.size()) < target_unique; ++rk) {
            if (!ensure_kth(V_GOAL, rk)) break;

            seg_ptrs.clear();
            FeatVec sum_feats{};
            int cur_v = V_GOAL;
            int cur_k = rk;
            while (cur_v != 0) {
                const Deriv& dv = d_memo[cur_v][cur_k];
                const LatticeArc& arc = nodes[cur_v].arcs[dv.arc_idx];
                if (arc.phrase_words != nullptr) {
                    seg_ptrs.push_back(arc.phrase_words);
                    for (int f = 0; f < NUM_FEATURES; ++f) {
                        sum_feats[f] += arc.step_feats[f];
                    }
                }
                cur_v = arc.parent_node;
                cur_k = dv.child_rank;
            }

            DecodedCandidate dc;
            for (int idx = static_cast<int>(seg_ptrs.size()) - 1; idx >= 0; --idx) {
                dc.words.insert(dc.words.end(), seg_ptrs[idx]->begin(), seg_ptrs[idx]->end());
            }
            if (dc.words.empty()) continue;

            uint64_t th = hash_span(dc.words.data(), dc.words.size());
            if (!seen_trans.insert(th)) continue;

            dc.feats = sum_feats;
            dc.score = dot_feat(sum_feats, weights);
            results.push_back(std::move(dc));
        }

        if (results.empty()) {
            DecodedCandidate fb;
            fb.words.push_back(tgt_vocab_.lookup(".") != UNK_ID ? tgt_vocab_.lookup(".") : 5);
            results.push_back(std::move(fb));
        }

        if (apply_mbr_to_top && cfg.use_mbr && results.size() >= 3) {
            apply_mbr_reranking(results, cfg.mbr_scale);
        }

        return results;
    }

    static void apply_mbr_reranking(std::vector<DecodedCandidate>& cands, double alpha) {
        size_t K = std::min<size_t>(cands.size(), 80);
        if (K < 3) return;
        double max_sc = cands[0].score;
        for (size_t i = 1; i < K; ++i) {
            if (cands[i].score > max_sc) max_sc = cands[i].score;
        }
        size_t ref_rk = std::min<size_t>(10, K - 1);
        double gap = std::max(1e-5, max_sc - cands[ref_rk].score);
        double eff_alpha = alpha * (1.4 / gap);

        std::vector<double> probs(K, 0.0);
        double psum = 0.0;
        for (size_t i = 0; i < K; ++i) {
            probs[i] = std::exp(std::max(-50.0, eff_alpha * (cands[i].score - max_sc)));
            psum += probs[i];
        }
        for (size_t i = 0; i < K; ++i) probs[i] /= std::max(1e-30, psum);

        std::vector<PrecomputedRef> as_refs(K);
        for (size_t j = 0; j < K; ++j) {
            as_refs[j] = precompute_ref_ngrams(cands[j].words);
        }

        std::vector<double> pair_bleu(K * K, 1.0);
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = i + 1; j < K; ++j) {
                double bij = smoothed_sentence_bleu(sentence_bleu_stats(cands[i].words, as_refs[j]));
                double bji = smoothed_sentence_bleu(sentence_bleu_stats(cands[j].words, as_refs[i]));
                double sym = 0.5 * (bij + bji);
                pair_bleu[i * K + j] = sym;
                pair_bleu[j * K + i] = sym;
            }
        }

        size_t best_i = 0;
        double best_expected_bleu = -1.0;
        for (size_t i = 0; i < K; ++i) {
            double exp_b = 0.0;
            for (size_t j = 0; j < K; ++j) {
                exp_b += probs[j] * pair_bleu[i * K + j];
            }
            if (exp_b > best_expected_bleu) {
                best_expected_bleu = exp_b;
                best_i = i;
            }
        }
        if (best_i != 0) {
            std::swap(cands[0], cands[best_i]);
        }
    }

private:
    std::vector<DecodedCandidate> decode_chunked(
        const std::vector<WordId>& src_sent,
        const std::array<double, NUM_FEATURES>& weights,
        const DecoderConfig& cfg,
        bool apply_mbr) const {
        DecodedCandidate combined;
        size_t start = 0, N = src_sent.size();
        while (start < N) {
            size_t end = std::min(N, start + 120);
            if (end < N) {
                for (size_t p = end; p > start + 80; --p) {
                    const std::string& sw = src_vocab_.str(src_sent[p - 1]);
                    if (sw == "," || sw == "." || sw == ";" || sw == ":" || sw == "?" || sw == "!") {
                        end = p;
                        break;
                    }
                }
            }
            std::vector<WordId> sub(src_sent.begin() + start, src_sent.begin() + end);
            DecoderConfig sub_cfg = cfg;
            sub_cfg.nbest_size = apply_mbr ? 40 : 1;
            auto sub_res = decode_nbest(sub, weights, sub_cfg, apply_mbr);
            if (!sub_res.empty()) {
                combined.words.insert(combined.words.end(), sub_res[0].words.begin(), sub_res[0].words.end());
                for (int f = 0; f < NUM_FEATURES; ++f) combined.feats[f] += sub_res[0].feats[f];
                combined.score += sub_res[0].score;
            }
            start = end;
        }
        return {combined};
    }

    const PhraseTable& pt_;
    const WordLM& word_lm_;
    const ClassLM& class_lm_;
    const BilingualModelSuite& bi_suite_;
    const WordClusterer& src_cls_;
    const WordClusterer& tgt_cls_;
    const Vocab& src_vocab_;
    const Vocab& tgt_vocab_;
};

} // namespace smt
