#pragma once
#include "common.hpp"
#include "aligner.hpp"
#include "bilingual_lm.hpp"
#include "compound.hpp"

namespace smt {

enum FeatIdx : int {
    F_LM_WORD = 0,
    F_LM_CLASS = 1,
    F_PHR_MKN_EF = 2,
    F_PHR_MKN_FE = 3,
    F_PHR_RF_EF = 4,
    F_PHR_RF_FE = 5,
    F_LEX_EF = 6,
    F_LEX_FE = 7,
    F_WORD_PEN = 8,
    F_PHRASE_PEN = 9,
    F_SINGLETON = 10,
    F_DISTORTION = 11,
    F_REORD_FWD_M = 12,
    F_REORD_FWD_S = 13,
    F_REORD_FWD_DL = 14,
    F_REORD_FWD_DR = 15,
    F_REORD_BWD = 16,
    F_GAPPY_IND = 17,
    F_GAPPY_SPAN = 18,
    F_OOV_COMP = 19,
    F_LM_BI_LEX = 20,
    F_LM_OSM_CLS = 21,
    F_SRC_CTX = 22,
    NUM_FEATURES = 23
};

using FeatVec = std::array<float, NUM_FEATURES>;

inline double dot_feat(const FeatVec& f, const std::array<double, NUM_FEATURES>& w) {
    double s = 0.0;
    for (int i = 0; i < NUM_FEATURES; ++i) s += static_cast<double>(f[i]) * w[i];
    return s;
}

enum Orient : int {
    ORI_M = 0,
    ORI_S = 1,
    ORI_DL = 2,
    ORI_DR = 3
};

struct TargetPhrase {
    std::vector<WordId> words;
    std::vector<WordId> bi_ids;         // Bilingual token (e_k, f_{a(k)}) per target word
    std::vector<uint8_t> src_cls_ids;   // Source class of aligned f_{a(k)} (or EPS_ID) per target word
    std::vector<int8_t> local_src_off;  // Local source offset (-1 if unaligned, else index in f_ptr)

    float mkn_ef = 0.0f;
    float mkn_fe = 0.0f;
    float rf_ef = 0.0f;
    float rf_fe = 0.0f;
    float lex_ef = 0.0f;
    float lex_fe = 0.0f;
    float singleton = 0.0f;
    float gappy_ind = 0.0f;
    float oov_comp = 0.0f;

    std::array<float, 4> fwd_reord = {-0.6f, -1.2f, -1.2f, -1.2f};
    std::array<float, 4> bwd_reord = {-0.6f, -1.2f, -1.2f, -1.2f};

    // Quantized left & right source-context class log10 likelihood ratio (0.02f * q, classes 0..63)
    std::array<int8_t, 64> lctx_q{};
    std::array<int8_t, 64> rctx_q{};

    float int_w_lm = 0.0f;
    float int_c_lm = 0.0f;
    float int_bi_lm = 0.0f;
    float int_osm_lm = 0.0f;
    float est_score = 0.0f;
};

class PhraseTable {
public:
    static constexpr int MAX_PHRASE_LEN = 7;
    static constexpr int MAX_GAP_PART = 2;
    static constexpr int MAX_GAP_DIST = 14;
    static constexpr int MAX_GAPPY_TGT = 5;
    static constexpr int MAX_CANDS_PER_SRC = 30;
    static constexpr int MAX_CANDS_GAPPY = 12;

    bool enable_gappy = true;

    void extract_and_score(
        const std::vector<std::vector<WordId>>& train_src,
        const std::vector<std::vector<WordId>>& train_tgt,
        const std::vector<SentAlignment>& alignments,
        const SparseLexTable& lex_ef,
        const SparseLexTable& lex_fe,
        const WordClusterer& src_cls,
        const WordClusterer& tgt_cls,
        const ModifiedKneserNeyLM<7>& word_lm,
        const ModifiedKneserNeyLM<7>& class_lm,
        const BilingualModelSuite& bi_suite,
        const Vocab& src_vocab,
        size_t V_train_src,
        const Vocab& tgt_vocab,
        const StatisticalMorphBackoff& morph_backoff,
        const std::vector<std::vector<WordId>>& needed_src_sents) {

        auto t0 = std::chrono::steady_clock::now();
        FlatSet needed_contig(needed_src_sents.size() * 25);
        FlatSet needed_gappy(enable_gappy ? needed_src_sents.size() * 40 : 16);
        FlatSet needed_unigrams(16384);

        WordId gbuf[MAX_GAP_PART * 2 + 1];
        for (const auto& s : needed_src_sents) {
            int L = static_cast<int>(s.size());
            for (int i = 0; i < L; ++i) {
                needed_unigrams.insert(s[i]);
                int max_l = std::min(MAX_PHRASE_LEN, L - i);
                for (int len = 1; len <= max_l; ++len) {
                    needed_contig.insert(hash_span(&s[i], len));
                }
                if (enable_gappy) {
                    for (int l1 = 1; l1 <= MAX_GAP_PART && i + l1 < L; ++l1) {
                        for (int k = 0; k < l1; ++k) gbuf[k] = s[i + k];
                        gbuf[l1] = GAP_ID;
                        int max_i3 = std::min(L - 1, i + l1 + MAX_GAP_DIST);
                        for (int i3 = i + l1 + 1; i3 <= max_i3; ++i3) {
                            for (int l2 = 1; l2 <= MAX_GAP_PART && i3 + l2 <= L; ++l2) {
                                for (int k = 0; k < l2; ++k) gbuf[l1 + 1 + k] = s[i3 + k];
                                needed_gappy.insert(hash_span(gbuf, l1 + 1 + l2));
                            }
                        }
                    }
                }
            }
        }

        // Also mark morphological base variants of OOV unigrams as needed so we extract their translations!
        for (const auto& s : needed_src_sents) {
            for (WordId wid : s) {
                if (wid >= V_train_src || src_vocab.count(wid) == 0) {
                    auto vars = morph_backoff.find_known_variants(src_vocab.str(wid), src_vocab, V_train_src);
                    for (WordId vid : vars) {
                        needed_contig.insert(hash_span(&vid, 1));
                    }
                }
            }
        }

        std::cerr << "[PhraseTable] Needed source keys: " << needed_contig.size()
                  << " contiguous, " << needed_gappy.size() << " gappy\n";

        struct PhraseSeq {
            uint32_t offset;
            uint16_t len;
        };
        std::vector<WordId> seq_arena;
        seq_arena.reserve(4000000);
        FlatMap<uint32_t> src_id_map(needed_contig.size() + 64);
        FlatMap<uint32_t> tgt_id_map(524288);
        std::vector<PhraseSeq> src_seqs, tgt_seqs;
        std::vector<uint8_t> src_is_gappy;

        auto get_or_add_src = [&](const WordId* ptr, int len, uint64_t h, bool is_gap) -> uint32_t {
            if (uint32_t* p = src_id_map.find(h)) return *p;
            uint32_t id = static_cast<uint32_t>(src_seqs.size());
            uint32_t off = static_cast<uint32_t>(seq_arena.size());
            seq_arena.insert(seq_arena.end(), ptr, ptr + len);
            src_seqs.push_back({off, static_cast<uint16_t>(len)});
            src_is_gappy.push_back(is_gap ? 1 : 0);
            src_id_map.insert(h, id);
            return id;
        };

        auto get_or_add_tgt = [&](const WordId* ptr, int len, uint64_t h) -> uint32_t {
            if (uint32_t* p = tgt_id_map.find(h)) return *p;
            uint32_t id = static_cast<uint32_t>(tgt_seqs.size());
            uint32_t off = static_cast<uint32_t>(seq_arena.size());
            seq_arena.insert(seq_arena.end(), ptr, ptr + len);
            tgt_seqs.push_back({off, static_cast<uint16_t>(len)});
            tgt_id_map.insert(h, id);
            return id;
        };

        struct PairStat {
            uint32_t count = 0;
            uint32_t fwd_ori[4] = {0, 0, 0, 0};
            uint32_t bwd_ori[4] = {0, 0, 0, 0};
            double lex_ef_sum = 0.0;
            double lex_fe_sum = 0.0;
            double best_lex_ef = -1e18;
            // Representative local target->source alignment offset (packed in small fixed array up to MAX_PHRASE_LEN)
            std::array<int8_t, MAX_PHRASE_LEN> rep_local_off = {-1, -1, -1, -1, -1, -1, -1};
        };

        FlatMap<uint32_t> pair_map(1048576);
        std::vector<std::pair<uint32_t, uint32_t>> pair_st;
        std::vector<PairStat> pair_stats;

        // Left & Right source-class context counts for contiguous needed phrases
        FlatMap<uint32_t> src_lctx_map(524288), src_rctx_map(524288);
        FlatMap<uint32_t> pair_lctx_map(1048576), pair_rctx_map(1048576);

        uint64_t global_fwd_ori[4] = {10, 10, 10, 10};
        uint64_t global_bwd_ori[4] = {10, 10, 10, 10};

        std::vector<std::vector<int>> s2t, t2s;
        std::vector<int> min_j_row, max_j_row, min_i_row, max_i_row;

        auto compute_lex_prob = [&](const WordId* f_ptr, int flen,
                                    const WordId* e_ptr, int elen,
                                    const std::vector<std::pair<int, int>>& local_links,
                                    bool forward_ef) -> double {
            double log_p = 0.0;
            if (forward_ef) {
                for (int j = 0; j < elen; ++j) {
                    if (e_ptr[j] == GAP_ID) continue;
                    double sum = 0.0;
                    int cnt = 0;
                    for (const auto& [li, lj] : local_links) {
                        if (lj == j) {
                            sum += lex_ef.get_prob(f_ptr[li], e_ptr[j]);
                            ++cnt;
                        }
                    }
                    double p = (cnt > 0) ? (sum / cnt) : lex_ef.get_prob(EPS_ID, e_ptr[j]);
                    log_p += std::log10(std::max(1e-9, p));
                }
            } else {
                for (int i = 0; i < flen; ++i) {
                    if (f_ptr[i] == GAP_ID) continue;
                    double sum = 0.0;
                    int cnt = 0;
                    for (const auto& [li, lj] : local_links) {
                        if (li == i) {
                            sum += lex_fe.get_prob(e_ptr[lj], f_ptr[i]);
                            ++cnt;
                        }
                    }
                    double p = (cnt > 0) ? (sum / cnt) : lex_fe.get_prob(EPS_ID, f_ptr[i]);
                    log_p += std::log10(std::max(1e-9, p));
                }
            }
            return log_p;
        };

        auto update_rep_off = [&](PairStat& ps, double cur_lex_ef,
                                  const WordId* f_ptr, const WordId* e_ptr, int elen,
                                  const std::vector<std::pair<int, int>>& local_links) {
            if (cur_lex_ef <= ps.best_lex_ef) return;
            ps.best_lex_ef = cur_lex_ef;
            ps.rep_local_off.fill(-1);
            for (int j = 0; j < elen && j < MAX_PHRASE_LEN; ++j) {
                float best_p = -1.0f;
                int8_t best_li = -1;
                for (const auto& [li, lj] : local_links) {
                    if (lj == j && f_ptr[li] != GAP_ID) {
                        float p = lex_ef.get_prob(f_ptr[li], e_ptr[j]);
                        if (p > best_p) {
                            best_p = p;
                            best_li = static_cast<int8_t>(li);
                        }
                    }
                }
                ps.rep_local_off[j] = best_li;
            }
        };

        std::vector<std::pair<int, int>> local_links;
        local_links.reserve(32);

        // ---------------- Pass 1: Extract needed (f, e) pairs, context counts & orientations ----------------
        for (size_t s = 0; s < train_src.size(); ++s) {
            const auto& F = train_src[s];
            const auto& E = train_tgt[s];
            const auto& A = alignments[s];
            int I = static_cast<int>(F.size());
            int J = static_cast<int>(E.size());
            if (I == 0 || J == 0 || A.empty()) continue;

            s2t.assign(I, {});
            t2s.assign(J, {});
            for (const auto& [i, j] : A) {
                if (i < I && j < J) {
                    s2t[i].push_back(j);
                    t2s[j].push_back(i);
                }
            }

            min_j_row.assign(I * I, J + 1);
            max_j_row.assign(I * I, -1);
            for (int i1 = 0; i1 < I; ++i1) {
                int lo = J + 1, hi = -1;
                for (int i2 = i1; i2 < I; ++i2) {
                    for (int j : s2t[i2]) {
                        if (j < lo) lo = j;
                        if (j > hi) hi = j;
                    }
                    min_j_row[i1 * I + i2] = lo;
                    max_j_row[i1 * I + i2] = hi;
                }
            }

            min_i_row.assign(J * J, I + 1);
            max_i_row.assign(J * J, -1);
            for (int j1 = 0; j1 < J; ++j1) {
                int lo = I + 1, hi = -1;
                for (int j2 = j1; j2 < J; ++j2) {
                    for (int i : t2s[j2]) {
                        if (i < lo) lo = i;
                        if (i > hi) hi = i;
                    }
                    min_i_row[j1 * J + j2] = lo;
                    max_i_row[j1 * J + j2] = hi;
                }
            }

            auto get_hier_fwd_orient = [&](int i1, int i2, int j1) -> int {
                if (j1 == 0) return (i1 == 0) ? ORI_M : ORI_DR;
                if (i1 > 0) {
                    for (int ip1 = i1 - 1; ip1 >= 0; --ip1) {
                        int jlo = min_j_row[ip1 * I + (i1 - 1)];
                        int jhi = max_j_row[ip1 * I + (i1 - 1)];
                        if (jhi > j1 - 1) break;
                        if (jhi >= 0 && jlo <= j1 - 1) {
                            if (min_i_row[jlo * J + (j1 - 1)] >= ip1 &&
                                max_i_row[jlo * J + (j1 - 1)] <= i1 - 1) {
                                return ORI_M;
                            }
                        }
                    }
                }
                if (i2 + 1 < I) {
                    for (int ip2 = i2 + 1; ip2 < I; ++ip2) {
                        int jlo = min_j_row[(i2 + 1) * I + ip2];
                        int jhi = max_j_row[(i2 + 1) * I + ip2];
                        if (jhi > j1 - 1) break;
                        if (jhi >= 0 && jlo <= j1 - 1) {
                            if (min_i_row[jlo * J + (j1 - 1)] >= i2 + 1 &&
                                max_i_row[jlo * J + (j1 - 1)] <= ip2) {
                                return ORI_S;
                            }
                        }
                    }
                }
                for (int jp = j1 - 1; jp >= 0; --jp) {
                    if (!t2s[jp].empty()) {
                        return (i1 > t2s[jp].back()) ? ORI_DR : ORI_DL;
                    }
                }
                return (i1 == 0) ? ORI_M : ORI_DR;
            };

            auto get_hier_bwd_orient = [&](int i1, int i2, int j2) -> int {
                if (j2 == J - 1) return (i2 == I - 1) ? ORI_M : ORI_DL;
                if (i2 + 1 < I) {
                    for (int in2 = i2 + 1; in2 < I; ++in2) {
                        int jlo = min_j_row[(i2 + 1) * I + in2];
                        int jhi = max_j_row[(i2 + 1) * I + in2];
                        if (jhi >= 0 && jlo < j2 + 1) break;
                        if (jhi >= j2 + 1) {
                            if (min_i_row[(j2 + 1) * J + jhi] >= i2 + 1 &&
                                max_i_row[(j2 + 1) * J + jhi] <= in2) {
                                return ORI_M;
                            }
                        }
                    }
                }
                if (i1 > 0) {
                    for (int in1 = i1 - 1; in1 >= 0; --in1) {
                        int jlo = min_j_row[in1 * I + (i1 - 1)];
                        int jhi = max_j_row[in1 * I + (i1 - 1)];
                        if (jhi >= 0 && jlo < j2 + 1) break;
                        if (jhi >= j2 + 1) {
                            if (min_i_row[(j2 + 1) * J + jhi] >= in1 &&
                                max_i_row[(j2 + 1) * J + jhi] <= i1 - 1) {
                                return ORI_S;
                            }
                        }
                    }
                }
                for (int jn = j2 + 1; jn < J; ++jn) {
                    if (!t2s[jn].empty()) {
                        return (t2s[jn].front() > i2) ? ORI_DR : ORI_DL;
                    }
                }
                return (i2 == I - 1) ? ORI_M : ORI_DL;
            };

            // 1. Contiguous Phrases
            for (int i1 = 0; i1 < I; ++i1) {
                int lc = std::clamp((i1 > 0) ? src_cls.cls(F[i1 - 1]) : static_cast<int>(BOS_ID), 0, 63);
                int max_i2 = std::min(I - 1, i1 + MAX_PHRASE_LEN - 1);
                for (int i2 = i1; i2 <= max_i2; ++i2) {
                    int j_lo = min_j_row[i1 * I + i2];
                    int j_hi = max_j_row[i1 * I + i2];
                    if (j_hi < 0 || (j_hi - j_lo + 1) > MAX_PHRASE_LEN) continue;

                    int flen = i2 - i1 + 1;
                    uint64_t fh = hash_span(&F[i1], flen);
                    bool need_this_f = needed_contig.contains(fh);
                    int rc = std::clamp((i2 + 1 < I) ? src_cls.cls(F[i2 + 1]) : static_cast<int>(EOS_ID), 0, 63);

                    for (int j1 = j_lo; j1 >= 0 && (j_hi - j1 + 1) <= MAX_PHRASE_LEN; --j1) {
                        if (j1 < j_lo && !t2s[j1].empty()) break;
                        for (int j2 = j_hi; j2 < J && (j2 - j1 + 1) <= MAX_PHRASE_LEN; ++j2) {
                            if (j2 > j_hi && !t2s[j2].empty()) break;
                            if (min_i_row[j1 * J + j2] < i1 || max_i_row[j1 * J + j2] > i2) continue;

                            int fo = get_hier_fwd_orient(i1, i2, j1);
                            int bo = get_hier_bwd_orient(i1, i2, j2);
                            global_fwd_ori[fo]++;
                            global_bwd_ori[bo]++;

                            if (!need_this_f) continue;

                            int elen = j2 - j1 + 1;
                            uint64_t eh = hash_span(&E[j1], elen);
                            uint32_t spid = get_or_add_src(&F[i1], flen, fh, false);
                            uint32_t tpid = get_or_add_tgt(&E[j1], elen, eh);

                            uint64_t pk = (static_cast<uint64_t>(spid) << 32) | static_cast<uint64_t>(tpid);
                            uint32_t pair_id;
                            if (uint32_t* pp = pair_map.find(pk)) {
                                pair_id = *pp;
                            } else {
                                pair_id = static_cast<uint32_t>(pair_stats.size());
                                pair_map.insert(pk, pair_id);
                                pair_st.push_back({spid, tpid});
                                pair_stats.push_back(PairStat{});
                            }

                            // Accumulate left & right source-class context counts for short phrases (flen <= 3)
                            if (flen <= 3) {
                                src_lctx_map[(static_cast<uint64_t>(spid) << 8) | static_cast<uint64_t>(lc)] += 1;
                                src_rctx_map[(static_cast<uint64_t>(spid) << 8) | static_cast<uint64_t>(rc)] += 1;
                                pair_lctx_map[(static_cast<uint64_t>(pair_id) << 8) | static_cast<uint64_t>(lc)] += 1;
                                pair_rctx_map[(static_cast<uint64_t>(pair_id) << 8) | static_cast<uint64_t>(rc)] += 1;
                            }

                            local_links.clear();
                            for (int ii = i1; ii <= i2; ++ii) {
                                for (int jj : s2t[ii]) {
                                    if (jj >= j1 && jj <= j2) {
                                        local_links.push_back({ii - i1, jj - j1});
                                    }
                                }
                            }
                            PairStat& ps = pair_stats[pair_id];
                            ps.count += 1;
                            ps.fwd_ori[fo] += 1;
                            ps.bwd_ori[bo] += 1;
                            double lef = compute_lex_prob(&F[i1], flen, &E[j1], elen, local_links, true);
                            double lfe = compute_lex_prob(&F[i1], flen, &E[j1], elen, local_links, false);
                            ps.lex_ef_sum += lef;
                            ps.lex_fe_sum += lfe;
                            update_rep_off(ps, lef, &F[i1], &E[j1], elen, local_links);
                        }
                    }
                }
            }

            // 2. 1-Gap Discontinuous Source -> Contiguous Target Frames
            if (enable_gappy) {
                for (int i1 = 0; i1 < I; ++i1) {
                    for (int l1 = 1; l1 <= MAX_GAP_PART && i1 + l1 < I; ++l1) {
                        int i2 = i1 + l1 - 1;
                        int j_lo_L = min_j_row[i1 * I + i2];
                        int j_hi_L = max_j_row[i1 * I + i2];
                        if (j_hi_L < 0) continue;

                        for (int k = 0; k < l1; ++k) gbuf[k] = F[i1 + k];
                        gbuf[l1] = GAP_ID;

                        int max_i3 = std::min(I - 1, i2 + 1 + MAX_GAP_DIST);
                        for (int i3 = i2 + 2; i3 <= max_i3; ++i3) {
                            if (max_j_row[(i2 + 1) * I + (i3 - 1)] < 0) continue;

                            for (int l2 = 1; l2 <= MAX_GAP_PART && i3 + l2 <= I; ++l2) {
                                int i4 = i3 + l2 - 1;
                                int j_lo_R = min_j_row[i3 * I + i4];
                                int j_hi_R = max_j_row[i3 * I + i4];
                                if (j_hi_R < 0) continue;

                                int j_lo = std::min(j_lo_L, j_lo_R);
                                int j_hi = std::max(j_hi_L, j_hi_R);
                                if (j_hi - j_lo + 1 > MAX_GAPPY_TGT) continue;

                                int g_flen = l1 + 1 + l2;
                                for (int k = 0; k < l2; ++k) gbuf[l1 + 1 + k] = F[i3 + k];
                                uint64_t fh = hash_span(gbuf, g_flen);
                                if (!needed_gappy.contains(fh)) continue;

                                bool ok = true;
                                for (int jj = j_lo; jj <= j_hi && ok; ++jj) {
                                    for (int ii : t2s[jj]) {
                                        if (!((ii >= i1 && ii <= i2) || (ii >= i3 && ii <= i4))) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (!ok) continue;

                                int min_j1 = (j_lo > 0 && t2s[j_lo - 1].empty()) ? (j_lo - 1) : j_lo;
                                int max_j2 = (j_hi + 1 < J && t2s[j_hi + 1].empty()) ? (j_hi + 1) : j_hi;
                                for (int j1 = j_lo; j1 >= min_j1; --j1) {
                                    for (int j2 = j_hi; j2 <= max_j2; ++j2) {
                                        int elen = j2 - j1 + 1;
                                        if (elen > MAX_GAPPY_TGT) continue;
                                        uint64_t eh = hash_span(&E[j1], elen);
                                        uint32_t spid = get_or_add_src(gbuf, g_flen, fh, true);
                                        uint32_t tpid = get_or_add_tgt(&E[j1], elen, eh);

                                        uint64_t pk = (static_cast<uint64_t>(spid) << 32) | static_cast<uint64_t>(tpid);
                                        uint32_t pair_id;
                                        if (uint32_t* pp = pair_map.find(pk)) {
                                            pair_id = *pp;
                                        } else {
                                            pair_id = static_cast<uint32_t>(pair_stats.size());
                                            pair_map.insert(pk, pair_id);
                                            pair_st.push_back({spid, tpid});
                                            pair_stats.push_back(PairStat{});
                                        }

                                        local_links.clear();
                                        for (int ii = i1; ii <= i2; ++ii) {
                                            for (int jj : s2t[ii]) {
                                                if (jj >= j1 && jj <= j2) local_links.push_back({ii - i1, jj - j1});
                                            }
                                        }
                                        for (int ii = i3; ii <= i4; ++ii) {
                                            for (int jj : s2t[ii]) {
                                                if (jj >= j1 && jj <= j2) local_links.push_back({l1 + 1 + (ii - i3), jj - j1});
                                            }
                                        }
                                        int fo = get_hier_fwd_orient(i1, i2, j1);
                                        int bo = get_hier_bwd_orient(i1, i2, j2);
                                        PairStat& ps = pair_stats[pair_id];
                                        ps.count += 1;
                                        ps.fwd_ori[fo] += 1;
                                        ps.bwd_ori[bo] += 1;
                                        double lef = compute_lex_prob(gbuf, g_flen, &E[j1], elen, local_links, true);
                                        double lfe = compute_lex_prob(gbuf, g_flen, &E[j1], elen, local_links, false);
                                        ps.lex_ef_sum += lef;
                                        ps.lex_fe_sum += lfe;
                                        update_rep_off(ps, lef, gbuf, &E[j1], elen, local_links);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---------------- Pass 2: Exact unfiltered target phrase marginals & continuation counts ----------------
        size_t num_src = src_seqs.size();
        size_t num_tgt = tgt_seqs.size();
        std::vector<uint64_t> tgt_contig_cnt(num_tgt, 0);
        std::vector<uint64_t> tgt_gappy_cnt(num_tgt, 0);
        std::vector<uint32_t> tgt_n1(num_tgt, 0), tgt_n2(num_tgt, 0), tgt_n3(num_tgt, 0);
        FlatMap<uint32_t> all_fe_for_needed_e(pair_stats.size() * 3 + 1024);

        for (size_t s = 0; s < train_src.size(); ++s) {
            const auto& F = train_src[s];
            const auto& E = train_tgt[s];
            const auto& A = alignments[s];
            int I = static_cast<int>(F.size());
            int J = static_cast<int>(E.size());
            if (I == 0 || J == 0 || A.empty()) continue;

            s2t.assign(I, {});
            t2s.assign(J, {});
            for (const auto& [i, j] : A) {
                if (i < I && j < J) {
                    s2t[i].push_back(j);
                    t2s[j].push_back(i);
                }
            }
            min_i_row.assign(J * J, I + 1);
            max_i_row.assign(J * J, -1);
            for (int j1 = 0; j1 < J; ++j1) {
                int lo = I + 1, hi = -1;
                for (int j2 = j1; j2 < J; ++j2) {
                    for (int i : t2s[j2]) {
                        if (i < lo) lo = i;
                        if (i > hi) hi = i;
                    }
                    min_i_row[j1 * J + j2] = lo;
                    max_i_row[j1 * J + j2] = hi;
                }
            }
            min_j_row.assign(I * I, J + 1);
            max_j_row.assign(I * I, -1);
            for (int i1 = 0; i1 < I; ++i1) {
                int lo = J + 1, hi = -1;
                for (int i2 = i1; i2 < I; ++i2) {
                    for (int j : s2t[i2]) {
                        if (j < lo) lo = j;
                        if (j > hi) hi = j;
                    }
                    min_j_row[i1 * I + i2] = lo;
                    max_j_row[i1 * I + i2] = hi;
                }
            }

            for (int j1 = 0; j1 < J; ++j1) {
                int max_j2 = std::min(J - 1, j1 + MAX_PHRASE_LEN - 1);
                for (int j2 = j1; j2 <= max_j2; ++j2) {
                    int i_lo = min_i_row[j1 * J + j2];
                    int i_hi = max_i_row[j1 * J + j2];
                    if (i_hi < 0 || (i_hi - i_lo + 1) > MAX_PHRASE_LEN) continue;

                    uint64_t eh = hash_span(&E[j1], j2 - j1 + 1);
                    uint32_t* tp_ptr = tgt_id_map.find(eh);
                    if (!tp_ptr) continue;
                    uint32_t tpid = *tp_ptr;

                    for (int i1 = i_lo; i1 >= 0 && (i_hi - i1 + 1) <= MAX_PHRASE_LEN; --i1) {
                        if (i1 < i_lo && !s2t[i1].empty()) break;
                        for (int i2 = i_hi; i2 < I && (i2 - i1 + 1) <= MAX_PHRASE_LEN; ++i2) {
                            if (i2 > i_hi && !s2t[i2].empty()) break;
                            if (min_j_row[i1 * I + i2] < j1 || max_j_row[i1 * I + i2] > j2) continue;

                            tgt_contig_cnt[tpid] += 1;
                            uint64_t fh = hash_span(&F[i1], i2 - i1 + 1);
                            uint64_t fe_key = hash_combine(fh, tpid);
                            uint32_t& fe_c = all_fe_for_needed_e[fe_key];
                            fe_c += 1;
                            if (fe_c == 1) {
                                tgt_n1[tpid] += 1;
                            } else if (fe_c == 2) {
                                tgt_n1[tpid] -= 1;
                                tgt_n2[tpid] += 1;
                            } else if (fe_c == 3) {
                                tgt_n2[tpid] -= 1;
                                tgt_n3[tpid] += 1;
                            }
                        }
                    }
                }
            }
        }

        uint64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        all_fe_for_needed_e.for_each([&](uint64_t, uint32_t c) {
            if (c == 1) ++c1;
            else if (c == 2) ++c2;
            else if (c == 3) ++c3;
            else if (c == 4) ++c4;
        });
        all_fe_for_needed_e = FlatMap<uint32_t>();

        std::vector<uint32_t> src_total_cnt(num_src, 0);
        std::vector<uint32_t> src_n1(num_src, 0), src_n2(num_src, 0), src_n3(num_src, 0);
        for (size_t pid = 0; pid < pair_stats.size(); ++pid) {
            auto [spid, tpid] = pair_st[pid];
            uint32_t c = pair_stats[pid].count;
            src_total_cnt[spid] += c;
            if (c == 1) src_n1[spid]++;
            else if (c == 2) src_n2[spid]++;
            else src_n3[spid]++;
            if (src_is_gappy[spid]) tgt_gappy_cnt[tpid] += c;
        }

        double Y = (c1 > 0 && c2 > 0) ? (static_cast<double>(c1) / (c1 + 2.0 * c2)) : 0.5;
        double D1 = (c1 > 0 && c2 > 0) ? std::clamp(1.0 - 2.0 * Y * (static_cast<double>(c2) / c1), 0.1, 0.95) : 0.65;
        double D2 = (c2 > 0 && c3 > 0) ? std::clamp(2.0 - 3.0 * Y * (static_cast<double>(c3) / c2), 0.2, 1.90) : 1.15;
        double D3 = (c3 > 0 && c4 > 0) ? std::clamp(3.0 - 4.0 * Y * (static_cast<double>(c4) / c3), 0.3, 2.80) : 1.50;
        auto get_D = [&](uint32_t c) -> double {
            if (c == 0) return 0.0;
            if (c == 1) return D1;
            if (c == 2) return D2;
            return D3;
        };

        double g_fwd_sum = static_cast<double>(global_fwd_ori[0] + global_fwd_ori[1] + global_fwd_ori[2] + global_fwd_ori[3]);
        double g_bwd_sum = static_cast<double>(global_bwd_ori[0] + global_bwd_ori[1] + global_bwd_ori[2] + global_bwd_ori[3]);
        double prior_fwd[4], prior_bwd[4];
        for (int o = 0; o < 4; ++o) {
            prior_fwd[o] = global_fwd_ori[o] / g_fwd_sum;
            prior_bwd[o] = global_bwd_ori[o] / g_bwd_sum;
        }

        std::vector<std::array<uint32_t, 4>> src_fwd_ori(num_src, {0, 0, 0, 0});
        std::vector<std::array<uint32_t, 4>> src_bwd_ori(num_src, {0, 0, 0, 0});
        for (size_t pid = 0; pid < pair_stats.size(); ++pid) {
            uint32_t spid = pair_st[pid].first;
            for (int o = 0; o < 4; ++o) {
                src_fwd_ori[spid][o] += pair_stats[pid].fwd_ori[o];
                src_bwd_ori[spid][o] += pair_stats[pid].bwd_ori[o];
            }
        }

        std::vector<std::vector<TargetPhrase>> grouped(num_src);
        for (size_t pid = 0; pid < pair_stats.size(); ++pid) {
            auto [spid, tpid] = pair_st[pid];
            const PairStat& ps = pair_stats[pid];
            bool is_gap = (src_is_gappy[spid] != 0);
            if (is_gap && ps.count < 2) continue;

            TargetPhrase tp;
            const PhraseSeq& sseq = src_seqs[spid];
            const PhraseSeq& tseq = tgt_seqs[tpid];
            const WordId* f_ptr = &seq_arena[sseq.offset];
            tp.words.assign(seq_arena.begin() + tseq.offset, seq_arena.begin() + tseq.offset + tseq.len);

            // Populate Bilingual & OSM alignment metadata per target word
            int elen = static_cast<int>(tp.words.size());
            tp.bi_ids.resize(elen);
            tp.src_cls_ids.resize(elen);
            tp.local_src_off.resize(elen);
            for (int k = 0; k < elen; ++k) {
                int8_t off = (k < MAX_PHRASE_LEN) ? ps.rep_local_off[k] : -1;
                if (off >= 0 && off < static_cast<int>(sseq.len) && f_ptr[off] != GAP_ID) {
                    WordId fid = f_ptr[off];
                    tp.bi_ids[k] = bi_suite.lookup_bi(tp.words[k], fid);
                    tp.src_cls_ids[k] = static_cast<uint8_t>(std::clamp(src_cls.cls(fid), 0, 63));
                    tp.local_src_off[k] = off;
                } else {
                    tp.bi_ids[k] = bi_suite.lookup_bi(tp.words[k], EPS_ID);
                    tp.src_cls_ids[k] = static_cast<uint8_t>(std::clamp(src_cls.cls(EPS_ID), 0, 63));
                    tp.local_src_off[k] = -1;
                }
            }

            double c = static_cast<double>(ps.count);
            double sf_tot = std::max(1.0, static_cast<double>(src_total_cnt[spid]));
            double te_tot = is_gap ? std::max(c, static_cast<double>(tgt_gappy_cnt[tpid]))
                                   : std::max(c, static_cast<double>(tgt_contig_cnt[tpid]));

            tp.lex_ef = static_cast<float>(ps.lex_ef_sum / c);
            tp.lex_fe = static_cast<float>(ps.lex_fe_sum / c);
            tp.rf_ef = static_cast<float>(std::log10((c + 0.05) / (sf_tot + 0.5)));
            tp.rf_fe = static_cast<float>(std::log10((c + 0.05) / (te_tot + 0.5)));

            double d = get_D(ps.count);
            double gamma_f = std::clamp((D1 * src_n1[spid] + D2 * src_n2[spid] + D3 * src_n3[spid]) / sf_tot, 1e-6, 0.999);
            double p_lex_ef = std::pow(10.0, std::max(-12.0, static_cast<double>(tp.lex_ef)));
            double p_mkn_ef = std::max(0.0, c - d) / sf_tot + gamma_f * std::max(1e-10, p_lex_ef);
            tp.mkn_ef = static_cast<float>(std::log10(std::max(1e-12, p_mkn_ef)));

            double gamma_e = is_gap
                ? std::clamp(D1 / std::sqrt(te_tot), 0.02, 0.95)
                : std::clamp((D1 * tgt_n1[tpid] + D2 * tgt_n2[tpid] + D3 * tgt_n3[tpid]) / te_tot, 1e-6, 0.999);
            double p_lex_fe = std::pow(10.0, std::max(-12.0, static_cast<double>(tp.lex_fe)));
            double p_mkn_fe = std::max(0.0, c - d) / te_tot + gamma_e * std::max(1e-10, p_lex_fe);
            tp.mkn_fe = static_cast<float>(std::log10(std::max(1e-12, p_mkn_fe)));

            tp.singleton = (ps.count == 1) ? 1.0f : 0.0f;
            tp.gappy_ind = is_gap ? 1.0f : 0.0f;
            tp.oov_comp = 0.0f;

            // Left & right source-context class log10 likelihood ratio (Dirichlet smoothed toward p_mkn_ef)
            tp.lctx_q.fill(0);
            tp.rctx_q.fill(0);
            if (!is_gap && sseq.len <= 3 && sf_tot >= 3.0) {
                const double tau_ctx = 4.0;
                double prior_p = std::max(1e-6, p_mkn_ef);
                for (int cl = 0; cl < 64; ++cl) {
                    const uint32_t* sc_l = src_lctx_map.find((static_cast<uint64_t>(spid) << 8) | static_cast<uint64_t>(cl));
                    if (sc_l && *sc_l >= 2) {
                        const uint32_t* pc_l = pair_lctx_map.find((static_cast<uint64_t>(pid) << 8) | static_cast<uint64_t>(cl));
                        double num = (pc_l ? static_cast<double>(*pc_l) : 0.0) + tau_ctx * prior_p;
                        double den = static_cast<double>(*sc_l) + tau_ctx;
                        double lr = std::log10(std::max(1e-9, num / den)) - std::log10(prior_p);
                        tp.lctx_q[cl] = static_cast<int8_t>(std::clamp(std::lround(50.0 * lr), -125L, 125L));
                    }
                    const uint32_t* sc_r = src_rctx_map.find((static_cast<uint64_t>(spid) << 8) | static_cast<uint64_t>(cl));
                    if (sc_r && *sc_r >= 2) {
                        const uint32_t* pc_r = pair_rctx_map.find((static_cast<uint64_t>(pid) << 8) | static_cast<uint64_t>(cl));
                        double num = (pc_r ? static_cast<double>(*pc_r) : 0.0) + tau_ctx * prior_p;
                        double den = static_cast<double>(*sc_r) + tau_ctx;
                        double lr = std::log10(std::max(1e-9, num / den)) - std::log10(prior_p);
                        tp.rctx_q[cl] = static_cast<int8_t>(std::clamp(std::lround(50.0 * lr), -125L, 125L));
                    }
                }
            }

            double sf_ori_sum = std::max(1.0, static_cast<double>(
                src_fwd_ori[spid][0] + src_fwd_ori[spid][1] + src_fwd_ori[spid][2] + src_fwd_ori[spid][3]));
            double sb_ori_sum = std::max(1.0, static_cast<double>(
                src_bwd_ori[spid][0] + src_bwd_ori[spid][1] + src_bwd_ori[spid][2] + src_bwd_ori[spid][3]));

            const double tau1 = 5.0, tau2 = 3.0;
            for (int o = 0; o < 4; ++o) {
                double pf_src = (src_fwd_ori[spid][o] + tau1 * prior_fwd[o]) / (sf_ori_sum + tau1);
                double pf = (ps.fwd_ori[o] + tau2 * pf_src) / (c + tau2);
                tp.fwd_reord[o] = static_cast<float>(std::log10(std::max(1e-6, pf)));

                double pb_src = (src_bwd_ori[spid][o] + tau1 * prior_bwd[o]) / (sb_ori_sum + tau1);
                double pb = (ps.bwd_ori[o] + tau2 * pb_src) / (c + tau2);
                tp.bwd_reord[o] = static_cast<float>(std::log10(std::max(1e-6, pb)));
            }

            tp.est_score = tp.mkn_ef + 0.5f * tp.mkn_fe + 0.5f * tp.lex_ef + 0.3f * tp.lex_fe;
            grouped[spid].push_back(std::move(tp));
        }

        // Free context maps immediately
        src_lctx_map = FlatMap<uint32_t>();
        src_rctx_map = FlatMap<uint32_t>();
        pair_lctx_map = FlatMap<uint32_t>();
        pair_rctx_map = FlatMap<uint32_t>();

        contig_table_.clear();
        gappy_table_.clear();
        contig_table_.reserve(num_src + 512);
        gappy_table_.reserve(enable_gappy ? num_src / 2 + 64 : 16);

        auto populate_internal_lms = [&](TargetPhrase& tp) {
            float w_lm = 0.0f, c_lm = 0.0f, b_lm = 0.0f, o_lm = 0.0f;
            WordId wbuf[7], cbuf[7], bbuf[7], obuf[7], oq[7];
            int k = static_cast<int>(tp.words.size());
            int prev_loc = -1;
            for (int idx = 0; idx < k; ++idx) {
                int n = std::min(idx + 1, word_lm.order);
                for (int m = 0; m < n; ++m) wbuf[m] = tp.words[idx - n + 1 + m];
                w_lm += word_lm.query_raw(wbuf, n);

                int cn = std::min(idx + 1, class_lm.order);
                for (int m = 0; m < cn; ++m) cbuf[m] = static_cast<WordId>(tgt_cls.cls(tp.words[idx - cn + 1 + m]));
                c_lm += class_lm.query_raw(cbuf, cn) + tgt_cls.emit_log10(tp.words[idx]);

                int bn = std::min(idx + 1, bi_suite.bi_lex_lm.order);
                for (int m = 0; m < bn; ++m) bbuf[m] = tp.bi_ids[idx - bn + 1 + m];
                b_lm += bi_suite.bi_lex_lm.query_raw(bbuf, bn);

                int loc = tp.local_src_off[idx];
                int jb = (idx == 0 && loc >= 0) ? 2 : BilingualModelSuite::osm_jump_bucket(loc, prev_loc);
                if (loc >= 0) prev_loc = loc;
                obuf[idx % 7] = bi_suite.pack_osm(tgt_cls.cls(tp.words[idx]), tp.src_cls_ids[idx], jb);
                int on = std::min(idx + 1, bi_suite.osm_cls_lm.order);
                for (int m = 0; m < on; ++m) oq[m] = obuf[(idx - on + 1 + m) % 7];
                o_lm += bi_suite.osm_cls_lm.query_raw(oq, on);
            }
            tp.int_w_lm = w_lm;
            tp.int_c_lm = c_lm;
            tp.int_bi_lm = b_lm;
            tp.int_osm_lm = o_lm;
        };

        size_t kept_contig = 0, kept_gappy = 0;
        for (size_t spid = 0; spid < num_src; ++spid) {
            auto& vec = grouped[spid];
            if (vec.empty()) continue;
            bool is_gap = (src_is_gappy[spid] != 0);
            int cap = is_gap ? MAX_CANDS_GAPPY : MAX_CANDS_PER_SRC;
            if (static_cast<int>(vec.size()) > cap) {
                std::partial_sort(vec.begin(), vec.begin() + cap, vec.end(),
                                  [](const TargetPhrase& a, const TargetPhrase& b) {
                                      return a.est_score > b.est_score;
                                  });
                vec.resize(cap);
            } else {
                std::sort(vec.begin(), vec.end(),
                          [](const TargetPhrase& a, const TargetPhrase& b) {
                              return a.est_score > b.est_score;
                          });
            }
            for (auto& tp_item : vec) populate_internal_lms(tp_item);
            const PhraseSeq& sseq = src_seqs[spid];
            uint64_t sh = hash_span(&seq_arena[sseq.offset], sseq.len);
            if (is_gap) {
                kept_gappy += vec.size();
                gappy_table_.insert(sh, std::move(vec));
            } else {
                kept_contig += vec.size();
                contig_table_.insert(sh, std::move(vec));
            }
        }

        // Inject Bilingual-Verified Suffix-Paradigm Morphological Backoff for OOV unigrams!
        size_t morph_injected = 0;
        for (const auto& s : needed_src_sents) {
            for (WordId wid : s) {
                uint64_t wh = hash_span(&wid, 1);
                if (contig_table_.find(wh) != nullptr) continue;

                const std::string& sw = src_vocab.str(wid);
                WordId tw_check = tgt_vocab.lookup(sw);
                // If OOV source word already appeared >= 2 times in English target training corpus, keep verbatim proper noun!
                if (tw_check != UNK_ID && tgt_vocab.count(tw_check) >= 2) continue;

                auto vars = morph_backoff.find_known_variants(sw, src_vocab, V_train_src);
                if (vars.empty()) continue;

                std::vector<TargetPhrase> synth;
                FlatSet seen_e(16);
                for (WordId vid : vars) {
                    const auto* vcands = contig_table_.find(hash_span(&vid, 1));
                    if (!vcands) continue;
                    int lim = std::min<int>(4, static_cast<int>(vcands->size()));
                    for (int k = 0; k < lim; ++k) {
                        TargetPhrase cp = (*vcands)[k];
                        uint64_t eh = hash_span(cp.words.data(), cp.words.size());
                        if (!seen_e.insert(eh)) continue;
                        cp.mkn_ef -= 0.4f;
                        cp.mkn_fe -= 0.4f;
                        cp.rf_ef  -= 0.4f;
                        cp.rf_fe  -= 0.4f;
                        cp.oov_comp = 1.0f;
                        cp.lctx_q.fill(0);
                        cp.rctx_q.fill(0);
                        synth.push_back(std::move(cp));
                    }
                    if (synth.size() >= 5) break;
                }
                if (!synth.empty()) {
                    if (tw_check != UNK_ID) {
                        TargetPhrase pt_raw;
                        pt_raw.words = {tw_check};
                        pt_raw.bi_ids = {UNK_ID};
                        pt_raw.src_cls_ids = {3};
                        pt_raw.local_src_off = {0};
                        pt_raw.mkn_ef = -1.6f;
                        pt_raw.mkn_fe = -1.6f;
                        pt_raw.rf_ef  = -1.6f;
                        pt_raw.rf_fe  = -1.6f;
                        pt_raw.lex_ef = -1.6f;
                        pt_raw.lex_fe = -1.6f;
                        pt_raw.oov_comp = 1.0f;
                        pt_raw.fwd_reord = {-0.3f, -1.0f, -1.2f, -1.2f};
                        pt_raw.bwd_reord = {-0.3f, -1.0f, -1.2f, -1.2f};
                        populate_internal_lms(pt_raw);
                        synth.push_back(std::move(pt_raw));
                    }
                    contig_table_.insert(wh, std::move(synth));
                    ++morph_injected;
                }
            }
        }

        std::cerr << "[PhraseTable] Extracted & scored " << kept_contig << " contiguous rules ("
                  << contig_table_.size() << " src keys, +" << morph_injected << " morph-OOV keys) and "
                  << kept_gappy << " 1-gap rules (" << gappy_table_.size() << " gappy keys) in "
                  << elapsed_sec(t0) << "s\n";
    }

    const std::vector<TargetPhrase>* lookup_contig(const WordId* ptr, int len) const {
        return contig_table_.find(hash_span(ptr, len));
    }

    const std::vector<TargetPhrase>* lookup_gappy(const WordId* fL, int l1, const WordId* fR, int l2) const {
        if (!enable_gappy) return nullptr;
        WordId gbuf[MAX_GAP_PART * 2 + 1];
        for (int k = 0; k < l1; ++k) gbuf[k] = fL[k];
        gbuf[l1] = GAP_ID;
        for (int k = 0; k < l2; ++k) gbuf[l1 + 1 + k] = fR[k];
        return gappy_table_.find(hash_span(gbuf, l1 + 1 + l2));
    }

private:
    FlatMap<std::vector<TargetPhrase>> contig_table_;
    FlatMap<std::vector<TargetPhrase>> gappy_table_;
};

} // namespace smt
