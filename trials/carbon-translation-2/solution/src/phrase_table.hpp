#pragma once
#include "aligner.hpp"
#include "biling_lm.hpp"
#include "vocab.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr int NUM_FEATS = 26;

// Feature indices:
// 0: L2R Word 5-gram MKN LM
// 1: L2R Class 6-gram MKN LM
// 2: Bilingual Tuple 4-gram MKN LM
// 3: log P_MKN(e | f) (3-discount Modified Kneser-Ney)
// 4: log P_MKN(f | e) (3-discount Modified Kneser-Ney)
// 5: log lex(e | f)
// 6: log lex(f | e)
// 7: log(1 + count(f, e)) phrase count support
// 8: Word penalty (+|e|)
// 9: Phrase penalty (+1.0)
// 10: Singleton / fallback indicator
// 11: Forward distortion distance
// 12: Backward distortion distance
// 13..15: Hier-Reord Prev M, S, D
// 16..18: Hier-Reord Next M, S, D
// 19: OOV passthrough indicator
// 20: Unsupervised Compound / Morphological Stem Backoff indicator
// 21: Discontinuous Gappy Phrase (A ~ B -> E) indicator
// 22: Discontinuous Gappy Phrase log(1 + gap_len)
// 23: 5-gram Bilingual Class-Jump Operation Sequence MKN LM (OSM)
// 24: Bidirectional Word 5-gram MKN residual (log P_R2L - log P_L2R)
// 25: Bidirectional Class 6-gram MKN residual (log P_R2L - log P_L2R)

struct PhraseCand {
    std::vector<uint32_t> tgt;
    std::vector<uint32_t> btoks; // bilingual tuple IDs aligned 1-to-1 with `tgt`
    std::vector<int8_t>   rel_j; // primary relative source index per `tgt` token (-1 if NULL)
    float p_kn_ef  = 0.0f;
    float p_kn_fe  = 0.0f;
    float lex_ef   = 0.0f;
    float lex_fe   = 0.0f;
    float log_cnt  = 0.0f;
    float is_singleton = 0.0f;
    float is_oov   = 0.0f;
    float is_morph = 0.0f;
    float is_gappy = 0.0f;
    float prev_msd[3] = {-0.35f, -1.9f, -1.9f};
    float next_msd[3] = {-0.35f, -1.9f, -1.9f};
};

struct GappyKey {
    uint32_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    bool operator==(const GappyKey& o) const {
        return a0 == o.a0 && a1 == o.a1 && b0 == o.b0 && b1 == o.b1;
    }
    bool operator<(const GappyKey& o) const {
        if (a0 != o.a0) return a0 < o.a0;
        if (a1 != o.a1) return a1 < o.a1;
        if (b0 != o.b0) return b0 < o.b0;
        return b1 < o.b1;
    }
};

struct GappyKeyHasher {
    size_t operator()(const GappyKey& k) const noexcept {
        uint64_t h1 = (static_cast<uint64_t>(k.a0) << 32) | k.a1;
        uint64_t h2 = (static_cast<uint64_t>(k.b0) << 32) | k.b1;
        h1 ^= h2 * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL + (h1 << 6) + (h1 >> 2);
        return static_cast<size_t>(h1 ^ (h1 >> 31));
    }
};

struct FlatHashCounter64 {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals;
    uint64_t mask = 0;

    void init(size_t pow2_cap) {
        size_t cap = 1;
        while (cap < pow2_cap) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, 0U);
        mask = cap - 1;
    }

    inline void add(uint64_t h, uint32_t delta = 1) {
        if (h == 0) h = 1;
        uint64_t idx = h & mask;
        while (true) {
            uint64_t k = keys[idx];
            if (k == h) { vals[idx] += delta; return; }
            if (k == 0ULL) { keys[idx] = h; vals[idx] = delta; return; }
            idx = (idx + 1) & mask;
        }
    }

    inline uint32_t get(uint64_t h) const {
        if (h == 0) h = 1;
        uint64_t idx = h & mask;
        while (true) {
            uint64_t k = keys[idx];
            if (k == h) return vals[idx];
            if (k == 0ULL) return 0U;
            idx = (idx + 1) & mask;
        }
    }
};

inline uint64_t hash_uint32_span(const uint32_t* ptr, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (len * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; ++i) {
        uint64_t x = ptr[i] + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        h ^= x;
        h *= 1099511628211ULL;
    }
    return (h == 0) ? 1ULL : h;
}

struct PhraseTable {
    static constexpr int MAX_SRC_LEN = 7;
    static constexpr int MAX_TGT_LEN = 8;
    static constexpr int MAX_CANDS_PER_SRC = 30;
    static constexpr int MAX_GAP_DIST = 16;

    struct TrieNode {
        std::vector<std::pair<uint32_t, uint32_t>> children;
        int32_t phrase_id = -1;
    };

    struct WordTrans {
        std::vector<uint32_t> tgt;
        std::vector<uint32_t> btoks;
        std::vector<int8_t>   rel_j;
        float p_ef = -5.0f;
        float p_fe = -5.0f;
    };

    std::vector<TrieNode> trie;
    std::vector<std::vector<PhraseCand>> cands;
    std::unordered_map<GappyKey, std::vector<PhraseCand>, GappyKeyHasher> gappy_cands;
    std::vector<std::vector<WordTrans>> word_top3;
    double global_prior_prev[3] = {0.70, 0.15, 0.15};
    double global_prior_next[3] = {0.70, 0.15, 0.15};

    int32_t step_trie(int32_t node, uint32_t w) const {
        const auto& ch = trie[node].children;
        size_t b = 0, e = ch.size();
        while (b < e) {
            size_t m = b + ((e - b) >> 1);
            if (ch[m].first < w) b = m + 1;
            else if (ch[m].first > w) e = m;
            else return static_cast<int32_t>(ch[m].second);
        }
        return -1;
    }

    void build_query_trie(const std::vector<const std::vector<std::vector<uint32_t>>*>& query_corpora) {
        std::vector<std::unordered_map<uint32_t, uint32_t>> tmp_ch(1);
        std::vector<int32_t> tmp_pid(1, -1);
        int32_t num_pids = 0;

        for (const auto* corp : query_corpora) {
            for (const auto& sent : *corp) {
                size_t J = sent.size();
                for (size_t j1 = 0; j1 < J; ++j1) {
                    uint32_t cur = 0;
                    size_t lim = std::min(J, j1 + static_cast<size_t>(MAX_SRC_LEN));
                    for (size_t j2 = j1; j2 < lim; ++j2) {
                        uint32_t w = sent[j2];
                        auto it = tmp_ch[cur].find(w);
                        if (it == tmp_ch[cur].end()) {
                            uint32_t nxt = static_cast<uint32_t>(tmp_ch.size());
                            tmp_ch[cur].emplace(w, nxt);
                            tmp_ch.emplace_back();
                            tmp_pid.push_back(-1);
                            cur = nxt;
                        } else {
                            cur = it->second;
                        }
                        if (tmp_pid[cur] == -1) tmp_pid[cur] = num_pids++;
                    }
                }
            }
        }

        trie.resize(tmp_ch.size());
        for (size_t u = 0; u < tmp_ch.size(); ++u) {
            trie[u].phrase_id = tmp_pid[u];
            trie[u].children.assign(tmp_ch[u].begin(), tmp_ch[u].end());
            std::sort(trie[u].children.begin(), trie[u].children.end());
            std::unordered_map<uint32_t, uint32_t>().swap(tmp_ch[u]);
        }
        cands.assign(num_pids, {});
    }

    struct RawOcc {
        uint32_t pid;
        uint64_t tgt_hash;
        uint32_t tgt_offset; // stores tgt[0..tlen-1], btoks[0..tlen-1], rel_j[0..tlen-1]
        uint8_t  tgt_len;
        uint8_t  prev_o;
        uint8_t  next_o;
        float    lex_ef;
        float    lex_fe;
    };

    struct RawGappyOcc {
        GappyKey key;
        uint64_t tgt_hash;
        uint32_t tgt_offset; // stores tgt[0..tlen-1], btoks[0..tlen-1], rel_j[0..tlen-1]
        uint8_t  tgt_len;
        float    lex_ef;
        float    lex_fe;
    };

    void extract_and_score(
        const std::vector<std::vector<uint32_t>>& sents_de,
        const std::vector<std::vector<uint32_t>>& sents_en,
        const std::vector<SymAlignment>& aligns,
        const WordAligner& aligner,
        const BilingualTupleModel& biling_model,
        const Vocab& v_de,
        const std::vector<const std::vector<std::vector<uint32_t>>*>& query_corpora,
        int n_threads = 4)
    {
        omp_set_num_threads(n_threads);
        const size_t N = sents_de.size();

        std::unordered_set<GappyKey, GappyKeyHasher> query_gappy_keys;
        query_gappy_keys.reserve(1500000);
        for (const auto* corp : query_corpora) {
            for (const auto& sent : *corp) {
                const int J = static_cast<int>(sent.size());
                for (int a1 = 0; a1 < J; ++a1) {
                    if (sent[a1] == Vocab::ID_UNK) continue;
                    for (int alen = 1; alen <= 2 && a1 + alen <= J; ++alen) {
                        int a2 = a1 + alen - 1;
                        if (sent[a2] == Vocab::ID_UNK) break;
                        uint32_t ka0 = sent[a1];
                        uint32_t ka1 = (alen == 2) ? sent[a2] : 0U;
                        int b1_max = std::min(J - 1, a2 + 1 + MAX_GAP_DIST);
                        for (int b1 = a2 + 2; b1 <= b1_max; ++b1) {
                            if (sent[b1] == Vocab::ID_UNK) continue;
                            for (int blen = 1; blen <= 2 && b1 + blen <= J; ++blen) {
                                int b2 = b1 + blen - 1;
                                if (sent[b2] == Vocab::ID_UNK) break;
                                query_gappy_keys.insert({ka0, ka1, sent[b1], (blen == 2) ? sent[b2] : 0U});
                            }
                        }
                    }
                }
            }
        }

        std::vector<FlatHashCounter64> tl_tgt_cnt(n_threads);
        std::vector<FlatHashCounter64> tl_tgt_disc(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            tl_tgt_cnt[t].init(1ULL << 22);
            tl_tgt_disc[t].init(1ULL << 22);
        }
        static constexpr size_t PAIR_SLOTS = 1ULL << 26; // 67.1M 2-bit counters = 16 MiB
        std::vector<std::atomic<uint8_t>> pair_2bit(PAIR_SLOTS >> 2);
        for (auto& x : pair_2bit) x.store(0, std::memory_order_relaxed);

        std::vector<std::vector<RawOcc>> tl_occs(n_threads);
        std::vector<std::vector<RawGappyOcc>> tl_gappy(n_threads);
        std::vector<std::vector<uint32_t>> tl_tgt_pool(n_threads);
        std::vector<FlatHashCounter64> tl_gsrc_cnt(n_threads);
        for (int t = 0; t < n_threads; ++t) tl_gsrc_cnt[t].init(1ULL << 20);

        uint64_t total_prev_orient[3] = {0, 0, 0};
        uint64_t total_next_orient[3] = {0, 0, 0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& t_cnt  = tl_tgt_cnt[tid];
            auto& t_disc = tl_tgt_disc[tid];
            auto& g_cnt = tl_gsrc_cnt[tid];
            auto& occs  = tl_occs[tid];
            auto& goccs = tl_gappy[tid];
            auto& pool  = tl_tgt_pool[tid];
            occs.reserve(600000);
            goccs.reserve(100000);
            pool.reserve(5400000);

            uint64_t loc_prev[3] = {0, 0, 0};
            uint64_t loc_next[3] = {0, 0, 0};

            std::vector<int> min_i_j, max_i_j, min_j_i, max_j_i, primary_j_i;
            std::vector<float> word_lex_ef, word_lex_fe, best_aff_i;
            std::vector<uint32_t> primary_biling_i;
            std::vector<uint8_t> deg_i, deg_j;
            std::vector<int> aligned_js;

            #pragma omp for schedule(static)
            for (size_t s = 0; s < N; ++s) {
                const auto& f_sent = sents_de[s];
                const auto& e_sent = sents_en[s];
                const auto& links  = aligns[s].links;
                const int J = static_cast<int>(f_sent.size());
                const int I = static_cast<int>(e_sent.size());
                if (J == 0 || I == 0 || links.empty()) continue;

                min_i_j.assign(J, I);
                max_i_j.assign(J, -1);
                min_j_i.assign(I, J);
                max_j_i.assign(I, -1);
                primary_j_i.assign(I, -1);
                word_lex_ef.assign(I, 0.0f);
                word_lex_fe.assign(J, 0.0f);
                best_aff_i.assign(I, -1.0f);
                primary_biling_i.assign(I, BilingualTupleModel::BI_UNK);
                deg_i.assign(I, 0);
                deg_j.assign(J, 0);

                for (int i = 0; i < I; ++i) {
                    primary_biling_i[i] = biling_model.lookup_pair(Vocab::ID_NULL, e_sent[i]);
                }

                for (auto [j, i] : links) {
                    if (j >= J || i >= I) continue;
                    if (i < min_i_j[j]) min_i_j[j] = i;
                    if (i > max_i_j[j]) max_i_j[j] = i;
                    if (j < min_j_i[i]) min_j_i[i] = j;
                    if (j > max_j_i[i]) max_j_i[i] = j;
                    float pef = aligner.get_prob_ef(e_sent[i], f_sent[j]);
                    float pfe = aligner.get_prob_fe(e_sent[i], f_sent[j]);
                    word_lex_ef[i] += pef;
                    word_lex_fe[j] += pfe;
                    deg_i[i]++;
                    deg_j[j]++;
                    float aff = pef * pfe;
                    if (aff > best_aff_i[i]) {
                        best_aff_i[i] = aff;
                        primary_biling_i[i] = biling_model.lookup_pair(f_sent[j], e_sent[i]);
                        primary_j_i[i] = static_cast<int>(j);
                    }
                }
                for (int i = 0; i < I; ++i) {
                    float p = (deg_i[i] > 0) ? (word_lex_ef[i] / deg_i[i]) : aligner.get_prob_ef(e_sent[i], 0);
                    word_lex_ef[i] = std::log(std::max(p, 1e-9f));
                }
                for (int j = 0; j < J; ++j) {
                    float p = (deg_j[j] > 0) ? (word_lex_fe[j] / deg_j[j]) : aligner.get_prob_fe(0, f_sent[j]);
                    word_lex_fe[j] = std::log(std::max(p, 1e-9f));
                }

                auto get_prev_orient = [&](int j1, int j2, int i1) -> uint8_t {
                    if (i1 == 0) return (j1 == 0) ? 0 : 2;
                    int req_jmin = J, req_jmax = -1;
                    bool has_al = false;
                    for (int c = i1 - 1; c >= 0; --c) {
                        if (max_j_i[c] >= 0) {
                            has_al = true;
                            if (min_j_i[c] < req_jmin) req_jmin = min_j_i[c];
                            if (max_j_i[c] > req_jmax) req_jmax = max_j_i[c];
                        }
                        if (!has_al) continue;
                        if (j1 > 0 && req_jmax <= j1 - 1) {
                            bool ok = true;
                            for (int jj = req_jmin; jj <= j1 - 1; ++jj) {
                                if (max_i_j[jj] >= 0 && (min_i_j[jj] < c || max_i_j[jj] > i1 - 1)) { ok = false; break; }
                            }
                            if (ok) return 0;
                        }
                        if (j2 + 1 < J && req_jmin >= j2 + 1) {
                            bool ok = true;
                            for (int jj = j2 + 1; jj <= req_jmax; ++jj) {
                                if (max_i_j[jj] >= 0 && (min_i_j[jj] < c || max_i_j[jj] > i1 - 1)) { ok = false; break; }
                            }
                            if (ok) return 1;
                        }
                    }
                    return 2;
                };

                auto get_next_orient = [&](int j1, int j2, int i2) -> uint8_t {
                    if (i2 == I - 1) return (j2 == J - 1) ? 0 : 2;
                    int req_jmin = J, req_jmax = -1;
                    bool has_al = false;
                    for (int d = i2 + 1; d < I; ++d) {
                        if (max_j_i[d] >= 0) {
                            has_al = true;
                            if (min_j_i[d] < req_jmin) req_jmin = min_j_i[d];
                            if (max_j_i[d] > req_jmax) req_jmax = max_j_i[d];
                        }
                        if (!has_al) continue;
                        if (j2 + 1 < J && req_jmin >= j2 + 1) {
                            bool ok = true;
                            for (int jj = j2 + 1; jj <= req_jmax; ++jj) {
                                if (max_i_j[jj] >= 0 && (min_i_j[jj] < i2 + 1 || max_i_j[jj] > d)) { ok = false; break; }
                            }
                            if (ok) return 0;
                        }
                        if (j1 > 0 && req_jmax <= j1 - 1) {
                            bool ok = true;
                            for (int jj = req_jmin; jj <= j1 - 1; ++jj) {
                                if (max_i_j[jj] >= 0 && (min_i_j[jj] < i2 + 1 || max_i_j[jj] > d)) { ok = false; break; }
                            }
                            if (ok) return 1;
                        }
                    }
                    return 2;
                };

                // 1. Contiguous phrase extraction
                for (int j1 = 0; j1 < J; ++j1) {
                    int32_t tnode = 0;
                    int imin = I, imax = -1;
                    int j_lim = std::min(J, j1 + MAX_SRC_LEN);
                    for (int j2 = j1; j2 < j_lim; ++j2) {
                        if (tnode >= 0) tnode = step_trie(tnode, f_sent[j2]);
                        int32_t pid = (tnode >= 0) ? trie[tnode].phrase_id : -1;

                        if (max_i_j[j2] >= 0) {
                            if (min_i_j[j2] < imin) imin = min_i_j[j2];
                            if (max_i_j[j2] > imax) imax = max_i_j[j2];
                        }
                        if (imax < 0) continue;
                        if (imax - imin + 1 > MAX_TGT_LEN) break;

                        bool ok = true;
                        for (int i = imin; i <= imax; ++i) {
                            if (max_j_i[i] >= 0 && (min_j_i[i] < j1 || max_j_i[i] > j2)) {
                                ok = false; break;
                            }
                        }
                        if (!ok) continue;

                        for (int i1 = imin; i1 >= 0 && (imax - i1 + 1) <= MAX_TGT_LEN; --i1) {
                            if (i1 < imin && max_j_i[i1] >= 0) break;
                            for (int i2 = imax; i2 < I && (i2 - i1 + 1) <= MAX_TGT_LEN; ++i2) {
                                if (i2 > imax && max_j_i[i2] >= 0) break;

                                size_t tlen = static_cast<size_t>(i2 - i1 + 1);
                                uint64_t th = hash_uint32_span(e_sent.data() + i1, tlen);
                                t_cnt.add(th, 1);
                                {
                                    uint64_t fh = hash_uint32_span(f_sent.data() + j1, static_cast<size_t>(j2 - j1 + 1));
                                    uint64_t ph = fh ^ (th * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL + (fh << 6) + (fh >> 2));
                                    ph = (ph ^ (ph >> 30)) * 0x94d049bb133111ebULL;
                                    size_t ps = static_cast<size_t>(ph ^ (ph >> 31)) & (PAIR_SLOTS - 1);
                                    auto& cell = pair_2bit[ps >> 2];
                                    unsigned sh = static_cast<unsigned>((ps & 3U) << 1);
                                    uint8_t old_b = cell.load(std::memory_order_relaxed);
                                    while (true) {
                                        uint8_t c = (old_b >> sh) & 3U;
                                        if (c == 3U) break;
                                        uint8_t new_b = static_cast<uint8_t>((old_b & ~(3U << sh)) | ((c + 1U) << sh));
                                        if (cell.compare_exchange_weak(old_b, new_b, std::memory_order_relaxed)) {
                                            uint32_t inc = (c == 0U) ? 72U : ((c == 1U) ? 36U : 30U);
                                            t_disc.add(th, inc);
                                            break;
                                        }
                                    }
                                }

                                if (pid >= 0) {
                                    uint8_t po = get_prev_orient(j1, j2, i1);
                                    uint8_t no = get_next_orient(j1, j2, i2);
                                    loc_prev[po]++;
                                    loc_next[no]++;

                                    float lef = 0.0f, lfe = 0.0f;
                                    for (int ii = i1; ii <= i2; ++ii) lef += word_lex_ef[ii];
                                    for (int jj = j1; jj <= j2; ++jj) lfe += word_lex_fe[jj];

                                    uint32_t toff = static_cast<uint32_t>(pool.size());
                                    for (int ii = i1; ii <= i2; ++ii) pool.push_back(e_sent[ii]);
                                    for (int ii = i1; ii <= i2; ++ii) pool.push_back(primary_biling_i[ii]);
                                    for (int ii = i1; ii <= i2; ++ii) {
                                        int pj = primary_j_i[ii];
                                        int8_t rj = (pj >= j1 && pj <= j2) ? static_cast<int8_t>(pj - j1) : static_cast<int8_t>(-1);
                                        pool.push_back(static_cast<uint32_t>(static_cast<uint8_t>(rj)));
                                    }

                                    occs.push_back({
                                        static_cast<uint32_t>(pid), th, toff,
                                        static_cast<uint8_t>(tlen), po, no, lef, lfe
                                    });
                                }
                            }
                        }
                    }
                }

                // 2. Discontinuous 2-span Gappy Phrase extraction (A ~ B -> E)
                for (int i1 = 0; i1 < I; ++i1) {
                    int i_lim = std::min(I, i1 + 4);
                    for (int i2 = i1; i2 < i_lim; ++i2) {
                        aligned_js.clear();
                        for (auto [j, i] : links) {
                            if (i >= i1 && i <= i2) aligned_js.push_back(j);
                        }
                        if (aligned_js.size() < 2) continue;
                        std::sort(aligned_js.begin(), aligned_js.end());
                        aligned_js.erase(std::unique(aligned_js.begin(), aligned_js.end()), aligned_js.end());
                        if (aligned_js.size() < 2 || aligned_js.size() > 4) continue;

                        int a1 = aligned_js[0], a2 = aligned_js[0];
                        size_t idx = 1;
                        while (idx < aligned_js.size() && aligned_js[idx] == a2 + 1) {
                            a2 = aligned_js[idx++];
                        }
                        if (idx == aligned_js.size()) continue;
                        int b1 = aligned_js[idx], b2 = aligned_js[idx];
                        idx++;
                        while (idx < aligned_js.size() && aligned_js[idx] == b2 + 1) {
                            b2 = aligned_js[idx++];
                        }
                        if (idx != aligned_js.size()) continue;

                        int alen = a2 - a1 + 1;
                        int blen = b2 - b1 + 1;
                        int gap  = b1 - a2 - 1;
                        if (alen > 2 || blen > 2 || gap < 1 || gap > MAX_GAP_DIST) continue;

                        bool ok = true;
                        for (int jj = a1; jj <= a2; ++jj) {
                            if (max_i_j[jj] >= 0 && (min_i_j[jj] < i1 || max_i_j[jj] > i2)) { ok = false; break; }
                        }
                        if (!ok) continue;
                        for (int jj = b1; jj <= b2; ++jj) {
                            if (max_i_j[jj] >= 0 && (min_i_j[jj] < i1 || max_i_j[jj] > i2)) { ok = false; break; }
                        }
                        if (!ok) continue;

                        GappyKey gk{f_sent[a1], (alen == 2) ? f_sent[a2] : 0U,
                                    f_sent[b1], (blen == 2) ? f_sent[b2] : 0U};

                        uint64_t gkh = GappyKeyHasher{}(gk);
                        g_cnt.add(gkh, 1);

                        size_t tlen = static_cast<size_t>(i2 - i1 + 1);
                        uint64_t th = hash_uint32_span(e_sent.data() + i1, tlen);
                        t_cnt.add(th, 1);

                        if (query_gappy_keys.count(gk)) {
                            float lef = 0.0f, lfe = 0.0f;
                            for (int ii = i1; ii <= i2; ++ii) lef += word_lex_ef[ii];
                            for (int jj = a1; jj <= a2; ++jj) lfe += word_lex_fe[jj];
                            for (int jj = b1; jj <= b2; ++jj) lfe += word_lex_fe[jj];

                            uint32_t toff = static_cast<uint32_t>(pool.size());
                            for (int ii = i1; ii <= i2; ++ii) pool.push_back(e_sent[ii]);
                            for (int ii = i1; ii <= i2; ++ii) pool.push_back(primary_biling_i[ii]);
                            for (int ii = i1; ii <= i2; ++ii) {
                                int pj = primary_j_i[ii];
                                int8_t rj = -1;
                                if (pj >= a1 && pj <= a2) rj = static_cast<int8_t>(pj - a1);
                                else if (pj >= b1 && pj <= b2) rj = static_cast<int8_t>(4 + (pj - b1));
                                pool.push_back(static_cast<uint32_t>(static_cast<uint8_t>(rj)));
                            }

                            goccs.push_back({gk, th, toff, static_cast<uint8_t>(tlen), lef, lfe});
                        }
                    }
                }
            }

            #pragma omp critical
            {
                for (int k = 0; k < 3; ++k) {
                    total_prev_orient[k] += loc_prev[k];
                    total_next_orient[k] += loc_next[k];
                }
            }
        }
        query_gappy_keys.clear();

        FlatHashCounter64 master_tgt_cnt;
        master_tgt_cnt.init(1ULL << 23);
        uint64_t total_phrase_events = 0;
        for (int t = 0; t < n_threads; ++t) {
            const auto& tc = tl_tgt_cnt[t];
            for (size_t idx = 0; idx < tc.keys.size(); ++idx) {
                if (tc.keys[idx] != 0ULL) {
                    master_tgt_cnt.add(tc.keys[idx], tc.vals[idx]);
                    total_phrase_events += tc.vals[idx];
                }
            }
            tl_tgt_cnt[t] = FlatHashCounter64();
        }
        std::vector<std::atomic<uint8_t>>().swap(pair_2bit);
        FlatHashCounter64 master_tgt_disc;
        master_tgt_disc.init(1ULL << 23);
        for (int t = 0; t < n_threads; ++t) {
            const auto& td = tl_tgt_disc[t];
            for (size_t idx = 0; idx < td.keys.size(); ++idx) {
                if (td.keys[idx] != 0ULL) master_tgt_disc.add(td.keys[idx], td.vals[idx]);
            }
            tl_tgt_disc[t] = FlatHashCounter64();
        }

        FlatHashCounter64 master_gsrc_cnt;
        master_gsrc_cnt.init(1ULL << 21);
        for (int t = 0; t < n_threads; ++t) {
            const auto& gc = tl_gsrc_cnt[t];
            for (size_t idx = 0; idx < gc.keys.size(); ++idx) {
                if (gc.keys[idx] != 0ULL) master_gsrc_cnt.add(gc.keys[idx], gc.vals[idx]);
            }
            tl_gsrc_cnt[t] = FlatHashCounter64();
        }

        double psum = static_cast<double>(total_prev_orient[0] + total_prev_orient[1] + total_prev_orient[2]);
        double nsum = static_cast<double>(total_next_orient[0] + total_next_orient[1] + total_next_orient[2]);
        if (psum > 0) for (int k = 0; k < 3; ++k) global_prior_prev[k] = total_prev_orient[k] / psum;
        if (nsum > 0) for (int k = 0; k < 3; ++k) global_prior_next[k] = total_next_orient[k] / nsum;

        // Score contiguous phrases with 3-Discount Modified Kneser-Ney (Foster, Kuhn & Johnson 2006)
        const size_t num_pids = cands.size();
        std::vector<uint32_t> pid_deg(num_pids, 0);
        for (int t = 0; t < n_threads; ++t) {
            for (const auto& o : tl_occs[t]) pid_deg[o.pid]++;
        }
        std::vector<uint32_t> pid_ptr(num_pids + 1, 0);
        for (size_t p = 0; p < num_pids; ++p) pid_ptr[p + 1] = pid_ptr[p] + pid_deg[p];

        struct TaggedOcc { RawOcc occ; uint8_t tid; };
        std::vector<TaggedOcc> all_occs(pid_ptr[num_pids]);
        std::vector<uint32_t> cur_ptr = pid_ptr;
        for (int t = 0; t < n_threads; ++t) {
            for (const auto& o : tl_occs[t]) all_occs[cur_ptr[o.pid]++] = {o, static_cast<uint8_t>(t)};
            std::vector<RawOcc>().swap(tl_occs[t]);
        }

        auto eq = [&](const TaggedOcc& a, const TaggedOcc& b_occ) {
            if (a.occ.tgt_hash != b_occ.occ.tgt_hash || a.occ.tgt_len != b_occ.occ.tgt_len) return false;
            const uint32_t* pa = tl_tgt_pool[a.tid].data() + a.occ.tgt_offset;
            const uint32_t* pb = tl_tgt_pool[b_occ.tid].data() + b_occ.occ.tgt_offset;
            for (uint8_t k = 0; k < a.occ.tgt_len; ++k) if (pa[k] != pb[k]) return false;
            return true;
        };

        auto cmp = [&](const TaggedOcc& a, const TaggedOcc& b_occ) {
            if (a.occ.tgt_hash != b_occ.occ.tgt_hash) return a.occ.tgt_hash < b_occ.occ.tgt_hash;
            if (a.occ.tgt_len != b_occ.occ.tgt_len) return a.occ.tgt_len < b_occ.occ.tgt_len;
            const uint32_t* pa = tl_tgt_pool[a.tid].data() + a.occ.tgt_offset;
            const uint32_t* pb = tl_tgt_pool[b_occ.tid].data() + b_occ.occ.tgt_offset;
            for (uint8_t k = 0; k < a.occ.tgt_len; ++k) if (pa[k] != pb[k]) return pa[k] < pb[k];
            return false;
        };

        uint64_t mkn_n1 = 0, mkn_n2 = 0, mkn_n3 = 0, mkn_n4 = 0;
        #pragma omp parallel for schedule(dynamic, 256) reduction(+:mkn_n1,mkn_n2,mkn_n3,mkn_n4)
        for (size_t p = 0; p < num_pids; ++p) {
            uint32_t b = pid_ptr[p], e = pid_ptr[p + 1];
            if (b == e) continue;
            std::sort(all_occs.begin() + b, all_occs.begin() + e, cmp);
            for (uint32_t i = b; i < e; ) {
                uint32_t j = i + 1;
                while (j < e && eq(all_occs[i], all_occs[j])) ++j;
                uint32_t c = j - i;
                if (c == 1) mkn_n1++;
                else if (c == 2) mkn_n2++;
                else if (c == 3) mkn_n3++;
                else if (c == 4) mkn_n4++;
                i = j;
            }
        }

        double kn_D1 = 0.72, kn_D2 = 1.08, kn_D3 = 1.38;
        if (mkn_n1 > 0 && mkn_n2 > 0 && mkn_n3 > 0 && mkn_n4 > 0) {
            double Y = static_cast<double>(mkn_n1) / (static_cast<double>(mkn_n1) + 2.0 * static_cast<double>(mkn_n2));
            kn_D1 = std::clamp(1.0 - 2.0 * Y * (static_cast<double>(mkn_n2) / mkn_n1), 0.10, 0.95);
            kn_D2 = std::clamp(2.0 - 3.0 * Y * (static_cast<double>(mkn_n3) / mkn_n2), 0.20, 1.90);
            kn_D3 = std::clamp(3.0 - 4.0 * Y * (static_cast<double>(mkn_n4) / mkn_n3), 0.30, 2.90);
        }

        const double inv_tot_events = 1.0 / std::max<double>(1.0, static_cast<double>(total_phrase_events));
        const double reord_alpha = 5.0;

        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t p = 0; p < num_pids; ++p) {
            uint32_t b = pid_ptr[p], e = pid_ptr[p + 1];
            if (b == e) continue;

            uint32_t c_f = e - b;
            uint32_t f_n1 = 0, f_n2 = 0, f_n3p = 0;
            for (uint32_t i = b; i < e; ) {
                uint32_t j = i + 1;
                while (j < e && eq(all_occs[i], all_occs[j])) ++j;
                uint32_t c = j - i;
                if (c == 1) f_n1++;
                else if (c == 2) f_n2++;
                else f_n3p++;
                i = j;
            }
            uint32_t n_distinct_e = f_n1 + f_n2 + f_n3p;
            double gamma_f = (kn_D1 * f_n1 + kn_D2 * f_n2 + kn_D3 * f_n3p) / static_cast<double>(c_f);
            double p_src_unigram = static_cast<double>(c_f) * inv_tot_events;

            struct ScoredCand { float prune_score; PhraseCand cand; };
            std::vector<ScoredCand> local_cands;
            local_cands.reserve(n_distinct_e);

            for (uint32_t i = b; i < e; ) {
                uint32_t j = i + 1;
                float best_lef = all_occs[i].occ.lex_ef;
                float best_lfe = all_occs[i].occ.lex_fe;
                uint32_t best_rep = i;
                uint32_t cnt_prev[3] = {0, 0, 0};
                uint32_t cnt_next[3] = {0, 0, 0};
                cnt_prev[all_occs[i].occ.prev_o]++;
                cnt_next[all_occs[i].occ.next_o]++;

                while (j < e && eq(all_occs[i], all_occs[j])) {
                    if (all_occs[j].occ.lex_ef > best_lef) {
                        best_lef = all_occs[j].occ.lex_ef;
                        best_rep = j;
                    }
                    if (all_occs[j].occ.lex_fe > best_lfe) best_lfe = all_occs[j].occ.lex_fe;
                    cnt_prev[all_occs[j].occ.prev_o]++;
                    cnt_next[all_occs[j].occ.next_o]++;
                    ++j;
                }

                uint32_t c_fe = j - i;
                uint32_t c_e  = std::max<uint32_t>(c_fe, master_tgt_cnt.get(all_occs[i].occ.tgt_hash));
                double d_val  = (c_fe == 1) ? kn_D1 : ((c_fe == 2) ? kn_D2 : kn_D3);

                double p_tgt_unigram = static_cast<double>(c_e) * inv_tot_events;
                double kn_ef = (std::max(0.0, static_cast<double>(c_fe) - d_val) / c_f) + gamma_f * p_tgt_unigram;
                double disc_sum_e = std::max(kn_D1, 0.01 * static_cast<double>(master_tgt_disc.get(all_occs[i].occ.tgt_hash)));
                double gamma_e = std::clamp(disc_sum_e / static_cast<double>(c_e), 0.005, 0.95);
                double kn_fe = (std::max(0.0, static_cast<double>(c_fe) - d_val) / c_e) + gamma_e * p_src_unigram;

                PhraseCand pc;
                uint8_t tlen = all_occs[best_rep].occ.tgt_len;
                const uint32_t* tptr = tl_tgt_pool[all_occs[best_rep].tid].data() + all_occs[best_rep].occ.tgt_offset;
                pc.tgt.assign(tptr, tptr + tlen);
                pc.btoks.assign(tptr + tlen, tptr + 2 * tlen);
                pc.rel_j.resize(tlen);
                for (uint8_t k = 0; k < tlen; ++k) {
                    pc.rel_j[k] = static_cast<int8_t>(static_cast<uint8_t>(tptr[2 * tlen + k]));
                }
                pc.p_kn_ef = static_cast<float>(std::log(std::max(kn_ef, 1e-12)));
                pc.p_kn_fe = static_cast<float>(std::log(std::max(kn_fe, 1e-12)));
                pc.lex_ef  = best_lef;
                pc.lex_fe  = best_lfe;
                pc.log_cnt = static_cast<float>(std::log(1.0 + static_cast<double>(c_fe)));
                pc.is_singleton = (c_fe == 1) ? 1.0f : 0.0f;

                double r_denom = static_cast<double>(c_fe) + reord_alpha;
                for (int k = 0; k < 3; ++k) {
                    pc.prev_msd[k] = static_cast<float>(std::log((cnt_prev[k] + reord_alpha * global_prior_prev[k]) / r_denom));
                    pc.next_msd[k] = static_cast<float>(std::log((cnt_next[k] + reord_alpha * global_prior_next[k]) / r_denom));
                }

                float pscore = pc.p_kn_ef + 0.5f * pc.p_kn_fe + 0.25f * pc.lex_ef + 0.25f * pc.lex_fe;
                local_cands.push_back({pscore, std::move(pc)});
                i = j;
            }

            if (local_cands.size() > MAX_CANDS_PER_SRC) {
                std::partial_sort(local_cands.begin(), local_cands.begin() + MAX_CANDS_PER_SRC, local_cands.end(),
                    [](const ScoredCand& a, const ScoredCand& b_sc) { return a.prune_score > b_sc.prune_score; });
                local_cands.resize(MAX_CANDS_PER_SRC);
            } else {
                std::sort(local_cands.begin(), local_cands.end(),
                    [](const ScoredCand& a, const ScoredCand& b_sc) { return a.prune_score > b_sc.prune_score; });
            }

            cands[p].reserve(local_cands.size());
            for (auto& sc : local_cands) cands[p].push_back(std::move(sc.cand));
        }
        std::vector<TaggedOcc>().swap(all_occs);

        // Score Discontinuous 2-span Gappy Phrases
        {
            struct TaggedGappy { RawGappyOcc occ; uint8_t tid; };
            size_t tot_g = 0;
            for (int t = 0; t < n_threads; ++t) tot_g += tl_gappy[t].size();
            std::vector<TaggedGappy> all_g;
            all_g.reserve(tot_g);
            for (int t = 0; t < n_threads; ++t) {
                for (const auto& go : tl_gappy[t]) all_g.push_back({go, static_cast<uint8_t>(t)});
                std::vector<RawGappyOcc>().swap(tl_gappy[t]);
            }

            std::sort(all_g.begin(), all_g.end(), [&](const TaggedGappy& a, const TaggedGappy& b) {
                if (!(a.occ.key == b.occ.key)) return a.occ.key < b.occ.key;
                if (a.occ.tgt_hash != b.occ.tgt_hash) return a.occ.tgt_hash < b.occ.tgt_hash;
                if (a.occ.tgt_len != b.occ.tgt_len) return a.occ.tgt_len < b.occ.tgt_len;
                const uint32_t* pa = tl_tgt_pool[a.tid].data() + a.occ.tgt_offset;
                const uint32_t* pb = tl_tgt_pool[b.tid].data() + b.occ.tgt_offset;
                for (uint8_t k = 0; k < a.occ.tgt_len; ++k) if (pa[k] != pb[k]) return pa[k] < pb[k];
                return false;
            });

            auto eq_tgt = [&](const TaggedGappy& a, const TaggedGappy& b) {
                if (a.occ.tgt_hash != b.occ.tgt_hash || a.occ.tgt_len != b.occ.tgt_len) return false;
                const uint32_t* pa = tl_tgt_pool[a.tid].data() + a.occ.tgt_offset;
                const uint32_t* pb = tl_tgt_pool[b.tid].data() + b.occ.tgt_offset;
                for (uint8_t k = 0; k < a.occ.tgt_len; ++k) if (pa[k] != pb[k]) return false;
                return true;
            };

            size_t i = 0;
            while (i < all_g.size()) {
                size_t key_end = i + 1;
                while (key_end < all_g.size() && all_g[key_end].occ.key == all_g[i].occ.key) ++key_end;
                const GappyKey gk = all_g[i].occ.key;
                uint32_t c_g = std::max<uint32_t>(static_cast<uint32_t>(key_end - i),
                                                  master_gsrc_cnt.get(GappyKeyHasher{}(gk)));

                struct ScoredCand { float sc; PhraseCand pc; };
                std::vector<ScoredCand> gcands;

                size_t p = i;
                while (p < key_end) {
                    size_t q = p + 1;
                    float best_lef = all_g[p].occ.lex_ef;
                    float best_lfe = all_g[p].occ.lex_fe;
                    size_t best_rep = p;
                    while (q < key_end && eq_tgt(all_g[p], all_g[q])) {
                        if (all_g[q].occ.lex_ef > best_lef) { best_lef = all_g[q].occ.lex_ef; best_rep = q; }
                        if (all_g[q].occ.lex_fe > best_lfe) best_lfe = all_g[q].occ.lex_fe;
                        ++q;
                    }
                    uint32_t c_ge = static_cast<uint32_t>(q - p);
                    if (c_ge >= 2 && static_cast<double>(c_ge) / c_g >= 0.04) {
                        uint32_t c_e = std::max<uint32_t>(c_ge, master_tgt_cnt.get(all_g[p].occ.tgt_hash));
                        double kn_ef = std::max(0.1, static_cast<double>(c_ge) - 0.4) / static_cast<double>(c_g);
                        double kn_fe = std::max(0.1, static_cast<double>(c_ge) - 0.4) / static_cast<double>(c_e);

                        PhraseCand pc;
                        uint8_t tlen = all_g[best_rep].occ.tgt_len;
                        const uint32_t* tptr = tl_tgt_pool[all_g[best_rep].tid].data() + all_g[best_rep].occ.tgt_offset;
                        pc.tgt.assign(tptr, tptr + tlen);
                        pc.btoks.assign(tptr + tlen, tptr + 2 * tlen);
                        pc.rel_j.resize(tlen);
                        for (uint8_t k = 0; k < tlen; ++k) {
                            pc.rel_j[k] = static_cast<int8_t>(static_cast<uint8_t>(tptr[2 * tlen + k]));
                        }
                        pc.p_kn_ef = static_cast<float>(std::log(std::max(kn_ef, 1e-10)));
                        pc.p_kn_fe = static_cast<float>(std::log(std::max(kn_fe, 1e-10)));
                        pc.lex_ef  = best_lef;
                        pc.lex_fe  = best_lfe;
                        pc.log_cnt = static_cast<float>(std::log(1.0 + static_cast<double>(c_ge)));
                        pc.is_gappy = 1.0f;
                        for (int k = 0; k < 3; ++k) {
                            pc.prev_msd[k] = static_cast<float>(std::log(global_prior_prev[k]));
                            pc.next_msd[k] = static_cast<float>(std::log(global_prior_next[k]));
                        }
                        float sc = pc.p_kn_ef + 0.5f * pc.p_kn_fe + 0.25f * pc.lex_ef + 0.25f * pc.lex_fe;
                        gcands.push_back({sc, std::move(pc)});
                    }
                    p = q;
                }

                if (!gcands.empty()) {
                    std::sort(gcands.begin(), gcands.end(), [](const ScoredCand& a, const ScoredCand& b) { return a.sc > b.sc; });
                    if (gcands.size() > 8) gcands.resize(8);
                    auto& dst = gappy_cands[gk];
                    dst.reserve(gcands.size());
                    for (auto& x : gcands) dst.push_back(std::move(x.pc));
                }
                i = key_end;
            }
        }

        for (int t = 0; t < n_threads; ++t) std::vector<uint32_t>().swap(tl_tgt_pool[t]);

        word_top3.assign(v_de.size(), {});
        struct LexHit { uint32_t e; float p_ef; float p_fe; float score; };
        std::vector<std::vector<LexHit>> all_hits(v_de.size());
        for (uint32_t e = 4; e < aligner.V_en; ++e) {
            uint32_t rb = aligner.row_ptr[e], re = aligner.row_ptr[e + 1];
            for (uint32_t eid = rb; eid < re; ++eid) {
                uint32_t f = aligner.col_f[eid];
                if (f >= 4 && f < v_de.size()) {
                    float pef = aligner.prob_ef[eid];
                    float pfe = aligner.prob_fe[eid];
                    if (pef > 0.03f) {
                        all_hits[f].push_back({e, pef, pfe, pef * std::sqrt(pfe)});
                    }
                }
            }
        }
        for (uint32_t f = 4; f < v_de.size(); ++f) {
            auto& vec = all_hits[f];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(), [](const LexHit& a, const LexHit& b) { return a.score > b.score; });
            if (vec.size() > 3) vec.resize(3);
            for (const auto& h : vec) {
                WordTrans wt;
                wt.tgt = {h.e};
                wt.btoks = {biling_model.lookup_pair(f, h.e)};
                wt.rel_j = {0};
                wt.p_ef = std::log(std::max(h.p_ef, 1e-9f));
                wt.p_fe = std::log(std::max(h.p_fe, 1e-9f));
                word_top3[f].push_back(std::move(wt));
            }
        }
        std::vector<std::vector<LexHit>>().swap(all_hits);

        for (const auto& [w, child_node] : trie[0].children) {
            int32_t pid = trie[child_node].phrase_id;
            if (pid < 0 || w < 4 || w >= v_de.size()) continue;
            if (cands[pid].empty()) {
                for (const auto& wt : word_top3[w]) {
                    PhraseCand pc;
                    pc.tgt = wt.tgt;
                    pc.btoks = wt.btoks;
                    pc.rel_j = wt.rel_j;
                    pc.p_kn_ef = wt.p_ef; pc.p_kn_fe = wt.p_fe;
                    pc.lex_ef  = wt.p_ef; pc.lex_fe  = wt.p_fe;
                    pc.log_cnt = 0.3f;
                    pc.is_singleton = 1.0f;
                    for (int k = 0; k < 3; ++k) {
                        pc.prev_msd[k] = static_cast<float>(std::log(global_prior_prev[k]));
                        pc.next_msd[k] = static_cast<float>(std::log(global_prior_next[k]));
                    }
                    cands[pid].push_back(std::move(pc));
                }
            } else {
                word_top3[w].clear();
                for (size_t k = 0; k < std::min<size_t>(3, cands[pid].size()); ++k) {
                    const auto& pc = cands[pid][k];
                    WordTrans wt;
                    wt.tgt = pc.tgt;
                    wt.btoks = pc.btoks;
                    wt.rel_j = pc.rel_j;
                    wt.p_ef = pc.p_kn_ef;
                    wt.p_fe = pc.p_kn_fe;
                    word_top3[w].push_back(std::move(wt));
                }
            }
        }
    }
};
