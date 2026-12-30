#pragma once
#include "common.hpp"

namespace smt {

// Unsupervised Bigram Maximum-Likelihood Exchange Word Clustering (Martin, Liermann & Ney 1998 / mkcls)
class WordClusterer {
public:
    int num_classes = 64;
    std::vector<int> word2class;
    std::vector<float> word_given_class_log10; // log10 P(w | class(w))

    void fit(const std::vector<std::vector<WordId>>& corpus, const Vocab& vocab,
             int n_classes = 64, int max_active_words = 12000, int n_iters = 6) {
        num_classes = std::max(8, n_classes);
        size_t V = vocab.size();
        word2class.assign(V, 3);
        word2class[EPS_ID] = 0;
        word2class[BOS_ID] = 1;
        word2class[EOS_ID] = 2;
        if (UNK_ID < V) word2class[UNK_ID] = 3;
        if (GAP_ID < V) word2class[GAP_ID] = 3;

        int first_cluster = 4;
        int K = num_classes;
        if (K <= first_cluster + 2) K = first_cluster + 2;
        num_classes = K;

        // Count word frequencies and bigrams in corpus (including BOS and EOS)
        std::vector<int64_t> w_cnt(V, 0);
        FlatMap<int32_t> bigram_map(262144);

        for (const auto& sent : corpus) {
            if (sent.empty()) continue;
            WordId prev = BOS_ID;
            w_cnt[BOS_ID]++;
            for (WordId w : sent) {
                w_cnt[w]++;
                uint64_t key = (static_cast<uint64_t>(prev) << 32) | static_cast<uint64_t>(w);
                bigram_map[key] += 1;
                prev = w;
            }
            w_cnt[EOS_ID]++;
            uint64_t key = (static_cast<uint64_t>(prev) << 32) | static_cast<uint64_t>(EOS_ID);
            bigram_map[key] += 1;
        }

        // Rank regular words by decreasing frequency
        std::vector<WordId> sorted_words;
        sorted_words.reserve(V);
        for (WordId w = 5; w < V; ++w) {
            if (w_cnt[w] > 0) sorted_words.push_back(w);
        }
        std::sort(sorted_words.begin(), sorted_words.end(), [&](WordId a, WordId b) {
            if (w_cnt[a] != w_cnt[b]) return w_cnt[a] > w_cnt[b];
            return a < b;
        });

        // Frequency-balanced initial assignment into classes [first_cluster .. K-1]
        int n_reg_classes = K - first_cluster;
        for (size_t rank = 0; rank < sorted_words.size(); ++rank) {
            WordId w = sorted_words[rank];
            // Zebra / round-robin assignment across frequency ranks so every class starts well-populated
            word2class[w] = first_cluster + static_cast<int>(rank % n_reg_classes);
        }

        // Build adjacency lists for fast exchange evaluation
        std::vector<std::vector<std::pair<WordId, int32_t>>> left_adj(V), right_adj(V);
        std::vector<int32_t> self_loop(V, 0);
        bigram_map.for_each([&](uint64_t key, int32_t cnt) {
            WordId u = static_cast<WordId>(key >> 32);
            WordId v = static_cast<WordId>(key & 0xFFFFFFFFULL);
            if (u == v) {
                self_loop[u] = cnt;
            } else {
                right_adj[u].push_back({v, cnt});
                left_adj[v].push_back({u, cnt});
            }
        });

        // Initialize class counts N(c) and class bigram matrix N(c1, c2)
        std::vector<int64_t> cls_cnt(K, 0);
        // Note: N_out[c] = sum_{c2} N(c, c2), N_in[c] = sum_{c1} N(c1, c)
        // Objective: sum_{c1,c2} N(c1,c2)*log(N(c1,c2)) - sum_c N_out(c)*log(N_out(c)) - sum_c N_in(c)*log(N_in(c))
        std::vector<int64_t> n_out(K, 0), n_in(K, 0);
        std::vector<int64_t> cc(K * K, 0);

        bigram_map.for_each([&](uint64_t key, int32_t cnt) {
            WordId u = static_cast<WordId>(key >> 32);
            WordId v = static_cast<WordId>(key & 0xFFFFFFFFULL);
            int cu = word2class[u];
            int cv = word2class[v];
            cc[cu * K + cv] += cnt;
            n_out[cu] += cnt;
            n_in[cv] += cnt;
        });
        for (WordId w = 0; w < V; ++w) {
            cls_cnt[word2class[w]] += w_cnt[w];
        }

        auto xlogx = [](int64_t x) -> double {
            return x <= 1 ? 0.0 : static_cast<double>(x) * std::log(static_cast<double>(x));
        };

        size_t active_limit = std::min(sorted_words.size(), static_cast<size_t>(max_active_words));
        std::vector<int64_t> l_cnt(K, 0), r_cnt(K, 0);
        std::vector<int> touched;
        std::vector<uint8_t> is_touched(K, 0);
        touched.reserve(K);

        for (int iter = 0; iter < n_iters; ++iter) {
            int moves = 0;
            for (size_t idx = 0; idx < active_limit; ++idx) {
                WordId w = sorted_words[idx];
                int g = word2class[w];
                int64_t nw_out = 0, nw_in = 0;
                int64_t ww = self_loop[w];

                // Prevent emptying a class completely
                if (cls_cnt[g] <= w_cnt[w]) continue;

                touched.clear();
                auto mark = [&](int c) {
                    if (!is_touched[c]) {
                        is_touched[c] = 1;
                        touched.push_back(c);
                    }
                };
                mark(g);
                for (const auto& [u, cnt] : left_adj[w]) {
                    int cu = word2class[u];
                    l_cnt[cu] += cnt;
                    nw_in += cnt;
                    mark(cu);
                }
                for (const auto& [v, cnt] : right_adj[w]) {
                    int cv = word2class[v];
                    r_cnt[cv] += cnt;
                    nw_out += cnt;
                    mark(cv);
                }
                nw_in += ww;
                nw_out += ww;

                // Precompute removal delta for leaving class g (excluding cells involving target h)
                double best_delta = 0.0;
                int best_h = g;

                for (int h = first_cluster; h < K; ++h) {
                    if (h == g) continue;
                    // Exact delta of objective when moving w from g to h:
                    // Marginal terms: - [xlogx(n_out'[g]) - xlogx(n_out[g]) + xlogx(n_out'[h]) - xlogx(n_out[h])]
                    //                 - [xlogx(n_in'[g])  - xlogx(n_in[g])  + xlogx(n_in'[h])  - xlogx(n_in[h])]
                    double delta = 0.0;
                    delta -= (xlogx(n_out[g] - nw_out) - xlogx(n_out[g])) +
                             (xlogx(n_out[h] + nw_out) - xlogx(n_out[h]));
                    delta -= (xlogx(n_in[g] - nw_in) - xlogx(n_in[g])) +
                             (xlogx(n_in[h] + nw_in) - xlogx(n_in[h]));

                    // For all c != g, h in touched:
                    // (c, g): -l_cnt[c], (c, h): +l_cnt[c]
                    // (g, c): -r_cnt[c], (h, c): +r_cnt[c]
                    for (int c : touched) {
                        if (c == g || c == h) continue;
                        int64_t lc = l_cnt[c];
                        if (lc != 0) {
                            int64_t old_cg = cc[c * K + g];
                            int64_t old_ch = cc[c * K + h];
                            delta += (xlogx(old_cg - lc) - xlogx(old_cg)) +
                                     (xlogx(old_ch + lc) - xlogx(old_ch));
                        }
                        int64_t rc = r_cnt[c];
                        if (rc != 0) {
                            int64_t old_gc = cc[g * K + c];
                            int64_t old_hc = cc[h * K + c];
                            delta += (xlogx(old_gc - rc) - xlogx(old_gc)) +
                                     (xlogx(old_hc + rc) - xlogx(old_hc));
                        }
                    }

                    // 4 special cells: (g,g), (g,h), (h,g), (h,h)
                    int64_t new_gg = cc[g * K + g] - l_cnt[g] - r_cnt[g] - ww;
                    int64_t new_gh = cc[g * K + h] + l_cnt[g] - r_cnt[h];
                    int64_t new_hg = cc[h * K + g] - l_cnt[h] + r_cnt[g];
                    int64_t new_hh = cc[h * K + h] + l_cnt[h] + r_cnt[h] + ww;

                    delta += (xlogx(new_gg) - xlogx(cc[g * K + g])) +
                             (xlogx(new_gh) - xlogx(cc[g * K + h])) +
                             (xlogx(new_hg) - xlogx(cc[h * K + g])) +
                             (xlogx(new_hh) - xlogx(cc[h * K + h]));

                    if (delta > best_delta + 1e-9) {
                        best_delta = delta;
                        best_h = h;
                    }
                }

                if (best_h != g) {
                    int h = best_h;
                    // Apply move g -> h
                    for (int c : touched) {
                        if (c == g || c == h) continue;
                        cc[c * K + g] -= l_cnt[c];
                        cc[c * K + h] += l_cnt[c];
                        cc[g * K + c] -= r_cnt[c];
                        cc[h * K + c] += r_cnt[c];
                    }
                    int64_t new_gg = cc[g * K + g] - l_cnt[g] - r_cnt[g] - ww;
                    int64_t new_gh = cc[g * K + h] + l_cnt[g] - r_cnt[h];
                    int64_t new_hg = cc[h * K + g] - l_cnt[h] + r_cnt[g];
                    int64_t new_hh = cc[h * K + h] + l_cnt[h] + r_cnt[h] + ww;
                    cc[g * K + g] = new_gg;
                    cc[g * K + h] = new_gh;
                    cc[h * K + g] = new_hg;
                    cc[h * K + h] = new_hh;

                    n_out[g] -= nw_out;
                    n_out[h] += nw_out;
                    n_in[g] -= nw_in;
                    n_in[h] += nw_in;
                    cls_cnt[g] -= w_cnt[w];
                    cls_cnt[h] += w_cnt[w];
                    word2class[w] = h;
                    ++moves;
                }

                for (int c : touched) {
                    l_cnt[c] = 0;
                    r_cnt[c] = 0;
                    is_touched[c] = 0;
                }
            }
            if (moves == 0) break;
        }

        // Single greedy assignment pass for remaining rare words using converged class transitions
        for (size_t idx = active_limit; idx < sorted_words.size(); ++idx) {
            WordId w = sorted_words[idx];
            int g = word2class[w];
            if (cls_cnt[g] <= w_cnt[w]) continue;
            touched.clear();
            auto mark = [&](int c) {
                if (!is_touched[c]) {
                    is_touched[c] = 1;
                    touched.push_back(c);
                }
            };
            mark(g);
            int64_t nw_out = self_loop[w], nw_in = self_loop[w], ww = self_loop[w];
            for (const auto& [u, cnt] : left_adj[w]) {
                int cu = word2class[u];
                l_cnt[cu] += cnt;
                nw_in += cnt;
                mark(cu);
            }
            for (const auto& [v, cnt] : right_adj[w]) {
                int cv = word2class[v];
                r_cnt[cv] += cnt;
                nw_out += cnt;
                mark(cv);
            }
            double best_delta = 0.0;
            int best_h = g;
            for (int h = first_cluster; h < K; ++h) {
                if (h == g) continue;
                double delta = 0.0;
                delta -= (xlogx(n_out[g] - nw_out) - xlogx(n_out[g])) +
                         (xlogx(n_out[h] + nw_out) - xlogx(n_out[h]));
                delta -= (xlogx(n_in[g] - nw_in) - xlogx(n_in[g])) +
                         (xlogx(n_in[h] + nw_in) - xlogx(n_in[h]));
                for (int c : touched) {
                    if (c == g || c == h) continue;
                    if (l_cnt[c]) {
                        delta += (xlogx(cc[c * K + g] - l_cnt[c]) - xlogx(cc[c * K + g])) +
                                 (xlogx(cc[c * K + h] + l_cnt[c]) - xlogx(cc[c * K + h]));
                    }
                    if (r_cnt[c]) {
                        delta += (xlogx(cc[g * K + c] - r_cnt[c]) - xlogx(cc[g * K + c])) +
                                 (xlogx(cc[h * K + c] + r_cnt[c]) - xlogx(cc[h * K + c]));
                    }
                }
                int64_t new_gg = cc[g * K + g] - l_cnt[g] - r_cnt[g] - ww;
                int64_t new_gh = cc[g * K + h] + l_cnt[g] - r_cnt[h];
                int64_t new_hg = cc[h * K + g] - l_cnt[h] + r_cnt[g];
                int64_t new_hh = cc[h * K + h] + l_cnt[h] + r_cnt[h] + ww;
                delta += (xlogx(new_gg) - xlogx(cc[g * K + g])) +
                         (xlogx(new_gh) - xlogx(cc[g * K + h])) +
                         (xlogx(new_hg) - xlogx(cc[h * K + g])) +
                         (xlogx(new_hh) - xlogx(cc[h * K + h]));
                if (delta > best_delta + 1e-9) {
                    best_delta = delta;
                    best_h = h;
                }
            }
            if (best_h != g) {
                int h = best_h;
                for (int c : touched) {
                    if (c == g || c == h) continue;
                    cc[c * K + g] -= l_cnt[c];
                    cc[c * K + h] += l_cnt[c];
                    cc[g * K + c] -= r_cnt[c];
                    cc[h * K + c] += r_cnt[c];
                }
                cc[g * K + g] = cc[g * K + g] - l_cnt[g] - r_cnt[g] - ww;
                cc[g * K + h] = cc[g * K + h] + l_cnt[g] - r_cnt[h];
                cc[h * K + g] = cc[h * K + g] - l_cnt[h] + r_cnt[g];
                cc[h * K + h] = cc[h * K + h] + l_cnt[h] + r_cnt[h] + ww;
                n_out[g] -= nw_out;
                n_out[h] += nw_out;
                n_in[g] -= nw_in;
                n_in[h] += nw_in;
                cls_cnt[g] -= w_cnt[w];
                cls_cnt[h] += w_cnt[w];
                word2class[w] = h;
            }
            for (int c : touched) {
                l_cnt[c] = 0;
                r_cnt[c] = 0;
                is_touched[c] = 0;
            }
        }

        // Compute smoothed emission log10 P(w | class(w))
        std::vector<int64_t> cls_types(K, 0);
        for (WordId w = 0; w < V; ++w) {
            if (w_cnt[w] > 0) cls_types[word2class[w]]++;
        }
        word_given_class_log10.assign(V, -5.0f);
        for (WordId w = 0; w < V; ++w) {
            int c = word2class[w];
            double num = static_cast<double>(w_cnt[w]) + 0.1;
            double den = static_cast<double>(cls_cnt[c]) + 0.1 * static_cast<double>(cls_types[c] + 1);
            word_given_class_log10[w] = static_cast<float>(std::log10(num / std::max(1.0, den)));
        }
    }

    int cls(WordId w) const {
        return w < word2class.size() ? word2class[w] : 3;
    }

    float emit_log10(WordId w) const {
        return w < word_given_class_log10.size() ? word_given_class_log10[w] : -5.0f;
    }
};

} // namespace smt
