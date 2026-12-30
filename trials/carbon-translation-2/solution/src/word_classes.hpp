#pragma once
#include "vocab.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

// Unsupervised two-sided bigram mutual information word clustering (Och 1999 exchange algorithm).
// Pure discrete combinatorial search on empirical bigram counts; zero gradients.
struct WordClusterer {
    uint32_t num_classes;
    std::vector<uint32_t> word2class; // size = vocab.size(), classes in [0 .. num_classes + 2]

    // Reserve class 0 for <null>, class 1 for <s>, class 2 for </s>, class 3..num_classes+2 for words
    static constexpr uint32_t CLS_NULL = 0;
    static constexpr uint32_t CLS_BOS  = 1;
    static constexpr uint32_t CLS_EOS  = 2;
    static constexpr uint32_t CLS_OFFSET = 3;

    uint32_t total_classes() const { return num_classes + CLS_OFFSET; }

    static inline double nlogn(int64_t n) {
        return (n > 0) ? (static_cast<double>(n) * std::log(static_cast<double>(n))) : 0.0;
    }

    void fit(const std::vector<std::vector<uint32_t>>& corpus, const Vocab& vocab, uint32_t K = 64, int max_iters = 10) {
        num_classes = K;
        const uint32_t V = static_cast<uint32_t>(vocab.size());
        const uint32_t C = K + CLS_OFFSET;
        word2class.assign(V, CLS_OFFSET);
        word2class[Vocab::ID_NULL] = CLS_NULL;
        word2class[Vocab::ID_BOS]  = CLS_BOS;
        word2class[Vocab::ID_EOS]  = CLS_EOS;
        word2class[Vocab::ID_UNK]  = CLS_OFFSET + (K - 1);

        // Collect bigram counts (u -> v) including BOS and EOS
        std::vector<uint64_t> raw_edges;
        size_t est_edges = 0;
        for (const auto& s : corpus) est_edges += s.size() + 1;
        raw_edges.reserve(est_edges);

        std::vector<int64_t> unigram(V, 0);
        for (const auto& s : corpus) {
            if (s.empty()) continue;
            uint32_t prev = Vocab::ID_BOS;
            unigram[prev]++;
            for (uint32_t w : s) {
                raw_edges.push_back((static_cast<uint64_t>(prev) << 32) | w);
                unigram[w]++;
                prev = w;
            }
            raw_edges.push_back((static_cast<uint64_t>(prev) << 32) | Vocab::ID_EOS);
            unigram[Vocab::ID_EOS]++;
        }

        std::sort(raw_edges.begin(), raw_edges.end());

        struct Edge { uint32_t to; int32_t cnt; };
        std::vector<std::vector<Edge>> out_adj(V), in_adj(V);
        std::vector<int32_t> self_loop(V, 0);

        size_t idx = 0;
        while (idx < raw_edges.size()) {
            size_t nxt = idx + 1;
            while (nxt < raw_edges.size() && raw_edges[nxt] == raw_edges[idx]) nxt++;
            uint32_t u = static_cast<uint32_t>(raw_edges[idx] >> 32);
            uint32_t v = static_cast<uint32_t>(raw_edges[idx] & 0xFFFFFFFFu);
            int32_t cnt = static_cast<int32_t>(nxt - idx);
            if (u == v) {
                self_loop[u] += cnt;
            }
            out_adj[u].push_back({v, cnt});
            in_adj[v].push_back({u, cnt});
            idx = nxt;
        }
        raw_edges.clear();
        raw_edges.shrink_to_fit();

        // Sort active words (id >= 4) by descending frequency
        std::vector<uint32_t> words;
        words.reserve(V > 4 ? V - 4 : 0);
        for (uint32_t w = 4; w < V; ++w) {
            if (unigram[w] > 0) words.push_back(w);
        }
        std::sort(words.begin(), words.end(), [&](uint32_t a, uint32_t b) {
            if (unigram[a] != unigram[b]) return unigram[a] > unigram[b];
            return a < b;
        });

        // Frequency-balanced initialization: top K-2 frequent words get dedicated classes,
        // remaining words round-robin across the remaining classes by log-mass balance.
        uint32_t dedicated = std::min<uint32_t>(K / 2, static_cast<uint32_t>(words.size()));
        for (uint32_t r = 0; r < words.size(); ++r) {
            uint32_t w = words[r];
            if (r < dedicated) {
                word2class[w] = CLS_OFFSET + r;
            } else {
                uint32_t rem = K - dedicated;
                word2class[w] = CLS_OFFSET + dedicated + ((r - dedicated) % rem);
            }
        }

        // Maintain class bigram count matrix N_cc[C * C] and class marginals N_c_out[C], N_c_in[C]
        std::vector<int64_t> N_cc(C * C, 0);
        std::vector<int64_t> N_out(C, 0), N_in(C, 0);
        for (uint32_t u = 0; u < V; ++u) {
            uint32_t cu = word2class[u];
            for (const auto& e : out_adj[u]) {
                uint32_t cv = word2class[e.to];
                N_cc[cu * C + cv] += e.cnt;
                N_out[cu] += e.cnt;
                N_in[cv]  += e.cnt;
            }
        }

        // Cluster active words (optimize top 25,000 words with count >= 2 via full exchange,
        // then 2 passes over rare/singleton words so all words get optimal context class)
        std::vector<int64_t> w_to_c(C, 0), c_to_w(C, 0);

        for (int iter = 0; iter < max_iters; ++iter) {
            size_t limit = (iter + 2 >= max_iters) ? words.size() : std::min<size_t>(words.size(), 25000);
            uint32_t moves = 0;
            for (size_t r = 0; r < limit; ++r) {
                uint32_t w = words[r];
                uint32_t old_c = word2class[w];
                int64_t w_out = 0, w_in = 0;

                std::fill(w_to_c.begin(), w_to_c.end(), 0);
                std::fill(c_to_w.begin(), c_to_w.end(), 0);

                for (const auto& e : out_adj[w]) {
                    w_to_c[word2class[e.to]] += e.cnt;
                    w_out += e.cnt;
                }
                for (const auto& e : in_adj[w]) {
                    c_to_w[word2class[e.to]] += e.cnt;
                    w_in += e.cnt;
                }
                int64_t ww = self_loop[w];

                // Do not empty out a class completely if it's the sole member
                if (N_out[old_c] == w_out && N_in[old_c] == w_in) continue;

                // Pre-collect touched classes for sparse evaluation
                // Wait: C <= 131, a direct loop of length C=67 takes ~150 ns and is vectorizable!
                // Remove w from old_c virtually:
                // Let's compute exact delta objective for moving w from old_c -> cand_c (for cand_c in CLS_OFFSET..C-1)
                // Objective L = sum_{a,b} N_cc[a,b] log N_cc[a,b] - sum_a N_out[a] log N_out[a] - sum_b N_in[b] log N_in[b]

                // First remove w from old_c in N_cc, N_out, N_in!
                // Wait: removing w from old_c first makes testing EVERY candidate class cand_c (including old_c!) completely symmetric and bug-free!
                for (uint32_t c = 0; c < C; ++c) {
                    if (c == old_c) continue;
                    N_cc[old_c * C + c] -= w_to_c[c];
                    N_cc[c * C + old_c] -= c_to_w[c];
                }
                // For c == old_c: w_to_c[old_c] included ww, and c_to_w[old_c] included ww.
                // Edges from w to OTHER words in old_c = w_to_c[old_c] - ww.
                // Edges from OTHER words in old_c to w = c_to_w[old_c] - ww.
                int64_t w_to_old_other = w_to_c[old_c] - ww;
                int64_t old_other_to_w = c_to_w[old_c] - ww;
                N_cc[old_c * C + old_c] -= (w_to_old_other + old_other_to_w + ww);
                N_out[old_c] -= w_out;
                N_in[old_c]  -= w_in;

                // Adjust w_to_c[old_c] and c_to_w[old_c] so they reflect OTHER words currently in old_c!
                w_to_c[old_c] = w_to_old_other;
                c_to_w[old_c] = old_other_to_w;

                // Precompute non-zero neighbor classes of w so we ONLY evaluate terms that actually change!
                uint32_t nz_out[140], nz_in[140];
                uint32_t n_out_cls = 0, n_in_cls = 0;
                for (uint32_t c = 0; c < C; ++c) {
                    if (w_to_c[c] > 0) nz_out[n_out_cls++] = c;
                    if (c_to_w[c] > 0) nz_in[n_in_cls++] = c;
                }

                double best_delta = -1e300;
                uint32_t best_c = old_c;

                for (uint32_t cand = CLS_OFFSET; cand < C; ++cand) {
                    double delta = 0.0;
                    // Marginal change for cand:
                    delta -= (nlogn(N_out[cand] + w_out) - nlogn(N_out[cand]));
                    delta -= (nlogn(N_in[cand]  + w_in)  - nlogn(N_in[cand]));

                    // Row cand (cand -> c for c != cand)
                    for (uint32_t i = 0; i < n_out_cls; ++i) {
                        uint32_t c = nz_out[i];
                        if (c == cand) continue;
                        int64_t base = N_cc[cand * C + c];
                        delta += nlogn(base + w_to_c[c]) - nlogn(base);
                    }
                    // Col cand (c -> cand for c != cand)
                    for (uint32_t i = 0; i < n_in_cls; ++i) {
                        uint32_t c = nz_in[i];
                        if (c == cand) continue;
                        int64_t base = N_cc[c * C + cand];
                        delta += nlogn(base + c_to_w[c]) - nlogn(base);
                    }
                    // Diagonal (cand -> cand)
                    int64_t diag_add = w_to_c[cand] + c_to_w[cand] + ww;
                    if (diag_add > 0) {
                        int64_t base = N_cc[cand * C + cand];
                        delta += nlogn(base + diag_add) - nlogn(base);
                    }

                    if (delta > best_delta + 1e-12) {
                        best_delta = delta;
                        best_c = cand;
                    }
                }

                // Insert w into best_c
                for (uint32_t i = 0; i < n_out_cls; ++i) {
                    uint32_t c = nz_out[i];
                    if (c != best_c) N_cc[best_c * C + c] += w_to_c[c];
                }
                for (uint32_t i = 0; i < n_in_cls; ++i) {
                    uint32_t c = nz_in[i];
                    if (c != best_c) N_cc[c * C + best_c] += c_to_w[c];
                }
                N_cc[best_c * C + best_c] += (w_to_c[best_c] + c_to_w[best_c] + ww);
                N_out[best_c] += w_out;
                N_in[best_c]  += w_in;
                word2class[w] = best_c;
                if (best_c != old_c) moves++;
            }
            if (moves == 0 && limit == words.size()) break;
        }
    }

    // Encode a sentence of word IDs into class IDs (for class LM training)
    std::vector<std::vector<uint32_t>> map_corpus(const std::vector<std::vector<uint32_t>>& corpus) const {
        std::vector<std::vector<uint32_t>> res;
        res.reserve(corpus.size());
        for (const auto& s : corpus) {
            std::vector<uint32_t> cs;
            cs.reserve(s.size());
            for (uint32_t w : s) cs.push_back(word2class[w]);
            res.push_back(std::move(cs));
        }
        return res;
    }

    // Compute log P(word | class(word)) with small add-0.01 smoothing per class
    std::vector<float> compute_word_given_class_logprob(const Vocab& vocab) const {
        uint32_t V = static_cast<uint32_t>(vocab.size());
        uint32_t C = total_classes();
        std::vector<double> cls_tot(C, 0.0);
        std::vector<uint32_t> cls_members(C, 0);
        for (uint32_t w = 4; w < V; ++w) {
            uint32_t c = word2class[w];
            cls_tot[c] += vocab.counts[w];
            cls_members[c]++;
        }
        std::vector<float> out(V, -12.0f);
        out[Vocab::ID_BOS] = 0.0f;
        out[Vocab::ID_EOS] = 0.0f;
        for (uint32_t w = 4; w < V; ++w) {
            uint32_t c = word2class[w];
            double denom = cls_tot[c] + 0.05 * (cls_members[c] + 1);
            double num = vocab.counts[w] + 0.05;
            out[w] = static_cast<float>(std::log(num / std::max(denom, 1e-9)));
        }
        // For OOV (<unk>): assign rare-word emission mass in UNK class
        uint32_t cu = word2class[Vocab::ID_UNK];
        double denom = cls_tot[cu] + 0.05 * (cls_members[cu] + 1);
        out[Vocab::ID_UNK] = static_cast<float>(std::log(0.05 / std::max(denom, 1e-9)));
        return out;
    }
};
