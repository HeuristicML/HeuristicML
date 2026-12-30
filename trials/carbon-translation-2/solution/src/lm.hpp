#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>

// Exact Interpolated Modified Kneser-Ney N-gram Language Model (Chen & Goodman 1998)
// stored in a compact CSR Trie with KenLM-style minimal backoff state reduction.
// Zero gradients; pure empirical count & continuation-count smoothing.
struct NgramLM {
    struct Edge {
        uint32_t word;
        float log_prob;
        uint32_t next_state; // minimal context state ID in [0 .. num_nodes-1]
    };

    struct Node {
        uint32_t edge_begin = 0;
        uint32_t edge_end   = 0;
        uint32_t backoff    = 0;
        float log_bow       = 0.0f;
    };

    int order = 5;
    uint32_t bos_id = 1;
    uint32_t eos_id = 2;
    uint32_t unk_id = 3;
    uint32_t vocab_size = 4;
    uint32_t bos_state = 0;

    std::vector<Node> nodes;
    std::vector<Edge> edges;
    // Fast direct O(1) lookup table for root unigram edges (node 0)
    std::vector<float> root_log_prob;
    std::vector<uint32_t> root_next_state;

    struct BuildNode {
        uint32_t parent = 0;
        uint32_t word = 0;
        uint8_t depth = 0;
        bool starts_with_bos = false;
        uint32_t backoff = 0;
        float log_bow = 0.0f;
        uint32_t true_count = 0;
        uint32_t cont_count = 0; // number of distinct left predecessors
        uint32_t child_begin = 0;
        uint32_t child_end = 0;
        float log_prob = 0.0f;
        uint32_t final_state_id = 0;
    };

    void fit(const std::vector<std::vector<uint32_t>>& corpus,
             uint32_t V,
             int max_order = 5,
             uint32_t id_bos = 1,
             uint32_t id_eos = 2,
             uint32_t id_unk = 3,
             uint32_t min_high_ctx_cnt = 1)
    {
        order = max_order;
        vocab_size = V;
        bos_id = id_bos;
        eos_id = id_eos;
        unk_id = id_unk;

        // Build Trie of all observed 1..N-grams level by level (BFS order!)
        // Wait: building level-by-level (depth 1, 2, ..., order) via sorting (parent_node, next_word)
        // uses ZERO hash maps, ZERO pointers, minimal RAM, and automatically keeps children sorted by word!
        std::vector<BuildNode> bnodes;
        bnodes.reserve(4000000);
        BuildNode root{};
        root.depth = 0;
        bnodes.push_back(root); // node 0 = empty context

        // Flatten corpus with single BOS prefix and single EOS suffix per sentence:
        // [BOS, w_1, w_2, ..., w_L, EOS]
        // Every k-gram (1 <= k <= order) is a contiguous slice of length k, EXCEPT the 1-gram [BOS]
        // itself is only a conditioning context (never predicted as target, though it HAS children!).
        std::vector<uint32_t> flat;
        std::vector<uint32_t> sent_starts;
        size_t tot_toks = 0;
        for (const auto& s : corpus) if (!s.empty()) tot_toks += s.size() + 2;
        flat.reserve(tot_toks);
        sent_starts.reserve(corpus.size() + 1);
        for (const auto& s : corpus) {
            if (s.empty()) continue;
            sent_starts.push_back(static_cast<uint32_t>(flat.size()));
            flat.push_back(bos_id);
            for (uint32_t w : s) flat.push_back(w);
            flat.push_back(eos_id);
        }
        sent_starts.push_back(static_cast<uint32_t>(flat.size()));
        const size_t num_sents = sent_starts.size() - 1;

        // Track for every position pos in `flat`, the current Trie node representing flat[pos .. pos + d - 1]
        std::vector<uint32_t> pos_node(flat.size(), 0);

        for (int d = 1; d <= order; ++d) {
            struct Pair {
                uint32_t parent;
                uint32_t word;
                uint32_t pos;
            };
            std::vector<Pair> pairs;
            pairs.reserve(flat.size());

            for (size_t s = 0; s < num_sents; ++s) {
                uint32_t beg = sent_starts[s];
                uint32_t end = sent_starts[s + 1];
                uint32_t len = end - beg;
                if (len < static_cast<uint32_t>(d)) continue;
                uint32_t lim = end - static_cast<uint32_t>(d) + 1;
                for (uint32_t p = beg; p < lim; ++p) {
                    uint32_t par = pos_node[p];
                    uint32_t w = flat[p + d - 1];
                    pairs.push_back({par, w, p});
                }
            }

            std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
                if (a.parent != b.parent) return a.parent < b.parent;
                return a.word < b.word;
            });

            size_t i = 0;
            while (i < pairs.size()) {
                size_t j = i + 1;
                while (j < pairs.size() && pairs[j].parent == pairs[i].parent && pairs[j].word == pairs[i].word) {
                    ++j;
                }
                uint32_t par = pairs[i].parent;
                uint32_t w   = pairs[i].word;
                uint32_t cnt = static_cast<uint32_t>(j - i);

                uint32_t nid = static_cast<uint32_t>(bnodes.size());
                BuildNode nd{};
                nd.parent = par;
                nd.word = w;
                nd.depth = static_cast<uint8_t>(d);
                nd.starts_with_bos = (d == 1) ? (w == bos_id) : bnodes[par].starts_with_bos;
                nd.true_count = cnt;
                bnodes.push_back(nd);

                if (bnodes[par].child_begin == 0 && bnodes[par].child_end == 0) {
                    bnodes[par].child_begin = nid;
                }
                bnodes[par].child_end = nid + 1;

                for (size_t k = i; k < j; ++k) {
                    pos_node[pairs[k].pos] = nid;
                }
                i = j;
            }
        }
        pos_node.clear();
        pos_node.shrink_to_fit();
        flat.clear();
        flat.shrink_to_fit();

        auto find_child = [&](uint32_t u, uint32_t w) -> uint32_t {
            uint32_t b = bnodes[u].child_begin;
            uint32_t e = bnodes[u].child_end;
            while (b < e) {
                uint32_t m = b + ((e - b) >> 1);
                if (bnodes[m].word < w) b = m + 1;
                else if (bnodes[m].word > w) e = m;
                else return m;
            }
            return UINT32_MAX;
        };

        // Compute backoff suffix links AND left-continuation counts!
        // Because nodes are sorted by depth 1, 2, ..., order:
        // For every node `u` at depth d >= 2 representing (w_1, w_2, ..., w_d):
        // Its suffix (w_2, ..., w_d) is simply `find_child(bnodes[u.parent].backoff, u.word)`!
        // AND every distinct node `u` at depth d >= 2 represents ONE distinct left predecessor `w_1`
        // of its suffix node `suf = (w_2, ..., w_d)`!
        // Wait: double check that!
        // Node `u` = (w_1, w_2, ..., w_d) exists iff c(w_1, w_2, ..., w_d) > 0!
        // Its backoff node `suf` = (w_2, ..., w_d) at depth d - 1 gets +1 distinct left predecessor `w_1`
        // for EVERY node `u` whose backoff link points to `suf`!!
        // PAUSE AND ADMIRE THAT:
        // `bnodes[suf].cont_count++` in a single O(|Trie|) loop computes EXACT Kneser-Ney continuation counts
        // for ALL orders 1..(N-1) simultaneously!!
        for (size_t id = 1; id < bnodes.size(); ++id) {
            uint8_t d = bnodes[id].depth;
            if (d == 1) {
                bnodes[id].backoff = 0;
            } else {
                uint32_t par_bo = bnodes[bnodes[id].parent].backoff;
                uint32_t suf = find_child(par_bo, bnodes[id].word);
                // Suffix MUST exist in Trie because every suffix of an observed n-gram in a sentence was also extracted!
                bnodes[id].backoff = (suf != UINT32_MAX) ? suf : 0;
                bnodes[bnodes[id].backoff].cont_count++;
            }
        }

        // Compute Modified Kneser-Ney discounts D1, D2, D3+ per depth d in 1..order
        auto effective_count = [&](const BuildNode& nd) -> uint32_t {
            if (nd.depth == 1 && nd.word == bos_id) return 0; // BOS is never predicted
            if (nd.depth == order || nd.starts_with_bos) return nd.true_count;
            return nd.cont_count;
        };

        struct Discounts { double D1 = 0.75, D2 = 1.0, D3 = 1.25; };
        std::vector<Discounts> disc(order + 1);
        for (int d = 1; d <= order; ++d) {
            uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
            for (size_t id = 1; id < bnodes.size(); ++id) {
                if (bnodes[id].depth != d) continue;
                uint32_t c = effective_count(bnodes[id]);
                if (c == 1) n1++;
                else if (c == 2) n2++;
                else if (c == 3) n3++;
                else if (c == 4) n4++;
            }
            if (n1 > 0 && n2 > 0 && n3 > 0 && n4 > 0) {
                double Y = static_cast<double>(n1) / (static_cast<double>(n1) + 2.0 * static_cast<double>(n2));
                disc[d].D1 = std::clamp(1.0 - 2.0 * Y * (static_cast<double>(n2) / n1), 0.05, 0.95);
                disc[d].D2 = std::clamp(2.0 - 3.0 * Y * (static_cast<double>(n3) / n2), 0.10, 1.90);
                disc[d].D3 = std::clamp(3.0 - 4.0 * Y * (static_cast<double>(n4) / n3), 0.20, 2.90);
            }
        }

        // Level 1 (Unigram) interpolated MKN probabilities with uniform smoothing over V-2 predicted words (excluding NULL and BOS)
        root_log_prob.assign(vocab_size, -15.0f);
        {
            uint64_t T = 0;
            uint64_t N1 = 0, N2 = 0, N3p = 0;
            for (uint32_t cid = bnodes[0].child_begin; cid < bnodes[0].child_end; ++cid) {
                uint32_t c = effective_count(bnodes[cid]);
                T += c;
                if (c == 1) N1++;
                else if (c == 2) N2++;
                else if (c >= 3) N3p++;
            }
            double D1 = disc[1].D1, D2 = disc[1].D2, D3 = disc[1].D3;
            double gamma0 = (T > 0) ? ((D1 * N1 + D2 * N2 + D3 * N3p) / static_cast<double>(T)) : 1.0;
            double unif_v = 1.0 / std::max<double>(1.0, static_cast<double>(vocab_size - 2)); // exclude NULL and BOS
            double base_p = gamma0 * unif_v;
            float base_lp = static_cast<float>(std::log(std::max(base_p, 1e-18)));
            std::fill(root_log_prob.begin(), root_log_prob.end(), base_lp);
            root_log_prob[0] = -30.0f;
            root_log_prob[bos_id] = -30.0f;

            for (uint32_t cid = bnodes[0].child_begin; cid < bnodes[0].child_end; ++cid) {
                uint32_t w = bnodes[cid].word;
                if (w == bos_id || w == 0) {
                    bnodes[cid].log_prob = -30.0f;
                    continue;
                }
                uint32_t c = effective_count(bnodes[cid]);
                double d_val = (c == 1) ? D1 : ((c == 2) ? D2 : ((c >= 3) ? D3 : 0.0));
                double p = ((c > 0 && T > 0) ? (std::max(0.0, static_cast<double>(c) - d_val) / T) : 0.0) + base_p;
                float lp = static_cast<float>(std::log(std::max(p, 1e-18)));
                bnodes[cid].log_prob = lp;
                if (w < vocab_size) root_log_prob[w] = lp;
            }
            bnodes[0].log_bow = 0.0f;
        }

        // Levels d = 2 .. order (proceeding top-down in BFS order so backoff's log_prob is ALREADY computed!)
        auto query_build_prob = [&](uint32_t ctx, uint32_t w) -> double {
            double log_acc = 0.0;
            uint32_t cur = ctx;
            while (cur != 0) {
                uint32_t ch = find_child(cur, w);
                if (ch != UINT32_MAX) {
                    return std::exp(log_acc + bnodes[ch].log_prob);
                }
                log_acc += bnodes[cur].log_bow;
                cur = bnodes[cur].backoff;
            }
            return std::exp(log_acc + root_log_prob[w < vocab_size ? w : unk_id]);
        };

        for (size_t par = 1; par < bnodes.size(); ++par) {
            if (bnodes[par].depth >= order) break; // leaves at max order have no children
            uint32_t cb = bnodes[par].child_begin;
            uint32_t ce = bnodes[par].child_end;
            if (cb == ce) {
                bnodes[par].log_bow = 0.0f;
                continue;
            }
            int d = bnodes[par].depth + 1;
            double D1 = disc[d].D1, D2 = disc[d].D2, D3 = disc[d].D3;

            uint64_t T = 0, N1 = 0, N2 = 0, N3p = 0;
            for (uint32_t cid = cb; cid < ce; ++cid) {
                uint32_t c = effective_count(bnodes[cid]);
                T += c;
                if (c == 1) N1++;
                else if (c == 2) N2++;
                else if (c >= 3) N3p++;
            }
            if (T == 0) {
                bnodes[par].log_bow = 0.0f;
                for (uint32_t cid = cb; cid < ce; ++cid) {
                    double bo_p = query_build_prob(bnodes[par].backoff, bnodes[cid].word);
                    bnodes[cid].log_prob = static_cast<float>(std::log(std::max(bo_p, 1e-18)));
                }
                continue;
            }
            double gamma = (D1 * N1 + D2 * N2 + D3 * N3p) / static_cast<double>(T);
            gamma = std::max(gamma, 1e-12);
            bnodes[par].log_bow = static_cast<float>(std::log(gamma));

            uint32_t bo_ctx = bnodes[par].backoff;
            for (uint32_t cid = cb; cid < ce; ++cid) {
                uint32_t c = effective_count(bnodes[cid]);
                double d_val = (c == 1) ? D1 : ((c == 2) ? D2 : ((c >= 3) ? D3 : 0.0));
                double bo_p = query_build_prob(bo_ctx, bnodes[cid].word);
                double p = (std::max(0.0, static_cast<double>(c) - d_val) / static_cast<double>(T)) + gamma * bo_p;
                bnodes[cid].log_prob = static_cast<float>(std::log(std::max(p, 1e-18)));
            }
        }

        // Minimal state reduction: only nodes with depth <= order-1 AND at least one child
        // with effective_count > 0 become active states!
        // Node 0 is always state 0.
        uint32_t num_states = 0;
        bnodes[0].final_state_id = num_states++;
        for (size_t id = 1; id < bnodes.size(); ++id) {
            bool is_active_ctx = (bnodes[id].depth < order) && (bnodes[id].child_begin < bnodes[id].child_end) && (bnodes[id].depth < 3 || bnodes[id].true_count >= min_high_ctx_cnt);
            if (is_active_ctx) {
                bnodes[id].final_state_id = num_states++;
            } else {
                // Backoff to nearest active ancestor! Since depth increases monotonically in BFS,
                // bnodes[id].backoff < id, so its final_state_id is ALREADY resolved!
                bnodes[id].final_state_id = bnodes[bnodes[id].backoff].final_state_id;
            }
        }

        // Compact into CSR `nodes` and `edges`
        nodes.resize(num_states);
        size_t total_edges = 0;
        for (size_t id = 0; id < bnodes.size(); ++id) {
            bool is_active_ctx = (id == 0) || ((bnodes[id].depth < order) && (bnodes[id].child_begin < bnodes[id].child_end) && (bnodes[id].depth < 3 || bnodes[id].true_count >= min_high_ctx_cnt));
            if (is_active_ctx) {
                total_edges += (bnodes[id].child_end - bnodes[id].child_begin);
            }
        }
        edges.reserve(total_edges);

        root_next_state.assign(vocab_size, 0);

        for (size_t id = 0; id < bnodes.size(); ++id) {
            bool is_active_ctx = (id == 0) || ((bnodes[id].depth < order) && (bnodes[id].child_begin < bnodes[id].child_end) && (bnodes[id].depth < 3 || bnodes[id].true_count >= min_high_ctx_cnt));
            if (!is_active_ctx) continue;

            uint32_t st = bnodes[id].final_state_id;
            nodes[st].backoff = (id == 0) ? 0 : bnodes[bnodes[id].backoff].final_state_id;
            nodes[st].log_bow = bnodes[id].log_bow;
            nodes[st].edge_begin = static_cast<uint32_t>(edges.size());

            for (uint32_t cid = bnodes[id].child_begin; cid < bnodes[id].child_end; ++cid) {
                uint32_t w = bnodes[cid].word;
                if (w == bos_id) continue; // BOS is never queried as a target transition
                Edge e;
                e.word = w;
                e.log_prob = bnodes[cid].log_prob;
                e.next_state = bnodes[cid].final_state_id;
                edges.push_back(e);
                if (id == 0 && w < vocab_size) {
                    root_next_state[w] = bnodes[cid].final_state_id;
                }
            }
            nodes[st].edge_end = static_cast<uint32_t>(edges.size());
        }

        uint32_t bos_bnode = find_child(0, bos_id);
        bos_state = (bos_bnode != UINT32_MAX) ? bnodes[bos_bnode].final_state_id : 0;
    }

    // Fast O(log degree) step: returns log P(w | state) and updates `state` to next minimal context state
    inline float step(uint32_t& state, uint32_t w) const {
        if (w >= vocab_size) w = unk_id;
        float acc_bow = 0.0f;
        uint32_t cur = state;
        while (cur != 0) {
            const Node& nd = nodes[cur];
            uint32_t b = nd.edge_begin;
            uint32_t e = nd.edge_end;
            while (b < e) {
                uint32_t m = b + ((e - b) >> 1);
                uint32_t mw = edges[m].word;
                if (mw < w) b = m + 1;
                else if (mw > w) e = m;
                else {
                    state = edges[m].next_state;
                    return acc_bow + edges[m].log_prob;
                }
            }
            acc_bow += nd.log_bow;
            cur = nd.backoff;
        }
        state = root_next_state[w];
        return acc_bow + root_log_prob[w];
    }

    // Score a full sentence (without modifying input)
    double score_sentence(const std::vector<uint32_t>& sent) const {
        uint32_t st = bos_state;
        double ll = 0.0;
        for (uint32_t w : sent) ll += step(st, w);
        ll += step(st, eos_id);
        return ll;
    }
};
