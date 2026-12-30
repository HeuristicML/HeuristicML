#include "lm_reader.hpp"
#include <chrono>
#include <iomanip>
#include <map>

using namespace smt;

struct NGramKey {
    // Stores [w_ctx_newest ... w_ctx_oldest] or chronological [oldest .. newest, word]
    // Here we store chronological [h_0, ..., h_{k-2}, word] up to length 7
    uint32_t w[7];
    uint8_t len;
    uint64_t hash;

    bool operator==(const NGramKey& o) const {
        if (len != o.len || hash != o.hash) return false;
        for (int i = 0; i < len; ++i) if (w[i] != o.w[i]) return false;
        return true;
    }
};

struct NGramHash {
    size_t operator()(const NGramKey& k) const { return static_cast<size_t>(k.hash); }
};

static inline NGramKey make_key(const uint32_t* ptr, int len) {
    NGramKey k;
    k.len = static_cast<uint8_t>(len);
    uint64_t h = len * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < len; ++i) {
        k.w[i] = ptr[i];
        h = splitmix64(h ^ (static_cast<uint64_t>(ptr[i]) + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2)));
    }
    k.hash = h;
    return k;
}

struct Discount {
    double d1 = 0.5, d2 = 1.0, d3 = 1.5;
    inline double get(uint32_t c) const {
        if (c == 0) return 0.0;
        if (c == 1) return d1;
        if (c == 2) return d2;
        return d3;
    }
};

static Discount compute_discounts(const std::vector<uint32_t>& counts, const std::string& label) {
    uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    for (uint32_t c : counts) {
        if (c == 1) ++n1;
        else if (c == 2) ++n2;
        else if (c == 3) ++n3;
        else if (c == 4) ++n4;
    }
    Discount d;
    if (n1 == 0 || n2 == 0) {
        d.d1 = 0.5; d.d2 = 0.75; d.d3 = 0.9;
    } else {
        double Y = static_cast<double>(n1) / static_cast<double>(n1 + 2 * n2);
        d.d1 = 1.0 - 2.0 * Y * (static_cast<double>(n2) / static_cast<double>(n1));
        d.d2 = (n3 > 0) ? (2.0 - 3.0 * Y * (static_cast<double>(n3) / static_cast<double>(n2))) : 1.0;
        d.d3 = (n3 > 0 && n4 > 0) ? (3.0 - 4.0 * Y * (static_cast<double>(n4) / static_cast<double>(n3))) : 1.5;
        d.d1 = std::clamp(d.d1, 0.05, 0.99);
        d.d2 = std::clamp(d.d2, 0.10, 1.99);
        d.d3 = std::clamp(d.d3, 0.15, 2.99);
    }
    std::cerr << label << " N1=" << n1 << " N2=" << n2 << " N3=" << n3 << " N4=" << n4
              << " -> D=(" << d.d1 << ", " << d.d2 << ", " << d.d3 << ")\n";
    return d;
}

int main(int argc, char** argv) {
    std::string train_path, out_path, eval_path, vocab_path;
    int order = 5, reverse = 0, unk_cutoff = 0, use_raw_bos = 1;
    std::vector<int> min_counts; // min_count for order 1..order
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--train") train_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--eval") eval_path = next();
        else if (a == "--vocab") vocab_path = next();
        else if (a == "--order") order = std::stoi(next());
        else if (a == "--reverse") reverse = std::stoi(next());
        else if (a == "--unk-cutoff") unk_cutoff = std::stoi(next());
        else if (a == "--raw-bos") use_raw_bos = std::stoi(next());
        else if (a == "--min-counts") {
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) min_counts.push_back(std::stoi(tok));
        } else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    if (order < 1 || order > 7) { std::cerr << "Order must be 1..7\n"; return 1; }
    while (static_cast<int>(min_counts.size()) < order) min_counts.push_back(1);

    auto t0 = std::chrono::steady_clock::now();
    MKNLM lm;
    lm.order = order;
    lm.reverse = (reverse != 0);

    // Load training corpus & build vocab
    std::vector<std::vector<uint32_t>> sents;
    if (!vocab_path.empty()) {
        std::ifstream ifs(vocab_path, std::ios::binary);
        lm.vocab.load(ifs);
        sents = read_corpus(train_path, lm.vocab, false);
    } else if (unk_cutoff > 0) {
        Vocab tmp;
        auto raw_s = read_corpus(train_path, tmp, true);
        std::vector<uint32_t> remap(tmp.size(), UNK_ID);
        for (size_t id = 3; id < tmp.size(); ++id) {
            if (tmp.counts[id] > static_cast<uint64_t>(unk_cutoff)) {
                remap[id] = lm.vocab.add_special(tmp.id2tok[id]);
                lm.vocab.counts[remap[id]] = tmp.counts[id];
            }
        }
        sents.resize(raw_s.size());
        for (size_t i = 0; i < raw_s.size(); ++i) {
            sents[i].reserve(raw_s[i].size());
            for (uint32_t x : raw_s[i]) sents[i].push_back(remap[x]);
        }
    } else {
        sents = read_corpus(train_path, lm.vocab, true);
    }
    uint32_t V = static_cast<uint32_t>(lm.vocab.size());
    std::cerr << "LM train sents=" << sents.size() << " vocab=" << V << " order=" << order << " rev=" << reverse << "\n";

    // Step 1: Collect raw counts for all orders 1..order
    std::vector<std::unordered_map<NGramKey, uint32_t, NGramHash>> raw_cnt(order + 1);
    for (int k = 1; k <= order; ++k) raw_cnt[k].reserve(k == 1 ? V * 2 : sents.size() * 12);

    std::vector<uint32_t> buf;
    for (const auto& sent : sents) {
        buf.clear();
        buf.reserve(sent.size() + 2);
        buf.push_back(BOS_ID);
        if (reverse) {
            for (int i = static_cast<int>(sent.size()) - 1; i >= 0; --i) buf.push_back(sent[i]);
        } else {
            for (uint32_t w : sent) buf.push_back(w);
        }
        buf.push_back(EOS_ID);
        int L = static_cast<int>(buf.size());
        for (int i = 1; i < L; ++i) { // never predict <s>
            int maxk = std::min(order, i + 1);
            for (int k = 1; k <= maxk; ++k) {
                raw_cnt[k][make_key(buf.data() + i - k + 1, k)]++;
            }
        }
    }
    for (int k = 1; k <= order; ++k) {
        std::cerr << "raw order " << k << ": " << raw_cnt[k].size() << " n-grams\n";
    }

    // Step 2: Compute Modified Kneser-Ney continuation counts c_KN for orders 1..order-1
    // (For order == max_order, use raw counts. For k < order, c_KN(h, w) = |{u: raw_cnt[k+1](u, h, w) > 0}|,
    //  plus raw_cnt[k](h, w) when h begins with BOS_ID if use_raw_bos.)
    std::vector<std::unordered_map<NGramKey, uint32_t, NGramHash>> kn_cnt(order + 1);
    kn_cnt[order] = raw_cnt[order];
    for (int k = order - 1; k >= 1; --k) {
        kn_cnt[k].reserve(raw_cnt[k].size() * 2);
        // count unique preceding words u from raw_cnt[k+1]
        for (const auto& kv : raw_cnt[k + 1]) {
            NGramKey suf = make_key(kv.first.w + 1, k);
            kn_cnt[k][suf]++;
        }
        if (use_raw_bos) {
            for (const auto& kv : raw_cnt[k]) {
                if (kv.first.w[0] == BOS_ID) {
                    kn_cnt[k][kv.first] = kv.second;
                }
            }
        }
    }
    // Note: raw_cnt no longer needed after kn_cnt built (except unigram vocab coverage check)
    for (int k = 1; k <= order; ++k) std::unordered_map<NGramKey, uint32_t, NGramHash>().swap(raw_cnt[k]);

    // Step 3: Compute discounts D1, D2, D3+ for each order 1..order
    std::vector<Discount> disc(order + 1);
    for (int k = 1; k <= order; ++k) {
        std::vector<uint32_t> cs;
        cs.reserve(kn_cnt[k].size());
        for (const auto& kv : kn_cnt[k]) cs.push_back(kv.second);
        disc[k] = compute_discounts(cs, "ord" + std::to_string(k));
    }

    // Step 4: Unigram Kneser-Ney probabilities
    double uni_tot = 0.0;
    double n1_u = 0.0, n2_u = 0.0, n3_u = 0.0;
    std::vector<uint32_t> u_c(V, 0);
    for (const auto& kv : kn_cnt[1]) {
        uint32_t w = kv.first.w[0];
        if (w < V && w != BOS_ID) {
            u_c[w] = kv.second;
            uni_tot += kv.second;
            if (kv.second == 1) n1_u += 1.0;
            else if (kv.second == 2) n2_u += 1.0;
            else n3_u += 1.0;
        }
    }
    // Smooth unseen / UNK with exact KN mass shared over V_eff (at least UNK + unseen)
    double gamma_u = (uni_tot > 0.0) ? (disc[1].d1 * n1_u + disc[1].d2 * n2_u + disc[1].d3 * n3_u) / uni_tot : 0.1;
    uint32_t active_u = 0;
    for (uint32_t w = 0; w < V; ++w) if (w != BOS_ID && u_c[w] > 0) ++active_u;
    double p_unseen = std::max(1e-9, gamma_u / static_cast<double>(std::max<uint32_t>(1, V - 1)));
    std::vector<double> uni_p(V, p_unseen);
    double sum_p = 0.0;
    for (uint32_t w = 0; w < V; ++w) {
        if (w == BOS_ID) { uni_p[w] = 1e-12; continue; }
        if (u_c[w] > 0) {
            uni_p[w] = std::max(0.0, static_cast<double>(u_c[w]) - disc[1].get(u_c[w])) / uni_tot + p_unseen;
        } else {
            uni_p[w] = p_unseen;
        }
        sum_p += uni_p[w];
    }
    // Exact normalization excluding BOS
    sum_p -= uni_p[BOS_ID];
    lm.uni_lp.resize(V);
    for (uint32_t w = 0; w < V; ++w) {
        lm.uni_lp[w] = static_cast<float>(std::log(std::max(1e-15, uni_p[w] / (w == BOS_ID ? 1.0 : sum_p))));
    }
    lm.uni_lp[BOS_ID] = -30.0f;

    // Step 5: Compute exact interpolated probabilities & backoff weights for orders 2..order
    // Build trie nodes order by order (order 2 contexts first, then order 3, ..., order N)
    // Context key of length k-1 is reversed [h_{k-2}, ..., h_0] for reverse trie!
    lm.uni_ctx.assign(V, UINT32_MAX);
    std::vector<std::unordered_map<NGramKey, uint32_t, NGramHash>> ctx2node(order); // index k-1 = ctx length

    // Wait: to keep trie closure when pruning min_counts[k-1] > 1, we prune leaf counts ONLY on highest order
    // or mark contexts that still have kept children. Better: build stats on ALL kn_cnt[k] first (exact bow & T(h)!),
    // then store entries that pass min_counts[k-1] (default 1 = keep everything, zero pruning loss!).
    // Wait: if we compute bow(h) from ALL kn_cnt[k] and only prune entries, bow stays accurate, though sum deviates slightly
    // only when pruned. Default min_counts=1 keeps 100% exact MKN!
    struct CtxStats {
        double T = 0.0;
        double n1 = 0.0, n2 = 0.0, n3 = 0.0;
        std::vector<std::pair<uint32_t, uint32_t>> wc; // (word, kn_count)
    };

    // Temp storage for node creation so we can finalize sorted children[] and entries[] cleanly
    std::vector<float> node_lbow;
    std::vector<std::vector<WordProb>> node_ents;
    std::vector<std::vector<WordChild>> node_chld;

    auto new_node = [&](float lbow) -> uint32_t {
        uint32_t id = static_cast<uint32_t>(node_lbow.size());
        node_lbow.push_back(lbow);
        node_ents.emplace_back();
        node_chld.emplace_back();
        return id;
    };

    // Helper: lookup lower-order interpolated prob P(word | ctx[0..len-1]) using already-built orders < k
    auto eval_lower = [&](uint32_t word, const uint32_t* ctx, int len) -> double {
        double best_lp = lm.uni_lp[word];
        if (len <= 0) return std::exp(best_lp);
        uint32_t w1 = ctx[len - 1];
        uint32_t cur = lm.uni_ctx[w1];
        if (cur == UINT32_MAX) return std::exp(best_lp);
        double bow_acc = 0.0;
        for (int s = 1; ; ++s) {
            const auto& ev = node_ents[cur];
            auto it = std::lower_bound(ev.begin(), ev.end(), word,
                                       [](const WordProb& a, uint32_t b) { return a.word < b; });
            if (it != ev.end() && it->word == word) {
                best_lp = it->log_prob;
                bow_acc = 0.0;
            } else {
                bow_acc += node_lbow[cur];
            }
            if (s >= len) break;
            uint32_t pw = ctx[len - 1 - s];
            const auto& cv = node_chld[cur];
            auto cit = std::lower_bound(cv.begin(), cv.end(), pw,
                                        [](const WordChild& a, uint32_t b) { return a.prev_word < b; });
            if (cit == cv.end() || cit->prev_word != pw) break;
            cur = cit->node_id;
        }
        return std::exp(best_lp + bow_acc);
    };

    for (int k = 2; k <= order; ++k) {
        std::unordered_map<NGramKey, CtxStats, NGramHash> cmap;
        cmap.reserve(kn_cnt[k].size() / 2 + 16);
        for (const auto& kv : kn_cnt[k]) {
            NGramKey ckey = make_key(kv.first.w, k - 1);
            auto& st = cmap[ckey];
            uint32_t c = kv.second;
            st.T += c;
            if (c == 1) st.n1 += 1.0;
            else if (c == 2) st.n2 += 1.0;
            else st.n3 += 1.0;
            st.wc.emplace_back(kv.first.w[k - 1], c);
        }

        // First sort children of parent nodes after inserting new nodes
        const Discount& dk = disc[k];
        int mc = min_counts[k - 1];
        std::vector<uint32_t> created_nodes;
        created_nodes.reserve(cmap.size());

        // For order k > 2, parent node must already exist (for unpruned k-1 it always exists!)
        for (auto& kv : cmap) {
            const NGramKey& ckey = kv.first; // chronological [h_0 .. h_{k-2}]
            CtxStats& st = kv.second;
            // Ensure parent exists if k > 2
            uint32_t parent_id = UINT32_MAX;
            if (k == 2) {
                if (ckey.w[0] == EOS_ID) continue; // EOS never starts a context
            } else {
                NGramKey pkey = make_key(ckey.w + 1, k - 2);
                auto pit = ctx2node[k - 2].find(pkey);
                if (pit == ctx2node[k - 2].end()) continue;
                parent_id = pit->second;
            }

            // Compute exact backoff weight for this context
            double bow = (dk.d1 * st.n1 + dk.d2 * st.n2 + dk.d3 * st.n3) / std::max(1e-12, st.T);
            bow = std::max(1e-12, bow);
            float lbow = static_cast<float>(std::log(bow));

            // Keep node if any entry survives min_count (or if k < order so children can attach)
            std::sort(st.wc.begin(), st.wc.end());
            std::vector<WordProb> kept;
            kept.reserve(st.wc.size());
            for (const auto& wc : st.wc) {
                if (k < order || static_cast<int>(wc.second) >= mc) {
                    double p_low = eval_lower(wc.first, ckey.w + 1, k - 2);
                    double p_hi = std::max(0.0, static_cast<double>(wc.second) - dk.get(wc.second)) / st.T + bow * p_low;
                    kept.push_back({wc.first, static_cast<float>(std::log(std::max(1e-15, p_hi)))});
                }
            }
            if (kept.empty() && k == order) continue;

            uint32_t nid = new_node(lbow);
            node_ents[nid] = std::move(kept);
            ctx2node[k - 1][ckey] = nid;
            if (k == 2) {
                lm.uni_ctx[ckey.w[0]] = nid;
            } else {
                node_chld[parent_id].push_back({ckey.w[0], nid});
            }
        }
        // Sort node_chld of all parent nodes from k-1 so binary search in eval_lower works for k+1!
        if (k > 2) {
            for (const auto& kv : ctx2node[k - 2]) {
                auto& cv = node_chld[kv.second];
                std::sort(cv.begin(), cv.end(), [](const WordChild& a, const WordChild& b) { return a.prev_word < b.prev_word; });
            }
        }
        // Release kn_cnt[k]
        std::unordered_map<NGramKey, uint32_t, NGramHash>().swap(kn_cnt[k]);
        std::cerr << "built order " << k << " contexts=" << ctx2node[k - 1].size() << " total_nodes=" << node_lbow.size() << "\n";
    }
    // Sort children of order N-1? Already empty. Release ctx2node
    ctx2node.clear();

    // Flatten into compact MKNLM arrays
    size_t nn = node_lbow.size();
    lm.nodes.resize(nn);
    size_t tot_e = 0, tot_c = 0;
    for (size_t i = 0; i < nn; ++i) {
        tot_e += node_ents[i].size();
        tot_c += node_chld[i].size();
    }
    lm.entries.reserve(tot_e);
    lm.children.reserve(tot_c);
    for (size_t i = 0; i < nn; ++i) {
        CtxNode& nd = lm.nodes[i];
        nd.log_bow = node_lbow[i];
        nd.ent_off = static_cast<uint32_t>(lm.entries.size());
        lm.entries.insert(lm.entries.end(), node_ents[i].begin(), node_ents[i].end());
        nd.ent_end = static_cast<uint32_t>(lm.entries.size());
        nd.child_off = static_cast<uint32_t>(lm.children.size());
        lm.children.insert(lm.children.end(), node_chld[i].begin(), node_chld[i].end());
        nd.child_end = static_cast<uint32_t>(lm.children.size());
        std::vector<WordProb>().swap(node_ents[i]);
        std::vector<WordChild>().swap(node_chld[i]);
    }
    std::cerr << "Flattened: nodes=" << nn << " entries=" << tot_e << " children=" << tot_c << "\n";

    // Sanity check: probability sum over entire vocab for <s> and one frequent word
    if (min_counts[order - 1] <= 1) {
        uint32_t ctx1[1] = {BOS_ID};
        double s0 = 0.0, s1 = 0.0;
        for (uint32_t w = 0; w < V; ++w) {
            if (w == BOS_ID) continue;
            s0 += std::exp(lm.score(w, nullptr, 0));
            s1 += std::exp(lm.score(w, ctx1, 1));
        }
        std::cerr << std::fixed << std::setprecision(6) << "Prob sum sanity: unigram=" << s0 << " after_BOS=" << s1 << "\n";
    }

    if (!out_path.empty()) {
        lm.save(out_path);
    }

    if (!eval_path.empty()) {
        auto ev = read_corpus(eval_path, lm.vocab, false);
        double tot_lp = 0.0;
        uint64_t tot_tok = 0, tot_oov = 0;
        for (const auto& s : ev) {
            tot_lp += lm.score_sentence(s, true);
            tot_tok += s.size() + 1;
            for (uint32_t w : s) if (w == UNK_ID) ++tot_oov;
        }
        double ppl = std::exp(-tot_lp / static_cast<double>(tot_tok));
        std::cerr << std::fixed << std::setprecision(2)
                  << "Eval ppl=" << ppl << " toks=" << tot_tok << " oov=" << tot_oov << "\n";
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "LM done in " << dt << "s\n";
    return 0;
}
