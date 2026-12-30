#include "lm_mkn.hpp"
#include <chrono>
#include <iomanip>

using namespace smt;

struct BuildEntry {
    uint32_t id = 0;         // node id in order k (used as suffix parent in k+1)
    uint32_t prefix_id = 0;  // node id of (w_1 .. w_{k-1}) in order k-1
    uint32_t raw_cnt = 0;
    uint32_t eff_cnt = 0;
    uint32_t flags = 0;      // bit 0: starts with BOS
    float log_p = 0.0f;
    float log_bo = 1.0f;
};

struct BuildOrder {
    // key = (uint64_t(suffix_id) << 32) | uint64_t(oldest_w)
    U64Map<uint32_t> map;  // maps key -> index in entries
    std::vector<BuildEntry> entries;

    uint32_t get_or_add(uint32_t suffix_id, uint32_t oldest_w, uint32_t prefix_id,
                        bool starts_bos, bool inc_raw) {
        uint64_t key = MKNLM::make_key(suffix_id, oldest_w);
        bool inserted = false;
        uint32_t& idx = map.get_or_insert(key, &inserted);
        if (inserted) {
            idx = static_cast<uint32_t>(entries.size());
            BuildEntry e;
            e.id = idx;
            e.prefix_id = prefix_id;
            e.raw_cnt = inc_raw ? 1u : 0u;
            e.flags = starts_bos ? 1u : 0u;
            entries.push_back(e);
        } else if (inc_raw) {
            entries[idx].raw_cnt++;
        }
        return idx;
    }

    int32_t find_idx(uint32_t suffix_id, uint32_t oldest_w) const {
        const uint32_t* p = map.find(MKNLM::make_key(suffix_id, oldest_w));
        return p ? static_cast<int32_t>(*p) : -1;
    }
};

struct Discounts {
    double d1 = 0.5, d2 = 1.0, d3p = 1.25;
};

template <typename Fn>
Discounts compute_mkn_discounts(size_t n_entries, Fn&& get_count, const char* tag) {
    uint64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    for (size_t i = 0; i < n_entries; ++i) {
        uint32_t c = get_count(i);
        if (c == 1) ++n1;
        else if (c == 2) ++n2;
        else if (c == 3) ++n3;
        else if (c == 4) ++n4;
    }
    Discounts d;
    if (n1 == 0 || n2 == 0) {
        d.d1 = 0.5; d.d2 = 0.75; d.d3p = 1.0;
    } else {
        double Y = static_cast<double>(n1) / (static_cast<double>(n1) + 2.0 * static_cast<double>(n2));
        d.d1 = 1.0 - 2.0 * Y * (static_cast<double>(n2) / static_cast<double>(n1));
        d.d2 = (n3 > 0) ? (2.0 - 3.0 * Y * (static_cast<double>(n3) / static_cast<double>(n2))) : 1.0;
        d.d3p = (n3 > 0 && n4 > 0) ? (3.0 - 4.0 * Y * (static_cast<double>(n4) / static_cast<double>(n3))) : 1.25;
    }
    d.d1 = std::min(0.99, std::max(0.05, d.d1));
    d.d2 = std::min(1.99, std::max(0.05, d.d2));
    d.d3p = std::min(2.99, std::max(0.05, d.d3p));
    std::cerr << "[build_lm] " << tag << " n1=" << n1 << " n2=" << n2 << " n3=" << n3 << " n4=" << n4
              << " => D1=" << d.d1 << " D2=" << d.d2 << " D3+=" << d.d3p << "\n";
    return d;
}

int main(int argc, char** argv) {
    std::string in_path, out_path, eval_path;
    int order = 5;
    bool reverse = false;
    int min_freq = 1;  // words with freq < min_freq mapped to <unk>
    double unk_mass = 0.0; // if 0, estimated from singletons

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--eval") eval_path = next();
        else if (a == "--order") order = std::atoi(next());
        else if (a == "--reverse") reverse = (std::atoi(next()) != 0);
        else if (a == "--min_freq") min_freq = std::atoi(next());
        else if (a == "--unk_mass") unk_mass = std::atof(next());
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }
    if (in_path.empty() || out_path.empty() || order < 2 || order > MAX_LM_ORDER) {
        std::cerr << "Usage: build_lm --in TEXT --out MODEL --order 5 [--reverse 0|1] [--eval TEXT] [--min_freq 1]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Pass 1: count words for optional min_freq -> UNK mapping
    std::unordered_map<std::string, uint32_t> word_freq;
    std::vector<std::vector<std::string>> raw_sents;
    {
        std::ifstream fin(in_path);
        if (!fin) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(fin, line)) {
            split_ws(line, toks);
            if (toks.empty()) continue;
            if (reverse) std::reverse(toks.begin(), toks.end());
            for (const auto& w : toks) word_freq[w]++;
            raw_sents.push_back(toks);
        }
    }
    Vocab vocab;
    for (const auto& kv : word_freq) {
        if (static_cast<int>(kv.second) >= min_freq) vocab.add(kv.first);
    }
    uint32_t V = static_cast<uint32_t>(vocab.size());
    std::cerr << "[build_lm] sents=" << raw_sents.size() << " vocab=" << V
              << " order=" << order << " reverse=" << reverse << "\n";

    std::vector<std::vector<uint32_t>> sents;
    sents.reserve(raw_sents.size());
    for (const auto& rs : raw_sents) {
        std::vector<uint32_t> s;
        s.reserve(rs.size() + 2);
        s.push_back(Vocab::BOS);
        for (const auto& w : rs) s.push_back(vocab.get(w));
        s.push_back(Vocab::EOS);
        sents.push_back(std::move(s));
    }
    raw_sents.clear();
    raw_sents.shrink_to_fit();

    // Order 1 raw counts
    std::vector<uint32_t> uni_raw(V, 0), uni_eff(V, 0);
    // Orders 2..order: BuildOrder[k-2]
    std::vector<BuildOrder> orders(order - 1);
    // Reserve rough sizes to avoid excessive rehashing
    for (int k = 2; k <= order; ++k) {
        orders[k - 2].map.init(std::min<size_t>(1 << 23, sents.size() * 8 * k));
    }

    // Collect all n-grams (remember reverse-trie key: (suffix_id, oldest_word))
    // For a position t predicting s[t] (t >= 1):
    //   k=1: w = s[t], node_id = w
    //   k=2: (s[t], s[t-1]) -> suffix_id = s[t], oldest = s[t-1], prefix_id = s[t-1]
    //   k=3: (id2(s[t-1], s[t]), s[t-2]) -> suffix_id = id2, oldest = s[t-2], prefix_id = id2(s[t-2], s[t-1])!
    // Track prev_ids[k] = node IDs of suffixes ending at t-1!
    std::vector<uint32_t> cur_ids(order + 1), prev_ids(order + 1);
    for (const auto& s : sents) {
        int L = static_cast<int>(s.size());
        prev_ids[1] = s[0];  // BOS
        int prev_avail = 1;
        for (int t = 1; t < L; ++t) {
            uint32_t w = s[t];
            uni_raw[w]++;
            cur_ids[1] = w;
            int max_k = std::min(order, prev_avail + 1);
            for (int k = 2; k <= max_k; ++k) {
                uint32_t suffix_id = cur_ids[k - 1];
                uint32_t oldest_w = s[t - k + 1];
                uint32_t prefix_id = prev_ids[k - 1];
                bool starts_bos = (oldest_w == Vocab::BOS);
                cur_ids[k] = orders[k - 2].get_or_add(suffix_id, oldest_w, prefix_id, starts_bos, true);
            }
            for (int k = 1; k <= max_k; ++k) prev_ids[k] = cur_ids[k];
            prev_avail = max_k;
        }
    }
    for (int k = 2; k <= order; ++k) {
        std::cerr << "[build_lm] order " << k << " unique=" << orders[k - 2].entries.size() << "\n";
    }

    // Bottom-up continuation counts: order == max_order keeps raw_cnt; lower orders get N1+(• s)
    // Wait: in reverse trie, for entry (suffix_id, oldest_w) in order k, its suffix IS suffix_id in order k-1!
    {
        auto& top_e = orders[order - 2].entries;
        for (auto& e : top_e) e.eff_cnt = e.raw_cnt;
    }
    for (int k = order - 1; k >= 2; --k) {
        auto& cur_e = orders[k - 2].entries;
        const auto& up_e = orders[k - 1].entries;
        std::vector<uint32_t> cont(cur_e.size(), 0);
        // Each unique entry in up_e has key (suffix_id, oldest_w); extract suffix_id from map!
        const auto& up_map = orders[k - 1].map;
        for (size_t i = 0; i < up_map.keys.size(); ++i) {
            if (up_map.keys[i] != U64Map<uint32_t>::EMPTY) {
                uint32_t s_id = static_cast<uint32_t>(up_map.keys[i] >> 32);
                cont[s_id]++;
            }
        }
        (void)up_e;
        for (size_t i = 0; i < cur_e.size(); ++i) {
            cur_e[i].eff_cnt = (cur_e[i].flags & 1u) ? cur_e[i].raw_cnt : cont[i];
        }
    }
    // Order 1 continuation counts from order 2
    {
        const auto& map2 = orders[0].map;
        for (size_t i = 0; i < map2.keys.size(); ++i) {
            if (map2.keys[i] != U64Map<uint32_t>::EMPTY) {
                uint32_t w = static_cast<uint32_t>(map2.keys[i] >> 32);
                uni_eff[w]++;
            }
        }
        uni_eff[Vocab::BOS] = 0;
        // If min_freq > 1, UNK might actually occur in sents and have continuation counts
    }

    // Compute unigram KN probabilities with small explicit UNK floor if UNK has 0 count
    std::vector<LMNode> unigrams(V);
    {
        double tot_u = 0.0;
        uint32_t n_obs = 0, n1_u = 0;
        for (uint32_t w = 0; w < V; ++w) {
            if (w == Vocab::BOS) continue;
            if (uni_eff[w] > 0) {
                tot_u += uni_eff[w];
                ++n_obs;
                if (uni_eff[w] == 1) ++n1_u;
            }
        }
        if (uni_eff[Vocab::UNK] > 0) {
            for (uint32_t w = 0; w < V; ++w) {
                unigrams[w].id = w;
                if (w == Vocab::BOS) unigrams[w].log_p = -20.0f;
                else {
                    double p = (uni_eff[w] > 0) ? (uni_eff[w] / tot_u) : (1e-6 / tot_u);
                    unigrams[w].log_p = static_cast<float>(std::log(p));
                }
            }
        } else {
            // Reserve small mass for UNK (default: half a singleton observation or 1/tot_u, clamped)
            double u_m = (unk_mass > 0.0) ? unk_mass : std::min(0.01, std::max(1e-5, (n1_u > 0 ? 0.5 * n1_u / std::max(1.0, (double)V) : 1.0) / std::max(1.0, tot_u)));
            // Normalize strictly so sum_{w != BOS} p(w) == 1.0
            double scale = 1.0 - u_m;
            for (uint32_t w = 0; w < V; ++w) {
                unigrams[w].id = w;
                if (w == Vocab::BOS) {
                    unigrams[w].log_p = -20.0f;
                } else if (w == Vocab::UNK) {
                    unigrams[w].log_p = static_cast<float>(std::log(u_m));
                } else if (uni_eff[w] > 0) {
                    unigrams[w].log_p = static_cast<float>(std::log(scale * uni_eff[w] / tot_u));
                } else {
                    unigrams[w].log_p = static_cast<float>(std::log(u_m));
                }
            }
            // Note: ensure sum_{w!=BOS, uni_eff>0} + p(UNK) = 1.0 (if any non-UNK has uni_eff==0, ignore)
            double check = 0.0;
            for (uint32_t w = 0; w < V; ++w) {
                if (w == Vocab::BOS) continue;
                if (w == Vocab::UNK || uni_eff[w] > 0) check += std::exp(static_cast<double>(unigrams[w].log_p));
            }
            std::cerr << "[build_lm] uni n_obs=" << n_obs << " n1=" << n1_u
                      << " unk_p=" << u_m << " uni_sum=" << std::setprecision(10) << check << "\n";
        }
    }

    // Helper: lookup current lower-order interpolated prob P_KN(w | h_suffix) during top-down pass!
    // We compute orders k = 2 .. order sequentially, so orders 1..k-1 already have log_p and log_bo set!
    // For an entry in order k with key = (suffix_id, oldest_w) and prefix_id h:
    // Its lower-order query is (k-1)-gram (w_2 .. w_k), which is literally `suffix_id` in order k-1!!
    // WAIT A SECOND! IS THAT TRUE?!
    // YES! In the reverse trie, `suffix_id` IS the exact node ID of (w_2 .. w_k) in order k-1,
    // whose `log_p` IS P_KN(w_k | w_2 .. w_{k-1}) ALREADY COMPUTED!!
    // O(1) lookup, ZERO recursion, ZERO hash probes!!
    for (int k = 2; k <= order; ++k) {
        auto& cur_e = orders[k - 2].entries;
        const auto& cur_map = orders[k - 2].map;
        std::string tag = "order" + std::to_string(k);
        Discounts d = compute_mkn_discounts(cur_e.size(), [&](size_t i) { return cur_e[i].eff_cnt; }, tag.c_str());

        size_t n_parent = (k == 2) ? V : orders[k - 3].entries.size();
        std::vector<double> c_sum(n_parent, 0.0);
        std::vector<uint32_t> n1(n_parent, 0), n2(n_parent, 0), n3p(n_parent, 0);

        for (size_t i = 0; i < cur_e.size(); ++i) {
            uint32_t h = cur_e[i].prefix_id;
            uint32_t c = cur_e[i].eff_cnt;
            if (c == 0) continue;
            c_sum[h] += c;
            if (c == 1) n1[h]++;
            else if (c == 2) n2[h]++;
            else n3p[h]++;
        }

        // Compute backoff weight gamma(h) and store log_bo on parent order k-1
        std::vector<double> gamma(n_parent, 1.0);
        for (size_t h = 0; h < n_parent; ++h) {
            if (c_sum[h] > 0.0) {
                double g = (d.d1 * n1[h] + d.d2 * n2[h] + d.d3p * n3p[h]) / c_sum[h];
                g = std::min(1.0, std::max(1e-12, g));
                gamma[h] = g;
                float lbo = static_cast<float>(std::log(g));
                if (k == 2) unigrams[h].log_bo = lbo;
                else orders[k - 3].entries[h].log_bo = lbo;
            }
        }

        // Compute interpolated log_p for every entry in order k using suffix_id in O(1)!
        for (size_t i = 0; i < cur_map.keys.size(); ++i) {
            if (cur_map.keys[i] == U64Map<uint32_t>::EMPTY) continue;
            uint32_t idx = cur_map.vals[i];
            uint32_t s_id = static_cast<uint32_t>(cur_map.keys[i] >> 32);
            auto& e = cur_e[idx];
            uint32_t h = e.prefix_id;
            double p_low = (k == 2)
                ? std::exp(static_cast<double>(unigrams[s_id].log_p))
                : std::exp(static_cast<double>(orders[k - 3].entries[s_id].log_p));
            if (c_sum[h] <= 0.0 || e.eff_cnt == 0) {
                e.log_p = static_cast<float>(std::log(std::max(p_low, 1e-30)));
            } else {
                double dc = (e.eff_cnt == 1) ? d.d1 : (e.eff_cnt == 2) ? d.d2 : d.d3p;
                double p_dir = std::max(static_cast<double>(e.eff_cnt) - dc, 0.0) / c_sum[h];
                double p = p_dir + gamma[h] * p_low;
                e.log_p = static_cast<float>(std::log(std::max(p, 1e-30)));
            }
        }
    }

    // Pack into compact runtime MKNLM
    MKNLM lm;
    lm.order = order;
    lm.vocab = std::move(vocab);
    lm.unigrams = std::move(unigrams);
    lm.mid.resize(order - 2);
    for (int k = 2; k < order; ++k) {
        const auto& bo = orders[k - 2];
        auto& dst = lm.mid[k - 2];
        dst.init(bo.entries.size() * 10 / 7 + 16);
        for (size_t i = 0; i < bo.map.keys.size(); ++i) {
            if (bo.map.keys[i] != U64Map<uint32_t>::EMPTY) {
                uint32_t idx = bo.map.vals[i];
                const auto& e = bo.entries[idx];
                LMNode nd;
                nd.id = e.id;
                nd.log_p = e.log_p;
                nd.log_bo = e.log_bo;
                dst.get_or_insert(bo.map.keys[i]) = nd;
            }
        }
    }
    {
        const auto& bo = orders[order - 2];
        lm.top.init(bo.entries.size() * 10 / 7 + 16);
        for (size_t i = 0; i < bo.map.keys.size(); ++i) {
            if (bo.map.keys[i] != U64Map<uint32_t>::EMPTY) {
                uint32_t idx = bo.map.vals[i];
                LMLeaf lf;
                lf.log_p = bo.entries[idx].log_p;
                lm.top.get_or_insert(bo.map.keys[i]) = lf;
            }
        }
    }
    // Free build memory before saving
    orders.clear();
    orders.shrink_to_fit();

    lm.save(out_path);
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[build_lm] Saved " << out_path << " in "
              << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    // Optional evaluation + normalization sanity check
    if (!eval_path.empty()) {
        // Normalization check on 3 contexts: BOS, empty, and a random bigram
        auto check_ctx = [&](const std::vector<uint32_t>& ctx, const char* name) {
            double s = 0.0;
            for (uint32_t w = 0; w < V; ++w) {
                if (w == Vocab::BOS) continue;
                if (uni_eff[w] > 0 || w == Vocab::UNK) {
                    s += std::exp(static_cast<double>(lm.score_raw(ctx.data(), static_cast<int>(ctx.size()), w)));
                }
            }
            std::cerr << "[norm_check] ctx=" << name << " sum_p=" << std::setprecision(9) << s << "\n";
        };
        check_ctx({}, "empty");
        check_ctx({Vocab::BOS}, "BOS");
        if (V > 100) check_ctx({10, 20}, "10,20");
        if (V > 100) check_ctx({Vocab::BOS, 10, 20}, "BOS,10,20");

        std::ifstream fe(eval_path);
        std::string line;
        std::vector<std::string> toks;
        double tot_lp = 0.0;
        uint64_t tot_toks = 0, tot_oov = 0;
        while (std::getline(fe, line)) {
            split_ws(line, toks);
            if (toks.empty()) continue;
            if (reverse) std::reverse(toks.begin(), toks.end());
            LMState st = lm.bos_state();
            for (const auto& tw : toks) {
                uint32_t w = lm.word_id(tw);
                if (w == Vocab::UNK) ++tot_oov;
                LMState nst;
                tot_lp += lm.score_step(st, w, nst);
                st = nst;
                ++tot_toks;
            }
            LMState nst;
            tot_lp += lm.score_step(st, Vocab::EOS, nst);
            ++tot_toks;
        }
        double ppl = std::exp(-tot_lp / std::max<uint64_t>(1, tot_toks));
        std::cerr << "[eval_lm] toks=" << tot_toks << " oov=" << tot_oov
                  << " avg_ln_p=" << (tot_lp / tot_toks) << " PPL=" << ppl << "\n";
    }
    return 0;
}
