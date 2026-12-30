#include "common.hpp"
#include <chrono>
#include <iomanip>
#include <random>

using namespace smt;

static inline double xlogx(int64_t x) {
    return (x <= 0) ? 0.0 : (static_cast<double>(x) * std::log(static_cast<double>(x)));
}

int main(int argc, char** argv) {
    std::string in_path, out_map_path, out_corpus_path;
    int K = 128;
    int min_freq = 3;
    int max_iters = 12;
    int seed = 42;
    bool verify = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--in") in_path = next();
        else if (a == "--out_map") out_map_path = next();
        else if (a == "--out_corpus") out_corpus_path = next();
        else if (a == "--k") K = std::atoi(next());
        else if (a == "--min_freq") min_freq = std::atoi(next());
        else if (a == "--iters") max_iters = std::atoi(next());
        else if (a == "--seed") seed = std::atoi(next());
        else if (a == "--verify") verify = (std::atoi(next()) != 0);
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (in_path.empty() || out_map_path.empty()) {
        std::cerr << "Usage: och_cluster --in TEXT --out_map MAP [--out_corpus CORP] [--k 128] [--min_freq 3] [--iters 12]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Pass 1: count word frequencies
    std::unordered_map<std::string, uint64_t> wfreq;
    std::vector<std::vector<std::string>> raw_sents;
    {
        std::ifstream fin(in_path);
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(fin, line)) {
            split_ws(line, toks);
            if (toks.empty()) continue;
            for (const auto& w : toks) wfreq[w]++;
            raw_sents.push_back(toks);
        }
    }

    // Special IDs: 0=<rare>, 1=<s>, 2=</s>; clustered words start at 3
    Vocab v;  // 0=<unk/rare>, 1=<s>, 2=</s>
    std::vector<std::pair<uint64_t, std::string>> sorted_w;
    sorted_w.reserve(wfreq.size());
    for (const auto& kv : wfreq) {
        if (static_cast<int>(kv.second) >= min_freq) sorted_w.emplace_back(kv.second, kv.first);
    }
    std::sort(sorted_w.begin(), sorted_w.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (const auto& p : sorted_w) v.add(p.second);
    uint32_t V = static_cast<uint32_t>(v.size());
    int n_cls = K + 3;  // 0=<rare>, 1=<s>, 2=</s>, 3..K+2=learned clusters
    std::cerr << "[och_cluster] sents=" << raw_sents.size() << " active_vocab=" << V
              << " total_types=" << wfreq.size() << " K=" << K << "\n";

    // Build bigram adjacency lists (excluding self bigram from left/right lists!)
    std::vector<std::unordered_map<uint32_t, int64_t>> left_map(V), right_map(V);
    std::vector<int64_t> self_cnt(V, 0);
    std::vector<int64_t> wl(V, 0), wr(V, 0);  // wl[w]=count as left word (w,*), wr[w]=count as right word (*,w)

    auto add_bi = [&](uint32_t a, uint32_t b) {
        wl[a]++;
        wr[b]++;
        if (a == b) {
            self_cnt[a]++;
        } else {
            right_map[a][b]++;
            left_map[b][a]++;
        }
    };
    for (const auto& s : raw_sents) {
        uint32_t prev = Vocab::BOS;
        for (const auto& w : s) {
            uint32_t id = v.get(w);  // 0 if rare (<min_freq)
            add_bi(prev, id);
            prev = id;
        }
        add_bi(prev, Vocab::EOS);
    }

    // Flatten adjacency for ultra-fast iteration
    struct Adj { uint32_t u; int64_t c; };
    std::vector<std::vector<Adj>> left_adj(V), right_adj(V);
    for (uint32_t w = 0; w < V; ++w) {
        for (const auto& kv : left_map[w]) left_adj[w].push_back({kv.first, kv.second});
        for (const auto& kv : right_map[w]) right_adj[w].push_back({kv.first, kv.second});
        left_map[w].clear();
        right_map[w].clear();
    }

    // Initialize clusters: 0->0, 1->1, 2->2; top K active words -> 3..K+2, rest round-robin weighted/random
    std::vector<int> cls(V, 0);
    cls[0] = 0; cls[1] = 1; cls[2] = 2;
    std::mt19937_64 rng(seed);
    for (uint32_t w = 3; w < V; ++w) {
        if (static_cast<int>(w - 3) < K) cls[w] = 3 + static_cast<int>(w - 3);
        else cls[w] = 3 + static_cast<int>(rng() % K);
    }

    // Build cluster bigram matrix N[a * n_cls + b], marginals nl[a], nr[b]
    std::vector<int64_t> Nmat(static_cast<size_t>(n_cls) * n_cls, 0);
    std::vector<int64_t> nl(n_cls, 0), nr(n_cls, 0);
    for (uint32_t w = 0; w < V; ++w) {
        int cw = cls[w];
        nl[cw] += wl[w];
        nr[cw] += wr[w];
        if (self_cnt[w] > 0) Nmat[cw * n_cls + cw] += self_cnt[w];
        for (const auto& ad : right_adj[w]) {
            Nmat[cw * n_cls + cls[ad.u]] += ad.c;
        }
    }

    auto full_obj = [&]() -> double {
        double s = 0.0;
        for (size_t i = 0; i < Nmat.size(); ++i) s += xlogx(Nmat[i]);
        for (int c = 0; c < n_cls; ++c) {
            s -= xlogx(nl[c]);
            s -= xlogx(nr[c]);
        }
        return s;
    };

    double init_obj = full_obj();
    std::cerr << "[och_cluster] init_obj=" << std::setprecision(10) << init_obj << "\n";

    // Temporary scratch per word: sparse aggregated neighbor counts by cluster
    std::vector<int64_t> lc_cnt(n_cls, 0), rc_cnt(n_cls, 0);
    std::vector<int> touched_l, touched_r;
    touched_l.reserve(n_cls);
    touched_r.reserve(n_cls);
    std::vector<uint8_t> mark_l(n_cls, 0), mark_r(n_cls, 0);
    std::vector<double> delta_bi(n_cls, 0.0);
    std::vector<int> word_order;
    word_order.reserve(V);
    for (uint32_t w = 3; w < V; ++w) word_order.push_back(static_cast<int>(w));

    // Och exchange passes!
    // Precompute delta cache for inserting word w into any cluster c2:
    // Notice: if we temporarily REMOVE w from c1:
    //   n(a, c2) changes by lc_cnt[a] for a in touched_l? NO!
    //   Wait: (u, w) contributes to N(cls[u], c2)! So as c2 varies over 3..n_cls-1,
    //   ONLY rows a in touched_l change N(a, c2) (by lc_cnt[a]),
    //   and ONLY cols b in touched_r change N(c2, b) (by rc_cnt[b])!
    //   AND for (c2, c2), BOTH change (plus self_cnt[w])!
    for (int it = 1; it <= max_iters; ++it) {
        int moves = 0;
        double iter_gain = 0.0;
        for (int wi : word_order) {
            uint32_t w = static_cast<uint32_t>(wi);
            int c1 = cls[w];
            int64_t w_l = wl[w], w_r = wr[w], w_self = self_cnt[w];
            if (w_l == 0 && w_r == 0) continue;

            // Aggregate left neighbors (u -> w) and right neighbors (w -> v) by cluster
            touched_l.clear();
            touched_r.clear();
            for (const auto& ad : left_adj[w]) {
                int cu = cls[ad.u];
                if (!mark_l[cu]) { mark_l[cu] = 1; touched_l.push_back(cu); lc_cnt[cu] = 0; }
                lc_cnt[cu] += ad.c;
            }
            for (const auto& ad : right_adj[w]) {
                int cv = cls[ad.u];
                if (!mark_r[cv]) { mark_r[cv] = 1; touched_r.push_back(cv); rc_cnt[cv] = 0; }
                rc_cnt[cv] += ad.c;
            }

            // Temporarily remove w from c1
            nl[c1] -= w_l;
            nr[c1] -= w_r;
            if (w_self > 0) Nmat[c1 * n_cls + c1] -= w_self;
            for (int a : touched_l) Nmat[a * n_cls + c1] -= lc_cnt[a];
            for (int b : touched_r) Nmat[c1 * n_cls + b] -= rc_cnt[b];

            // Compute exact insertion gain for all c2 in [3 .. n_cls-1]!
            for (int c2 = 3; c2 < n_cls; ++c2) {
                delta_bi[c2] = -(xlogx(nl[c2] + w_l) - xlogx(nl[c2]))
                               -(xlogx(nr[c2] + w_r) - xlogx(nr[c2]));
                if (w_self > 0) {
                    int64_t base = Nmat[c2 * n_cls + c2];
                    int64_t add = w_self + (mark_l[c2] ? lc_cnt[c2] : 0) + (mark_r[c2] ? rc_cnt[c2] : 0);
                    delta_bi[c2] += xlogx(base + add) - xlogx(base);
                } else if (mark_l[c2] && mark_r[c2]) {
                    int64_t base = Nmat[c2 * n_cls + c2];
                    int64_t add = lc_cnt[c2] + rc_cnt[c2];
                    delta_bi[c2] += xlogx(base + add) - xlogx(base);
                }
            }
            for (int a : touched_l) {
                int64_t cnt = lc_cnt[a];
                for (int c2 = 3; c2 < n_cls; ++c2) {
                    if (c2 == a && (w_self > 0 || mark_r[c2])) continue;
                    int64_t base = Nmat[a * n_cls + c2];
                    delta_bi[c2] += xlogx(base + cnt) - xlogx(base);
                }
            }
            for (int b : touched_r) {
                int64_t cnt = rc_cnt[b];
                for (int c2 = 3; c2 < n_cls; ++c2) {
                    if (c2 == b && (w_self > 0 || mark_l[c2])) continue;
                    int64_t base = Nmat[c2 * n_cls + b];
                    delta_bi[c2] += xlogx(base + cnt) - xlogx(base);
                }
            }

            int best_c = c1;
            double best_d = delta_bi[c1];
            for (int c2 = 3; c2 < n_cls; ++c2) {
                if (delta_bi[c2] > best_d + 1e-9) {
                    best_d = delta_bi[c2];
                    best_c = c2;
                }
            }

            // Re-insert w into best_c
            cls[w] = best_c;
            nl[best_c] += w_l;
            nr[best_c] += w_r;
            if (w_self > 0) Nmat[best_c * n_cls + best_c] += w_self;
            for (int a : touched_l) Nmat[a * n_cls + best_c] += lc_cnt[a];
            for (int b : touched_r) Nmat[best_c * n_cls + b] += rc_cnt[b];

            if (best_c != c1) {
                ++moves;
                iter_gain += (best_d - delta_bi[c1]);
            }

            for (int a : touched_l) { mark_l[a] = 0; lc_cnt[a] = 0; }
            for (int b : touched_r) { mark_r[b] = 0; rc_cnt[b] = 0; }
        }
        if (verify && it == 1) {
            double fo = full_obj();
            std::cerr << "[verify] expected=" << (init_obj + iter_gain) << " actual=" << fo
                      << " diff=" << std::abs((init_obj + iter_gain) - fo) << "\n";
        }
        std::cerr << "[och_cluster] iter=" << it << " moves=" << moves
                  << " gain=" << iter_gain << "\n";
        if (moves < std::max(5, static_cast<int>(V / 500))) break;
    }

    // Write map: word cluster_id (format: c0..c{K+2} tokens for LM compatibility)
    {
        std::ofstream om(out_map_path);
        for (uint32_t w = 3; w < V; ++w) {
            om << v.id2str[w] << '\t' << cls[w] << '\n';
        }
    }
    if (!out_corpus_path.empty()) {
        std::ofstream oc(out_corpus_path);
        for (const auto& s : raw_sents) {
            for (size_t i = 0; i < s.size(); ++i) {
                if (i) oc << ' ';
                uint32_t id = v.get(s[i]);
                oc << 'C' << cls[id];
            }
            oc << '\n';
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[och_cluster] Done in " << std::chrono::duration<double>(t1 - t0).count() << "s\n";
    return 0;
}
