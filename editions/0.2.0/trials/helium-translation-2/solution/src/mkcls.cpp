#include "common.hpp"
#include <chrono>
#include <iomanip>
#include <numeric>
#include <random>

using namespace smt;

// Exact Kneser-Ney (1995) / Och (1999) bidirectional bigram exchange clustering.
// Maximizes log-likelihood of class bigram model:
//   L = sum_{a,b} n(a,b) log n(a,b) - 2 * sum_c n(c) log n(c)
// (Equivalently sum_{a,b} n(a,b) log(n(a,b)/(n_l(a)*n_r(b))) where n_l, n_r are left/right marginals.)
static inline double xlogx(double x) {
    return (x > 0.0) ? (x * std::log(x)) : 0.0;
}

int main(int argc, char** argv) {
    std::string corpus_path, out_path;
    int K = 128, iters = 10, min_freq = 3, seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--corpus") corpus_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--classes") K = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--min-freq") min_freq = std::stoi(next());
        else if (a == "--seed") seed = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    auto t0 = std::chrono::steady_clock::now();
    Vocab v;
    auto sents = read_corpus(corpus_path, v, true);
    uint32_t V = static_cast<uint32_t>(v.size());

    // Add BOS/EOS counts explicitly (keep BOS as class 0, EOS as class 1, or let them optimize freely)
    std::vector<uint64_t> wfreq(V, 0);
    for (const auto& s : sents) {
        wfreq[BOS_ID]++;
        wfreq[EOS_ID]++;
        for (uint32_t w : s) wfreq[w]++;
    }

    // Build word-to-word bigram adjacency (coalesced for rare words mapped to UNK_ID so rare words don't explode deg!)
    std::vector<uint8_t> is_rare(V, 0);
    std::vector<uint32_t> active_words;
    for (uint32_t w = 1; w < V; ++w) {
        if (wfreq[w] >= static_cast<uint64_t>(min_freq)) active_words.push_back(w);
        else is_rare[w] = 1;
    }
    // Map rare words to UNK_ID (fixed dummy word) during clustering, then assign best class at end
    auto map_w = [&](uint32_t w) -> uint32_t { return is_rare[w] ? UNK_ID : w; };

    std::vector<std::unordered_map<uint32_t, uint32_t>> out_nb(V), in_nb(V);
    for (const auto& s : sents) {
        uint32_t prev = BOS_ID;
        for (uint32_t raw : s) {
            uint32_t cur = map_w(raw);
            out_nb[prev][cur]++;
            in_nb[cur][prev]++;
            prev = cur;
        }
        out_nb[prev][EOS_ID]++;
        in_nb[EOS_ID][prev]++;
    }

    // Convert to flat neighbor vectors for blazing fast iteration
    struct NB { uint32_t w; uint32_t c; };
    std::vector<std::vector<NB>> out_v(V), in_v(V);
    std::vector<uint64_t> w_out(V, 0), w_in(V, 0), w_self(V, 0);
    for (uint32_t w = 0; w < V; ++w) {
        for (const auto& kv : out_nb[w]) {
            if (kv.first == w) w_self[w] += kv.second;
            else out_v[w].push_back({kv.first, kv.second});
            w_out[w] += kv.second;
        }
        for (const auto& kv : in_nb[w]) {
            if (kv.first != w) in_v[w].push_back({kv.first, kv.second});
            w_in[w] += kv.second;
        }
    }
    out_nb.clear(); in_nb.clear();

    // Sort active_words by frequency descending
    std::sort(active_words.begin(), active_words.end(), [&](uint32_t a, uint32_t b) { return wfreq[a] > wfreq[b]; });
    K = std::min(K, std::max(2, static_cast<int>(active_words.size())));

    // Initialization (Och 1999): top K-1 words each get their own class; rest go to class K-1 (or round-robin!)
    std::vector<int> cls(V, K - 1);
    cls[UNK_ID] = K - 1;
    std::mt19937 rng(seed);
    for (size_t i = 0; i < active_words.size(); ++i) {
        uint32_t w = active_words[i];
        if (static_cast<int>(i) < K - 1) cls[w] = static_cast<int>(i);
        else cls[w] = K - 1;
    }

    // Class count matrices
    std::vector<int64_t> n_l(K, 0), n_r(K, 0);
    std::vector<int64_t> n_cc(static_cast<size_t>(K) * K, 0);
    for (uint32_t w = 0; w < V; ++w) {
        if (w_out[w] == 0 && w_in[w] == 0) continue;
        int cw = cls[w];
        n_l[cw] += static_cast<int64_t>(w_out[w]);
        n_r[cw] += static_cast<int64_t>(w_in[w]);
        if (w_self[w]) n_cc[cw * K + cw] += static_cast<int64_t>(w_self[w]);
        for (const auto& nb : out_v[w]) {
            n_cc[cw * K + cls[nb.w]] += static_cast<int64_t>(nb.c);
        }
    }

    // Scratch arrays for aggregated neighbor counts by class
    std::vector<int64_t> wo_cls(K, 0), wi_cls(K, 0);
    std::vector<int> touched_o, touched_i;
    touched_o.reserve(K); touched_i.reserve(K);
    std::vector<uint8_t> mark_o(K, 0), mark_i(K, 0);

    // Move w out of c0, find best c1 in 0..K-1, move w into c1
    auto try_move = [&](uint32_t w, bool update_counts) -> bool {
        int c0 = cls[w];
        int64_t wl = static_cast<int64_t>(w_out[w]);
        int64_t wr = static_cast<int64_t>(w_in[w]);
        int64_t ws = static_cast<int64_t>(w_self[w]);
        if (wl == 0 && wr == 0) return false;

        touched_o.clear();
        touched_i.clear();
        for (const auto& nb : out_v[w]) {
            int cn = cls[nb.w];
            if (!mark_o[cn]) { mark_o[cn] = 1; touched_o.push_back(cn); }
            wo_cls[cn] += nb.c;
        }
        for (const auto& nb : in_v[w]) {
            int cn = cls[nb.w];
            if (!mark_i[cn]) { mark_i[cn] = 1; touched_i.push_back(cn); }
            wi_cls[cn] += nb.c;
        }

        // Remove w from c0
        n_l[c0] -= wl;
        n_r[c0] -= wr;
        if (ws) n_cc[c0 * K + c0] -= ws;
        for (int cn : touched_o) n_cc[c0 * K + cn] -= wo_cls[cn];
        for (int cn : touched_i) n_cc[cn * K + c0] -= wi_cls[cn];

        // Compute exact marginal delta of adding w to candidate class c!
        // Note: L(c) = -xlogx(n_l[c]) - xlogx(n_r[c]) + sum_d xlogx(n_cc[c,d]) + sum_d xlogx(n_cc[d,c]) - xlogx(n_cc[c,c])
        double best_delta = -1e300;
        int best_c = c0;
        for (int c = 0; c < K; ++c) {
            double delta =
                -(xlogx(static_cast<double>(n_l[c] + wl)) - xlogx(static_cast<double>(n_l[c])))
                -(xlogx(static_cast<double>(n_r[c] + wr)) - xlogx(static_cast<double>(n_r[c])));
            // Outgoing edges c -> cn (for cn != c)
            int64_t self_add = ws + wo_cls[c] + wi_cls[c];
            for (int cn : touched_o) {
                if (cn == c) continue;
                int64_t old_v = n_cc[c * K + cn];
                delta += xlogx(static_cast<double>(old_v + wo_cls[cn])) - xlogx(static_cast<double>(old_v));
            }
            for (int cn : touched_i) {
                if (cn == c) continue;
                int64_t old_v = n_cc[cn * K + c];
                delta += xlogx(static_cast<double>(old_v + wi_cls[cn])) - xlogx(static_cast<double>(old_v));
            }
            if (self_add > 0) {
                int64_t old_v = n_cc[c * K + c];
                delta += xlogx(static_cast<double>(old_v + self_add)) - xlogx(static_cast<double>(old_v));
            }
            if (delta > best_delta + (c == c0 ? 1e-12 : 1e-9)) {
                best_delta = delta;
                best_c = c;
            }
        }

        int put = update_counts ? best_c : c0;
        cls[w] = put;
        n_l[put] += wl;
        n_r[put] += wr;
        if (ws) n_cc[put * K + put] += ws;
        for (int cn : touched_o) { n_cc[put * K + cn] += wo_cls[cn]; wo_cls[cn] = 0; mark_o[cn] = 0; }
        for (int cn : touched_i) { n_cc[cn * K + put] += wi_cls[cn]; wi_cls[cn] = 0; mark_i[cn] = 0; }
        return best_c != c0;
    };

    auto eval_ll = [&]() -> double {
        double ll = 0.0;
        for (int c = 0; c < K; ++c) ll -= xlogx(static_cast<double>(n_l[c])) + xlogx(static_cast<double>(n_r[c]));
        for (int64_t x : n_cc) ll += xlogx(static_cast<double>(x));
        return ll;
    };

    // Main greedy exchange iterations (only optimize active_words, leaving UNK_ID fixed or moving too)
    std::vector<uint32_t> opt_words = active_words;
    // Actually allow words of freq>=min_freq (skip top 0? No, let BOS/EOS optimize or pin them? Pinning isn't needed!)
    double init_ll = eval_ll();
    std::cerr << std::fixed << std::setprecision(1) << "mkcls K=" << K << " active=" << opt_words.size()
              << "/" << V << " init_ll=" << init_ll << "\n";

    for (int it = 0; it < iters; ++it) {
        int moves = 0;
        // Alternate frequency-ordered and shuffled passes (fast convergence!)
        for (uint32_t w : opt_words) {
            if (try_move(w, true)) ++moves;
        }
        double ll = eval_ll();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << std::fixed << std::setprecision(1) << "[" << dt << "s] iter " << (it + 1)
                  << " moves=" << moves << " ll=" << ll << "\n";
        if (moves == 0) break;
    }

    // Also assign rare words (freq < min_freq) to their best single-shot class using true neighbor counts!
    std::vector<std::unordered_map<uint32_t, uint32_t>> r_out(V), r_in(V);
    for (const auto& s : sents) {
        uint32_t prev = BOS_ID;
        for (uint32_t cur : s) {
            if (is_rare[prev]) r_out[prev][cur]++;
            if (is_rare[cur]) r_in[cur][prev]++;
            prev = cur;
        }
        if (is_rare[prev]) r_out[prev][EOS_ID]++;
    }
    for (uint32_t w = 3; w < V; ++w) {
        if (!is_rare[w]) continue;
        // Score each class c by log P(c | prev) + log P(next | c)
        double best_sc = -1e300;
        int best_c = cls[UNK_ID];
        for (int c = 0; c < K; ++c) {
            double sc = 0.0;
            double nl = std::max(1.0, static_cast<double>(n_l[c]));
            double nr = std::max(1.0, static_cast<double>(n_r[c]));
            for (const auto& kv : r_out[w]) {
                int cn = cls[kv.first];
                sc += kv.second * std::log((n_cc[c * K + cn] + 0.5) / (nl + 0.5 * K));
            }
            for (const auto& kv : r_in[w]) {
                int cp = cls[kv.first];
                double nlp = std::max(1.0, static_cast<double>(n_l[cp]));
                sc += kv.second * std::log((n_cc[cp * K + c] + 0.5) / (nlp + 0.5 * K));
            }
            sc += 0.01 * std::log(nr); // mild smoothing
            if (sc > best_sc) { best_sc = sc; best_c = c; }
        }
        cls[w] = best_c;
    }

    std::ofstream ofs(out_path);
    for (uint32_t w = 0; w < V; ++w) {
        ofs << v.id2tok[w] << " " << cls[w] << "\n";
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "mkcls saved to " << out_path << " in " << dt << "s\n";
    return 0;
}
