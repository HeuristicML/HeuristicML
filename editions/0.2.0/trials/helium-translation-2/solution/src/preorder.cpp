#include "common.hpp"
#include <chrono>
#include <iomanip>

using namespace smt;

// Tromble & Eisner (2009)-style purely data-driven pairwise precedence preordering!
// Zero hardcoded linguistics, zero gradients, zero neural networks.
// Learns smoothed empirical log-odds P(align(i) < align(j)) vs P(align(i) > align(j))
// strictly from word-aligned training bitext + unsupervised word classes (mkcls).

static constexpr int MAX_PAIR_DIST = 24;

static inline int dist_bin(int d) {
    if (d <= 1) return 0;
    if (d == 2) return 1;
    if (d <= 4) return 2;
    if (d <= 8) return 3;
    if (d <= 14) return 4;
    return 5;
}

static inline int rel_pos_bin(int p, int J) {
    if (J <= 1) return 0;
    int b = (p * 4) / J;
    return std::clamp(b, 0, 3);
}

struct Stat2 {
    uint32_t keep = 0; // a(i) < a(j)
    uint32_t swap = 0; // a(i) > a(j)
    inline void add(bool is_swap) { if (is_swap) ++swap; else ++keep; }
    inline double log_odds(double prior_keep, double alpha) const {
        double pk = static_cast<double>(keep) + alpha * prior_keep;
        double ps = static_cast<double>(swap) + alpha * (1.0 - prior_keep);
        return std::log(std::max(1e-6, pk) / std::max(1e-6, ps));
    }
};

struct PreorderModel {
    int n_cls = 64;
    double prior_keep = 0.85;
    std::unordered_map<uint64_t, Stat2> cc_d;    // (ci, cj, dbin)
    std::unordered_map<uint64_t, Stat2> cc;      // (ci, cj)
    std::unordered_map<uint64_t, Stat2> wc_i;    // (wi, cj, dbin) for frequent words
    std::unordered_map<uint64_t, Stat2> cw_j;    // (ci, wj, dbin)
    std::unordered_map<uint64_t, Stat2> ctx_l;   // (ci_prev, ci, cj)
    std::unordered_map<uint64_t, Stat2> ctx_r;   // (ci, cj, cj_next)
    std::unordered_map<uint64_t, Stat2> pos_j;   // (cj, relpos_j, dbin)
    std::vector<Stat2> cross_c;                  // [c] crossing barrier: when c lies strictly between i and j!
    std::unordered_map<std::string, uint32_t> tok2cls;
    std::unordered_map<std::string, uint32_t> freq_id; // 0 = rare, 1..K = top frequent words

    uint32_t get_cls(const std::string& w) const {
        auto it = tok2cls.find(w);
        return it == tok2cls.end() ? 0 : it->second;
    }
    uint32_t get_fid(const std::string& w) const {
        auto it = freq_id.find(w);
        return it == freq_id.end() ? 0 : it->second;
    }

    static inline uint64_t k3(uint32_t a, uint32_t b, uint32_t c) {
        return (static_cast<uint64_t>(a) << 32) | (static_cast<uint64_t>(b) << 12) | c;
    }
    static inline uint64_t k2(uint32_t a, uint32_t b) {
        return (static_cast<uint64_t>(a) << 20) | b;
    }

    // Return score W(i, j) > 0 preferring i before j, < 0 preferring j before i
    double score_pair(const std::vector<uint32_t>& cs, const std::vector<uint32_t>& fs, int J, int i, int j,
                      const std::vector<double>& cross_lo) const {
        int d = j - i;
        if (d <= 0 || d > MAX_PAIR_DIST) return 2.5; // keep distant pairs weakly monotone
        int db = dist_bin(d);
        uint32_t ci = cs[i], cj = cs[j];
        uint32_t fi = fs[i], fj = fs[j];
        double base = std::log(prior_keep / std::max(1e-6, 1.0 - prior_keep));

        // Hierarchical empirical log-odds centered around prior base:
        double lo = base;
        auto it_cc = cc.find(k2(ci, cj));
        double lo_cc = (it_cc != cc.end()) ? it_cc->second.log_odds(prior_keep, 10.0) : base;

        auto it_ccd = cc_d.find(k3(ci, cj, db));
        double lo_ccd = (it_ccd != cc_d.end()) ? it_ccd->second.log_odds(prior_keep, 12.0) : lo_cc;
        lo = 0.5 * lo_cc + 0.5 * lo_ccd;

        // Lexicalized overrides for frequent tokens (data-selected purely by frequency!)
        double lex_shift = 0.0; int nlex = 0;
        if (fi > 0) {
            auto it = wc_i.find(k3(fi, cj, db));
            if (it != wc_i.end() && it->second.keep + it->second.swap >= 15) {
                lex_shift += it->second.log_odds(prior_keep, 15.0) - lo_ccd;
                ++nlex;
            }
        }
        if (fj > 0) {
            auto it = cw_j.find(k3(ci, fj, db));
            if (it != cw_j.end() && it->second.keep + it->second.swap >= 15) {
                lex_shift += it->second.log_odds(prior_keep, 15.0) - lo_ccd;
                ++nlex;
            }
        }
        if (nlex > 0) lo += 0.6 * (lex_shift / nlex);

        // Local context adjustments (neighboring classes)
        uint32_t cip = (i > 0) ? cs[i - 1] : static_cast<uint32_t>(n_cls);
        uint32_t cjn = (j + 1 < J) ? cs[j + 1] : static_cast<uint32_t>(n_cls + 1);
        auto it_l = ctx_l.find(k3(cip, ci, cj));
        if (it_l != ctx_l.end() && it_l->second.keep + it_l->second.swap >= 20) {
            lo += 0.25 * (it_l->second.log_odds(prior_keep, 20.0) - lo_cc);
        }
        auto it_r = ctx_r.find(k3(ci, cj, cjn));
        if (it_r != ctx_r.end() && it_r->second.keep + it_r->second.swap >= 20) {
            lo += 0.25 * (it_r->second.log_odds(prior_keep, 20.0) - lo_cc);
        }
        auto it_pj = pos_j.find(k3(cj, rel_pos_bin(j, J), db));
        if (it_pj != pos_j.end() && it_pj->second.keep + it_pj->second.swap >= 20) {
            lo += 0.25 * (it_pj->second.log_odds(prior_keep, 20.0) - base);
        }

        // Crossing barrier: sum only the strongest barrier class inside (i, j)
        // (automatically discovers sentence-internal clause separators like commas/conjunctions!)
        double max_bar = 0.0;
        for (int k = i + 1; k < j; ++k) {
            double b = cross_lo[cs[k]] - base;
            if (b > max_bar) max_bar = b;
        }
        lo += 0.8 * max_bar;
        return lo;
    }

    std::vector<int> reorder(const std::vector<std::string>& toks, const std::vector<double>& cross_lo,
                             double mono_bias = 0.0, int* out_moved = nullptr) const {
        int J = static_cast<int>(toks.size());
        std::vector<int> perm(J);
        for (int i = 0; i < J; ++i) perm[i] = i;
        if (J <= 2 || J > 80) return perm;

        std::vector<uint32_t> cs(J), fs(J);
        for (int i = 0; i < J; ++i) { cs[i] = get_cls(toks[i]); fs[i] = get_fid(toks[i]); }

        // Precompute antisymmetric W[a * J + b] = score preferring original a before original b
        // Note: pair (a, b) with a < b has score_pair(a, b) + mono_bias; if > 0 prefers a before b!
        std::vector<float> W(static_cast<size_t>(J) * J, 0.0f);
        for (int i = 0; i < J; ++i) {
            for (int j = i + 1; j < J; ++j) {
                float w = static_cast<float>(score_pair(cs, fs, J, i, j, cross_lo) + mono_bias);
                W[i * J + j] = w;
                W[j * J + i] = -w;
            }
        }

        // Fast discrete local search: adjacent swaps, single-element relocations, short block swaps
        // Objective = sum_{p < q} W[perm[p] * J + perm[q]]
        bool improved = true;
        int iters = 0;
        while (improved && iters < 30) {
            improved = false;
            ++iters;
            // 1. Adjacent swaps
            for (int p = 0; p + 1 < J; ++p) {
                int a = perm[p], b = perm[p + 1];
                if (W[b * J + a] > 0.0f) {
                    std::swap(perm[p], perm[p + 1]);
                    improved = true;
                }
            }
            // 2. Single-token move (crucial for German verb-final leaping 5..20 words left/right!)
            for (int p = 0; p < J; ++p) {
                int x = perm[p];
                float best_gain = 0.0f;
                int best_q = p;
                // Moving left: crossing perm[q..p-1]
                float gain = 0.0f;
                for (int q = p - 1; q >= std::max(0, p - MAX_PAIR_DIST); --q) {
                    gain += 2.0f * W[x * J + perm[q]];
                    if (gain > best_gain + 1e-4f) { best_gain = gain; best_q = q; }
                }
                // Moving right: crossing perm[p+1..q]
                gain = 0.0f;
                for (int q = p + 1; q < std::min(J, p + MAX_PAIR_DIST + 1); ++q) {
                    gain += 2.0f * W[perm[q] * J + x];
                    if (gain > best_gain + 1e-4f) { best_gain = gain; best_q = q; }
                }
                if (best_q != p) {
                    if (best_q < p) {
                        for (int k = p; k > best_q; --k) perm[k] = perm[k - 1];
                    } else {
                        for (int k = p; k < best_q; ++k) perm[k] = perm[k + 1];
                    }
                    perm[best_q] = x;
                    improved = true;
                }
            }
        }
        if (out_moved) {
            int mv = 0;
            for (int i = 0; i < J; ++i) if (perm[i] != i) ++mv;
            *out_moved = mv;
        }
        return perm;
    }
};

int main(int argc, char** argv) {
    std::string train_src, train_align, src_cls_path;
    std::vector<std::string> app_in, app_out;
    int top_lex = 400;
    double mono_bias = 0.35; // mild conservatism to avoid noisy over-reordering!
    int eval_holdout = 5000;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--train-src") train_src = next();
        else if (a == "--train-align") train_align = next();
        else if (a == "--src-cls") src_cls_path = next();
        else if (a == "--in") app_in.push_back(next());
        else if (a == "--out") app_out.push_back(next());
        else if (a == "--top-lex") top_lex = std::stoi(next());
        else if (a == "--mono-bias") mono_bias = std::stod(next());
        else if (a == "--eval-holdout") eval_holdout = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    auto t0 = std::chrono::steady_clock::now();
    PreorderModel pm;

    // Load classes
    {
        std::ifstream ifs(src_cls_path);
        if (!ifs) { std::cerr << "Error opening cls: " << src_cls_path << "\n"; return 1; }
        std::string tok; int c; int mx = 0;
        while (ifs >> tok >> c) {
            pm.tok2cls[tok] = static_cast<uint32_t>(c);
            if (c + 1 > mx) mx = c + 1;
        }
        pm.n_cls = mx;
    }
    pm.cross_c.resize(pm.n_cls + 2);

    // Load training source & find top_lex most frequent words
    std::vector<std::vector<std::string>> sents;
    std::unordered_map<std::string, uint64_t> wfreq;
    {
        std::ifstream ifs(train_src);
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> toks;
            split_ws(line, toks);
            for (const auto& t : toks) wfreq[t]++;
            sents.push_back(std::move(toks));
        }
    }
    {
        std::vector<std::pair<uint64_t, std::string>> vf;
        vf.reserve(wfreq.size());
        for (const auto& kv : wfreq) vf.emplace_back(kv.second, kv.first);
        std::sort(vf.begin(), vf.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < std::min<int>(top_lex, vf.size()); ++i) {
            pm.freq_id[vf[i].second] = static_cast<uint32_t>(i + 1);
        }
    }
    auto aligns = read_alignments(train_align);
    size_t N = std::min(sents.size(), aligns.size());
    size_t N_tr = (eval_holdout > 0 && static_cast<int>(N) > eval_holdout * 2) ? (N - eval_holdout) : N;

    uint64_t tot_keep = 0, tot_swap = 0;
    std::vector<uint32_t> cs, fs;
    std::vector<float> avg_t;
    std::vector<int> cnt_t;

    for (size_t s = 0; s < N_tr; ++s) {
        const auto& toks = sents[s];
        const auto& al = aligns[s];
        int J = static_cast<int>(toks.size());
        if (J < 2 || J > 80) continue;

        avg_t.assign(J, 0.0f); cnt_t.assign(J, 0);
        for (const auto& p : al) {
            if (p.s < J) { avg_t[p.s] += p.t; cnt_t[p.s]++; }
        }
        for (int i = 0; i < J; ++i) if (cnt_t[i] > 0) avg_t[i] /= cnt_t[i];

        cs.resize(J); fs.resize(J);
        for (int i = 0; i < J; ++i) { cs[i] = pm.get_cls(toks[i]); fs[i] = pm.get_fid(toks[i]); }

        for (int i = 0; i < J; ++i) {
            if (!cnt_t[i]) continue;
            uint32_t ci = cs[i], fi = fs[i];
            uint32_t cip = (i > 0) ? cs[i - 1] : static_cast<uint32_t>(pm.n_cls);
            int jlim = std::min(J, i + MAX_PAIR_DIST + 1);
            for (int j = i + 1; j < jlim; ++j) {
                if (!cnt_t[j] || avg_t[i] == avg_t[j]) continue;
                bool sw = (avg_t[i] > avg_t[j]);
                if (sw) ++tot_swap; else ++tot_keep;
                int db = dist_bin(j - i);
                uint32_t cj = cs[j], fj = fs[j];
                uint32_t cjn = (j + 1 < J) ? cs[j + 1] : static_cast<uint32_t>(pm.n_cls + 1);

                pm.cc[PreorderModel::k2(ci, cj)].add(sw);
                pm.cc_d[PreorderModel::k3(ci, cj, db)].add(sw);
                if (fi > 0) pm.wc_i[PreorderModel::k3(fi, cj, db)].add(sw);
                if (fj > 0) pm.cw_j[PreorderModel::k3(ci, fj, db)].add(sw);
                pm.ctx_l[PreorderModel::k3(cip, ci, cj)].add(sw);
                pm.ctx_r[PreorderModel::k3(ci, cj, cjn)].add(sw);
                pm.pos_j[PreorderModel::k3(cj, rel_pos_bin(j, J), db)].add(sw);
                for (int k = i + 1; k < j; ++k) pm.cross_c[cs[k]].add(sw);
            }
        }
    }
    pm.prior_keep = static_cast<double>(tot_keep) / std::max<uint64_t>(1, tot_keep + tot_swap);
    std::vector<double> cross_lo(pm.n_cls + 2, 0.0);
    for (int c = 0; c < pm.n_cls; ++c) cross_lo[c] = pm.cross_c[c].log_odds(pm.prior_keep, 20.0);

    std::cerr << std::fixed << std::setprecision(4)
              << "Trained preorder on " << N_tr << " sents: prior_keep=" << pm.prior_keep
              << " (swap_rate=" << (1.0 - pm.prior_keep) << ") in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    // Evaluate Kendall's tau / inversion count reduction on held-out slice of train!
    if (N_tr < N) {
        uint64_t inv_before = 0, inv_after = 0, tot_pairs = 0;
        for (size_t s = N_tr; s < N; ++s) {
            const auto& toks = sents[s];
            const auto& al = aligns[s];
            int J = static_cast<int>(toks.size());
            if (J < 2 || J > 80) continue;
            avg_t.assign(J, 0.0f); cnt_t.assign(J, 0);
            for (const auto& p : al) if (p.s < J) { avg_t[p.s] += p.t; cnt_t[p.s]++; }
            for (int i = 0; i < J; ++i) if (cnt_t[i] > 0) avg_t[i] /= cnt_t[i];
            auto perm = pm.reorder(toks, cross_lo, mono_bias);
            for (int p = 0; p < J; ++p) {
                int a = perm[p];
                for (int q = p + 1; q < J; ++q) {
                    int b = perm[q];
                    if (cnt_t[a] && cnt_t[b] && avg_t[a] != avg_t[b]) {
                        ++tot_pairs;
                        if (avg_t[a] > avg_t[b]) ++inv_after;
                    }
                }
            }
            for (int i = 0; i < J; ++i) {
                for (int j = i + 1; j < J; ++j) {
                    if (cnt_t[i] && cnt_t[j] && avg_t[i] != avg_t[j] && avg_t[i] > avg_t[j]) ++inv_before;
                }
            }
        }
        std::cerr << std::fixed << std::setprecision(2)
                  << "Holdout inversions: BEFORE=" << inv_before << " (" << (100.0 * inv_before / std::max<uint64_t>(1, tot_pairs)) << "%) "
                  << "AFTER=" << inv_after << " (" << (100.0 * inv_after / std::max<uint64_t>(1, tot_pairs)) << "%) "
                  << "reduction=" << (100.0 * (1.0 - (double)inv_after / std::max<uint64_t>(1, inv_before))) << "%\n";
    }

    // Apply preordering to all --in / --out files
    for (size_t f = 0; f < app_in.size(); ++f) {
        std::ifstream ifs(app_in[f]);
        std::ofstream ofs(app_out[f]);
        std::string line;
        std::vector<std::string> toks;
        uint64_t ns = 0, n_chg = 0, n_tok_mv = 0, n_tok = 0;
        while (std::getline(ifs, line)) {
            split_ws(line, toks);
            int mv = 0;
            auto perm = pm.reorder(toks, cross_lo, mono_bias, &mv);
            if (mv > 0) ++n_chg;
            n_tok_mv += mv; n_tok += toks.size(); ++ns;
            for (size_t i = 0; i < perm.size(); ++i) {
                if (i) ofs << ' ';
                ofs << toks[perm[i]];
            }
            ofs << '\n';
        }
        std::cerr << "Preordered " << app_in[f] << ": sents_changed=" << n_chg << "/" << ns
                  << " (" << std::fixed << std::setprecision(1) << (100.0 * n_chg / std::max<uint64_t>(1, ns))
                  << "%) toks_moved=" << (100.0 * n_tok_mv / std::max<uint64_t>(1, n_tok)) << "%\n";
    }
    return 0;
}
