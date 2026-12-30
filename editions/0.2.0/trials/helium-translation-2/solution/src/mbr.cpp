#include "common.hpp"
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <random>

using namespace smt;

// Tromble et al. (2008) Multi-System Linear Minimum Bayes Risk (MBR) Decoding
// Given M systems, each supplying a weighted n-best list with reranked score s_m(e) for sentence sid:
//   P_post(e | f) = sum_m alpha_m * [softmax_{e' in N_m} (beta_m * s_m(e'))]
// For each unique pooled candidate hypothesis e across union_m N_m:
//   G(e) = theta_0 * |e| + sum_{n=1}^4 theta_n * sum_{g in ngrams_n(e)} P_ngram(g)
// where P_ngram(g) = sum_{e' containing g} P_post(e' | f) (or expected clipped count: min(c_g(e), ...)!)
// Notice: using clipped-count expectation sum_{e'} P_post(e') * min(c_g(e), c_g(e')) is exact expected BLEU n-gram match,
// and standard binary/indicator Tromble uses sum_{g in unique ngrams(e)} P_post(g) (very fast & super strong!).
// Here we support BOTH (--mode expected_clip | binary).
// Hyperparameters (alpha_m, beta_m, theta_0..theta_4) are tuned strictly via zero-gradient discrete search
// (coordinate + random directions / Nelder-Mead) maximizing exact corpus BLEU-4 on tuning set!

struct MbrHyp {
    std::string text;
    std::vector<std::string> toks;
    int len = 0;
    // Per-system normalized score (for fast softmax recomputation during tuning!)
    // Stored as raw dot-product score in sys_scores[m] (or -1e30 if absent from system m)
    std::vector<double> sys_scores;
    std::vector<uint8_t> in_sys;
    // Pre-hashed n-grams (n=1..4) for blazing fast MBR expectation!
    std::vector<uint64_t> ng[4];
    // Clip matches against reference (for tuning eval only)
    int ref_m[4] = {0, 0, 0, 0};
    int ref_t[4] = {0, 0, 0, 0};
};

static inline uint64_t hash_str_span(const std::vector<std::string>& toks, int i, int n) {
    uint64_t h = n * 0x9e3779b97f4a7c15ULL;
    for (int k = 0; k < n; ++k) {
        for (unsigned char c : toks[i + k]) h = splitmix64(h ^ c);
        h = splitmix64(h ^ 0xFF);
    }
    return h;
}

static std::vector<double> load_weights_file(const std::string& p) {
    std::vector<double> w;
    std::ifstream ifs(p);
    if (!ifs) { std::cerr << "Error opening weights: " << p << "\n"; std::exit(1); }
    double x;
    while (ifs >> x) w.push_back(x);
    return w;
}

static double eval_corpus_bleu(const std::vector<int>& chosen,
                               const std::vector<std::vector<MbrHyp>>& pool,
                               const std::vector<int>& ref_lens,
                               double* out_bp = nullptr, double* out_rat = nullptr) {
    int64_t m[4] = {0, 0, 0, 0}, t[4] = {0, 0, 0, 0}, hl = 0, rl = 0;
    for (size_t s = 0; s < pool.size(); ++s) {
        if (pool[s].empty()) continue;
        const MbrHyp& h = pool[s][chosen[s]];
        for (int i = 0; i < 4; ++i) { m[i] += h.ref_m[i]; t[i] += h.ref_t[i]; }
        hl += h.len;
        rl += ref_lens[s];
    }
    if (hl <= 0) return 0.0;
    double lp = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (m[i] <= 0 || t[i] <= 0) return 0.0;
        lp += std::log(static_cast<double>(m[i]) / static_cast<double>(t[i]));
    }
    double bp = (hl >= rl) ? 1.0 : std::exp(1.0 - static_cast<double>(rl) / static_cast<double>(hl));
    if (out_bp) *out_bp = bp;
    if (out_rat) *out_rat = static_cast<double>(hl) / std::max<int64_t>(1, rl);
    return 100.0 * bp * std::exp(0.25 * lp);
}

static std::vector<int> decode_mbr(const std::vector<std::vector<MbrHyp>>& pool,
                                   int M,
                                   const std::vector<double>& alpha,
                                   const std::vector<double>& beta,
                                   const double theta[5],
                                   bool binary_ng,
                                   double bonus_1best = 0.0) {
    int S = static_cast<int>(pool.size());
    std::vector<int> chosen(S, 0);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int s = 0; s < S; ++s) {
        const auto& hyps = pool[s];
        int H = static_cast<int>(hyps.size());
        if (H <= 1) { chosen[s] = 0; continue; }

        // Compute pooled posterior P_post[h] = sum_m alpha[m] * softmax(beta[m] * sys_scores[h][m])
        std::vector<double> post(H, 0.0);
        double tot_alpha = 0.0;
        for (int m = 0; m < M; ++m) {
            if (alpha[m] <= 1e-9) continue;
            double mx = -1e300;
            bool any = false;
            for (int h = 0; h < H; ++h) {
                if (hyps[h].in_sys[m]) {
                    double v = beta[m] * hyps[h].sys_scores[m];
                    if (v > mx) mx = v;
                    any = true;
                }
            }
            if (!any) continue;
            tot_alpha += alpha[m];
            double z = 0.0;
            for (int h = 0; h < H; ++h) {
                if (hyps[h].in_sys[m]) z += std::exp(beta[m] * hyps[h].sys_scores[m] - mx);
            }
            double inv_z = alpha[m] / std::max(1e-300, z);
            for (int h = 0; h < H; ++h) {
                if (hyps[h].in_sys[m]) post[h] += std::exp(beta[m] * hyps[h].sys_scores[m] - mx) * inv_z;
            }
        }
        if (tot_alpha <= 1e-9) { chosen[s] = 0; continue; }
        double inv_ta = 1.0 / tot_alpha;
        for (int h = 0; h < H; ++h) post[h] *= inv_ta;

        // Accumulate posterior probabilities of each n-gram hash (n=1..4)
        // For binary_ng=true: P(g) = sum_{h: g in h} P_post[h] (each distinct g counted once per hyp).
        // For binary_ng=false: expected count E[c_g] = sum_h P_post[h] * c_g(h), scored via log/linear!
        std::unordered_map<uint64_t, double> ng_post[4];
        for (int n = 0; n < 4; ++n) ng_post[n].reserve(H * 2);

        for (int h = 0; h < H; ++h) {
            double ph = post[h];
            if (ph < 1e-6) continue;
            for (int n = 0; n < 4; ++n) {
                const auto& gv = hyps[h].ng[n];
                if (binary_ng) {
                    for (size_t i = 0; i < gv.size(); ++i) {
                        bool dup = false;
                        for (size_t j = 0; j < i; ++j) if (gv[j] == gv[i]) { dup = true; break; }
                        if (!dup) ng_post[n][gv[i]] += ph;
                    }
                } else {
                    for (uint64_t g : gv) ng_post[n][g] += ph;
                }
            }
        }

        // Pick hypothesis maximizing Tromble (2008) linear expected gain:
        //   theta[0] * len(e) + sum_{n=1..4} theta[n] * sum_{g in e} P_post(g) + bonus_1best * P_post(e)
        int best_h = 0;
        double best_g = -1e300;
        for (int h = 0; h < H; ++h) {
            // Optionally restrict candidate set to non-tiny posterior or all pooled
            double g = theta[0] * hyps[h].len + bonus_1best * post[h];
            for (int n = 0; n < 4; ++n) {
                double th = theta[n + 1];
                if (th == 0.0) continue;
                const auto& gv = hyps[h].ng[n];
                double sn = 0.0;
                for (size_t i = 0; i < gv.size(); ++i) {
                    if (binary_ng) {
                        bool dup = false;
                        for (size_t j = 0; j < i; ++j) if (gv[j] == gv[i]) { dup = true; break; }
                        if (dup) continue;
                    }
                    auto it = ng_post[n].find(gv[i]);
                    if (it != ng_post[n].end()) sn += std::min(1.0, it->second);
                }
                g += th * sn;
            }
            if (g > best_g) { best_g = g; best_h = h; }
        }
        chosen[s] = best_h;
    }
    return chosen;
}

int main(int argc, char** argv) {
    std::vector<std::string> sys_nbest, sys_weights;
    std::string ref_path, out_hyp, params_in, params_out;
    std::string mode = "binary"; // binary | exp
    int tune = 0, threads = 4, iters = 4, rand_steps = 80, seed = 42;
    double init_theta[5] = {-0.25, 0.20, 0.45, 0.70, 0.90};
    double init_beta_def = 0.5;
    double bonus_1best = 0.0;
    int max_hyps_per_sys = 200;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--sys") {
            std::string nb = next();
            std::string wf = next();
            sys_nbest.push_back(nb);
            sys_weights.push_back(wf);
        } else if (a == "--ref") ref_path = next();
        else if (a == "--out") out_hyp = next();
        else if (a == "--params-in") params_in = next();
        else if (a == "--params-out") params_out = next();
        else if (a == "--mode") mode = next();
        else if (a == "--tune") tune = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--rand-steps") rand_steps = std::stoi(next());
        else if (a == "--beta") init_beta_def = std::stod(next());
        else if (a == "--max-hyps") max_hyps_per_sys = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--seed") seed = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    int M = static_cast<int>(sys_nbest.size());
    assert(M >= 1);
    omp_set_num_threads(threads);

    // Load optional ref for evaluation/tuning
    std::vector<std::vector<std::string>> refs;
    std::vector<std::unordered_map<uint64_t, int>> ref_ng[4];
    std::vector<int> ref_lens;
    bool has_ref = !ref_path.empty();
    if (has_ref) {
        std::ifstream ifs(ref_path);
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> toks;
            split_ws(line, toks);
            ref_lens.push_back(static_cast<int>(toks.size()));
            for (int n = 0; n < 4; ++n) {
                std::unordered_map<uint64_t, int> mp;
                for (int i = 0; i + n + 1 <= static_cast<int>(toks.size()); ++i) {
                    mp[hash_str_span(toks, i, n + 1)]++;
                }
                ref_ng[n].push_back(std::move(mp));
            }
            refs.push_back(std::move(toks));
        }
    }

    // Determine sentence count from ref or max sid
    int S = has_ref ? static_cast<int>(refs.size()) : 0;
    std::vector<std::vector<std::pair<std::string, double>>> per_sys_raw(M);
    // Temporarily store sid->vector of (hyp, score)
    std::vector<std::vector<std::vector<std::pair<std::string, double>>>> sys_data(M);

    for (int m = 0; m < M; ++m) {
        auto w = load_weights_file(sys_weights[m]);
        int F = static_cast<int>(w.size());
        // Normalize weights by L1 for consistent beta scale across systems!
        double l1 = 0.0;
        for (double x : w) l1 += std::abs(x);
        if (l1 > 1e-12) for (double& x : w) x /= l1;

        std::ifstream ifs(sys_nbest[m]);
        if (!ifs) { std::cerr << "Error opening " << sys_nbest[m] << "\n"; return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            size_t p1 = line.find(" ||| ");
            if (p1 == std::string::npos) continue;
            size_t p2 = line.find(" ||| ", p1 + 5);
            if (p2 == std::string::npos) continue;
            size_t p3 = line.find(" ||| ", p2 + 5);
            int sid = std::stoi(line.substr(0, p1));
            if (sid + 1 > S && !has_ref) S = sid + 1;
            if (sid < 0 || (has_ref && sid >= S)) continue;
            if (static_cast<int>(sys_data[m].size()) <= sid) sys_data[m].resize(sid + 1);
            std::string hyp = line.substr(p1 + 5, p2 - p1 - 5);
            std::string fstr = (p3 == std::string::npos) ? line.substr(p2 + 5) : line.substr(p2 + 5, p3 - p2 - 5);
            std::stringstream ss(fstr);
            double sc = 0.0, v = 0.0; int k = 0;
            while (ss >> v && k < F) { sc += w[k] * v; ++k; }
            sys_data[m][sid].emplace_back(std::move(hyp), sc);
        }
        // Print 1-best BLEU of system m if ref available
        if (has_ref) {
            int64_t mm[4] = {0}, tt[4] = {0}, hl = 0, rl = 0;
            for (int s = 0; s < S; ++s) {
                if (s >= static_cast<int>(sys_data[m].size()) || sys_data[m][s].empty()) continue;
                auto& vec = sys_data[m][s];
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                if (static_cast<int>(vec.size()) > max_hyps_per_sys) vec.resize(max_hyps_per_sys);
                std::vector<std::string> ht; split_ws(vec[0].first, ht);
                hl += ht.size(); rl += ref_lens[s];
                for (int n = 0; n < 4; ++n) {
                    int cnt = std::max(0, static_cast<int>(ht.size()) - n);
                    tt[n] += cnt;
                    std::unordered_map<uint64_t, int> hc;
                    for (int i = 0; i < cnt; ++i) hc[hash_str_span(ht, i, n + 1)]++;
                    for (const auto& kv : hc) {
                        auto it = ref_ng[n][s].find(kv.first);
                        if (it != ref_ng[n][s].end()) mm[n] += std::min(kv.second, it->second);
                    }
                }
            }
            double bp = (hl >= rl) ? 1.0 : std::exp(1.0 - (double)rl / hl);
            double b = 100.0 * bp * std::exp(0.25 * (std::log((double)mm[0]/tt[0]) + std::log((double)mm[1]/tt[1]) + std::log((double)mm[2]/tt[2]) + std::log((double)mm[3]/tt[3])));
            std::cerr << std::fixed << std::setprecision(4) << "Sys " << m << " 1-best BLEU=" << b << " BP=" << bp << "\n";
        } else {
            for (auto& vec : sys_data[m]) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                if (static_cast<int>(vec.size()) > max_hyps_per_sys) vec.resize(max_hyps_per_sys);
            }
        }
    }

    // Pool unique candidates per sentence
    std::vector<std::vector<MbrHyp>> pool(S);
    uint64_t tot_pool = 0;
    for (int s = 0; s < S; ++s) {
        std::unordered_map<std::string, int> idx_map;
        for (int m = 0; m < M; ++m) {
            if (s >= static_cast<int>(sys_data[m].size())) continue;
            for (const auto& hs : sys_data[m][s]) {
                auto it = idx_map.find(hs.first);
                if (it == idx_map.end()) {
                    int id = static_cast<int>(pool[s].size());
                    idx_map[hs.first] = id;
                    MbrHyp mh;
                    mh.text = hs.first;
                    split_ws(mh.text, mh.toks);
                    mh.len = static_cast<int>(mh.toks.size());
                    mh.sys_scores.assign(M, -1e30);
                    mh.in_sys.assign(M, 0);
                    mh.sys_scores[m] = hs.second;
                    mh.in_sys[m] = 1;
                    for (int n = 0; n < 4; ++n) {
                        int cnt = std::max(0, mh.len - n);
                        mh.ng[n].reserve(cnt);
                        for (int i = 0; i < cnt; ++i) mh.ng[n].push_back(hash_str_span(mh.toks, i, n + 1));
                        if (has_ref) {
                            mh.ref_t[n] = cnt;
                            std::unordered_map<uint64_t, int> hc;
                            for (uint64_t g : mh.ng[n]) hc[g]++;
                            int mc = 0;
                            for (const auto& kv : hc) {
                                auto rit = ref_ng[n][s].find(kv.first);
                                if (rit != ref_ng[n][s].end()) mc += std::min(kv.second, rit->second);
                            }
                            mh.ref_m[n] = mc;
                        }
                    }
                    pool[s].push_back(std::move(mh));
                } else {
                    auto& mh = pool[s][it->second];
                    if (!mh.in_sys[m] || hs.second > mh.sys_scores[m]) {
                        mh.in_sys[m] = 1;
                        mh.sys_scores[m] = hs.second;
                    }
                }
            }
        }
        tot_pool += pool[s].size();
    }
    sys_data.clear();
    std::cerr << "Pooled " << tot_pool << " unique hyps across " << S << " sents (" << M << " systems)\n";

    std::vector<double> alpha(M, 1.0 / M);
    std::vector<double> beta(M, init_beta_def);
    double theta[5];
    for (int i = 0; i < 5; ++i) theta[i] = init_theta[i];

    // Check typical std of top-10 scores to auto-scale beta smoothly if not loaded!
    if (!params_in.empty()) {
        std::ifstream ifs(params_in);
        for (int m = 0; m < M; ++m) ifs >> alpha[m];
        for (int m = 0; m < M; ++m) ifs >> beta[m];
        for (int i = 0; i < 5; ++i) ifs >> theta[i];
        ifs >> bonus_1best;
    } else {
        // Auto-calibrate initial beta per system so score gap between rank 0 and rank 10 is ~2.0!
        for (int m = 0; m < M; ++m) {
            double sum_gap = 0.0; int cnt = 0;
            for (int s = 0; s < S; ++s) {
                std::vector<double> scs;
                for (const auto& h : pool[s]) if (h.in_sys[m]) scs.push_back(h.sys_scores[m]);
                if (scs.size() >= 11) {
                    std::sort(scs.rbegin(), scs.rend());
                    sum_gap += scs[0] - scs[10];
                    ++cnt;
                }
            }
            if (cnt > 0 && sum_gap > 1e-6) {
                beta[m] = 2.0 / (sum_gap / cnt);
                std::cerr << "Auto-calibrated beta[" << m << "] = " << beta[m] << "\n";
            }
        }
    }

    bool binary_ng = (mode == "binary");

    if (tune && has_ref) {
        auto eval_cfg = [&](const std::vector<double>& a, const std::vector<double>& b, const double th[5], double bon) {
            auto ch = decode_mbr(pool, M, a, b, th, binary_ng, bon);
            double bp = 0, rat = 0;
            double bl = eval_corpus_bleu(ch, pool, ref_lens, &bp, &rat);
            return std::make_tuple(bl, bp, rat);
        };
        auto [best_bl, best_bp, best_rat] = eval_cfg(alpha, beta, theta, bonus_1best);
        std::cerr << std::fixed << std::setprecision(4)
                  << "Init MBR BLEU=" << best_bl << " BP=" << best_bp << " ratio=" << best_rat << "\n";

        // Discrete coordinate grid search + random perturbations (zero gradients!)
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);

        for (int it = 0; it < iters; ++it) {
            double step_scale = (it == 0) ? 1.0 : (it == 1 ? 0.5 : 0.25);
            // 1. Optimize theta[0] (length penalty!) finely for BP
            for (double delta : {-0.15, -0.08, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04, 0.08, 0.15}) {
                double th[5]; for (int i = 0; i < 5; ++i) th[i] = theta[i];
                th[0] += delta * step_scale;
                auto [bl, bp, rat] = eval_cfg(alpha, beta, th, bonus_1best);
                if (bl > best_bl + 1e-6) { best_bl = bl; best_bp = bp; best_rat = rat; theta[0] = th[0]; }
            }
            // 2. Optimize theta[1..4]
            for (int k = 1; k <= 4; ++k) {
                for (double mult : {0.5, 0.75, 1.25, 1.5, 2.0}) {
                    double th[5]; for (int i = 0; i < 5; ++i) th[i] = theta[i];
                    th[k] = std::max(0.0, th[k] * (1.0 + (mult - 1.0) * step_scale));
                    auto [bl, bp, rat] = eval_cfg(alpha, beta, th, bonus_1best);
                    if (bl > best_bl + 1e-6) { best_bl = bl; best_bp = bp; best_rat = rat; theta[k] = th[k]; }
                }
            }
            // 3. Optimize beta[m] (sharpness) and alpha[m] (system weight)
            for (int m = 0; m < M; ++m) {
                for (double mult : {0.4, 0.65, 1.4, 2.0}) {
                    auto nb = beta;
                    nb[m] = std::clamp(nb[m] * (1.0 + (mult - 1.0) * step_scale), 0.1, 200.0);
                    auto [bl, bp, rat] = eval_cfg(alpha, nb, theta, bonus_1best);
                    if (bl > best_bl + 1e-6) { best_bl = bl; best_bp = bp; best_rat = rat; beta = nb; }
                }
                if (M > 1) {
                    for (double mult : {0.3, 0.6, 1.5, 2.2}) {
                        auto na = alpha;
                        na[m] = std::clamp(na[m] * (1.0 + (mult - 1.0) * step_scale), 0.01, 10.0);
                        auto [bl, bp, rat] = eval_cfg(na, beta, theta, bonus_1best);
                        if (bl > best_bl + 1e-6) { best_bl = bl; best_bp = bp; best_rat = rat; alpha = na; }
                    }
                }
            }
            // 4. Optimize bonus_1best
            for (double db : {0.0, 0.05, 0.15, 0.30, 0.60, 1.20}) {
                auto [bl, bp, rat] = eval_cfg(alpha, beta, theta, db);
                if (bl > best_bl + 1e-6) { best_bl = bl; best_bp = bp; best_rat = rat; bonus_1best = db; }
            }
            std::cerr << std::fixed << std::setprecision(4)
                      << "Iter " << (it + 1) << " BEST BLEU=" << best_bl
                      << " BP=" << best_bp << " ratio=" << best_rat << "\n";
        }
        // Random local search refinement
        for (int rs = 0; rs < rand_steps; ++rs) {
            auto na = alpha, nb = beta;
            double th[5]; for (int i = 0; i < 5; ++i) th[i] = theta[i];
            if (M > 1) for (int m = 0; m < M; ++m) na[m] = std::max(0.01, na[m] * std::exp(0.18 * nd(rng)));
            for (int m = 0; m < M; ++m) nb[m] = std::clamp(nb[m] * std::exp(0.20 * nd(rng)), 0.1, 200.0);
            th[0] += 0.04 * nd(rng);
            for (int k = 1; k <= 4; ++k) th[k] = std::max(0.0, th[k] * std::exp(0.18 * nd(rng)));
            double bon = std::max(0.0, bonus_1best + 0.1 * nd(rng));
            auto [bl, bp, rat] = eval_cfg(na, nb, th, bon);
            if (bl > best_bl + 1e-6) {
                best_bl = bl; best_bp = bp; best_rat = rat;
                alpha = na; beta = nb; bonus_1best = bon;
                for (int i = 0; i < 5; ++i) theta[i] = th[i];
                std::cerr << "  rand " << rs << " NEW BEST BLEU=" << best_bl << " BP=" << best_bp << "\n";
            }
        }
        if (!params_out.empty()) {
            std::ofstream ofs(params_out);
            for (int m = 0; m < M; ++m) ofs << std::setprecision(6) << alpha[m] << " ";
            for (int m = 0; m < M; ++m) ofs << std::setprecision(6) << beta[m] << " ";
            for (int i = 0; i < 5; ++i) ofs << std::setprecision(6) << theta[i] << " ";
            ofs << std::setprecision(6) << bonus_1best << "\n";
        }
    }

    auto chosen = decode_mbr(pool, M, alpha, beta, theta, binary_ng, bonus_1best);
    if (has_ref) {
        double bp = 0, rat = 0;
        double bl = eval_corpus_bleu(chosen, pool, ref_lens, &bp, &rat);
        std::cerr << std::fixed << std::setprecision(4)
                  << "FINAL MBR BLEU=" << bl << " BP=" << bp << " ratio=" << rat << "\n";
        std::cerr << "alpha:"; for (double x : alpha) std::cerr << " " << x;
        std::cerr << " | beta:"; for (double x : beta) std::cerr << " " << x;
        std::cerr << " | theta:"; for (double x : theta) std::cerr << " " << x;
        std::cerr << " | bonus=" << bonus_1best << "\n";
    }
    if (!out_hyp.empty()) {
        std::ofstream ofs(out_hyp);
        for (int s = 0; s < S; ++s) {
            if (pool[s].empty()) ofs << ".\n";
            else ofs << pool[s][chosen[s]].text << "\n";
        }
    }
    return 0;
}
