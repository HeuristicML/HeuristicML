#include "common.hpp"
#include <chrono>
#include <iomanip>
#include <random>
#include <unordered_set>

using namespace smt;

struct Cand {
    std::vector<float> feats;
    BleuStats stats;
    uint64_t str_hash = 0;
};

struct SentCands {
    std::vector<Cand> cands;
    std::unordered_set<std::string> seen;
};

int main(int argc, char** argv) {
    std::string ref_path, out_weights, init_weights_file, init_weights_str;
    std::vector<std::string> nbest_paths;
    int num_feats = 18;
    int lm_idx = 0;
    int wp_idx = 1;
    int pp_idx = 2;
    int de_pop = 40;
    int de_gens = 120;
    int rand_dirs = 60;
    int seed = 42;
    bool allow_neg_probs = false;
    bool fix_lm_one = true;
    int max_cands_per_sent = 800;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--ref") ref_path = next();
        else if (a == "--nbest") nbest_paths.push_back(next());
        else if (a == "--out") out_weights = next();
        else if (a == "--init_file") init_weights_file = next();
        else if (a == "--init") init_weights_str = next();
        else if (a == "--nfeats") num_feats = std::atoi(next());
        else if (a == "--lm_idx") lm_idx = std::atoi(next());
        else if (a == "--wp_idx") wp_idx = std::atoi(next());
        else if (a == "--pp_idx") pp_idx = std::atoi(next());
        else if (a == "--pop") de_pop = std::atoi(next());
        else if (a == "--gens") de_gens = std::atoi(next());
        else if (a == "--dirs") rand_dirs = std::atoi(next());
        else if (a == "--seed") seed = std::atoi(next());
        else if (a == "--allow_neg") allow_neg_probs = (std::atoi(next()) != 0);
        else if (a == "--fix_lm") fix_lm_one = (std::atoi(next()) != 0);
        else if (a == "--max_cands") max_cands_per_sent = std::atoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (ref_path.empty() || nbest_paths.empty() || out_weights.empty()) {
        std::cerr << "Usage: tune_de --ref REF --nbest F1 [--nbest F2 ...] --out W_FILE [opts]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Load references into a vocab (lowercased ASCII safe; dataset is already lowercased)
    Vocab v;
    std::vector<std::vector<uint32_t>> refs;
    {
        std::ifstream fr(ref_path);
        if (!fr) { std::cerr << "Cannot open ref: " << ref_path << "\n"; return 1; }
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(fr, line)) {
            split_ws(line, toks);
            std::vector<uint32_t> r;
            r.reserve(toks.size());
            for (const auto& w : toks) r.push_back(v.add(w));
            refs.push_back(std::move(r));
        }
    }
    size_t N = refs.size();
    std::vector<SentCands> data(N);

    uint64_t total_cands = 0;
    for (const auto& path : nbest_paths) {
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open nbest: " << path << "\n"; return 1; }
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(in, line)) {
            size_t p1 = line.find(" ||| ");
            if (p1 == std::string::npos) continue;
            size_t p2 = line.find(" ||| ", p1 + 5);
            if (p2 == std::string::npos) continue;
            size_t p3 = line.find(" ||| ", p2 + 5);
            int sid = std::atoi(line.substr(0, p1).c_str());
            if (sid < 0 || static_cast<size_t>(sid) >= N) continue;
            auto& sc = data[sid];
            if (static_cast<int>(sc.cands.size()) >= max_cands_per_sent) continue;
            std::string hyp_str = line.substr(p1 + 5, p2 - (p1 + 5));
            if (!sc.seen.insert(hyp_str).second) continue;

            std::string fstr = (p3 == std::string::npos) ? line.substr(p2 + 5) : line.substr(p2 + 5, p3 - (p2 + 5));
            std::stringstream ss(fstr);
            std::vector<float> fv(num_feats, 0.0f);
            for (int f = 0; f < num_feats; ++f) {
                if (!(ss >> fv[f])) break;
            }
            split_ws(hyp_str, toks);
            std::vector<uint32_t> hyp;
            hyp.reserve(toks.size());
            for (const auto& w : toks) hyp.push_back(v.add(w));

            Cand c;
            c.feats = std::move(fv);
            c.stats = compute_sent_bleu_stats(hyp, refs[sid]);
            sc.cands.push_back(std::move(c));
            ++total_cands;
        }
    }
    // Free seen strings to save memory
    for (auto& sc : data) sc.seen.clear();
    std::cerr << "[tune_de] Loaded N=" << N << " total_unique_cands=" << total_cands
              << " avg_cands=" << (static_cast<double>(total_cands) / std::max<size_t>(1, N))
              << " nfeats=" << num_feats << "\n";

    // Parse initial weights
    std::vector<double> init_w(num_feats, 0.1);
    if (!init_weights_file.empty()) {
        std::ifstream fi(init_weights_file);
        std::string line;
        std::getline(fi, line);
        std::stringstream ss(line);
        std::string tok;
        int i = 0;
        while (std::getline(ss, tok, ',') && i < num_feats) init_w[i++] = std::atof(tok.c_str());
    } else if (!init_weights_str.empty()) {
        std::stringstream ss(init_weights_str);
        std::string tok;
        int i = 0;
        while (std::getline(ss, tok, ',') && i < num_feats) init_w[i++] = std::atof(tok.c_str());
    }

    auto normalize_w = [&](std::vector<double>& w) {
        if (fix_lm_one) {
            double lm = std::max(1e-4, w[lm_idx]);
            for (int f = 0; f < num_feats; ++f) w[f] /= lm;
            w[lm_idx] = 1.0;
        } else {
            double norm = 0.0;
            for (int f = 0; f < num_feats; ++f) norm += w[f] * w[f];
            norm = std::sqrt(norm);
            if (norm > 1e-9) {
                for (int f = 0; f < num_feats; ++f) w[f] /= norm;
            }
        }
    };

    auto clamp_w = [&](std::vector<double>& w) {
        w[lm_idx] = std::max(0.05, w[lm_idx]);  // LM weight positive
        if (!allow_neg_probs) {
            for (int f = 0; f < num_feats; ++f) {
                if (f == lm_idx || f == wp_idx || f == pp_idx) continue;
                if (w[f] < 0.0) w[f] = 0.0;
            }
        }
        // Keep weights in sensible box
        for (int f = 0; f < num_feats; ++f) {
            w[f] = std::min(30.0, std::max(-30.0, w[f]));
        }
        normalize_w(w);
    };

    clamp_w(init_w);

    // Pack features & stats contiguously for blazing cache-local eval_bleu!
    std::vector<size_t> sent_off(N + 1, 0);
    for (size_t i = 0; i < N; ++i) sent_off[i + 1] = sent_off[i] + data[i].cands.size();
    size_t M_tot = sent_off[N];
    std::vector<float> flat_f(M_tot * num_feats);
    std::vector<BleuStats> flat_st(M_tot);
    for (size_t i = 0; i < N; ++i) {
        size_t o = sent_off[i];
        for (size_t j = 0; j < data[i].cands.size(); ++j) {
            std::memcpy(flat_f.data() + (o + j) * num_feats, data[i].cands[j].feats.data(), num_feats * sizeof(float));
            flat_st[o + j] = data[i].cands[j].stats;
        }
    }
    std::vector<float> wf(num_feats);
    auto eval_bleu = [&](const std::vector<double>& w) -> double {
        for (int f = 0; f < num_feats; ++f) wf[f] = static_cast<float>(w[f]);
        BleuStats tot;
        for (size_t i = 0; i < N; ++i) {
            size_t o0 = sent_off[i], o1 = sent_off[i + 1];
            if (o0 == o1) { tot.ref_len += refs[i].size(); continue; }
            size_t best_j = o0;
            float best_s = -1e30f;
            for (size_t j = o0; j < o1; ++j) {
                const float* fv = flat_f.data() + j * num_feats;
                float s = 0.0f;
                for (int f = 0; f < num_feats; ++f) s += wf[f] * fv[f];
                if (s > best_s) { best_s = s; best_j = j; }
            }
            tot.add(flat_st[best_j]);
        }
        return tot.bleu();
    };

    // Exact Och (2003) 1D piecewise-constant line maximization along arbitrary direction d (W + t * d)
    // Computes exact upper envelope of linear lines y_j(t) = a_j + t * b_j per sentence!
    auto exact_line_opt = [&](const std::vector<double>& base_w,
                              const std::vector<double>& dir,
                              double& out_best_t,
                              double& out_best_bleu) {
        struct Event {
            double t;
            uint32_t sent;
            uint32_t cand;
            bool operator<(const Event& o) const { return t < o.t; }
        };
        std::vector<Event> events;
        events.reserve(N * 6);
        std::vector<uint32_t> cur_cand(N, 0);
        BleuStats cur_tot;

        // Bound t so weights stay valid (LM > 0, prob weights >= 0 if !allow_neg_probs)
        double t_min = -5.0, t_max = 5.0;
        for (int f = 0; f < num_feats; ++f) {
            if (std::abs(dir[f]) < 1e-12) continue;
            if (f == lm_idx || (!allow_neg_probs && f != wp_idx && f != pp_idx)) {
                double lb = (f == lm_idx ? 0.05 : 0.0);
                double bound = (lb - base_w[f]) / dir[f];
                if (dir[f] > 0) t_min = std::max(t_min, bound);
                else t_max = std::min(t_max, bound);
            }
            double b1 = (-30.0 - base_w[f]) / dir[f];
            double b2 = (30.0 - base_w[f]) / dir[f];
            t_min = std::max(t_min, std::min(b1, b2));
            t_max = std::min(t_max, std::max(b1, b2));
        }
        if (t_min >= t_max) {
            out_best_t = 0.0;
            out_best_bleu = eval_bleu(base_w);
            return;
        }

        // Compute upper envelope per sentence in O(K log K) using monotone convex hull trick!
        struct Line {
            double a, b;  // a + b*t
            uint32_t idx;
            bool operator<(const Line& o) const {
                if (b != o.b) return b < o.b;
                return a > o.a;
            }
        };
        std::vector<Line> lines;
        std::vector<Line> hull;
        std::vector<double> hull_t;

        for (size_t i = 0; i < N; ++i) {
            const auto& cs = data[i].cands;
            if (cs.empty()) { cur_tot.ref_len += refs[i].size(); continue; }
            lines.clear();
            lines.reserve(cs.size());
            for (size_t j = 0; j < cs.size(); ++j) {
                const auto& fv = cs[j].feats;
                double a = 0.0, b = 0.0;
                for (int f = 0; f < num_feats; ++f) {
                    a += base_w[f] * fv[f];
                    b += dir[f] * fv[f];
                }
                lines.push_back({a, b, static_cast<uint32_t>(j)});
            }
            std::sort(lines.begin(), lines.end());
            hull.clear();
            hull_t.clear();
            for (const auto& ln : lines) {
                if (!hull.empty() && std::abs(ln.b - hull.back().b) < 1e-12) continue;
                while (!hull.empty()) {
                    double tx = (hull.back().a - ln.a) / (ln.b - hull.back().b);
                    if (hull_t.empty() || tx > hull_t.back()) {
                        hull.push_back(ln);
                        hull_t.push_back(tx);
                        break;
                    }
                    hull.pop_back();
                    hull_t.pop_back();
                }
                if (hull.empty()) {
                    hull.push_back(ln);
                }
            }
            // Find starting active hull line at t_min
            size_t start_h = 0;
            while (start_h + 1 < hull.size() && hull_t[start_h] <= t_min) ++start_h;
            cur_cand[i] = hull[start_h].idx;
            cur_tot.add(cs[cur_cand[i]].stats);
            for (size_t h = start_h; h + 1 < hull.size(); ++h) {
                double tx = hull_t[h];
                if (tx > t_max) break;
                events.push_back({tx, static_cast<uint32_t>(i), hull[h + 1].idx});
            }
        }

        std::sort(events.begin(), events.end());
        double best_bleu = cur_tot.bleu();
        double best_t = 0.0;
        // Check t=0 explicitly as fallback tie-breaker
        best_bleu = eval_bleu(base_w);

        size_t e = 0;
        while (e < events.size()) {
            double t_cur = events[e].t;
            while (e < events.size() && events[e].t <= t_cur + 1e-12) {
                uint32_t si = events[e].sent;
                uint32_t nj = events[e].cand;
                const auto& old_st = data[si].cands[cur_cand[si]].stats;
                const auto& new_st = data[si].cands[nj].stats;
                for (int k = 0; k < 4; ++k) {
                    cur_tot.match[k] = cur_tot.match[k] - old_st.match[k] + new_st.match[k];
                    cur_tot.total[k] = cur_tot.total[k] - old_st.total[k] + new_st.total[k];
                }
                cur_tot.hyp_len = cur_tot.hyp_len - old_st.hyp_len + new_st.hyp_len;
                cur_cand[si] = nj;
                ++e;
            }
            double t_next = (e < events.size()) ? events[e].t : t_max;
            double mid_t = 0.5 * (t_cur + t_next);
            if (mid_t < t_min || mid_t > t_max) continue;
            double b = cur_tot.bleu();
            if (b > best_bleu + 1e-9) {
                best_bleu = b;
                best_t = mid_t;
            }
        }
        out_best_t = best_t;
        out_best_bleu = best_bleu;
    };

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> gauss(0.0, 1.0);

    double init_bleu = eval_bleu(init_w);
    std::cerr << "[tune_de] init_bleu=" << std::setprecision(5) << init_bleu << "\n";

    // Stage 1: Differential Evolution (pure derivative-free population search!)
    std::vector<std::vector<double>> pop(de_pop, init_w);
    std::vector<double> fit(de_pop, init_bleu);
    for (int i = 1; i < de_pop; ++i) {
        for (int f = 0; f < num_feats; ++f) {
            if (fix_lm_one && f == 0) continue;
            double scale = (i < de_pop / 2) ? 0.35 : 0.85;
            pop[i][f] = init_w[f] + gauss(rng) * scale;
        }
        clamp_w(pop[i]);
        fit[i] = eval_bleu(pop[i]);
    }

    int best_idx = 0;
    for (int i = 1; i < de_pop; ++i) if (fit[i] > fit[best_idx]) best_idx = i;
    std::vector<double> best_w = pop[best_idx];
    double best_bleu = fit[best_idx];
    std::cerr << "[tune_de] after init pop best=" << best_bleu << "\n";

    // Keep track of which features are active (nonzero variance)
    std::vector<uint8_t> active(num_feats, 0);
    for (size_t i = 0; i < N; ++i) {
        for (const auto& c : data[i].cands) {
            for (int f = 0; f < num_feats; ++f) {
                if (std::abs(c.feats[f]) > 1e-9f) active[f] = 1;
            }
        }
    }

    for (int g = 0; g < de_gens; ++g) {
        for (int i = 0; i < de_pop; ++i) {
            int a, b, c;
            do { a = static_cast<int>(rng() % de_pop); } while (a == i);
            do { b = static_cast<int>(rng() % de_pop); } while (b == i || b == a);
            do { c = static_cast<int>(rng() % de_pop); } while (c == i || c == a || c == b);
            double F = 0.4 + 0.5 * u01(rng);
            double CR = 0.7;
            int jrand = static_cast<int>(rng() % num_feats);
            std::vector<double> trial = pop[i];
            for (int f = 0; f < num_feats; ++f) {
                if ((fix_lm_one && f == lm_idx) || !active[f]) continue;
                if (u01(rng) < CR || f == jrand) {
                    trial[f] = pop[a][f] + F * (pop[b][f] - pop[c][f]);
                }
            }
            clamp_w(trial);
            double tf = eval_bleu(trial);
            if (tf >= fit[i]) {
                pop[i] = std::move(trial);
                fit[i] = tf;
                if (tf > best_bleu) {
                    best_bleu = tf;
                    best_w = pop[i];
                }
            }
        }
    }
    std::cerr << "[tune_de] after DE(" << de_gens << " gens) best=" << best_bleu << "\n";

    // Stage 2: Random-Direction Exact Envelope Line Search (Och 2003, isotropic random directions, zero coordinate steps!)
    // Run from best_w (plus 2 random restarts from top DE individuals for extra robustness)
    std::vector<int> order_idx(de_pop);
    for (int i = 0; i < de_pop; ++i) order_idx[i] = i;
    std::sort(order_idx.begin(), order_idx.end(), [&](int a, int b) { return fit[a] > fit[b]; });

    int n_starts = std::min(3, de_pop);
    for (int st = 0; st < n_starts; ++st) {
        std::vector<double> cur = (st == 0) ? best_w : pop[order_idx[st]];
        double cur_b = eval_bleu(cur);
        for (int d_it = 0; d_it < rand_dirs; ++d_it) {
            std::vector<double> dir(num_feats, 0.0);
            double nrm = 0.0;
            for (int f = 0; f < num_feats; ++f) {
                if ((fix_lm_one && f == lm_idx) || !active[f]) continue;
                dir[f] = gauss(rng);
                nrm += dir[f] * dir[f];
            }
            nrm = std::sqrt(nrm);
            if (nrm < 1e-9) continue;
            for (int f = 0; f < num_feats; ++f) dir[f] /= nrm;
            double bt = 0.0, bb = cur_b;
            exact_line_opt(cur, dir, bt, bb);
            if (bb > cur_b + 1e-7) {
                std::vector<double> nw(num_feats);
                for (int f = 0; f < num_feats; ++f) nw[f] = cur[f] + bt * dir[f];
                clamp_w(nw);
                double vb = eval_bleu(nw);
                if (vb > cur_b + 1e-7) {
                    cur = std::move(nw);
                    cur_b = vb;
                }
            }
        }
        if (cur_b > best_bleu) {
            best_bleu = cur_b;
            best_w = cur;
        }
    }

    // Scale weights nicely so decoder scale (~0.5 LM) stays similar to default if fix_lm_one
    double scale_out = 1.0;
    if (fix_lm_one) scale_out = 0.5;
    std::ofstream out(out_weights);
    out << std::setprecision(7);
    for (int f = 0; f < num_feats; ++f) {
        if (f) out << ',';
        out << (best_w[f] * scale_out);
    }
    out << '\n';

    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[tune_de] FINAL best_bleu=" << std::setprecision(5) << best_bleu
              << " time=" << std::chrono::duration<double>(t1 - t0).count() << "s\n";
    std::cerr << "[tune_de] weights=";
    for (int f = 0; f < num_feats; ++f) {
        if (f) std::cerr << ',';
        std::cerr << std::setprecision(4) << (best_w[f] * scale_out);
    }
    std::cerr << "\n";
    return 0;
}
