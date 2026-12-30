#include "common.hpp"
#include <chrono>
#include <iomanip>
#include <omp.h>
#include <random>

using namespace smt;

static constexpr int MAX_N = 4;

struct SentRef {
    std::vector<std::string> toks;
    std::unordered_map<std::string, int> ngrams[MAX_N];
    int len = 0;
};

struct Hyp {
    std::string text;
    std::vector<float> feats;
    int len = 0;
    // Exact clipped n-gram match counts against reference!
    int matches[MAX_N] = {0, 0, 0, 0};
    int totals[MAX_N] = {0, 0, 0, 0};
};

static SentRef build_ref(const std::string& line) {
    SentRef r;
    split_ws(line, r.toks);
    r.len = static_cast<int>(r.toks.size());
    for (int n = 1; n <= MAX_N; ++n) {
        for (int i = 0; i + n <= r.len; ++i) {
            std::string g = r.toks[i];
            for (int k = 1; k < n; ++k) { g.push_back(' '); g += r.toks[i + k]; }
            r.ngrams[n - 1][g]++;
        }
    }
    return r;
}

static void score_hyp_stats(Hyp& h, const SentRef& ref) {
    std::vector<std::string> toks;
    split_ws(h.text, toks);
    h.len = static_cast<int>(toks.size());
    for (int n = 1; n <= MAX_N; ++n) {
        h.totals[n - 1] = std::max(0, h.len - n + 1);
        h.matches[n - 1] = 0;
        if (h.totals[n - 1] == 0) continue;
        std::unordered_map<std::string, int> hc;
        for (int i = 0; i + n <= h.len; ++i) {
            std::string g = toks[i];
            for (int k = 1; k < n; ++k) { g.push_back(' '); g += toks[i + k]; }
            hc[g]++;
        }
        int m = 0;
        for (const auto& kv : hc) {
            auto it = ref.ngrams[n - 1].find(kv.first);
            if (it != ref.ngrams[n - 1].end()) m += std::min(kv.second, it->second);
        }
        h.matches[n - 1] = m;
    }
}

struct BleuStats {
    int64_t m[4] = {0, 0, 0, 0};
    int64_t t[4] = {0, 0, 0, 0};
    int64_t hyp_len = 0;
    int64_t ref_len = 0;

    void add(const Hyp& h, int rlen) {
        for (int i = 0; i < 4; ++i) { m[i] += h.matches[i]; t[i] += h.totals[i]; }
        hyp_len += h.len;
        ref_len += rlen;
    }
    void sub(const Hyp& h, int rlen) {
        for (int i = 0; i < 4; ++i) { m[i] -= h.matches[i]; t[i] -= h.totals[i]; }
        hyp_len -= h.len;
        ref_len -= rlen;
    }
    double bleu() const {
        if (hyp_len <= 0) return 0.0;
        double log_p = 0.0;
        for (int i = 0; i < 4; ++i) {
            if (t[i] <= 0 || m[i] <= 0) return 0.0;
            log_p += std::log(static_cast<double>(m[i]) / static_cast<double>(t[i]));
        }
        double bp = (hyp_len >= ref_len) ? 1.0 : std::exp(1.0 - static_cast<double>(ref_len) / static_cast<double>(hyp_len));
        return 100.0 * bp * std::exp(0.25 * log_p);
    }
};

// Exact Och (2003) 1D upper-envelope line optimization along w(alpha) = w + alpha * d
// Returns (best_alpha, best_bleu).
static std::pair<double, double> line_opt(
    const std::vector<std::vector<Hyp>>& nbest,
    const std::vector<SentRef>& refs,
    const std::vector<double>& w,
    const std::vector<double>& d,
    double alpha_min, double alpha_max
) {
    struct Event {
        double alpha;
        int sid;
        int old_h;
        int new_h;
        bool operator<(const Event& o) const { return alpha < o.alpha; }
    };
    int S = static_cast<int>(nbest.size());
    int F = static_cast<int>(w.size());
    std::vector<int> cur_h(S, 0);
    std::vector<Event> events;
    events.reserve(S * 8);

    struct Line { double a, b; int idx; };
    std::vector<Line> lines;
    std::vector<Line> hull;
    std::vector<double> hull_x;

    for (int s = 0; s < S; ++s) {
        const auto& hyps = nbest[s];
        if (hyps.empty()) continue;
        lines.clear();
        lines.reserve(hyps.size());
        for (int k = 0; k < static_cast<int>(hyps.size()); ++k) {
            double a = 0.0, b = 0.0;
            const auto& fv = hyps[k].feats;
            for (int f = 0; f < F; ++f) {
                a += w[f] * fv[f];
                b += d[f] * fv[f];
            }
            lines.push_back({a, b, k});
        }
        // Sort by slope b ascending; for identical slopes keep largest intercept a
        std::sort(lines.begin(), lines.end(), [](const Line& x, const Line& y) {
            if (x.b != y.b) return x.b < y.b;
            return x.a > y.a;
        });
        hull.clear();
        hull_x.clear();
        for (const auto& ln : lines) {
            if (!hull.empty() && std::abs(ln.b - hull.back().b) < 1e-12) continue;
            while (!hull.empty()) {
                double x = (hull.back().a - ln.a) / (ln.b - hull.back().b);
                if (!hull_x.empty() && x <= hull_x.back() + 1e-12) {
                    hull.pop_back();
                    hull_x.pop_back();
                } else {
                    hull_x.push_back(x);
                    break;
                }
            }
            hull.push_back(ln);
        }
        // Clip hull to [alpha_min, alpha_max]
        size_t pos = 0;
        while (pos < hull_x.size() && hull_x[pos] <= alpha_min) ++pos;
        cur_h[s] = hull[pos].idx;
        for (size_t i = pos; i < hull_x.size() && hull_x[i] < alpha_max; ++i) {
            events.push_back({hull_x[i], s, hull[i].idx, hull[i + 1].idx});
        }
    }

    BleuStats bs;
    for (int s = 0; s < S; ++s) {
        if (!nbest[s].empty()) bs.add(nbest[s][cur_h[s]], refs[s].len);
    }
    std::sort(events.begin(), events.end());

    double best_bleu = bs.bleu();
    // Initial midpoint between alpha_min and first event (or 0.0 if 0 is in that interval)
    double cur_left = alpha_min;
    double best_alpha = (0.0 >= alpha_min && (events.empty() || 0.0 < events[0].alpha)) ? 0.0 : cur_left;

    size_t i = 0;
    while (i < events.size()) {
        double ax = events[i].alpha;
        // Apply all simultaneous events at ax
        while (i < events.size() && std::abs(events[i].alpha - ax) < 1e-12) {
            int s = events[i].sid;
            bs.sub(nbest[s][events[i].old_h], refs[s].len);
            bs.add(nbest[s][events[i].new_h], refs[s].len);
            ++i;
        }
        double right = (i < events.size()) ? events[i].alpha : alpha_max;
        double mid = 0.5 * (ax + right);
        double bl = bs.bleu();
        if (bl > best_bleu + 1e-9) {
            best_bleu = bl;
            best_alpha = mid;
        }
        cur_left = ax;
    }
    (void)cur_left;
    return {best_alpha, best_bleu};
}

static void normalize_l1(std::vector<double>& w) {
    double s = 0.0;
    for (double x : w) s += std::abs(x);
    if (s > 1e-12) for (double& x : w) x /= s;
}

static double eval_weights(const std::vector<std::vector<Hyp>>& nbest,
                           const std::vector<SentRef>& refs,
                           const std::vector<double>& w,
                           BleuStats* out_bs = nullptr) {
    BleuStats bs;
    int F = static_cast<int>(w.size());
    for (size_t s = 0; s < nbest.size(); ++s) {
        if (nbest[s].empty()) continue;
        int best_k = 0;
        double best_sc = -1e300;
        for (size_t k = 0; k < nbest[s].size(); ++k) {
            double sc = 0.0;
            for (int f = 0; f < F; ++f) sc += w[f] * nbest[s][k].feats[f];
            if (sc > best_sc) { best_sc = sc; best_k = static_cast<int>(k); }
        }
        bs.add(nbest[s][best_k], refs[s].len);
    }
    if (out_bs) *out_bs = bs;
    return bs.bleu();
}

int main(int argc, char** argv) {
    std::string ref_path, out_weights, init_weights_str, hyp_eval_path;
    std::vector<std::string> nbest_paths;
    int restarts = 12, rand_dirs = 10, max_passes = 5, seed = 42, threads = 4;
    std::string sign_str;
    double step_bound = 2.0;
    double min_lm_w = 0.02; // prevent degenerate zero LM weight during random restarts
    int eval_only = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--ref") ref_path = next();
        else if (a == "--nbest") nbest_paths.push_back(next());
        else if (a == "--out-weights") out_weights = next();
        else if (a == "--init") init_weights_str = next();
        else if (a == "--restarts") restarts = std::stoi(next());
        else if (a == "--rand-dirs") rand_dirs = std::stoi(next());
        else if (a == "--max-passes") max_passes = std::stoi(next());
        else if (a == "--bound") step_bound = std::stod(next());
        else if (a == "--min-lm-w") min_lm_w = std::stod(next());
        else if (a == "--seed") seed = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--signs") sign_str = next();
        else if (a == "--eval-hyp") { hyp_eval_path = next(); eval_only = 1; }
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }

    // Load refs
    std::vector<SentRef> refs;
    {
        std::ifstream ifs(ref_path);
        if (!ifs) { std::cerr << "Error opening ref: " << ref_path << "\n"; return 1; }
        std::string line;
        while (std::getline(ifs, line)) refs.push_back(build_ref(line));
    }
    int S = static_cast<int>(refs.size());

    if (eval_only) {
        std::ifstream ifs(hyp_eval_path);
        std::string line;
        BleuStats bs;
        int s = 0;
        while (std::getline(ifs, line) && s < S) {
            Hyp h;
            h.text = line;
            score_hyp_stats(h, refs[s]);
            bs.add(h, refs[s].len);
            ++s;
        }
        double bp = (bs.hyp_len >= bs.ref_len) ? 1.0 : std::exp(1.0 - (double)bs.ref_len / bs.hyp_len);
        std::cout << std::fixed << std::setprecision(4)
                  << "BLEU=" << bs.bleu()
                  << " P=" << 100.0 * bs.m[0] / std::max<int64_t>(1, bs.t[0])
                  << "/" << 100.0 * bs.m[1] / std::max<int64_t>(1, bs.t[1])
                  << "/" << 100.0 * bs.m[2] / std::max<int64_t>(1, bs.t[2])
                  << "/" << 100.0 * bs.m[3] / std::max<int64_t>(1, bs.t[3])
                  << " BP=" << bp << " ratio=" << (double)bs.hyp_len / std::max<int64_t>(1, bs.ref_len)
                  << " (" << bs.hyp_len << "/" << bs.ref_len << ")\n";
        return 0;
    }

    // Load & merge pooled n-best lists (deduplicated per sentence by text!)
    std::vector<std::vector<Hyp>> nbest(S);
    std::vector<std::unordered_map<std::string, bool>> seen(S);
    int F = 0;
    size_t total_hyps = 0;
    for (const auto& path : nbest_paths) {
        std::ifstream ifs(path);
        if (!ifs) { std::cerr << "Error opening nbest: " << path << "\n"; return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            size_t p1 = line.find(" ||| ");
            if (p1 == std::string::npos) continue;
            size_t p2 = line.find(" ||| ", p1 + 5);
            if (p2 == std::string::npos) continue;
            size_t p3 = line.find(" ||| ", p2 + 5);
            int sid = std::stoi(line.substr(0, p1));
            if (sid < 0 || sid >= S) continue;
            std::string hyp_txt = line.substr(p1 + 5, p2 - p1 - 5);
            if (seen[sid].count(hyp_txt)) continue;
            seen[sid][hyp_txt] = true;
            std::string feat_str = (p3 == std::string::npos) ? line.substr(p2 + 5) : line.substr(p2 + 5, p3 - p2 - 5);
            Hyp h;
            h.text = std::move(hyp_txt);
            std::stringstream ss(feat_str);
            float v;
            while (ss >> v) h.feats.push_back(v);
            if (F == 0) F = static_cast<int>(h.feats.size());
            if (static_cast<int>(h.feats.size()) != F) continue;
            score_hyp_stats(h, refs[sid]);
            nbest[sid].push_back(std::move(h));
            ++total_hyps;
        }
    }
    seen.clear();
    std::cerr << "Loaded " << total_hyps << " unique hyps across " << S << " sents, F=" << F << "\n";

    // Parse initial weights
    std::vector<double> w_init(F, 0.05);
    if (!init_weights_str.empty()) {
        std::stringstream ss(init_weights_str);
        std::string tok;
        int k = 0;
        while (std::getline(ss, tok, ',') && k < F) w_init[k++] = std::stod(tok);
        if (k < F) {
            std::stringstream ss2(init_weights_str);
            k = 0;
            while (ss2 >> tok && k < F) w_init[k++] = std::stod(tok);
        }
    }
    normalize_l1(w_init);

    // Compute oracle BLEU upper bound (just diagnostic!)
    {
        BleuStats init_bs;
        double ib = eval_weights(nbest, refs, w_init, &init_bs);
        std::cerr << std::fixed << std::setprecision(3) << "Initial BLEU on pooled n-best: " << ib
                  << " ratio=" << (double)init_bs.hyp_len / init_bs.ref_len << "\n";
    }

    // Sign constraints: +1 => w[f] >= 0, -1 => w[f] <= 0, 0 => free
    std::vector<int> signs(F, 0);
    if (!sign_str.empty()) {
        std::stringstream ss(sign_str);
        std::string tok;
        int k = 0;
        while (std::getline(ss, tok, ',') && k < F) signs[k++] = std::stoi(tok);
    }
    auto clamp_signs = [&](std::vector<double>& w) {
        if (w[0] < min_lm_w) w[0] = min_lm_w;
        for (int f = 0; f < F; ++f) {
            if (signs[f] > 0 && w[f] < 0.0) w[f] = 0.0;
            if (signs[f] < 0 && w[f] > 0.0) w[f] = 0.0;
        }
    };
    clamp_signs(w_init);
    normalize_l1(w_init);
    omp_set_num_threads(threads);
    std::vector<double> best_w = w_init;
    double best_score = eval_weights(nbest, refs, w_init);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int rs = 0; rs < restarts; ++rs) {
        std::mt19937_64 rng(seed + rs * 10007ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::uniform_real_distribution<double> ud(-0.5, 0.5);

        std::vector<double> w = w_init;
        if (rs > 0) {
            for (int f = 0; f < F; ++f) {
                double scale = std::max(0.02, std::abs(w_init[f]));
                w[f] = w_init[f] + ud(rng) * 2.0 * scale;
            }
            clamp_signs(w);
            normalize_l1(w);
        }
        double cur_score = eval_weights(nbest, refs, w);

        for (int pass = 0; pass < max_passes; ++pass) {
            double start_score = cur_score;
            std::vector<int> order(F);
            for (int f = 0; f < F; ++f) order[f] = f;
            std::shuffle(order.begin(), order.end(), rng);
            for (int f : order) {
                std::vector<double> d(F, 0.0);
                d[f] = 1.0;
                double lo = -step_bound, hi = step_bound;
                if (f == 0 && min_lm_w > 0.0) lo = std::max(lo, min_lm_w - w[0]);
                if (signs[f] > 0) lo = std::max(lo, -w[f]);
                if (signs[f] < 0) hi = std::min(hi, -w[f]);
                if (lo >= hi - 1e-9) continue;
                auto res = line_opt(nbest, refs, w, d, lo, hi);
                if (res.second > cur_score + 1e-6) {
                    w[f] += res.first;
                    cur_score = res.second;
                }
            }
            for (int rd = 0; rd < rand_dirs; ++rd) {
                std::vector<double> d(F);
                double norm = 0.0;
                for (int f = 0; f < F; ++f) {
                    d[f] = nd(rng) * std::max(0.02, std::abs(w[f]) + 0.015);
                    norm += d[f] * d[f];
                }
                norm = std::sqrt(std::max(1e-18, norm));
                for (int f = 0; f < F; ++f) d[f] /= norm;
                double lo = -step_bound, hi = step_bound;
                auto apply_lb = [&](int f, double lb) {
                    if (std::abs(d[f]) < 1e-9) return;
                    double b = (lb - w[f]) / d[f];
                    if (d[f] > 0) lo = std::max(lo, b);
                    else hi = std::min(hi, b);
                };
                auto apply_ub = [&](int f, double ub) {
                    if (std::abs(d[f]) < 1e-9) return;
                    double b = (ub - w[f]) / d[f];
                    if (d[f] > 0) hi = std::min(hi, b);
                    else lo = std::max(lo, b);
                };
                if (min_lm_w > 0.0) apply_lb(0, min_lm_w);
                for (int f = 0; f < F; ++f) {
                    if (signs[f] > 0) apply_lb(f, 0.0);
                    if (signs[f] < 0) apply_ub(f, 0.0);
                }
                if (lo >= hi - 1e-9) continue;
                auto res = line_opt(nbest, refs, w, d, lo, hi);
                if (res.second > cur_score + 1e-6) {
                    for (int f = 0; f < F; ++f) w[f] += res.first * d[f];
                    cur_score = res.second;
                }
            }
            clamp_signs(w);
            normalize_l1(w);
            if (cur_score - start_score < 1e-4) break;
        }
        #pragma omp critical
        {
            if (cur_score > best_score + 1e-6) {
                best_score = cur_score;
                best_w = w;
                std::cerr << std::fixed << std::setprecision(4) << "  restart " << rs << " NEW BEST BLEU=" << best_score << "\n";
            }
        }
    }

    BleuStats fbs;
    double fb = eval_weights(nbest, refs, best_w, &fbs);
    double bp = (fbs.hyp_len >= fbs.ref_len) ? 1.0 : std::exp(1.0 - (double)fbs.ref_len / fbs.hyp_len);
    std::cerr << std::fixed << std::setprecision(4)
              << "Final MERT BLEU=" << fb << " BP=" << bp
              << " ratio=" << (double)fbs.hyp_len / fbs.ref_len << "\n";
    std::cerr << "Weights:";
    for (int f = 0; f < F; ++f) std::cerr << " " << std::setprecision(5) << best_w[f];
    std::cerr << "\n";

    if (!out_weights.empty()) {
        std::ofstream ofs(out_weights);
        for (int f = 0; f < F; ++f) {
            if (f) ofs << " ";
            ofs << std::setprecision(8) << best_w[f];
        }
        ofs << "\n";
    }
    return 0;
}
