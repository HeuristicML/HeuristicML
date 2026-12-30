#include "lm_mkn.hpp"
#include <chrono>
#include <iomanip>

using namespace smt;

static constexpr int NUM_SYS = 4;
static constexpr int NUM_PFEATS = 30;
//  0..3: log(P_sys(h) + 1e-4) for sys 0..3
//  4..7: 1/(rank+1) for sys 0..3
//  8: wp (|h|)
//  9: lm6
// 10: lm6_rev
// 11: c64_8
// 12: c64_8_rev
// 13: c128_7
// 14: c128_7_rev
// 15: c512_7
// 16: c512_7_rev
// 17: agree_ibm1_ef
// 18: agree_ibm1_fe
// 19: fp20_ibm1_ef
// 20: fp20_ibm1_fe
// 21: len_ratio_sq
// 22: punct_diff
// 23: digit_diff
// 24: ngram_rep
// 25: mbr_sent_bleu (cross-system posterior)
// 26..29: mbr expected 1..4-gram log-ratio? No, linear expected precision [0..1]*10!

static float score_lm_sent(const MKNLM& lm, const std::vector<std::string>& toks,
                           bool rev, const std::unordered_map<std::string, std::string>* cmp) {
    LMState st = lm.bos_state();
    float sum = 0.0f;
    int n = static_cast<int>(toks.size());
    for (int i = 0; i < n; ++i) {
        const std::string& w = toks[rev ? (n - 1 - i) : i];
        uint32_t id = 0;
        if (cmp) {
            auto it = cmp->find(w);
            id = lm.word_id(it == cmp->end() ? "C0" : it->second);
        } else {
            id = lm.word_id(w);
        }
        LMState nst;
        sum += lm.score_step(st, id, nst);
        st = nst;
    }
    LMState nst;
    sum += lm.score_step(st, Vocab::EOS, nst);
    return sum;
}

struct SparseLex {
    Vocab cv, pv;
    U64Map<float> map;
    bool loaded = false;
    void load(const std::string& path) {
        if (path.empty()) return;
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open lex: " << path << "\n"; std::exit(1); }
        std::string pw, cw; float pr;
        map.init(1 << 22);
        while (in >> pw >> cw >> pr) {
            uint32_t cid = (cw == "NULL") ? 0u : (cv.add(cw) + 1u);
            uint32_t pid = (pw == "NULL") ? 0u : (pv.add(pw) + 1u);
            map.get_or_insert((static_cast<uint64_t>(cid) << 32) | pid) = pr;
        }
        loaded = true;
    }
    float score_ibm1(const std::vector<std::string>& src, const std::vector<std::string>& tgt) const {
        if (!loaded || src.empty() || tgt.empty()) return 0.0f;
        std::vector<uint32_t> cids; cids.reserve(src.size());
        for (const auto& w : src) {
            uint32_t id = cv.get(w);
            cids.push_back(id == Vocab::UNK ? 0u : (id + 1u));
        }
        float p_null = 0.15f, w_s = (1.0f - p_null) / static_cast<float>(src.size()), tot = 0.0f;
        for (const auto& e : tgt) {
            uint32_t id = pv.get(e);
            if (id == Vocab::UNK) { tot += -11.5f; continue; }
            uint32_t pid = id + 1u;
            const float* pn = map.find(static_cast<uint64_t>(pid));
            float sum = p_null * (pn ? *pn : 1e-6f);
            for (uint32_t cid : cids) {
                if (cid == 0u) continue;
                const float* p = map.find((static_cast<uint64_t>(cid) << 32) | pid);
                if (p) sum += w_s * (*p);
            }
            tot += std::log(std::max(sum, 1e-6f));
        }
        return tot;
    }
};

static bool is_punct_tok(const std::string& w) {
    for (unsigned char ch : w) if (std::isalnum(ch)) return false;
    return true;
}
static bool has_digit_tok(const std::string& w) {
    for (unsigned char ch : w) if (std::isdigit(ch)) return true;
    return false;
}
static float calc_ngram_rep(const std::vector<std::string>& toks) {
    int n = static_cast<int>(toks.size());
    float rep = 0.0f;
    if (n >= 4) {
        std::unordered_map<std::string, int> bi;
        for (int i = 0; i + 1 < n; ++i) if (++bi[toks[i] + " " + toks[i + 1]] > 1) rep += 1.0f;
    }
    if (n >= 6) {
        std::unordered_map<std::string, int> tri;
        for (int i = 0; i + 2 < n; ++i) if (++tri[toks[i] + " " + toks[i + 1] + " " + toks[i + 2]] > 1) rep += 2.0f;
    }
    return -rep;
}

int main(int argc, char** argv) {
    std::string src_p, out_p;
    std::string nb_p[NUM_SYS];
    std::string lm6_p, lm6_rev_p;
    std::string c64_m, c64_l, c64_r;
    std::string c128_m, c128_l, c128_r;
    std::string c512_m, c512_l, c512_r;
    std::string ag_ef, ag_fe, fp_ef, fp_fe;
    double len_ratio = 1.056;
    double sys_alpha[NUM_SYS] = {0.4, 0.4, 0.4, 0.4};
    double sys_w[NUM_SYS] = {0.35, 0.25, 0.25, 0.15};
    int max_per_sys = 80;
    int max_pool = 220;
    int num_threads = get_num_threads(4);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--src") src_p = next();
        else if (a == "--out") out_p = next();
        else if (a == "--nb0") nb_p[0] = next();
        else if (a == "--nb1") nb_p[1] = next();
        else if (a == "--nb2") nb_p[2] = next();
        else if (a == "--nb3") nb_p[3] = next();
        else if (a == "--lm6") lm6_p = next();
        else if (a == "--lm6_rev") lm6_rev_p = next();
        else if (a == "--c64_map") c64_m = next();
        else if (a == "--c64_lm") c64_l = next();
        else if (a == "--c64_rev") c64_r = next();
        else if (a == "--c128_map") c128_m = next();
        else if (a == "--c128_lm") c128_l = next();
        else if (a == "--c128_rev") c128_r = next();
        else if (a == "--c512_map") c512_m = next();
        else if (a == "--c512_lm") c512_l = next();
        else if (a == "--c512_rev") c512_r = next();
        else if (a == "--ag_ef") ag_ef = next();
        else if (a == "--ag_fe") ag_fe = next();
        else if (a == "--fp_ef") fp_ef = next();
        else if (a == "--fp_fe") fp_fe = next();
        else if (a == "--max_per_sys") max_per_sys = std::atoi(next());
        else if (a == "--max_pool") max_pool = std::atoi(next());
        else if (a == "--len_ratio") len_ratio = std::atof(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<std::string>> srcs;
    {
        std::ifstream fs(src_p);
        std::string line; std::vector<std::string> t;
        while (std::getline(fs, line)) { split_ws(line, t); srcs.push_back(t); }
    }
    size_t N = srcs.size();

    struct Cand {
        std::string str;
        std::vector<std::string> toks;
        float sys_p[NUM_SYS] = {0, 0, 0, 0};
        float sys_rr[NUM_SYS] = {0, 0, 0, 0};  // 1/(rank+1)
        float pool_p = 0.0f;
        float feats[NUM_PFEATS] = {};
    };
    std::vector<std::vector<Cand>> pool(N);

    // Load all systems, compute per-system softmax posteriors, merge into pool!
    std::vector<std::unordered_map<std::string, int>> str2idx(N);
    for (int sys = 0; sys < NUM_SYS; ++sys) {
        if (nb_p[sys].empty()) continue;
        std::vector<std::vector<std::pair<std::string, float>>> raw(N);
        std::ifstream in(nb_p[sys]);
        std::string line;
        while (std::getline(in, line)) {
            size_t p1 = line.find(" ||| ");
            if (p1 == std::string::npos) continue;
            size_t p2 = line.find(" ||| ", p1 + 5);
            if (p2 == std::string::npos) continue;
            size_t p3 = line.find(" ||| ", p2 + 5);
            int sid = std::atoi(line.substr(0, p1).c_str());
            if (sid < 0 || static_cast<size_t>(sid) >= N) continue;
            if (static_cast<int>(raw[sid].size()) >= max_per_sys) continue;
            std::string h = line.substr(p1 + 5, p2 - (p1 + 5));
            float sc = (p3 == std::string::npos) ? 0.0f : std::strtof(line.substr(p3 + 5).c_str(), nullptr);
            raw[sid].emplace_back(std::move(h), sc);
        }
        for (size_t s = 0; s < N; ++s) {
            const auto& rv = raw[s];
            if (rv.empty()) continue;
            float max_s = -1e30f;
            for (const auto& pr : rv) if (pr.second > max_s) max_s = pr.second;
            double z = 0.0;
            for (const auto& pr : rv) z += std::exp(sys_alpha[sys] * (pr.second - max_s));
            for (size_t r = 0; r < rv.size(); ++r) {
                float prob = static_cast<float>(std::exp(sys_alpha[sys] * (rv[r].second - max_s)) / z);
                auto& sm = str2idx[s];
                auto it = sm.find(rv[r].first);
                if (it == sm.end()) {
                    int idx = static_cast<int>(pool[s].size());
                    Cand c;
                    c.str = rv[r].first;
                    split_ws(c.str, c.toks);
                    c.sys_p[sys] = prob;
                    c.sys_rr[sys] = 1.0f / static_cast<float>(r + 1);
                    pool[s].push_back(std::move(c));
                    sm.emplace(pool[s].back().str, idx);
                } else {
                    auto& c = pool[s][it->second];
                    if (prob > c.sys_p[sys]) c.sys_p[sys] = prob;
                    float rr = 1.0f / static_cast<float>(r + 1);
                    if (rr > c.sys_rr[sys]) c.sys_rr[sys] = rr;
                }
            }
        }
        std::cerr << "[pool] Loaded sys " << sys << " from " << nb_p[sys] << "\n";
    }
    str2idx.clear();

    // Compute combined pool_p and trim to max_pool descending by pool_p
    uint64_t tot_c = 0;
    for (size_t s = 0; s < N; ++s) {
        auto& pv = pool[s];
        for (auto& c : pv) {
            double pp = 0.0;
            for (int sys = 0; sys < NUM_SYS; ++sys) pp += sys_w[sys] * c.sys_p[sys];
            c.pool_p = static_cast<float>(pp);
        }
        if (static_cast<int>(pv.size()) > max_pool) {
            std::partial_sort(pv.begin(), pv.begin() + max_pool, pv.end(),
                              [](const Cand& a, const Cand& b) { return a.pool_p > b.pool_p; });
            pv.resize(max_pool);
        } else {
            std::sort(pv.begin(), pv.end(), [](const Cand& a, const Cand& b) { return a.pool_p > b.pool_p; });
        }
        // Renormalize pool_p
        double z = 0.0;
        for (const auto& c : pv) z += c.pool_p;
        if (z > 0.0) for (auto& c : pv) c.pool_p = static_cast<float>(c.pool_p / z);
        for (auto& c : pv) {
            for (int sys = 0; sys < NUM_SYS; ++sys) {
                c.feats[sys] = std::log(c.sys_p[sys] + 1e-4f);
                c.feats[4 + sys] = c.sys_rr[sys];
            }
            c.feats[8] = static_cast<float>(c.toks.size());
        }
        tot_c += pv.size();
    }
    std::cerr << "[pool] Total unique pooled cands=" << tot_c << " avg=" << (double(tot_c) / N) << "\n";

    auto load_cls = [](const std::string& p, std::unordered_map<std::string, std::string>& mp) {
        if (p.empty()) return;
        std::ifstream f(p); std::string w; int c;
        while (f >> w >> c) mp[w] = "C" + std::to_string(c);
    };
    auto run_lm = [&](const std::string& path, int fidx, bool rev,
                      const std::unordered_map<std::string, std::string>* mp) {
        if (path.empty()) return;
        MKNLM lm; lm.load(path);
        parallel_for_dynamic(N, num_threads, [&](size_t s, int) {
            for (auto& c : pool[s]) c.feats[fidx] = score_lm_sent(lm, c.toks, rev, mp);
        }, 32);
        std::cerr << "[pool] Scored feat " << fidx << " from " << path << "\n";
    };

    run_lm(lm6_p, 9, false, nullptr);
    run_lm(lm6_rev_p, 10, true, nullptr);
    std::unordered_map<std::string, std::string> c64, c128, c512;
    load_cls(c64_m, c64); run_lm(c64_l, 11, false, &c64); run_lm(c64_r, 12, true, &c64);
    load_cls(c128_m, c128); run_lm(c128_l, 13, false, &c128); run_lm(c128_r, 14, true, &c128);
    load_cls(c512_m, c512); run_lm(c512_l, 15, false, &c512); run_lm(c512_r, 16, true, &c512);

    auto run_lex = [&](const std::string& path, int fidx, bool inv) {
        if (path.empty()) return;
        SparseLex lx; lx.load(path);
        parallel_for_dynamic(N, num_threads, [&](size_t s, int) {
            for (auto& c : pool[s]) {
                c.feats[fidx] = inv ? lx.score_ibm1(c.toks, srcs[s]) : lx.score_ibm1(srcs[s], c.toks);
            }
        }, 32);
        std::cerr << "[pool] Scored lex feat " << fidx << " from " << path << "\n";
    };
    run_lex(ag_ef, 17, false);
    run_lex(ag_fe, 18, true);
    run_lex(fp_ef, 19, false);
    run_lex(fp_fe, 20, true);

    // Surface + Cross-System MBR expected BLEU & n-gram precisions!
    parallel_for_dynamic(N, num_threads, [&](size_t s, int) {
        const auto& src = srcs[s];
        int s_len = static_cast<int>(src.size());
        std::unordered_map<std::string, int> sp, sd;
        for (const auto& w : src) {
            if (is_punct_tok(w)) sp[w]++;
            if (has_digit_tok(w)) sd[w]++;
        }
        auto& pv = pool[s];
        size_t M = pv.size();
        if (M == 0) return;

        Vocab lv;
        std::vector<std::vector<uint32_t>> ids(M);
        for (size_t i = 0; i < M; ++i) {
            const auto& ht = pv[i].toks;
            int h_len = static_cast<int>(ht.size());
            double rr = static_cast<double>(h_len) / std::max(1.0, len_ratio * s_len) - 1.0;
            pv[i].feats[21] = static_cast<float>(-rr * rr * 10.0);
            std::unordered_map<std::string, int> hp, hd;
            for (const auto& w : ht) {
                if (is_punct_tok(w)) hp[w]++;
                if (has_digit_tok(w)) hd[w]++;
            }
            int pm = 0, dm = 0;
            for (const auto& kv : sp) pm += std::abs(kv.second - (hp.count(kv.first) ? hp[kv.first] : 0));
            for (const auto& kv : hp) if (!sp.count(kv.first)) pm += kv.second;
            for (const auto& kv : sd) dm += std::abs(kv.second - (hd.count(kv.first) ? hd[kv.first] : 0));
            for (const auto& kv : hd) if (!sd.count(kv.first)) dm += kv.second;
            pv[i].feats[22] = -static_cast<float>(pm);
            pv[i].feats[23] = -static_cast<float>(dm);
            pv[i].feats[24] = calc_ngram_rep(ht);
            ids[i].reserve(h_len);
            for (const auto& w : ht) ids[i].push_back(lv.add(w));
        }

        // Cross-system MBR against top K=100 pooled hypotheses weighted by pool_p!
        size_t K = std::min<size_t>(M, 100);
        for (size_t i = 0; i < M; ++i) {
            double eb = 0.0, ep[4] = {0, 0, 0, 0};
            for (size_t j = 0; j < K; ++j) {
                double pj = pv[j].pool_p;
                if (pj < 1e-5) continue;
                if (i == j) {
                    eb += pj;
                    for (int n = 0; n < 4; ++n) ep[n] += pj;
                } else {
                    BleuStats st = compute_sent_bleu_stats(ids[i], ids[j]);
                    eb += pj * st.smooth_sent_bleu();
                    for (int n = 0; n < 4; ++n) {
                        if (st.total[n] > 0) ep[n] += pj * (static_cast<double>(st.match[n]) / static_cast<double>(st.total[n]));
                    }
                }
            }
            pv[i].feats[25] = static_cast<float>(eb * 10.0);
            for (int n = 0; n < 4; ++n) pv[i].feats[26 + n] = static_cast<float>(ep[n] * 10.0);
        }
    }, 32);

    std::ofstream out(out_p);
    out << std::setprecision(6);
    for (size_t s = 0; s < N; ++s) {
        for (const auto& c : pool[s]) {
            out << s << " ||| " << c.str << " ||| ";
            for (int f = 0; f < NUM_PFEATS; ++f) { if (f) out << ' '; out << c.feats[f]; }
            out << " ||| " << c.pool_p << '\n';
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[pool] Done in " << std::chrono::duration<double>(t1 - t0).count() << "s.\n";
    return 0;
}
