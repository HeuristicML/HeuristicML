#include "lm_reader.hpp"
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <regex>

using namespace smt;

struct MTU {
    int s1, s2;
    int t1, t2;
};

static std::vector<MTU> extract_mtus_local(int J, int I, const std::vector<AlignPair>& al) {
    int N = J + I;
    std::vector<int> par(N);
    for (int i = 0; i < N; ++i) par[i] = i;
    auto find = [&](int x) {
        while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a); b = find(b);
        if (a != b) par[b] = a;
    };
    std::vector<uint8_t> sa(J, 0), ta(I, 0);
    for (const auto& p : al) {
        if (p.s >= J || p.t >= I) continue;
        sa[p.s] = 1; ta[p.t] = 1;
        unite(p.s, J + p.t);
    }
    std::vector<MTU> comps;
    std::unordered_map<int, int> root2idx;
    for (int j = 0; j < J; ++j) {
        if (!sa[j]) continue;
        int r = find(j);
        auto it = root2idx.find(r);
        if (it == root2idx.end()) {
            root2idx[r] = static_cast<int>(comps.size());
            comps.push_back({j, j, I, -1});
        } else {
            auto& m = comps[it->second];
            m.s1 = std::min(m.s1, j);
            m.s2 = std::max(m.s2, j);
        }
    }
    for (int i = 0; i < I; ++i) {
        if (!ta[i]) continue;
        int r = find(J + i);
        auto& m = comps[root2idx[r]];
        m.t1 = std::min(m.t1, i);
        m.t2 = std::max(m.t2, i);
    }
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t a = 0; a < comps.size(); ++a) {
            if (comps[a].s1 < 0) continue;
            for (size_t b = a + 1; b < comps.size(); ++b) {
                if (comps[b].s1 < 0) continue;
                bool s_ov = !(comps[a].s2 < comps[b].s1 || comps[b].s2 < comps[a].s1);
                bool t_ov = !(comps[a].t2 < comps[b].t1 || comps[b].t2 < comps[a].t1);
                if (s_ov || t_ov) {
                    comps[a].s1 = std::min(comps[a].s1, comps[b].s1);
                    comps[a].s2 = std::max(comps[a].s2, comps[b].s2);
                    comps[a].t1 = std::min(comps[a].t1, comps[b].t1);
                    comps[a].t2 = std::max(comps[a].t2, comps[b].t2);
                    comps[b].s1 = -1;
                    merged = true;
                }
            }
        }
    }
    std::vector<MTU> out;
    for (const auto& m : comps) if (m.s1 >= 0) out.push_back(m);
    for (int i = 0; i < I; ++i) if (!ta[i]) out.push_back({-1, -1, i, i});
    std::sort(out.begin(), out.end(), [](const MTU& a, const MTU& b) {
        if (a.t1 != b.t1) return a.t1 < b.t1;
        return a.s1 < b.s1;
    });
    return out;
}

static std::string emit_jump_op(std::vector<uint8_t>& cov, int J, int& cur_f, int s1, int s2) {
    if (s1 < 0) return "";
    std::string op;
    if (s1 == cur_f) op = "";
    else if (s1 > cur_f) {
        int blocks = 0; bool in_blk = false;
        for (int j = cur_f; j < s1; ++j) {
            if (!cov[j]) { if (!in_blk) { ++blocks; in_blk = true; } }
            else in_blk = false;
        }
        if (blocks == 1) op = "OP_JF1";
        else if (blocks == 2) op = "OP_JF2";
        else if (blocks >= 3) op = "OP_JF3";
    } else {
        int blocks = 0; bool in_blk = false;
        for (int j = s2 + 1; j < std::min(J, cur_f); ++j) {
            if (!cov[j]) { if (!in_blk) { ++blocks; in_blk = true; } }
            else in_blk = false;
        }
        if (blocks == 0) op = "OP_JB0";
        else if (blocks == 1) op = "OP_JB1";
        else if (blocks == 2) op = "OP_JB2";
        else op = "OP_JB3";
    }
    for (int j = s1; j <= s2; ++j) cov[j] = 1;
    cur_f = s2 + 1;
    return op;
}

static std::unordered_map<std::string, std::string> load_cls_map(const std::string& p) {
    std::unordered_map<std::string, std::string> mp;
    if (p.empty()) return mp;
    std::ifstream ifs(p);
    std::string tok, c;
    while (ifs >> tok >> c) mp[tok] = c;
    return mp;
}

static inline bool has_digit(const std::string& w) {
    for (char c : w) if (c >= '0' && c <= '9') return true;
    return false;
}
static inline bool is_html_ent(const std::string& w) {
    return w.size() >= 4 && w.front() == '&' && w.back() == ';';
}
static inline bool is_punct1(const std::string& w) {
    return w.size() == 1 && !std::isalnum(static_cast<unsigned char>(w[0]));
}

static float score_lm_str(const MKNLM& lm, const std::vector<std::string>& toks) {
    std::vector<uint32_t> ids;
    ids.reserve(toks.size());
    for (const auto& t : toks) ids.push_back(lm.vocab.get(t));
    return lm.score_sentence(ids, true);
}

int main(int argc, char** argv) {
    std::string src_path, nbest_in, nbest_out;
    std::string train_src, train_tgt;
    std::string lm6_fwd_p, lm6_bwd_p, lm_c256_f_p, lm_c256_b_p, lm_c64_f_p, lm_c64_b_p;
    std::string osm_lex_p, osm_cls_p, osm_jt_p, osm_bi_p;
    std::string t_ef_p, t_fe_p, src_cls_p, tgt_cls256_p, tgt_cls64_p;
    int min_lex_freq = 20, max_mtu_span = 2, threads = 4;
    float len_mu = 1.04f, len_sig = 0.16f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--src") src_path = next();
        else if (a == "--in") nbest_in = next();
        else if (a == "--out") nbest_out = next();
        else if (a == "--train-src") train_src = next();
        else if (a == "--train-tgt") train_tgt = next();
        else if (a == "--lm6-fwd") lm6_fwd_p = next();
        else if (a == "--lm6-bwd") lm6_bwd_p = next();
        else if (a == "--lm-c256-fwd") lm_c256_f_p = next();
        else if (a == "--lm-c256-bwd") lm_c256_b_p = next();
        else if (a == "--lm-c64-fwd") lm_c64_f_p = next();
        else if (a == "--lm-c64-bwd") lm_c64_b_p = next();
        else if (a == "--osm-lex") osm_lex_p = next();
        else if (a == "--osm-cls") osm_cls_p = next();
        else if (a == "--osm-jt") osm_jt_p = next();
        else if (a == "--osm-bi") osm_bi_p = next();
        else if (a == "--t-ef") t_ef_p = next();
        else if (a == "--t-fe") t_fe_p = next();
        else if (a == "--src-cls") src_cls_p = next();
        else if (a == "--tgt-cls256") tgt_cls256_p = next();
        else if (a == "--tgt-cls64") tgt_cls64_p = next();
        else if (a == "--min-lex-freq") min_lex_freq = std::stoi(next());
        else if (a == "--max-mtu") max_mtu_span = std::stoi(next());
        else if (a == "--len-mu") len_mu = std::stof(next());
        else if (a == "--len-sig") len_sig = std::stof(next());
        else if (a == "--threads") threads = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();

    // Load LMs
    MKNLM lm6_f, lm6_b, lmc256_f, lmc256_b, lmc64_f, lmc64_b;
    MKNLM osm_lex, osm_cls, osm_jt, osm_bi;
    bool has_lm6_f = !lm6_fwd_p.empty(); if (has_lm6_f) lm6_f.load(lm6_fwd_p);
    bool has_lm6_b = !lm6_bwd_p.empty(); if (has_lm6_b) lm6_b.load(lm6_bwd_p);
    bool has_c256_f = !lm_c256_f_p.empty(); if (has_c256_f) lmc256_f.load(lm_c256_f_p);
    bool has_c256_b = !lm_c256_b_p.empty(); if (has_c256_b) lmc256_b.load(lm_c256_b_p);
    bool has_c64_f = !lm_c64_f_p.empty(); if (has_c64_f) lmc64_f.load(lm_c64_f_p);
    bool has_c64_b = !lm_c64_b_p.empty(); if (has_c64_b) lmc64_b.load(lm_c64_b_p);
    bool has_osm_lex = !osm_lex_p.empty(); if (has_osm_lex) osm_lex.load(osm_lex_p);
    bool has_osm_cls = !osm_cls_p.empty(); if (has_osm_cls) osm_cls.load(osm_cls_p);
    bool has_osm_jt = !osm_jt_p.empty(); if (has_osm_jt) osm_jt.load(osm_jt_p);
    bool has_osm_bi = !osm_bi_p.empty(); if (has_osm_bi) osm_bi.load(osm_bi_p);

    // Load IBM/HMM lexical tables
    Vocab sv_ef, tv_ef, tv_fe, sv_fe;
    std::vector<std::vector<std::pair<uint32_t, float>>> t_ef, t_fe;
    bool has_ibm1 = !t_ef_p.empty() && !t_fe_p.empty();
    if (has_ibm1) {
        { std::ifstream f(t_ef_p + ".vocab", std::ios::binary); sv_ef.load(f); tv_ef.load(f); }
        { std::ifstream f(t_fe_p + ".vocab", std::ios::binary); tv_fe.load(f); sv_fe.load(f); }
        t_ef = load_lex_table(t_ef_p);
        t_fe = load_lex_table(t_fe_p);
    }

    auto scls = load_cls_map(src_cls_p);
    auto tcls256 = load_cls_map(tgt_cls256_p);
    auto tcls64 = load_cls_map(tgt_cls64_p);

    // Train word freqs for lexical OSM matching
    std::unordered_map<std::string, uint64_t> sf, tf;
    if (has_osm_lex && !train_src.empty() && !train_tgt.empty()) {
        std::ifstream fs(train_src), ft(train_tgt);
        std::string l; std::vector<std::string> toks;
        while (std::getline(fs, l)) { split_ws(l, toks); for (auto& t : toks) sf[t]++; }
        while (std::getline(ft, l)) { split_ws(l, toks); for (auto& t : toks) tf[t]++; }
    }

    auto lex_s = [&](const std::string& w) -> std::string {
        auto it = sf.find(w);
        if (it != sf.end() && static_cast<int>(it->second) >= min_lex_freq) return w;
        auto ci = scls.find(w);
        return "SC" + (ci == scls.end() ? std::string("0") : ci->second);
    };
    auto lex_t = [&](const std::string& w) -> std::string {
        auto it = tf.find(w);
        if (it != tf.end() && static_cast<int>(it->second) >= min_lex_freq) return w;
        auto ci = tcls256.find(w);
        return "TC" + (ci == tcls256.end() ? std::string("0") : ci->second);
    };
    auto cls_s = [&](const std::string& w) -> std::string {
        auto ci = scls.find(w);
        return "S" + (ci == scls.end() ? std::string("0") : ci->second);
    };
    auto cls_t256 = [&](const std::string& w) -> std::string {
        auto ci = tcls256.find(w);
        return "T" + (ci == tcls256.end() ? std::string("0") : ci->second);
    };
    auto c256_lm_tok = [&](const std::string& w) -> std::string {
        auto ci = tcls256.find(w);
        return "C" + (ci == tcls256.end() ? std::string("0") : ci->second);
    };
    auto c64_lm_tok = [&](const std::string& w) -> std::string {
        auto ci = tcls64.find(w);
        return "C" + (ci == tcls64.end() ? std::string("0") : ci->second);
    };

    // Load source sentences
    std::vector<std::vector<std::string>> src_sents;
    {
        std::ifstream ifs(src_path);
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> toks;
            split_ws(line, toks);
            src_sents.push_back(std::move(toks));
        }
    }

    // Load all n-best lines grouped for parallel scoring
    std::vector<std::string> lines;
    {
        std::ifstream ifs(nbest_in);
        if (!ifs) { std::cerr << "Error opening nbest_in: " << nbest_in << "\n"; return 1; }
        std::string l;
        while (std::getline(ifs, l)) if (!l.empty()) lines.push_back(std::move(l));
    }
    std::cerr << std::fixed << std::setprecision(2)
              << "Loaded models + " << lines.size() << " n-best lines in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    std::vector<std::string> out_lines(lines.size());
    bool any_osm = has_osm_lex || has_osm_cls || has_osm_jt || has_osm_bi;

    auto t_sc = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 512)
    for (size_t idx = 0; idx < lines.size(); ++idx) {
        const std::string& line = lines[idx];
        size_t p1 = line.find(" ||| ");
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find(" ||| ", p1 + 5);
        if (p2 == std::string::npos) continue;
        size_t p3 = line.find(" ||| ", p2 + 5);
        size_t p4 = (p3 == std::string::npos) ? std::string::npos : line.find(" ||| ", p3 + 5);

        int sid = std::stoi(line.substr(0, p1));
        std::string hyp_str = line.substr(p1 + 5, p2 - p1 - 5);
        std::string base_feats = (p3 == std::string::npos) ? line.substr(p2 + 5) : line.substr(p2 + 5, p3 - p2 - 5);
        std::string align_str = (p4 == std::string::npos) ? "" : line.substr(p4 + 5);
        std::string old_score = (p3 == std::string::npos) ? "0" :
                                (p4 == std::string::npos ? line.substr(p3 + 5) : line.substr(p3 + 5, p4 - p3 - 5));

        const auto& st = src_sents[sid];
        std::vector<std::string> tt;
        split_ws(hyp_str, tt);
        int J = static_cast<int>(st.size()), I = static_cast<int>(tt.size());

        std::vector<float> extra;
        extra.reserve(20);

        // LMs
        extra.push_back(has_lm6_f ? score_lm_str(lm6_f, tt) : 0.0f);
        extra.push_back(has_lm6_b ? score_lm_str(lm6_b, tt) : 0.0f);
        if (has_c256_f || has_c256_b) {
            std::vector<std::string> ct; ct.reserve(I);
            for (const auto& w : tt) ct.push_back(c256_lm_tok(w));
            extra.push_back(has_c256_f ? score_lm_str(lmc256_f, ct) : 0.0f);
            extra.push_back(has_c256_b ? score_lm_str(lmc256_b, ct) : 0.0f);
        } else {
            extra.push_back(0.0f); extra.push_back(0.0f);
        }
        if (has_c64_f || has_c64_b) {
            std::vector<std::string> ct; ct.reserve(I);
            for (const auto& w : tt) ct.push_back(c64_lm_tok(w));
            extra.push_back(has_c64_f ? score_lm_str(lmc64_f, ct) : 0.0f);
            extra.push_back(has_c64_b ? score_lm_str(lmc64_b, ct) : 0.0f);
        } else {
            extra.push_back(0.0f); extra.push_back(0.0f);
        }

        // OSM features from phrase-alignment trace (internally aligned via t_ef/t_fe!)
        if (any_osm && !align_str.empty()) {
            std::vector<std::string> blocks;
            split_ws(align_str, blocks);
            std::vector<AlignPair> word_al;
            for (const auto& blk : blocks) {
                // format: s1-s2:t1-t2
                size_t col = blk.find(':');
                if (col == std::string::npos) continue;
                size_t d1 = blk.find('-');
                size_t d2 = blk.find('-', col + 1);
                if (d1 == std::string::npos || d2 == std::string::npos) continue;
                int s1 = std::stoi(blk.substr(0, d1));
                int s2 = std::stoi(blk.substr(d1 + 1, col - d1 - 1));
                int t1 = std::stoi(blk.substr(col + 1, d2 - col - 1));
                int t2 = std::stoi(blk.substr(d2 + 1));
                if (s1 < 0 || s2 >= J || t1 < 0 || t2 >= I || s1 > s2 || t1 > t2) continue;
                if (s1 == s2 && t1 == t2) {
                    word_al.push_back({static_cast<uint16_t>(s1), static_cast<uint16_t>(t1)});
                } else if (has_ibm1) {
                    // Best internal links via geometric mean of t_ef * t_fe
                    for (int ti = t1; ti <= t2; ++ti) {
                        uint32_t eid_f = tv_ef.get(tt[ti]), eid_b = tv_fe.get(tt[ti]);
                        int best_sj = -1; float best_p = 0.01f;
                        for (int sj = s1; sj <= s2; ++sj) {
                            uint32_t sid_f = sv_ef.get(st[sj]), sid_b = sv_fe.get(st[sj]);
                            float p1 = (sid_f < t_ef.size()) ? lookup_lex(t_ef[sid_f], eid_f, 1e-6f) : 1e-6f;
                            float p2 = (eid_b < t_fe.size()) ? lookup_lex(t_fe[eid_b], sid_b, 1e-6f) : 1e-6f;
                            float gm = std::sqrt(p1 * p2);
                            if (gm > best_p) { best_p = gm; best_sj = sj; }
                        }
                        if (best_sj >= 0) word_al.push_back({static_cast<uint16_t>(best_sj), static_cast<uint16_t>(ti)});
                    }
                    // Also check unaligned source word in block
                    for (int sj = s1; sj <= s2; ++sj) {
                        bool used = false;
                        for (const auto& p : word_al) if (p.s == sj && p.t >= t1 && p.t <= t2) { used = true; break; }
                        if (!used) {
                            uint32_t sid_f = sv_ef.get(st[sj]), sid_b = sv_fe.get(st[sj]);
                            int best_ti = -1; float best_p = 0.05f;
                            for (int ti = t1; ti <= t2; ++ti) {
                                uint32_t eid_f = tv_ef.get(tt[ti]), eid_b = tv_fe.get(tt[ti]);
                                float p1 = (sid_f < t_ef.size()) ? lookup_lex(t_ef[sid_f], eid_f, 1e-6f) : 1e-6f;
                                float p2 = (eid_b < t_fe.size()) ? lookup_lex(t_fe[eid_b], sid_b, 1e-6f) : 1e-6f;
                                float gm = std::sqrt(p1 * p2);
                                if (gm > best_p) { best_p = gm; best_ti = ti; }
                            }
                            if (best_ti >= 0) word_al.push_back({static_cast<uint16_t>(sj), static_cast<uint16_t>(best_ti)});
                        }
                    }
                } else {
                    // Fallback: link diagonal
                    word_al.push_back({static_cast<uint16_t>(s1), static_cast<uint16_t>(t1)});
                    word_al.push_back({static_cast<uint16_t>(s2), static_cast<uint16_t>(t2)});
                }
            }
            auto mtus = extract_mtus_local(J, I, word_al);
            std::vector<uint8_t> cov(J, 0), sa(J, 0);
            for (const auto& p : word_al) if (p.s < J) sa[p.s] = 1;
            for (int j = 0; j < J; ++j) if (!sa[j]) cov[j] = 1;
            int cur_f = 0; while (cur_f < J && cov[cur_f]) ++cur_f;

            std::vector<std::string> seq_lex, seq_cls, seq_jt, seq_bi;
            for (const auto& m : mtus) {
                if (m.s1 >= 0) {
                    std::string jop = emit_jump_op(cov, J, cur_f, m.s1, m.s2);
                    while (cur_f < J && cov[cur_f]) ++cur_f;
                    if (!jop.empty()) {
                        seq_lex.push_back(jop);
                        seq_cls.push_back(jop);
                        seq_jt.push_back(jop);
                    }
                }
                if (m.s1 < 0) {
                    if (has_osm_lex) seq_lex.push_back("NULL=>" + lex_t(tt[m.t1]));
                    if (has_osm_cls || has_osm_bi) {
                        std::string tok = "N=>" + cls_t256(tt[m.t1]);
                        if (has_osm_cls) seq_cls.push_back(tok);
                        if (has_osm_bi) seq_bi.push_back(tok);
                    }
                } else {
                    int slen = m.s2 - m.s1 + 1, tlen = m.t2 - m.t1 + 1;
                    if (slen <= max_mtu_span && tlen <= max_mtu_span) {
                        if (has_osm_lex) {
                            std::string tok = lex_s(st[m.s1]);
                            for (int j = m.s1 + 1; j <= m.s2; ++j) tok += "_" + lex_s(st[j]);
                            tok += "=>" + lex_t(tt[m.t1]);
                            for (int i = m.t1 + 1; i <= m.t2; ++i) tok += "_" + lex_t(tt[i]);
                            seq_lex.push_back(std::move(tok));
                        }
                        if (has_osm_cls || has_osm_bi) {
                            std::string tok = cls_s(st[m.s1]);
                            for (int j = m.s1 + 1; j <= m.s2; ++j) tok += "_" + cls_s(st[j]);
                            tok += "=>" + cls_t256(tt[m.t1]);
                            for (int i = m.t1 + 1; i <= m.t2; ++i) tok += "_" + cls_t256(tt[i]);
                            if (has_osm_cls) seq_cls.push_back(tok);
                            if (has_osm_bi) seq_bi.push_back(std::move(tok));
                        }
                    } else {
                        if (has_osm_lex) seq_lex.push_back("LONG_MTU");
                        if (has_osm_cls) seq_cls.push_back("LONG_MTU");
                        if (has_osm_bi) seq_bi.push_back("LONG_MTU");
                    }
                }
                if (has_osm_jt && m.t1 >= 0) {
                    for (int i = m.t1; i <= m.t2; ++i) seq_jt.push_back(cls_t256(tt[i]));
                }
            }
            extra.push_back(has_osm_lex ? score_lm_str(osm_lex, seq_lex) : 0.0f);
            extra.push_back(has_osm_cls ? score_lm_str(osm_cls, seq_cls) : 0.0f);
            extra.push_back(has_osm_jt ? score_lm_str(osm_jt, seq_jt) : 0.0f);
            extra.push_back(has_osm_bi ? score_lm_str(osm_bi, seq_bi) : 0.0f);
        } else {
            extra.push_back(0.0f); extra.push_back(0.0f); extra.push_back(0.0f); extra.push_back(0.0f);
        }

        // Whole-sentence IBM Model 1 features (sum log avg and sum log max, both directions!)
        if (has_ibm1 && J > 0 && I > 0) {
            double ef_avg = 0.0, ef_max = 0.0;
            double fe_avg = 0.0, fe_max = 0.0;
            double inv_J1 = 1.0 / (J + 1.0), inv_I1 = 1.0 / (I + 1.0);
            for (int i = 0; i < I; ++i) {
                uint32_t eid = tv_ef.get(tt[i]);
                double sum = lookup_lex(t_ef[0], eid, 1e-6f);
                double mx = sum;
                for (int j = 0; j < J; ++j) {
                    uint32_t sid_f = sv_ef.get(st[j]);
                    double p = (sid_f > 0 && sid_f < t_ef.size()) ? lookup_lex(t_ef[sid_f], eid, 1e-6f) : 1e-6;
                    sum += p;
                    if (p > mx) mx = p;
                }
                ef_avg += std::log(std::max(1e-9, sum * inv_J1));
                ef_max += std::log(std::max(1e-9, mx));
            }
            for (int j = 0; j < J; ++j) {
                uint32_t sid_b = sv_fe.get(st[j]);
                double sum = lookup_lex(t_fe[0], sid_b, 1e-6f);
                double mx = sum;
                for (int i = 0; i < I; ++i) {
                    uint32_t eid = tv_fe.get(tt[i]);
                    double p = (eid > 0 && eid < t_fe.size()) ? lookup_lex(t_fe[eid], sid_b, 1e-6f) : 1e-6;
                    sum += p;
                    if (p > mx) mx = p;
                }
                fe_avg += std::log(std::max(1e-9, sum * inv_I1));
                fe_max += std::log(std::max(1e-9, mx));
            }
            extra.push_back(static_cast<float>(ef_avg));
            extra.push_back(static_cast<float>(fe_avg));
            extra.push_back(static_cast<float>(ef_max));
            extra.push_back(static_cast<float>(fe_max));
        } else {
            extra.push_back(0.0f); extra.push_back(0.0f); extra.push_back(0.0f); extra.push_back(0.0f);
        }

        // Length ratio quadratic & surface conservation features
        float r = (J > 0) ? (static_cast<float>(I) / static_cast<float>(J)) : 1.0f;
        float z = (r - len_mu) / std::max(0.05f, len_sig);
        extra.push_back(-z * z);
        int sdig = 0, tdig = 0, sent = 0, tent = 0, spnc = 0, tpnc = 0;
        for (const auto& w : st) { if (has_digit(w)) ++sdig; if (is_html_ent(w)) ++sent; if (is_punct1(w)) ++spnc; }
        for (const auto& w : tt) { if (has_digit(w)) ++tdig; if (is_html_ent(w)) ++tent; if (is_punct1(w)) ++tpnc; }
        extra.push_back(-static_cast<float>(std::abs(sdig - tdig)));
        extra.push_back(-static_cast<float>(std::abs(sent - tent)));
        extra.push_back(-static_cast<float>(std::abs(spnc - tpnc)));

        std::ostringstream oss;
        oss << sid << " ||| " << hyp_str << " ||| " << base_feats;
        for (float v : extra) oss << ' ' << std::setprecision(6) << v;
        oss << " ||| " << old_score;
        out_lines[idx] = oss.str();
    }

    std::ofstream ofs(nbest_out);
    for (const auto& l : out_lines) if (!l.empty()) ofs << l << '\n';
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sc).count();
    std::cerr << std::fixed << std::setprecision(2) << "Reranked " << lines.size() << " hyps in " << dt << "s\n";
    return 0;
}
