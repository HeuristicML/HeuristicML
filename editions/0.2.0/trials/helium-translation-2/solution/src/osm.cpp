#include "common.hpp"
#include <chrono>
#include <iomanip>

using namespace smt;

// Generate Durrani et al. (2011) Operation Sequence Model (OSM) token sequences
// from either:
//   (a) word-aligned training bitext (align mode)
//   (b) n-best phrase-aligned trace (handled inside rerank.cpp using same op emitter!)
//
// Exact operations emitted in target order:
//   OP_JF1 / OP_JF2 / OP_JF3 : jump forward crossing 1, 2, or >=3 uncovered blocks
//   OP_JB1 / OP_JB2 / OP_JB3 : jump backward to 1st, 2nd, or >=3rd open gap to the left
//   OP_G : mark a gap created when jumping past uncovered source positions
//   MTU tokens:
//     - lexical: "s1_s2=>t1_t2" (rare words mapped to class token or <R> to control vocab!)
//     - class:   "sc1_sc2=>tc1_tc2" (or "DEL:sc" / "INS:tc")
//
// Note: We track minimal consistent blocks (connected components merged if spans overlap).

struct MTU {
    int s1, s2; // inclusive; s1 == -1 means NULL source (insertion)
    int t1, t2; // inclusive; t1 == -1 means NULL target (deletion)
};

static std::vector<MTU> extract_mtus(int J, int I, const std::vector<AlignPair>& al) {
    // Union-find over source nodes 0..J-1 and target nodes J..J+I-1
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

    // Build initial spans per aligned component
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

    // Merge overlapping spans until minimal consistent blocks (non-overlapping in BOTH s and t!)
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
    // Add unaligned target words as insertion MTUs (NULL => e_i)
    for (int i = 0; i < I; ++i) {
        if (!ta[i]) out.push_back({-1, -1, i, i});
    }
    // Sort by target position t1 ascending
    std::sort(out.begin(), out.end(), [](const MTU& a, const MTU& b) {
        if (a.t1 != b.t1) return a.t1 < b.t1;
        return a.s1 < b.s1;
    });
    return out;
}

static std::string emit_jump_op(std::vector<uint8_t>& cov, int J, int& cur_f, int s1, int s2) {
    if (s1 < 0) return "";
    // Skip unaligned? Here cov marks covered aligned positions (treat gaps of uncovered positions)
    std::string op;
    if (s1 == cur_f) {
        op = ""; // monotone
    } else if (s1 > cur_f) {
        // Count uncovered contiguous blocks skipped between cur_f and s1
        int blocks = 0;
        bool in_blk = false;
        for (int j = cur_f; j < s1; ++j) {
            if (!cov[j]) { if (!in_blk) { ++blocks; in_blk = true; } }
            else in_blk = false;
        }
        if (blocks == 1) op = "OP_JF1";
        else if (blocks == 2) op = "OP_JF2";
        else if (blocks >= 3) op = "OP_JF3";
    } else {
        // Jumping left to s1 < cur_f: count how many uncovered blocks lie between s2+1 and cur_f
        int blocks = 0;
        bool in_blk = false;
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
    std::ifstream ifs(p);
    if (!ifs) { std::cerr << "Error opening cls: " << p << "\n"; std::exit(1); }
    std::string tok, c;
    while (ifs >> tok >> c) mp[tok] = c;
    return mp;
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, align_path, src_cls_path, tgt_cls_path;
    std::string out_lex_osm, out_cls_osm, out_cls_bi, out_jump_tgt;
    int min_lex_freq = 5, max_mtu_span = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--align") align_path = next();
        else if (a == "--src-cls") src_cls_path = next();
        else if (a == "--tgt-cls") tgt_cls_path = next();
        else if (a == "--out-lex") out_lex_osm = next();
        else if (a == "--out-cls") out_cls_osm = next();
        else if (a == "--out-bi") out_cls_bi = next();
        else if (a == "--out-jt") out_jump_tgt = next();
        else if (a == "--min-lex-freq") min_lex_freq = std::stoi(next());
        else if (a == "--max-mtu") max_mtu_span = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }

    auto scls = load_cls_map(src_cls_path);
    auto tcls = load_cls_map(tgt_cls_path);
    auto aligns = read_alignments(align_path);

    // First pass: word frequencies for lexical OSM backoff
    std::unordered_map<std::string, uint64_t> sf, tf;
    {
        std::ifstream fs(src_path), ft(tgt_path);
        std::string l; std::vector<std::string> toks;
        while (std::getline(fs, l)) { split_ws(l, toks); for (auto& t : toks) sf[t]++; }
        while (std::getline(ft, l)) { split_ws(l, toks); for (auto& t : toks) tf[t]++; }
    }

    std::ifstream fs(src_path), ft(tgt_path);
    std::ofstream olex(out_lex_osm), ocls(out_cls_osm), obi(out_cls_bi), ojt(out_jump_tgt);
    std::string sl, tl;
    std::vector<std::string> st, tt;
    size_t sid = 0;
    uint64_t tot_mtu = 0, tot_ops = 0;

    // Limit lexicalized words to top frequent words so OSM LM stays compact and generalizes!
    auto lex_s = [&](const std::string& w) -> std::string {
        auto it = sf.find(w);
        if (it != sf.end() && static_cast<int>(it->second) >= min_lex_freq) return w;
        auto ci = scls.find(w);
        return "SC" + (ci == scls.end() ? std::string("0") : ci->second);
    };
    auto lex_t = [&](const std::string& w) -> std::string {
        auto it = tf.find(w);
        if (it != tf.end() && static_cast<int>(it->second) >= min_lex_freq) return w;
        auto ci = tcls.find(w);
        return "TC" + (ci == tcls.end() ? std::string("0") : ci->second);
    };
    auto cls_s = [&](const std::string& w) -> std::string {
        auto ci = scls.find(w);
        return "S" + (ci == scls.end() ? std::string("0") : ci->second);
    };
    auto cls_t = [&](const std::string& w) -> std::string {
        auto ci = tcls.find(w);
        return "T" + (ci == tcls.end() ? std::string("0") : ci->second);
    };

    while (std::getline(fs, sl) && std::getline(ft, tl) && sid < aligns.size()) {
        split_ws(sl, st);
        split_ws(tl, tt);
        int J = static_cast<int>(st.size()), I = static_cast<int>(tt.size());
        auto mtus = extract_mtus(J, I, aligns[sid]);

        std::vector<uint8_t> cov(J, 0);
        // Mark completely unaligned source words as covered so jump block counting ignores them
        std::vector<uint8_t> sa(J, 0);
        for (const auto& p : aligns[sid]) if (p.s < J) sa[p.s] = 1;
        for (int j = 0; j < J; ++j) if (!sa[j]) cov[j] = 1;

        int cur_f = 0;
        // Skip leading unaligned source words in cursor
        while (cur_f < J && cov[cur_f]) ++cur_f;

        bool fl = true, fc = true, fb = true, fj = true;
        auto emit = [&](std::ofstream& os, bool& first, const std::string& tok) {
            if (!os.is_open() || tok.empty()) return;
            if (!first) os << ' ';
            os << tok;
            first = false;
        };

        for (const auto& m : mtus) {
            ++tot_mtu;
            std::string jop;
            if (m.s1 >= 0) {
                jop = emit_jump_op(cov, J, cur_f, m.s1, m.s2);
                while (cur_f < J && cov[cur_f]) ++cur_f;
            }
            if (!jop.empty()) {
                ++tot_ops;
                emit(olex, fl, jop);
                emit(ocls, fc, jop);
                emit(ojt, fj, jop);
            }
            // Build MTU token strings
            std::string ltok, ctok;
            if (m.s1 < 0) {
                ltok = "NULL=>" + lex_t(tt[m.t1]);
                ctok = "N=>" + cls_t(tt[m.t1]);
            } else {
                int slen = m.s2 - m.s1 + 1;
                int tlen = m.t2 - m.t1 + 1;
                if (slen <= max_mtu_span && tlen <= max_mtu_span) {
                    ltok = lex_s(st[m.s1]);
                    ctok = cls_s(st[m.s1]);
                    for (int j = m.s1 + 1; j <= m.s2; ++j) {
                        ltok += "_" + lex_s(st[j]);
                        ctok += "_" + cls_s(st[j]);
                    }
                    ltok += "=>" + lex_t(tt[m.t1]);
                    ctok += "=>" + cls_t(tt[m.t1]);
                    for (int i = m.t1 + 1; i <= m.t2; ++i) {
                        ltok += "_" + lex_t(tt[i]);
                        ctok += "_" + cls_t(tt[i]);
                    }
                } else {
                    ltok = "LONG_MTU";
                    ctok = "LONG_MTU";
                }
            }
            emit(olex, fl, ltok);
            emit(ocls, fc, ctok);
            emit(obi, fb, ctok);
            // Also target word-class + jump op sequence (factored!)
            if (m.t1 >= 0) {
                for (int i = m.t1; i <= m.t2; ++i) emit(ojt, fj, cls_t(tt[i]));
            }
        }
        if (olex.is_open()) olex << '\n';
        if (ocls.is_open()) ocls << '\n';
        if (obi.is_open()) obi << '\n';
        if (ojt.is_open()) ojt << '\n';
        ++sid;
    }
    std::cerr << "OSM corpus built: sents=" << sid << " mtus=" << tot_mtu << " jump_ops=" << tot_ops << "\n";
    return 0;
}
