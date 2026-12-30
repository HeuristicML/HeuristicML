#include "common.hpp"
#include <chrono>
#include <filesystem>
#include <iomanip>

using namespace smt;

static constexpr int MAX_PLEN = 7;

struct LexTable {
    // key = (uint64_t(cond_id) << 32) | uint64_t(pred_id), 0 = NULL
    U64Map<float> map;

    void load(const std::string& path, Vocab& cond_v, Vocab& pred_v) {
        // format: pred cond prob
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open lex table: " << path << "\n"; std::exit(1); }
        std::string pw, cw;
        float pr;
        map.init(1 << 23);
        while (in >> pw >> cw >> pr) {
            uint32_t cid = (cw == "NULL") ? 0u : (cond_v.get(cw) + 1u);
            uint32_t pid = (pw == "NULL") ? 0u : (pred_v.get(pw) + 1u);
            if ((cw != "NULL" && cid == 1u) || (pw != "NULL" && pid == 1u)) {
                // Note: Vocab::UNK is 0, so get()+1 == 1 means unknown word not in vocab
                continue;
            }
            uint64_t key = (static_cast<uint64_t>(cid) << 32) | static_cast<uint64_t>(pid);
            map.get_or_insert(key) = pr;
        }
        std::cerr << "[extract] Loaded lex " << path << " entries=" << map.count << "\n";
    }

    inline float get(uint32_t cond_id, uint32_t pred_id) const {
        uint64_t key = (static_cast<uint64_t>(cond_id) << 32) | static_cast<uint64_t>(pred_id);
        const float* p = map.find(key);
        return p ? *p : 1e-7f;
    }
};

struct RawPhraseRec {
    uint8_t flen;
    uint8_t elen;
    uint8_t orient_prev;  // 0=M, 1=S, 2=DL, 3=DR
    uint8_t orient_next;
    float lex_fe;
    float lex_ef;
    uint64_t aln_mask;    // bit (j*MAX_PLEN + i) set if aligned
    uint32_t f[MAX_PLEN];
    uint32_t e[MAX_PLEN];
};

struct SliceKey {
    uint8_t len;
    uint32_t tok[MAX_PLEN];
    bool operator==(const SliceKey& o) const {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) if (tok[i] != o.tok[i]) return false;
        return true;
    }
};

struct SliceKeyHash {
    size_t operator()(const SliceKey& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ k.len;
        for (uint8_t i = 0; i < k.len; ++i) {
            h = splitmix64(h * 1000003ULL + k.tok[i] + 19ULL);
        }
        return static_cast<size_t>(h);
    }
};

struct PairKey {
    uint8_t flen, elen;
    uint32_t f[MAX_PLEN];
    uint32_t e[MAX_PLEN];
    bool operator==(const PairKey& o) const {
        if (flen != o.flen || elen != o.elen) return false;
        for (uint8_t i = 0; i < flen; ++i) if (f[i] != o.f[i]) return false;
        for (uint8_t i = 0; i < elen; ++i) if (e[i] != o.e[i]) return false;
        return true;
    }
};

struct PairKeyHash {
    size_t operator()(const PairKey& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(k.flen) << 8) ^ k.elen;
        for (uint8_t i = 0; i < k.flen; ++i) h = splitmix64(h * 1000003ULL + k.f[i] + 19ULL);
        for (uint8_t i = 0; i < k.elen; ++i) h = splitmix64(h * 1000033ULL + k.e[i] + 37ULL);
        return static_cast<size_t>(h);
    }
};

struct AggPair {
    uint32_t count = 0;
    float max_lex_fe = 0.0f;
    float max_lex_ef = 0.0f;
    uint32_t oprev[4] = {0, 0, 0, 0};
    uint32_t onext[4] = {0, 0, 0, 0};
    uint64_t best_aln = 0;
    float best_aln_score = -1.0f;
};

// Check hierarchical orientation (Galley & Manning 2008) for phrase [fs..fe, es..ee]
// prev: look at blocks ending at ee' = es - 1
// next: look at blocks starting at es' = ee + 1
inline int compute_hier_orient_prev(int S, int T, int fs, int fe, int es,
                                    const std::vector<std::vector<int>>& s2t,
                                    const std::vector<std::vector<int>>& t2s,
                                    const std::vector<int>& s_tmin, const std::vector<int>& s_tmax,
                                    const std::vector<int>& t_smin, const std::vector<int>& t_smax) {
    (void)T; (void)fe;
    if (es == 0) {
        return (fs == 0) ? 0 : 2;  // virtual (-1, -1): M if fs==0, else DR (label 2: prev_f < fs)
    }
    int prev_e = es - 1;
    // If prev_e is unaligned, scan left slightly to nearest aligned target word for DL/DR fallback
    // Exact check for M: exists consistent phrase ending at (fs-1, es-1)
    // Exact check for S: exists consistent phrase starting at (fe+1, es-1) (i.e. f_start = fe+1, e_end = es-1)
    bool can_m = false, can_s = false;
    if (fs > 0) {
        // Walk left from es-1 up to span 12 checking if enclosed source span ends at fs-1
        int fmin = S, fmax = -1;
        int lim = std::max(0, es - 16);
        for (int e = prev_e; e >= lim; --e) {
            if (!t2s[e].empty()) {
                fmin = std::min(fmin, t_smin[e]);
                fmax = std::max(fmax, t_smax[e]);
                if (fmax > fs - 1) break;
                if (fmax == fs - 1) {
                    // Verify no source in [fmin, fmax] points outside [e, prev_e]
                    bool ok = true;
                    for (int f = fmin; f <= fmax; ++f) {
                        if (!s2t[f].empty() && (s_tmin[f] < e || s_tmax[f] > prev_e)) {
                            ok = false; break;
                        }
                    }
                    if (ok) { can_m = true; break; }
                }
            }
        }
        // Also direct point check (fs-1, es-1)
        if (!can_m && !t2s[prev_e].empty() && t_smax[prev_e] == fs - 1 && t_smin[prev_e] == fs - 1) {
            // already covered unless fmin->e outside; check direct link:
        }
    }
    if (can_m) return 0;  // M

    if (fe + 1 < S) {
        int fmin = S, fmax = -1;
        int lim = std::max(0, es - 16);
        for (int e = prev_e; e >= lim; --e) {
            if (!t2s[e].empty()) {
                fmin = std::min(fmin, t_smin[e]);
                fmax = std::max(fmax, t_smax[e]);
                if (fmin < fe + 1) break;
                if (fmin == fe + 1) {
                    bool ok = true;
                    for (int f = fmin; f <= fmax; ++f) {
                        if (!s2t[f].empty() && (s_tmin[f] < e || s_tmax[f] > prev_e)) {
                            ok = false; break;
                        }
                    }
                    if (ok) { can_s = true; break; }
                }
            }
        }
    }
    if (can_s) return 1;  // S

    // Fallback: direct/nearest aligned source for prev_e (DL if < fs, DR if > fe)
    for (int e = prev_e; e >= 0; --e) {
        if (!t2s[e].empty()) {
            if (t_smax[e] < fs) return 2;  // prev_f < fs (jumped right)
            if (t_smin[e] > fe) return 3;  // prev_f > fe (jumped left)
            return 2;
        }
    }
    return 2;  // DL
}

inline int compute_hier_orient_next(int S, int T, int fs, int fe, int ee,
                                    const std::vector<std::vector<int>>& s2t,
                                    const std::vector<std::vector<int>>& t2s,
                                    const std::vector<int>& s_tmin, const std::vector<int>& s_tmax,
                                    const std::vector<int>& t_smin, const std::vector<int>& t_smax) {
    if (ee == T - 1) {
        return (fe == S - 1) ? 0 : 3;  // virtual (S, T): M if fe==S-1, else DR (label 3: next_f > fe)
    }
    int next_e = ee + 1;
    bool can_m = false, can_s = false;
    if (fe + 1 < S) {
        int fmin = S, fmax = -1;
        int lim = std::min(T - 1, ee + 16);
        for (int e = next_e; e <= lim; ++e) {
            if (!t2s[e].empty()) {
                fmin = std::min(fmin, t_smin[e]);
                fmax = std::max(fmax, t_smax[e]);
                if (fmin < fe + 1) break;
                if (fmin == fe + 1) {
                    bool ok = true;
                    for (int f = fmin; f <= fmax; ++f) {
                        if (!s2t[f].empty() && (s_tmin[f] < next_e || s_tmax[f] > e)) {
                            ok = false; break;
                        }
                    }
                    if (ok) { can_m = true; break; }
                }
            }
        }
    }
    if (can_m) return 0;

    if (fs > 0) {
        int fmin = S, fmax = -1;
        int lim = std::min(T - 1, ee + 16);
        for (int e = next_e; e <= lim; ++e) {
            if (!t2s[e].empty()) {
                fmin = std::min(fmin, t_smin[e]);
                fmax = std::max(fmax, t_smax[e]);
                if (fmax > fs - 1) break;
                if (fmax == fs - 1) {
                    bool ok = true;
                    for (int f = fmin; f <= fmax; ++f) {
                        if (!s2t[f].empty() && (s_tmin[f] < next_e || s_tmax[f] > e)) {
                            ok = false; break;
                        }
                    }
                    if (ok) { can_s = true; break; }
                }
            }
        }
    }
    if (can_s) return 1;

    for (int e = next_e; e < T; ++e) {
        if (!t2s[e].empty()) {
            if (t_smax[e] < fs) return 2;  // prev_f < fs (jumped right)
            if (t_smin[e] > fe) return 3;  // prev_f > fe (jumped left)
            return 3;
        }
    }
    return 3;  // DR
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, aln_path, lex_f2e_path, lex_e2f_path, out_path;
    std::string tmp_dir = "/work/tmp/extr_part";
    int max_len = 7;
    int top_k = 30;
    int min_count_multi = 1;  // if >1, prune phrase pairs with |f|>=2 and count < min_count_multi
    double orient_smooth = 0.5;
    int num_parts = 16;
    int num_threads = get_num_threads(4);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--aln") aln_path = next();
        else if (a == "--lex_f2e") lex_f2e_path = next();
        else if (a == "--lex_e2f") lex_e2f_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--tmp") tmp_dir = next();
        else if (a == "--max_len") max_len = std::min(MAX_PLEN, std::atoi(next()));
        else if (a == "--top_k") top_k = std::atoi(next());
        else if (a == "--min_count_multi") min_count_multi = std::atoi(next());
        else if (a == "--orient_smooth") orient_smooth = std::atof(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (src_path.empty() || tgt_path.empty() || aln_path.empty() || out_path.empty()) {
        std::cerr << "Usage: extract_phrases --src F --tgt E --aln A --lex_f2e LF --lex_e2f LE --out OUT\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::create_directories(tmp_dir);

    // Load corpora + build vocabs (0=<unk>, 1=<s>, 2=</s>, 3+=words)
    Vocab src_v, tgt_v;
    std::vector<std::vector<uint32_t>> srcs, tgts;
    std::vector<std::vector<std::pair<int, int>>> alns;
    {
        std::ifstream fs(src_path), ft(tgt_path), fa(aln_path);
        std::string ls, lt, la;
        std::vector<std::string> ts, tt, ta;
        while (std::getline(fs, ls) && std::getline(ft, lt) && std::getline(fa, la)) {
            split_ws(ls, ts);
            split_ws(lt, tt);
            split_ws(la, ta);
            std::vector<uint32_t> sv, tv;
            sv.reserve(ts.size());
            tv.reserve(tt.size());
            for (const auto& w : ts) sv.push_back(src_v.add(w));
            for (const auto& w : tt) tv.push_back(tgt_v.add(w));
            std::vector<std::pair<int, int>> av;
            av.reserve(ta.size());
            for (const auto& p : ta) {
                size_t d = p.find('-');
                if (d != std::string::npos) {
                    av.emplace_back(std::atoi(p.c_str()), std::atoi(p.c_str() + d + 1));
                }
            }
            srcs.push_back(std::move(sv));
            tgts.push_back(std::move(tv));
            alns.push_back(std::move(av));
        }
    }
    std::cerr << "[extract] Loaded " << srcs.size() << " pairs, src_v=" << src_v.size()
              << " tgt_v=" << tgt_v.size() << "\n";

    LexTable lex_f2e, lex_e2f;
    lex_f2e.load(lex_f2e_path, src_v, tgt_v);
    lex_e2f.load(lex_e2f_path, tgt_v, src_v);

    // Save vocabs alongside phrase table
    src_v.save(out_path + ".src_v");
    tgt_v.save(out_path + ".tgt_v");

    // Pass 1: extract raw phrase occurrences partitioned by src_hash % num_parts
    // Also count global c(e) via tgt partition files (compact: only SliceKey + count? Even faster: in-memory hash map of e counts?
    // Wait: max ~5M-8M unique target phrases of len<=7 -> let's count c(e) in partition files too to stay <1.5GB RAM!)
    std::vector<std::ofstream> pf(num_parts);
    for (int p = 0; p < num_parts; ++p) {
        pf[p].open(tmp_dir + "/p_" + std::to_string(p) + ".bin", std::ios::binary);
    }
    std::vector<std::ofstream> ef(num_parts);
    for (int p = 0; p < num_parts; ++p) {
        ef[p].open(tmp_dir + "/e_" + std::to_string(p) + ".bin", std::ios::binary);
    }

    uint64_t total_extracted = 0;
    uint64_t global_prev[4] = {0, 0, 0, 0};
    uint64_t global_next[4] = {0, 0, 0, 0};

    std::vector<std::vector<RawPhraseRec>> buf_p(num_parts);
    std::vector<std::vector<SliceKey>> buf_e(num_parts);
    for (int p = 0; p < num_parts; ++p) {
        buf_p[p].reserve(4096);
        buf_e[p].reserve(4096);
    }
    auto flush_p = [&](int p) {
        if (!buf_p[p].empty()) {
            pf[p].write(reinterpret_cast<const char*>(buf_p[p].data()),
                        buf_p[p].size() * sizeof(RawPhraseRec));
            buf_p[p].clear();
        }
    };
    auto flush_e = [&](int p) {
        if (!buf_e[p].empty()) {
            ef[p].write(reinterpret_cast<const char*>(buf_e[p].data()),
                        buf_e[p].size() * sizeof(SliceKey));
            buf_e[p].clear();
        }
    };

    std::vector<std::vector<int>> s2t, t2s;
    std::vector<int> s_tmin, s_tmax, t_smin, t_smax;
    SliceKeyHash sk_hash;

    for (size_t k = 0; k < srcs.size(); ++k) {
        const auto& fv = srcs[k];
        const auto& ev = tgts[k];
        int S = static_cast<int>(fv.size());
        int T = static_cast<int>(ev.size());
        if (S == 0 || T == 0) continue;

        s2t.assign(S, {}); t2s.assign(T, {});
        s_tmin.assign(S, T); s_tmax.assign(S, -1);
        t_smin.assign(T, S); t_smax.assign(T, -1);
        for (const auto& pr : alns[k]) {
            int j = pr.first, i = pr.second;
            if (j < 0 || j >= S || i < 0 || i >= T) continue;
            s2t[j].push_back(i);
            t2s[i].push_back(j);
            if (i < s_tmin[j]) s_tmin[j] = i;
            if (i > s_tmax[j]) s_tmax[j] = i;
            if (j < t_smin[i]) t_smin[i] = j;
            if (j > t_smax[i]) t_smax[i] = j;
        }

        for (int fs = 0; fs < S; ++fs) {
            int fe_lim = std::min(S - 1, fs + max_len - 1);
            int min_e = T, max_e = -1;
            for (int fe = fs; fe <= fe_lim; ++fe) {
                if (!s2t[fe].empty()) {
                    if (s_tmin[fe] < min_e) min_e = s_tmin[fe];
                    if (s_tmax[fe] > max_e) max_e = s_tmax[fe];
                }
                if (max_e < 0) continue;  // no aligned point yet
                if (max_e - min_e + 1 > max_len) break;

                // Check consistency of [min_e, max_e] against [fs, fe]
                bool ok = true;
                for (int e = min_e; e <= max_e; ++e) {
                    if (!t2s[e].empty() && (t_smin[e] < fs || t_smax[e] > fe)) {
                        ok = false; break;
                    }
                }
                if (!ok) continue;

                // Expand unaligned boundary target words within max_len
                int es = min_e;
                while (es >= 0 && (es == min_e || t2s[es].empty()) && (max_e - es + 1 <= max_len)) {
                    int ee = max_e;
                    while (ee < T && (ee == max_e || t2s[ee].empty()) && (ee - es + 1 <= max_len)) {
                        int flen = fe - fs + 1;
                        int elen = ee - es + 1;

                        // Compute lexical weights lex(e|f) and lex(f|e) and alignment bitmask
                        float l_ef = 1.0f;
                        for (int e = es; e <= ee; ++e) {
                            uint32_t e_id = ev[e] + 1u;
                            if (t2s[e].empty()) {
                                l_ef *= lex_f2e.get(0u, e_id);
                            } else {
                                float sum_p = 0.0f;
                                for (int j : t2s[e]) sum_p += lex_f2e.get(fv[j] + 1u, e_id);
                                l_ef *= (sum_p / static_cast<float>(t2s[e].size()));
                            }
                        }
                        float l_fe = 1.0f;
                        uint64_t mask = 0;
                        for (int j = fs; j <= fe; ++j) {
                            uint32_t f_id = fv[j] + 1u;
                            if (s2t[j].empty()) {
                                l_fe *= lex_e2f.get(0u, f_id);
                            } else {
                                float sum_p = 0.0f;
                                for (int e : s2t[j]) {
                                    sum_p += lex_e2f.get(ev[e] + 1u, f_id);
                                    mask |= (1ULL << ((j - fs) * MAX_PLEN + (e - es)));
                                }
                                l_fe *= (sum_p / static_cast<float>(s2t[j].size()));
                            }
                        }

                        int op = compute_hier_orient_prev(S, T, fs, fe, es, s2t, t2s, s_tmin, s_tmax, t_smin, t_smax);
                        int on = compute_hier_orient_next(S, T, fs, fe, ee, s2t, t2s, s_tmin, s_tmax, t_smin, t_smax);
                        global_prev[op]++;
                        global_next[on]++;

                        RawPhraseRec rec;
                        rec.flen = static_cast<uint8_t>(flen);
                        rec.elen = static_cast<uint8_t>(elen);
                        rec.orient_prev = static_cast<uint8_t>(op);
                        rec.orient_next = static_cast<uint8_t>(on);
                        rec.lex_fe = l_fe;
                        rec.lex_ef = l_ef;
                        rec.aln_mask = mask;
                        std::memset(rec.f, 0, sizeof(rec.f));
                        std::memset(rec.e, 0, sizeof(rec.e));
                        for (int i = 0; i < flen; ++i) rec.f[i] = fv[fs + i];
                        for (int i = 0; i < elen; ++i) rec.e[i] = ev[es + i];

                        SliceKey fsk;
                        fsk.len = rec.flen;
                        std::memcpy(fsk.tok, rec.f, sizeof(rec.f));
                        int pp = static_cast<int>(sk_hash(fsk) & (num_parts - 1));
                        buf_p[pp].push_back(rec);
                        if (buf_p[pp].size() >= 4096) flush_p(pp);

                        SliceKey esk;
                        esk.len = rec.elen;
                        std::memcpy(esk.tok, rec.e, sizeof(rec.e));
                        int ep = static_cast<int>(sk_hash(esk) & (num_parts - 1));
                        buf_e[ep].push_back(esk);
                        if (buf_e[ep].size() >= 4096) flush_e(ep);

                        ++total_extracted;
                        ++ee;
                    }
                    --es;
                }
            }
        }
    }
    for (int p = 0; p < num_parts; ++p) {
        flush_p(p); pf[p].close();
        flush_e(p); ef[p].close();
    }
    // Free alignment/lex memory we no longer need
    srcs.clear(); srcs.shrink_to_fit();
    tgts.clear(); tgts.shrink_to_fit();
    alns.clear(); alns.shrink_to_fit();
    lex_f2e.map = U64Map<float>{};
    lex_e2f.map = U64Map<float>{};

    double gp_tot = static_cast<double>(global_prev[0] + global_prev[1] + global_prev[2] + global_prev[3]);
    double gn_tot = static_cast<double>(global_next[0] + global_next[1] + global_next[2] + global_next[3]);
    double prior_prev[4], prior_next[4];
    for (int o = 0; o < 4; ++o) {
        prior_prev[o] = global_prev[o] / std::max(1.0, gp_tot);
        prior_next[o] = global_next[o] / std::max(1.0, gn_tot);
    }
    std::cerr << "[extract] Extracted " << total_extracted << " phrase occurrences.\n";
    std::cerr << "[extract] Global prev prior M/S/DL/DR = "
              << prior_prev[0] << "/" << prior_prev[1] << "/" << prior_prev[2] << "/" << prior_prev[3] << "\n";
    std::cerr << "[extract] Global next prior M/S/DL/DR = "
              << prior_next[0] << "/" << prior_next[1] << "/" << prior_next[2] << "/" << prior_next[3] << "\n";

    // Pass 2: aggregate c(e) across target partitions and keep as vector of maps (exact, collision-free!)
    // Also count total_e (singletons included). Note: using unordered_map per partition in parallel!
    std::vector<std::unordered_map<SliceKey, uint32_t, SliceKeyHash>> tgt_counts(num_parts);
    parallel_for(num_parts, num_threads, [&](size_t p0, size_t p1, int) {
        for (size_t p = p0; p < p1; ++p) {
            std::string path = tmp_dir + "/e_" + std::to_string(p) + ".bin";
            std::ifstream in(path, std::ios::binary);
            std::vector<SliceKey> chunk(4096);
            auto& mp = tgt_counts[p];
            mp.reserve(500000);
            while (in) {
                in.read(reinterpret_cast<char*>(chunk.data()), chunk.size() * sizeof(SliceKey));
                size_t got = in.gcount() / sizeof(SliceKey);
                for (size_t i = 0; i < got; ++i) mp[chunk[i]]++;
            }
            std::filesystem::remove(path);
        }
    });
    uint64_t uniq_e = 0;
    for (int p = 0; p < num_parts; ++p) uniq_e += tgt_counts[p].size();
    std::cerr << "[extract] Unique target phrases: " << uniq_e << "\n";

    // Pass 3: process each src partition independently, compute scores + hier-mslr + top_k, write binary output!
    // Binary format per source phrase group:
    //   uint8_t flen, uint32_t f[flen], uint16_t n_opts
    //   For each option:
    //     uint8_t elen, uint32_t e[elen], uint64_t aln_mask, uint32_t count,
    //     float feat[12] = {log_pfe, log_lex_fe, log_pef, log_lex_ef,
    //                       log_pm_p, log_ps_p, log_pdl_p, log_pdr_p,
    //                       log_pm_n, log_ps_n, log_pdl_n, log_pdr_n}
    std::vector<std::string> part_out(num_parts);
    std::vector<uint64_t> part_src_cnt(num_parts, 0), part_pair_cnt(num_parts, 0);

    parallel_for(num_parts, num_threads, [&](size_t p0, size_t p1, int) {
        for (size_t p = p0; p < p1; ++p) {
            std::string path = tmp_dir + "/p_" + std::to_string(p) + ".bin";
            std::ifstream in(path, std::ios::binary);
            std::unordered_map<PairKey, AggPair, PairKeyHash> pairs;
            std::unordered_map<SliceKey, uint32_t, SliceKeyHash> src_tot;
            pairs.reserve(1000000);
            src_tot.reserve(500000);
            std::vector<RawPhraseRec> chunk(4096);
            while (in) {
                in.read(reinterpret_cast<char*>(chunk.data()), chunk.size() * sizeof(RawPhraseRec));
                size_t got = in.gcount() / sizeof(RawPhraseRec);
                for (size_t i = 0; i < got; ++i) {
                    const auto& r = chunk[i];
                    PairKey pk;
                    pk.flen = r.flen; pk.elen = r.elen;
                    std::memcpy(pk.f, r.f, sizeof(pk.f));
                    std::memcpy(pk.e, r.e, sizeof(pk.e));
                    auto& ag = pairs[pk];
                    ag.count++;
                    if (r.lex_fe > ag.max_lex_fe) ag.max_lex_fe = r.lex_fe;
                    if (r.lex_ef > ag.max_lex_ef) ag.max_lex_ef = r.lex_ef;
                    ag.oprev[r.orient_prev]++;
                    ag.onext[r.orient_next]++;
                    float aln_sc = r.lex_fe * r.lex_ef;
                    if (aln_sc > ag.best_aln_score) {
                        ag.best_aln_score = aln_sc;
                        ag.best_aln = r.aln_mask;
                    }
                    SliceKey fsk;
                    fsk.len = r.flen;
                    std::memcpy(fsk.tok, r.f, sizeof(fsk.tok));
                    src_tot[fsk]++;
                }
            }
            std::filesystem::remove(path);

            // Group by source phrase
            struct Opt {
                uint8_t elen;
                uint32_t e[MAX_PLEN];
                uint64_t aln_mask;
                uint32_t count;
                float feat[12];
                float sort_sc;
            };
            std::unordered_map<SliceKey, std::vector<Opt>, SliceKeyHash> grouped;
            grouped.reserve(src_tot.size());

            for (const auto& kv : pairs) {
                const auto& pk = kv.first;
                const auto& ag = kv.second;
                if (pk.flen >= 2 && static_cast<int>(ag.count) < min_count_multi) continue;
                SliceKey fsk;
                fsk.len = pk.flen;
                std::memcpy(fsk.tok, pk.f, sizeof(fsk.tok));
                SliceKey esk;
                esk.len = pk.elen;
                std::memcpy(esk.tok, pk.e, sizeof(esk.tok));

                uint32_t cf = src_tot[fsk];
                int ep = static_cast<int>(sk_hash(esk) & (num_parts - 1));
                auto it_e = tgt_counts[ep].find(esk);
                uint32_t ce = (it_e == tgt_counts[ep].end()) ? ag.count : it_e->second;

                float pef = static_cast<float>(ag.count) / static_cast<float>(std::max(1u, cf));
                float pfe = static_cast<float>(ag.count) / static_cast<float>(std::max(1u, ce));
                float l_ef = std::max(ag.max_lex_ef, 1e-12f);
                float l_fe = std::max(ag.max_lex_fe, 1e-12f);

                Opt o;
                o.elen = pk.elen;
                std::memcpy(o.e, pk.e, sizeof(o.e));
                o.aln_mask = ag.best_aln;
                o.count = ag.count;
                o.feat[0] = std::log(std::max(pfe, 1e-12f));
                o.feat[1] = std::log(l_fe);
                o.feat[2] = std::log(std::max(pef, 1e-12f));
                o.feat[3] = std::log(l_ef);

                float denom_p = static_cast<float>(ag.count) + static_cast<float>(orient_smooth);
                float denom_n = static_cast<float>(ag.count) + static_cast<float>(orient_smooth);
                for (int oi = 0; oi < 4; ++oi) {
                    float pp_v = (ag.oprev[oi] + orient_smooth * prior_prev[oi]) / denom_p;
                    float pn_v = (ag.onext[oi] + orient_smooth * prior_next[oi]) / denom_n;
                    o.feat[4 + oi] = std::log(std::max(pp_v, 1e-7f));
                    o.feat[8 + oi] = std::log(std::max(pn_v, 1e-7f));
                }
                o.sort_sc = 0.2f * (o.feat[0] + o.feat[1] + o.feat[2] + o.feat[3]);
                grouped[fsk].push_back(o);
            }

            std::string opath = tmp_dir + "/out_" + std::to_string(p) + ".bin";
            part_out[p] = opath;
            std::ofstream out(opath, std::ios::binary);
            uint64_t sc = 0, pc = 0;
            for (auto& gkv : grouped) {
                auto& opts = gkv.second;
                if (opts.empty()) continue;
                if (static_cast<int>(opts.size()) > top_k) {
                    std::partial_sort(opts.begin(), opts.begin() + top_k, opts.end(),
                                      [](const Opt& a, const Opt& b) { return a.sort_sc > b.sort_sc; });
                    opts.resize(top_k);
                } else {
                    std::sort(opts.begin(), opts.end(),
                              [](const Opt& a, const Opt& b) { return a.sort_sc > b.sort_sc; });
                }
                uint8_t fl = gkv.first.len;
                uint16_t no = static_cast<uint16_t>(opts.size());
                out.write(reinterpret_cast<const char*>(&fl), 1);
                out.write(reinterpret_cast<const char*>(gkv.first.tok), fl * sizeof(uint32_t));
                out.write(reinterpret_cast<const char*>(&no), sizeof(no));
                for (const auto& o : opts) {
                    out.write(reinterpret_cast<const char*>(&o.elen), 1);
                    out.write(reinterpret_cast<const char*>(o.e), o.elen * sizeof(uint32_t));
                    out.write(reinterpret_cast<const char*>(&o.aln_mask), sizeof(o.aln_mask));
                    out.write(reinterpret_cast<const char*>(&o.count), sizeof(o.count));
                    out.write(reinterpret_cast<const char*>(o.feat), sizeof(o.feat));
                }
                sc++;
                pc += no;
            }
            part_src_cnt[p] = sc;
            part_pair_cnt[p] = pc;
        }
    });

    // Concatenate parts into single phrase table file with header
    uint64_t tot_src = 0, tot_pairs = 0;
    for (int p = 0; p < num_parts; ++p) {
        tot_src += part_src_cnt[p];
        tot_pairs += part_pair_cnt[p];
    }
    {
        std::ofstream out(out_path, std::ios::binary);
        uint32_t magic = 0x50544231u;
        uint32_t ml = static_cast<uint32_t>(max_len);
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&ml), sizeof(ml));
        out.write(reinterpret_cast<const char*>(&tot_src), sizeof(tot_src));
        out.write(reinterpret_cast<const char*>(&tot_pairs), sizeof(tot_pairs));
        for (int p = 0; p < num_parts; ++p) {
            std::ifstream in(part_out[p], std::ios::binary);
            out << in.rdbuf();
            in.close();
            std::filesystem::remove(part_out[p]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[extract] Done in " << std::chrono::duration<double>(t1 - t0).count()
              << "s. uniq_src=" << tot_src << " kept_pairs=" << tot_pairs << "\n";
    return 0;
}
