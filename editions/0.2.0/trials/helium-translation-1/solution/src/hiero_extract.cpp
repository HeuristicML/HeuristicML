#include "common.hpp"
#include <chrono>
#include <filesystem>
#include <iomanip>

using namespace smt;

static constexpr uint32_t NT1 = 0xFFFFFFFEu;
static constexpr uint32_t NT2 = 0xFFFFFFFDu;
static constexpr int MAX_SRC_RHS = 5;
static constexpr int MAX_TGT_RHS = 7;
static constexpr int MAX_INIT_SRC = 6;
static constexpr int MAX_INIT_TGT = 6;
static constexpr int MAX_PHRASE_LEN = 6;

struct LexTable {
    U64Map<float> map;
    void load(const std::string& path, Vocab& cond_v, Vocab& pred_v) {
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open lex: " << path << "\n"; std::exit(1); }
        std::string pw, cw;
        float pr;
        map.init(1 << 22);
        while (in >> pw >> cw >> pr) {
            uint32_t cid = (cw == "NULL") ? 0u : (cond_v.get(cw) + 1u);
            uint32_t pid = (pw == "NULL") ? 0u : (pred_v.get(pw) + 1u);
            if ((cw != "NULL" && cid == 1u) || (pw != "NULL" && pid == 1u)) continue;
            uint64_t key = (static_cast<uint64_t>(cid) << 32) | static_cast<uint64_t>(pid);
            map.get_or_insert(key) = pr;
        }
    }
    inline float get(uint32_t cid, uint32_t pid) const {
        const float* p = map.find((static_cast<uint64_t>(cid) << 32) | static_cast<uint64_t>(pid));
        return p ? *p : 1e-7f;
    }
};

struct RawRule {
    uint8_t slen, tlen, arity, inverted;
    float frac_cnt;
    float lex_fe, lex_ef;
    uint32_t s[MAX_PHRASE_LEN];
    uint32_t t[MAX_TGT_RHS];
};

struct RhsKey {
    uint8_t len;
    uint32_t tok[MAX_TGT_RHS];
    bool operator==(const RhsKey& o) const {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) if (tok[i] != o.tok[i]) return false;
        return true;
    }
};

struct RhsHash {
    size_t operator()(const RhsKey& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ k.len;
        for (uint8_t i = 0; i < k.len; ++i) h = splitmix64(h * 1000003ULL + k.tok[i] + 19ULL);
        return static_cast<size_t>(h);
    }
};

struct RuleKey {
    uint8_t slen, tlen;
    uint32_t s[MAX_PHRASE_LEN];
    uint32_t t[MAX_TGT_RHS];
    bool operator==(const RuleKey& o) const {
        if (slen != o.slen || tlen != o.tlen) return false;
        for (uint8_t i = 0; i < slen; ++i) if (s[i] != o.s[i]) return false;
        for (uint8_t i = 0; i < tlen; ++i) if (t[i] != o.t[i]) return false;
        return true;
    }
};

struct RuleKeyHash {
    size_t operator()(const RuleKey& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(k.slen) << 8) ^ k.tlen;
        for (uint8_t i = 0; i < k.slen; ++i) h = splitmix64(h * 1000003ULL + k.s[i] + 19ULL);
        for (uint8_t i = 0; i < k.tlen; ++i) h = splitmix64(h * 1000033ULL + k.t[i] + 37ULL);
        return static_cast<size_t>(h);
    }
};

struct AggRule {
    double count = 0.0;
    uint32_t raw_cnt = 0;
    float max_lex_fe = 0.0f;
    float max_lex_ef = 0.0f;
    uint8_t arity = 0;
    uint8_t inverted = 0;
};

struct InitPhrase {
    int fs, fe, es, ee;
    float lex_fe, lex_ef;
};

int main(int argc, char** argv) {
    std::string src_path, tgt_path, aln_path, lex_f2e_path, lex_e2f_path, out_path;
    std::string tmp_dir = "/work/tmp/hiero_part";
    int top_k = 20;
    int min_cnt_abs = 2;  // prune 1-NT/2-NT rules with count < min_cnt_abs
    int min_cnt_lex = 1;
    int num_parts = 32;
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
        else if (a == "--top_k") top_k = std::atoi(next());
        else if (a == "--min_cnt_abs") min_cnt_abs = std::atoi(next());
        else if (a == "--min_cnt_lex") min_cnt_lex = std::atoi(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::create_directories(tmp_dir);

    Vocab src_v, tgt_v;
    std::vector<std::vector<uint32_t>> srcs, tgts;
    std::vector<std::vector<std::pair<int, int>>> alns;
    {
        std::ifstream fs(src_path), ft(tgt_path), fa(aln_path);
        std::string ls, lt, la;
        std::vector<std::string> ts, tt, ta;
        while (std::getline(fs, ls) && std::getline(ft, lt) && std::getline(fa, la)) {
            split_ws(ls, ts); split_ws(lt, tt); split_ws(la, ta);
            std::vector<uint32_t> sv, tv;
            sv.reserve(ts.size()); tv.reserve(tt.size());
            for (const auto& w : ts) sv.push_back(src_v.add(w));
            for (const auto& w : tt) tv.push_back(tgt_v.add(w));
            std::vector<std::pair<int, int>> av;
            av.reserve(ta.size());
            for (const auto& p : ta) {
                size_t d = p.find('-');
                if (d != std::string::npos) av.emplace_back(std::atoi(p.c_str()), std::atoi(p.c_str() + d + 1));
            }
            srcs.push_back(std::move(sv));
            tgts.push_back(std::move(tv));
            alns.push_back(std::move(av));
        }
    }
    LexTable lex_f2e, lex_e2f;
    lex_f2e.load(lex_f2e_path, src_v, tgt_v);
    lex_e2f.load(lex_e2f_path, tgt_v, src_v);
    src_v.save(out_path + ".src_v");
    tgt_v.save(out_path + ".tgt_v");

    std::vector<std::ofstream> pf(num_parts), ef(num_parts);
    std::vector<std::vector<RawRule>> bp(num_parts);
    std::vector<std::vector<std::pair<RhsKey, float>>> be(num_parts);
    for (int p = 0; p < num_parts; ++p) {
        pf[p].open(tmp_dir + "/hp_" + std::to_string(p) + ".bin", std::ios::binary);
        ef[p].open(tmp_dir + "/he_" + std::to_string(p) + ".bin", std::ios::binary);
        bp[p].reserve(4096);
        be[p].reserve(4096);
    }
    RhsHash rhs_h;
    auto emit_rule = [&](const RawRule& r) {
        RhsKey sk, tk;
        sk.len = r.slen; std::memset(sk.tok, 0, sizeof(sk.tok));
        std::memcpy(sk.tok, r.s, r.slen * sizeof(uint32_t));
        tk.len = r.tlen; std::memset(tk.tok, 0, sizeof(tk.tok));
        std::memcpy(tk.tok, r.t, r.tlen * sizeof(uint32_t));
        int sp = static_cast<int>(rhs_h(sk) & (num_parts - 1));
        int ep = static_cast<int>(rhs_h(tk) & (num_parts - 1));
        bp[sp].push_back(r);
        if (bp[sp].size() >= 4096) {
            pf[sp].write(reinterpret_cast<const char*>(bp[sp].data()), bp[sp].size() * sizeof(RawRule));
            bp[sp].clear();
        }
        be[ep].emplace_back(tk, r.frac_cnt);
        if (be[ep].size() >= 4096) {
            ef[ep].write(reinterpret_cast<const char*>(be[ep].data()), be[ep].size() * sizeof(std::pair<RhsKey, float>));
            be[ep].clear();
        }
    };

    std::vector<std::vector<int>> s2t, t2s;
    std::vector<int> s_tmin, s_tmax, t_smin, t_smax;
    std::vector<InitPhrase> init_p;
    // Fast lookup of valid tight initial phrases (no boundary unaligned expansion for sub-phrases!)
    // Use tight aligned phrases for NTs, and full expanded phrases for outer rule!
    uint64_t tot_emitted = 0;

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
            s2t[j].push_back(i); t2s[i].push_back(j);
            if (i < s_tmin[j]) s_tmin[j] = i;
            if (i > s_tmax[j]) s_tmax[j] = i;
            if (j < t_smin[i]) t_smin[i] = j;
            if (j > t_smax[i]) t_smax[i] = j;
        }

        // Collect all tight consistent phrases up to MAX_INIT_SRC x MAX_INIT_TGT
        // Store per-sentence in flat vector indexed by (fs, fe) via tight_list
        init_p.clear();
        std::vector<std::vector<std::pair<int, int>>> tight_by_f(S);  // fs -> list of (fe, tight_idx)
        struct TightSpan { int fs, fe, es, ee; };
        std::vector<TightSpan> tights;

        for (int fs = 0; fs < S; ++fs) {
            int fe_lim = std::min(S - 1, fs + MAX_INIT_SRC - 1);
            int min_e = T, max_e = -1;
            for (int fe = fs; fe <= fe_lim; ++fe) {
                if (!s2t[fe].empty()) {
                    if (s_tmin[fe] < min_e) min_e = s_tmin[fe];
                    if (s_tmax[fe] > max_e) max_e = s_tmax[fe];
                }
                if (max_e < 0) continue;
                if (max_e - min_e + 1 > MAX_INIT_TGT) break;
                bool ok = true;
                for (int e = min_e; e <= max_e; ++e) {
                    if (!t2s[e].empty() && (t_smin[e] < fs || t_smax[e] > fe)) { ok = false; break; }
                }
                if (!ok) continue;
                int tid = static_cast<int>(tights.size());
                tights.push_back({fs, fe, min_e, max_e});
                tight_by_f[fs].emplace_back(fe, tid);
            }
        }

        // Helper: lexical weight over *terminal* positions only
        auto calc_lex = [&](int fs, int fe, int es, int ee,
                            int n1fs, int n1fe, int n1es, int n1ee,
                            int n2fs, int n2fe, int n2es, int n2ee,
                            float& out_lfe, float& out_lef) {
            float lef = 1.0f;
            for (int e = es; e <= ee; ++e) {
                if ((n1es >= 0 && e >= n1es && e <= n1ee) || (n2es >= 0 && e >= n2es && e <= n2ee)) continue;
                uint32_t eid = ev[e] + 1u;
                if (t2s[e].empty()) lef *= lex_f2e.get(0u, eid);
                else {
                    float sp = 0.0f; int cnt = 0;
                    for (int j : t2s[e]) {
                        if ((n1fs >= 0 && j >= n1fs && j <= n1fe) || (n2fs >= 0 && j >= n2fs && j <= n2fe)) continue;
                        sp += lex_f2e.get(fv[j] + 1u, eid);
                        ++cnt;
                    }
                    lef *= (cnt > 0 ? sp / cnt : lex_f2e.get(0u, eid));
                }
            }
            float lfe = 1.0f;
            for (int j = fs; j <= fe; ++j) {
                if ((n1fs >= 0 && j >= n1fs && j <= n1fe) || (n2fs >= 0 && j >= n2fs && j <= n2fe)) continue;
                uint32_t fid = fv[j] + 1u;
                if (s2t[j].empty()) lfe *= lex_e2f.get(0u, fid);
                else {
                    float sp = 0.0f; int cnt = 0;
                    for (int e : s2t[j]) {
                        if ((n1es >= 0 && e >= n1es && e <= n1ee) || (n2es >= 0 && e >= n2es && e <= n2ee)) continue;
                        sp += lex_e2f.get(ev[e] + 1u, fid);
                        ++cnt;
                    }
                    lfe *= (cnt > 0 ? sp / cnt : lex_e2f.get(0u, fid));
                }
            }
            out_lfe = lfe;
            out_lef = lef;
        };

        // For each tight outer phrase, emit:
        // (a) 0-NT phrasal rules (including unaligned target boundary expansions up to MAX_PHRASE_LEN!)
        // (b) 1-NT and 2-NT abstract rules (from tight inner phrases strictly smaller than outer span!)
        for (const auto& op : tights) {
            int fs = op.fs, fe = op.fe, es0 = op.es, ee0 = op.ee;
            int flen = fe - fs + 1;

            // (a) 0-NT phrases (with boundary expansion up to MAX_PHRASE_LEN)
            if (flen <= MAX_PHRASE_LEN) {
                int es = es0;
                while (es >= 0 && (es == es0 || t2s[es].empty()) && (ee0 - es + 1 <= MAX_PHRASE_LEN)) {
                    int ee = ee0;
                    while (ee < T && (ee == ee0 || t2s[ee].empty()) && (ee - es + 1 <= MAX_PHRASE_LEN)) {
                        RawRule r{};
                        r.slen = static_cast<uint8_t>(flen);
                        r.tlen = static_cast<uint8_t>(ee - es + 1);
                        r.arity = 0; r.inverted = 0; r.frac_cnt = 1.0f;
                        for (int i = 0; i < flen; ++i) r.s[i] = fv[fs + i];
                        for (int i = 0; i < r.tlen; ++i) r.t[i] = ev[es + i];
                        calc_lex(fs, fe, es, ee, -1,-1,-1,-1, -1,-1,-1,-1, r.lex_fe, r.lex_ef);
                        emit_rule(r);
                        ++tot_emitted;
                        ++ee;
                    }
                    --es;
                }
            }

            // (b) Collect valid tight sub-phrases strictly inside [fs, fe] x [es0, ee0]
            if (flen < 2) continue;
            std::vector<int> subs;
            for (int f1 = fs; f1 <= fe; ++f1) {
                for (const auto& pe : tight_by_f[f1]) {
                    int f2 = pe.first;
                    if (f2 > fe) continue;
                    if (f1 == fs && f2 == fe) continue;  // must leave >=1 source terminal!
                    const auto& sp = tights[pe.second];
                    if (sp.es >= es0 && sp.ee <= ee0) {
                        subs.push_back(pe.second);
                    }
                }
            }
            if (subs.empty() || subs.size() > 14) continue;

            // Collect all valid 1-NT and 2-NT abstract rules for this outer phrase, then assign fractional count 1/N
            std::vector<RawRule> local_abs;
            // 1-NT rules
            for (int si : subs) {
                const auto& a = tights[si];
                int sl = (a.fs - fs) + 1 + (fe - a.fe);
                int tl = (a.es - es0) + 1 + (ee0 - a.ee);
                if (sl > MAX_SRC_RHS || tl > MAX_TGT_RHS || sl < 2 || tl < 2) continue;
                if ((a.fe - a.fs + 1) < 1 || (fe - fs + 1) > 6) continue;
                bool has_aln_t = false;
                for (int j = fs; j < a.fs; ++j) if (!s2t[j].empty()) has_aln_t = true;
                for (int j = a.fe + 1; j <= fe; ++j) if (!s2t[j].empty()) has_aln_t = true;
                if (!has_aln_t) continue;
                RawRule r{};
                r.slen = static_cast<uint8_t>(sl);
                r.tlen = static_cast<uint8_t>(tl);
                r.arity = 1; r.inverted = 0;
                int p = 0;
                for (int j = fs; j < a.fs; ++j) r.s[p++] = fv[j];
                r.s[p++] = NT1;
                for (int j = a.fe + 1; j <= fe; ++j) r.s[p++] = fv[j];
                p = 0;
                for (int e = es0; e < a.es; ++e) r.t[p++] = ev[e];
                r.t[p++] = NT1;
                for (int e = a.ee + 1; e <= ee0; ++e) r.t[p++] = ev[e];
                calc_lex(fs, fe, es0, ee0, a.fs, a.fe, a.es, a.ee, -1,-1,-1,-1, r.lex_fe, r.lex_ef);
                local_abs.push_back(r);
            }
            // 2-NT rules (only non-overlapping on both src & tgt, non-adjacent on src per Chiang 2005!)
            // Cap subs check cleanly for long spans (limit to <= 25 subs if huge)
            int ns = static_cast<int>(subs.size());
            if (ns <= 20 && flen >= 3) {
                for (int i1 = 0; i1 < ns; ++i1) {
                    const auto& a = tights[subs[i1]];
                    for (int i2 = 0; i2 < ns; ++i2) {
                        const auto& b = tights[subs[i2]];
                        // Require a strictly before b on source with >= 1 terminal gap between them!
                        if (b.fs <= a.fe + 1) continue;
                        // Require non-overlapping on target
                        bool mono = (a.ee < b.es);
                        bool inv = (b.ee < a.es);
                        if (!mono && !inv) continue;
                        int sl = (a.fs - fs) + 1 + (b.fs - a.fe - 1) + 1 + (fe - b.fe);
                        int tl = (ee0 - es0 + 1) - (a.ee - a.es + 1) - (b.ee - b.es + 1) + 2;
                        if (sl > MAX_SRC_RHS || tl > MAX_TGT_RHS) continue;
                        bool has_aln2 = false;
                        for (int j = fs; j < a.fs; ++j) if (!s2t[j].empty()) has_aln2 = true;
                        for (int j = a.fe + 1; j < b.fs; ++j) if (!s2t[j].empty()) has_aln2 = true;
                        for (int j = b.fe + 1; j <= fe; ++j) if (!s2t[j].empty()) has_aln2 = true;
                        if (!has_aln2) continue;
                        RawRule r{};
                        r.slen = static_cast<uint8_t>(sl);
                        r.tlen = static_cast<uint8_t>(tl);
                        r.arity = 2; r.inverted = inv ? 1 : 0;
                        int p = 0;
                        for (int j = fs; j < a.fs; ++j) r.s[p++] = fv[j];
                        r.s[p++] = NT1;
                        for (int j = a.fe + 1; j < b.fs; ++j) r.s[p++] = fv[j];
                        r.s[p++] = NT2;
                        for (int j = b.fe + 1; j <= fe; ++j) r.s[p++] = fv[j];
                        p = 0;
                        if (mono) {
                            for (int e = es0; e < a.es; ++e) r.t[p++] = ev[e];
                            r.t[p++] = NT1;
                            for (int e = a.ee + 1; e < b.es; ++e) r.t[p++] = ev[e];
                            r.t[p++] = NT2;
                            for (int e = b.ee + 1; e <= ee0; ++e) r.t[p++] = ev[e];
                        } else {
                            for (int e = es0; e < b.es; ++e) r.t[p++] = ev[e];
                            r.t[p++] = NT2;
                            for (int e = b.ee + 1; e < a.es; ++e) r.t[p++] = ev[e];
                            r.t[p++] = NT1;
                            for (int e = a.ee + 1; e <= ee0; ++e) r.t[p++] = ev[e];
                        }
                        calc_lex(fs, fe, es0, ee0, a.fs, a.fe, a.es, a.ee, b.fs, b.fe, b.es, b.ee, r.lex_fe, r.lex_ef);
                        local_abs.push_back(r);
                    }
                }
            }
            if (!local_abs.empty()) {
                float fc = 1.0f / static_cast<float>(local_abs.size());
                for (auto& r : local_abs) {
                    r.frac_cnt = fc;
                    emit_rule(r);
                    ++tot_emitted;
                }
            }
        }
    }
    for (int p = 0; p < num_parts; ++p) {
        if (!bp[p].empty()) pf[p].write(reinterpret_cast<const char*>(bp[p].data()), bp[p].size() * sizeof(RawRule));
        pf[p].close();
        if (!be[p].empty()) ef[p].write(reinterpret_cast<const char*>(be[p].data()), be[p].size() * sizeof(std::pair<RhsKey, float>));
        ef[p].close();
    }
    srcs.clear(); tgts.clear(); alns.clear();
    lex_f2e.map = U64Map<float>{}; lex_e2f.map = U64Map<float>{};
    std::cerr << "[hiero_extract] Pass1 emitted " << tot_emitted << " raw rules in " << std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() << "s\n";

    // Pass 2: sum target fractional counts c(e)
    std::vector<std::unordered_map<RhsKey, double, RhsHash>> tgt_cnt(num_parts);
    parallel_for(num_parts, num_threads, [&](size_t p0, size_t p1, int) {
        for (size_t p = p0; p < p1; ++p) {
            std::string path = tmp_dir + "/he_" + std::to_string(p) + ".bin";
            std::ifstream in(path, std::ios::binary);
            auto& mp = tgt_cnt[p];
            mp.reserve(500000);
            std::vector<std::pair<RhsKey, float>> ch(4096);
            while (in) {
                in.read(reinterpret_cast<char*>(ch.data()), ch.size() * sizeof(std::pair<RhsKey, float>));
                size_t got = in.gcount() / sizeof(std::pair<RhsKey, float>);
                for (size_t i = 0; i < got; ++i) mp[ch[i].first] += ch[i].second;
            }
            std::filesystem::remove(path);
        }
    });

    std::cerr << "[hiero_extract] Pass2 done in " << std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() << "s\n";
    // Pass 3: aggregate rules by src RHS, prune & keep top_k, write binary grammar!
    // Binary format (magic 0x48494531):
    //   per src RHS: uint8_t slen, uint32_t s[slen], uint16_t n_opts
    //   per opt: uint8_t tlen, uint8_t arity, uint8_t inverted, uint8_t pad,
    //            uint32_t t[tlen], float count, float feat[4] (log_pfe, log_lfe, log_pef, log_lef)
    std::vector<std::string> part_out(num_parts);
    std::vector<uint64_t> p_src(num_parts, 0), p_rul(num_parts, 0), p_abs(num_parts, 0), p_inv(num_parts, 0);
    parallel_for(num_parts, num_threads, [&](size_t p0, size_t p1, int) {
        for (size_t p = p0; p < p1; ++p) {
            std::string path = tmp_dir + "/hp_" + std::to_string(p) + ".bin";
            std::ifstream in(path, std::ios::binary);
            std::unordered_map<RuleKey, AggRule, RuleKeyHash> rules;
            std::unordered_map<RhsKey, double, RhsHash> src_tot;
            rules.reserve(1000000); src_tot.reserve(500000);
            std::vector<RawRule> ch(4096);
            while (in) {
                in.read(reinterpret_cast<char*>(ch.data()), ch.size() * sizeof(RawRule));
                size_t got = in.gcount() / sizeof(RawRule);
                for (size_t i = 0; i < got; ++i) {
                    const auto& r = ch[i];
                    RuleKey rk;
                    rk.slen = r.slen; rk.tlen = r.tlen;
                    std::memset(rk.s, 0, sizeof(rk.s));
                    std::memset(rk.t, 0, sizeof(rk.t));
                    std::memcpy(rk.s, r.s, r.slen * sizeof(uint32_t));
                    std::memcpy(rk.t, r.t, r.tlen * sizeof(uint32_t));
                    auto& ag = rules[rk];
                    ag.count += r.frac_cnt;
                    ag.raw_cnt++;
                    ag.arity = r.arity;
                    ag.inverted = r.inverted;
                    if (r.lex_fe > ag.max_lex_fe) ag.max_lex_fe = r.lex_fe;
                    if (r.lex_ef > ag.max_lex_ef) ag.max_lex_ef = r.lex_ef;
                    RhsKey sk; sk.len = r.slen;
                    std::memset(sk.tok, 0, sizeof(sk.tok));
                    std::memcpy(sk.tok, r.s, r.slen * sizeof(uint32_t));
                    src_tot[sk] += r.frac_cnt;
                }
            }
            std::filesystem::remove(path);

            struct Opt {
                uint8_t tlen, arity, inverted;
                uint32_t t[MAX_TGT_RHS];
                float count;
                float feat[4];
                float sort_sc;
            };
            std::unordered_map<RhsKey, std::vector<Opt>, RhsHash> grouped;
            for (const auto& kv : rules) {
                const auto& rk = kv.first;
                const auto& ag = kv.second;
                if (ag.arity >= 1 && static_cast<int>(ag.raw_cnt) < min_cnt_abs) continue;
                if (ag.arity == 0 && static_cast<int>(ag.raw_cnt) < min_cnt_lex) continue;
                RhsKey sk; sk.len = rk.slen;
                std::memset(sk.tok, 0, sizeof(sk.tok));
                std::memcpy(sk.tok, rk.s, rk.slen * sizeof(uint32_t));
                RhsKey tk; tk.len = rk.tlen;
                std::memset(tk.tok, 0, sizeof(tk.tok));
                std::memcpy(tk.tok, rk.t, rk.tlen * sizeof(uint32_t));
                double cf = std::max(ag.count, src_tot[sk]);
                int ep = static_cast<int>(rhs_h(tk) & (num_parts - 1));
                auto it = tgt_cnt[ep].find(tk);
                double ce = (it == tgt_cnt[ep].end()) ? ag.count : std::max(ag.count, it->second);
                Opt o;
                o.tlen = rk.tlen; o.arity = ag.arity; o.inverted = ag.inverted;
                std::memcpy(o.t, rk.t, rk.tlen * sizeof(uint32_t));
                o.count = static_cast<float>(ag.raw_cnt);
                o.feat[0] = static_cast<float>(std::log(std::max(1e-12, ag.count / ce)));
                o.feat[1] = std::log(std::max(1e-12f, ag.max_lex_fe));
                o.feat[2] = static_cast<float>(std::log(std::max(1e-12, ag.count / cf)));
                o.feat[3] = std::log(std::max(1e-12f, ag.max_lex_ef));
                o.sort_sc = 0.25f * (o.feat[0] + o.feat[1] + o.feat[2] + o.feat[3]);
                grouped[sk].push_back(o);
            }
            std::string opath = tmp_dir + "/hout_" + std::to_string(p) + ".bin";
            part_out[p] = opath;
            std::ofstream out(opath, std::ios::binary);
            for (auto& gkv : grouped) {
                auto& opts = gkv.second;
                if (opts.empty()) continue;
                // Keep lexical top_k separately from abstract if many? Partial sort all together by sort_sc
                if (static_cast<int>(opts.size()) > top_k) {
                    std::partial_sort(opts.begin(), opts.begin() + top_k, opts.end(),
                                      [](const Opt& a, const Opt& b) { return a.sort_sc > b.sort_sc; });
                    opts.resize(top_k);
                } else {
                    std::sort(opts.begin(), opts.end(),
                              [](const Opt& a, const Opt& b) { return a.sort_sc > b.sort_sc; });
                }
                uint8_t sl = gkv.first.len;
                uint16_t no = static_cast<uint16_t>(opts.size());
                out.write(reinterpret_cast<const char*>(&sl), 1);
                out.write(reinterpret_cast<const char*>(gkv.first.tok), sl * sizeof(uint32_t));
                out.write(reinterpret_cast<const char*>(&no), sizeof(no));
                for (const auto& o : opts) {
                    uint8_t pad = 0;
                    out.write(reinterpret_cast<const char*>(&o.tlen), 1);
                    out.write(reinterpret_cast<const char*>(&o.arity), 1);
                    out.write(reinterpret_cast<const char*>(&o.inverted), 1);
                    out.write(reinterpret_cast<const char*>(&pad), 1);
                    out.write(reinterpret_cast<const char*>(o.t), o.tlen * sizeof(uint32_t));
                    out.write(reinterpret_cast<const char*>(&o.count), sizeof(o.count));
                    out.write(reinterpret_cast<const char*>(o.feat), sizeof(o.feat));
                }
                p_src[p]++; p_rul[p] += no;
                for (const auto& o : opts) { if (o.arity > 0) p_abs[p]++; if (o.inverted) p_inv[p]++; }
            }
        }
    });

    uint64_t tot_s = 0, tot_r = 0, tot_a = 0, tot_i = 0;
    for (int p = 0; p < num_parts; ++p) { tot_s += p_src[p]; tot_r += p_rul[p]; tot_a += p_abs[p]; tot_i += p_inv[p]; }
    {
        std::ofstream out(out_path, std::ios::binary);
        uint32_t magic = 0x48494531u;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&tot_s), sizeof(tot_s));
        out.write(reinterpret_cast<const char*>(&tot_r), sizeof(tot_r));
        for (int p = 0; p < num_parts; ++p) {
            std::ifstream in(part_out[p], std::ios::binary);
            out << in.rdbuf();
            in.close();
            std::filesystem::remove(part_out[p]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[hiero_extract] Done in " << std::chrono::duration<double>(t1 - t0).count()
              << "s. uniq_src=" << tot_s << " kept_rules=" << tot_r << " abs=" << tot_a << " inv=" << tot_i << "\n";
    return 0;
}
