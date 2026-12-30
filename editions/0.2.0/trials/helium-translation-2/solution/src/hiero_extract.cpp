#include "hiero_common.hpp"
#include <chrono>
#include <iomanip>
#include <unistd.h>

using namespace smt;

static constexpr int NUM_SHARDS = 16;

struct HPacked {
    uint32_t w[7];
    uint8_t len;
    uint64_t hash;
    bool operator==(const HPacked& o) const {
        if (len != o.len || hash != o.hash) return false;
        for (int i = 0; i < len; ++i) if (w[i] != o.w[i]) return false;
        return true;
    }
};
struct HPackedHash { size_t operator()(const HPacked& k) const { return static_cast<size_t>(k.hash); } };

struct HKey {
    HPacked src, tgt;
    bool operator==(const HKey& o) const { return src == o.src && tgt == o.tgt; }
};
struct HKeyHash {
    size_t operator()(const HKey& k) const {
        return static_cast<size_t>(splitmix64(k.src.hash ^ (k.tgt.hash * 0x9e3779b97f4a7c15ULL)));
    }
};

static inline HPacked pack_h(const uint32_t* w, int len) {
    HPacked p;
    p.len = static_cast<uint8_t>(len);
    for (int i = 0; i < len; ++i) p.w[i] = w[i];
    for (int i = len; i < 7; ++i) p.w[i] = 0;
    p.hash = hash_u32_vec(w, static_cast<size_t>(len));
    return p;
}

#pragma pack(push, 1)
struct RawHRec {
    uint8_t slen, tlen, flags; // flags: bit2=swap, bit3=mono, bit4=has_nt
    uint32_t sw[5];
    uint32_t tw[7];
    float frac;
    float lex_fe;
    float lex_ef;
};
#pragma pack(pop)

struct HStat {
    float count = 0.0f;
    uint32_t raw_cnt = 0;
    float max_lex_fe = 0.0f;
    float max_lex_ef = 0.0f;
    uint8_t flags = 0;
};

static void compute_lex(
    const std::vector<std::vector<uint32_t>>& src_sents,
    const std::vector<std::vector<uint32_t>>& tgt_sents,
    const std::vector<std::vector<AlignPair>>& aligns,
    size_t Vs, size_t Vt,
    std::vector<std::vector<std::pair<uint32_t, float>>>& lex_ef,
    std::vector<std::vector<std::pair<uint32_t, float>>>& lex_fe
) {
    std::unordered_map<PairKey, uint32_t, PairKeyHash> cef, cfe;
    cef.reserve(3000000); cfe.reserve(3000000);
    std::vector<uint64_t> tot_f(Vs, 0), tot_e(Vt, 0);
    std::vector<uint8_t> sa, ta;
    for (size_t s = 0; s < src_sents.size(); ++s) {
        const auto& f = src_sents[s]; const auto& e = tgt_sents[s]; const auto& al = aligns[s];
        sa.assign(f.size(), 0); ta.assign(e.size(), 0);
        for (const auto& p : al) {
            if (p.s >= f.size() || p.t >= e.size()) continue;
            sa[p.s] = 1; ta[p.t] = 1;
            cef[{f[p.s], e[p.t]}]++; tot_f[f[p.s]]++;
            cfe[{e[p.t], f[p.s]}]++; tot_e[e[p.t]]++;
        }
        for (size_t j = 0; j < f.size(); ++j) if (!sa[j]) { cfe[{0, f[j]}]++; tot_e[0]++; }
        for (size_t i = 0; i < e.size(); ++i) if (!ta[i]) { cef[{0, e[i]}]++; tot_f[0]++; }
    }
    lex_ef.assign(Vs, {});
    for (const auto& kv : cef) lex_ef[kv.first.a].emplace_back(kv.first.b, (float)kv.second / std::max<uint64_t>(1, tot_f[kv.first.a]));
    for (auto& r : lex_ef) std::sort(r.begin(), r.end());
    lex_fe.assign(Vt, {});
    for (const auto& kv : cfe) lex_fe[kv.first.a].emplace_back(kv.first.b, (float)kv.second / std::max<uint64_t>(1, tot_e[kv.first.a]));
    for (auto& r : lex_fe) std::sort(r.begin(), r.end());
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, align_path, out_path, tmp_dir = "/work/_tmp";
    int max_span = 10, max_init_src = 5, max_init_tgt = 7;
    int min_cnt_nt = 2, max_per_src = 25, max_len = 120;
    int max_subs_per_span = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--align") align_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--tmp-dir") tmp_dir = next();
        else if (a == "--max-span") max_span = std::stoi(next());
        else if (a == "--min-cnt-nt") min_cnt_nt = std::stoi(next());
        else if (a == "--max-per-src") max_per_src = std::stoi(next());
        else if (a == "--max-len") max_len = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    auto t0 = std::chrono::steady_clock::now();

    HieroGrammar gr;
    gr.max_span = max_span;
    auto src_sents = read_corpus(src_path, gr.src_vocab, true);
    auto tgt_sents = read_corpus(tgt_path, gr.tgt_vocab, true);
    auto aligns = read_alignments(align_path);
    size_t N = src_sents.size();

    std::vector<std::vector<std::pair<uint32_t, float>>> lex_ef, lex_fe;
    compute_lex(src_sents, tgt_sents, aligns, gr.src_vocab.size(), gr.tgt_vocab.size(), lex_ef, lex_fe);

    std::vector<std::ofstream> shards(NUM_SHARDS);
    std::vector<std::string> spaths(NUM_SHARDS);
    for (int sh = 0; sh < NUM_SHARDS; ++sh) {
        spaths[sh] = tmp_dir + "/h_sh_" + std::to_string(sh) + "_" + std::to_string(getpid()) + ".bin";
        shards[sh].open(spaths[sh], std::ios::binary);
    }

    // Track global counts per source & target pattern? Only compute exact counts during shard pass for src;
    // for tgt use a fast global float map (only patterns kept with min_cnt check)!
    std::unordered_map<HPacked, float, HPackedHash> c_e_map, c_f_map;
    c_e_map.reserve(5000000);
    c_f_map.reserve(5000000);

    uint64_t n_0nt = 0, n_1nt = 0, n_2nt = 0, n_swap = 0;
    struct PhraseSpan { int f1, f2, e1, e2; };

    std::vector<std::vector<int>> s2t, t2s;
    std::vector<int> s_min, s_max, t_min, t_max;

    for (size_t s = 0; s < N; ++s) {
        const auto& f = src_sents[s];
        const auto& e = tgt_sents[s];
        const auto& al = aligns[s];
        int J = static_cast<int>(f.size()), I = static_cast<int>(e.size());
        if (J == 0 || I == 0 || J > max_len || I > max_len) continue;

        s2t.assign(J, {}); t2s.assign(I, {});
        s_min.assign(J, I); s_max.assign(J, -1);
        t_min.assign(I, J); t_max.assign(I, -1);
        for (const auto& p : al) {
            if (p.s >= J || p.t >= I) continue;
            s2t[p.s].push_back(p.t); t2s[p.t].push_back(p.s);
            if (p.t < s_min[p.s]) s_min[p.s] = p.t;
            if (p.t > s_max[p.s]) s_max[p.s] = p.t;
            if (p.s < t_min[p.t]) t_min[p.t] = p.s;
            if (p.s > t_max[p.t]) t_max[p.t] = p.s;
        }

        // Collect all tight consistent phrase spans (NO unaligned expansion for sub-phrases to keep rules crisp!)
        std::vector<PhraseSpan> tight_spans;
        // Also collect unaligned-extended initial 0-NT spans (for exact phrase parity!)
        std::vector<PhraseSpan> init_spans;
        std::vector<std::vector<int>> by_f1(J);

        for (int f1 = 0; f1 < J; ++f1) {
            int emin = I, emax = -1;
            int f2_lim = std::min(J - 1, f1 + max_span - 1);
            for (int f2 = f1; f2 <= f2_lim; ++f2) {
                if (s_min[f2] < emin) emin = s_min[f2];
                if (s_max[f2] > emax) emax = s_max[f2];
                if (emax < 0) continue;
                if (emax - emin + 1 > max_span + 2) break;
                bool ok = true;
                for (int ti = emin; ti <= emax; ++ti) {
                    if (t_max[ti] >= 0 && (t_min[ti] < f1 || t_max[ti] > f2)) { ok = false; break; }
                }
                if (!ok) continue;

                // Tight phrase recorded for sub-phrase punching and 1/2-NT rules
                tight_spans.push_back({f1, f2, emin, emax});
                if (f2 - f1 + 1 <= max_span - 1 && emax - emin + 1 <= max_span) {
                    by_f1[f1].push_back(static_cast<int>(tight_spans.size()) - 1);
                }

                // Initial 0-NT phrase (allow unaligned target extensions up to max_init_tgt)
                if (f2 - f1 + 1 <= max_init_src && emax - emin + 1 <= max_init_tgt) {
                    int e1_lo = emin, e2_hi = emax;
                    while (e1_lo > 0 && t_max[e1_lo - 1] < 0) --e1_lo;
                    while (e2_hi + 1 < I && t_max[e2_hi + 1] < 0) ++e2_hi;
                    for (int e1 = e1_lo; e1 <= emin; ++e1) {
                        int e2_lim = std::min(e2_hi, e1 + max_init_tgt - 1);
                        for (int e2 = std::max(emax, e1); e2 <= e2_lim; ++e2) {
                            init_spans.push_back({f1, f2, e1, e2});
                        }
                    }
                }
            }
        }

        auto calc_lex = [&](const PhraseSpan& p, const PhraseSpan* sub1, const PhraseSpan* sub2, float& lfe, float& lef) {
            auto in_sub = [&](int pos, bool is_src) {
                if (sub1) {
                    if (is_src ? (pos >= sub1->f1 && pos <= sub1->f2) : (pos >= sub1->e1 && pos <= sub1->e2)) return true;
                }
                if (sub2) {
                    if (is_src ? (pos >= sub2->f1 && pos <= sub2->f2) : (pos >= sub2->e1 && pos <= sub2->e2)) return true;
                }
                return false;
            };
            lfe = 1.0f;
            for (int ti = p.e1; ti <= p.e2; ++ti) {
                if (in_sub(ti, false)) continue;
                double sum = 0.0; int cnt = 0;
                for (int sj : t2s[ti]) {
                    if (sj >= p.f1 && sj <= p.f2 && !in_sub(sj, true)) {
                        sum += lookup_lex(lex_ef[f[sj]], e[ti], 1e-6f);
                        ++cnt;
                    }
                }
                double w = (cnt > 0) ? (sum / cnt) : lookup_lex(lex_ef[0], e[ti], 1e-6f);
                lfe *= static_cast<float>(std::max(1e-6, w));
            }
            lef = 1.0f;
            for (int sj = p.f1; sj <= p.f2; ++sj) {
                if (in_sub(sj, true)) continue;
                double sum = 0.0; int cnt = 0;
                for (int ti : s2t[sj]) {
                    if (ti >= p.e1 && ti <= p.e2 && !in_sub(ti, false)) {
                        sum += lookup_lex(lex_fe[e[ti]], f[sj], 1e-6f);
                        ++cnt;
                    }
                }
                double w = (cnt > 0) ? (sum / cnt) : lookup_lex(lex_fe[0], f[sj], 1e-6f);
                lef *= static_cast<float>(std::max(1e-6, w));
            }
        };

        auto emit_rec = [&](const uint32_t* sw, int sl, const uint32_t* tw, int tl, uint8_t fl, float frac, float lfe, float lef) {
            HPacked sp = pack_h(sw, sl);
            HPacked tp = pack_h(tw, tl);
            c_f_map[sp] += frac;
            c_e_map[tp] += frac;
            RawHRec r;
            r.slen = static_cast<uint8_t>(sl);
            r.tlen = static_cast<uint8_t>(tl);
            r.flags = fl;
            for (int i = 0; i < sl; ++i) r.sw[i] = sw[i];
            for (int i = sl; i < 5; ++i) r.sw[i] = 0;
            for (int i = 0; i < tl; ++i) r.tw[i] = tw[i];
            for (int i = tl; i < 7; ++i) r.tw[i] = 0;
            r.frac = frac; r.lex_fe = lfe; r.lex_ef = lef;
            shards[sp.hash & (NUM_SHARDS - 1)].write(reinterpret_cast<const char*>(&r), sizeof(r));
        };

        // 1. Emit 0-NT rules (exact count 1.0 each)
        uint32_t sw[5], tw[7];
        for (const auto& p : init_spans) {
            int sl = p.f2 - p.f1 + 1, tl = p.e2 - p.e1 + 1;
            for (int i = 0; i < sl; ++i) sw[i] = f[p.f1 + i];
            for (int i = 0; i < tl; ++i) tw[i] = e[p.e1 + i];
            float lfe, lef;
            calc_lex(p, nullptr, nullptr, lfe, lef);
            emit_rec(sw, sl, tw, tl, 0, 1.0f, lfe, lef);
            ++n_0nt;
        }

        // 2. Emit 1-NT and 2-NT rules from tight parent spans (must contain >=1 aligned terminal!)
        for (const auto& p : tight_spans) {
            int psl = p.f2 - p.f1 + 1, ptl = p.e2 - p.e1 + 1;
            if (psl < 2 || ptl < 2) continue;

            // Collect valid sub-spans strictly inside p (and smaller than p)
            std::vector<int> subs;
            for (int u1 = p.f1; u1 <= p.f2; ++u1) {
                for (int idx : by_f1[u1]) {
                    const auto& sub = tight_spans[idx];
                    if (sub.f2 > p.f2 || sub.e1 < p.e1 || sub.e2 > p.e2) continue;
                    if (sub.f1 == p.f1 && sub.f2 == p.f2) continue; // strict subspan
                    if (sub.e1 == p.e1 && sub.e2 == p.e2) continue;
                    // Check remaining source/target terminals fit RHS caps quickly
                    int rem_s = psl - (sub.f2 - sub.f1 + 1) + 1;
                    int rem_t = ptl - (sub.e2 - sub.e1 + 1) + 1;
                    if (rem_s <= 5 && rem_t <= 7) subs.push_back(idx);
                }
            }
            // Limit huge combinatorial lists on very aligned spans (prefer largest/tightest sub-spans)
            std::sort(subs.begin(), subs.end(), [&](int a, int b) {
                int la = tight_spans[a].f2 - tight_spans[a].f1;
                int lb = tight_spans[b].f2 - tight_spans[b].f1;
                if (la != lb) return la > lb;
                return tight_spans[a].f1 < tight_spans[b].f1;
            });
            if (static_cast<int>(subs.size()) > max_subs_per_span) subs.resize(max_subs_per_span);

            // Emit 1-NT rules
            for (int si : subs) {
                const auto& sub = tight_spans[si];
                int sl = 0, tl = 0;
                bool has_al_term = false;
                for (int j = p.f1; j <= p.f2; ) {
                    if (j == sub.f1) { sw[sl++] = NT_SRC_ID; j = sub.f2 + 1; }
                    else { if (s_max[j] >= p.e1 && s_min[j] <= p.e2) has_al_term = true; sw[sl++] = f[j++]; }
                }
                if (!has_al_term || sl < 2 || sl > 5) continue;
                for (int i = p.e1; i <= p.e2; ) {
                    if (i == sub.e1) { tw[tl++] = NT1_ID; i = sub.e2 + 1; }
                    else { tw[tl++] = e[i++]; }
                }
                if (tl < 2 || tl > 7) continue;
                float lfe, lef;
                calc_lex(p, &sub, nullptr, lfe, lef);
                emit_rec(sw, sl, tw, tl, 16, 1.0f, lfe, lef); // bit4=has_nt
                ++n_1nt;
            }

            // Emit 2-NT rules (strictly non-adjacent on source side: sub2.f1 > sub1.f2 + 1!)
            if (psl >= 3 && ptl >= 3) {
                for (size_t a = 0; a < subs.size(); ++a) {
                    const auto& s1_r = tight_spans[subs[a]];
                    for (size_t b = 0; b < subs.size(); ++b) {
                        if (a == b) continue;
                        const auto& s2_r = tight_spans[subs[b]];
                        if (s2_r.f1 <= s1_r.f2 + 1) continue; // enforce ordering + non-adjacent terminal on src!
                        // Must also be disjoint on target side
                        bool mono = (s1_r.e2 < s2_r.e1);
                        bool swap = (s2_r.e2 < s1_r.e1);
                        if (!mono && !swap) continue;
                        int rem_s = psl - (s1_r.f2 - s1_r.f1 + 1) - (s2_r.f2 - s2_r.f1 + 1) + 2;
                        int rem_t = ptl - (s1_r.e2 - s1_r.e1 + 1) - (s2_r.e2 - s2_r.e1 + 1) + 2;
                        if (rem_s < 3 || rem_s > 5 || rem_t < 2 || rem_t > 7) continue;

                        int sl = 0, tl = 0;
                        bool has_al_term = false;
                        for (int j = p.f1; j <= p.f2; ) {
                            if (j == s1_r.f1) { sw[sl++] = NT_SRC_ID; j = s1_r.f2 + 1; }
                            else if (j == s2_r.f1) { sw[sl++] = NT_SRC_ID; j = s2_r.f2 + 1; }
                            else { if (s_max[j] >= p.e1 && s_min[j] <= p.e2) has_al_term = true; sw[sl++] = f[j++]; }
                        }
                        if (!has_al_term) continue;
                        for (int i = p.e1; i <= p.e2; ) {
                            if (i == s1_r.e1) { tw[tl++] = NT1_ID; i = s1_r.e2 + 1; }
                            else if (i == s2_r.e1) { tw[tl++] = NT2_ID; i = s2_r.e2 + 1; }
                            else { tw[tl++] = e[i++]; }
                        }
                        uint8_t fl = 16 | (swap ? 4 : 8);
                        float lfe, lef;
                        calc_lex(p, &s1_r, &s2_r, lfe, lef);
                        emit_rec(sw, sl, tw, tl, fl, 1.0f, lfe, lef);
                        ++n_2nt;
                        if (swap) ++n_swap;
                    }
                }
            }
        }
    }
    for (int sh = 0; sh < NUM_SHARDS; ++sh) shards[sh].close();
    lex_ef.clear(); lex_fe.clear();
    std::cerr << std::fixed << std::setprecision(1)
              << "Hiero extracted: 0NT=" << n_0nt << " 1NT=" << n_1nt << " 2NT=" << n_2nt
              << " (swap=" << n_swap << ") uniq_src=" << c_f_map.size()
              << " uniq_tgt=" << c_e_map.size()
              << " in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    // Aggregate shards, prune singletons on 1/2-NT rules, keep top max_per_src per source pattern
    uint64_t kept_src = 0, kept_rules = 0;
    for (int sh = 0; sh < NUM_SHARDS; ++sh) {
        std::unordered_map<HKey, HStat, HKeyHash> map;
        map.reserve(2000000);
        {
            std::ifstream ifs(spaths[sh], std::ios::binary);
            RawHRec r;
            while (ifs.read(reinterpret_cast<char*>(&r), sizeof(r))) {
                HKey k;
                k.src = pack_h(r.sw, r.slen);
                k.tgt = pack_h(r.tw, r.tlen);
                auto& st = map[k];
                st.count += r.frac;
                st.raw_cnt++;
                st.flags |= r.flags;
                if (r.lex_fe > st.max_lex_fe) st.max_lex_fe = r.lex_fe;
                if (r.lex_ef > st.max_lex_ef) st.max_lex_ef = r.lex_ef;
            }
        }
        std::remove(spaths[sh].c_str());

        std::unordered_map<HPacked, std::vector<std::pair<HPacked, HStat>>, HPackedHash> by_src;
        for (auto& kv : map) {
            bool has_nt = (kv.second.flags & 16) != 0;
            if (has_nt && static_cast<int>(kv.second.raw_cnt) < min_cnt_nt) continue;
            by_src[kv.first.src].emplace_back(kv.first.tgt, kv.second);
        }
        map.clear();

        for (auto& kv : by_src) {
            const auto& sp = kv.first;
            auto& vec = kv.second;
            float cf = std::max(1.0f, c_f_map[sp]);
            struct Cand { size_t idx; float rk, pfe, pef, lfe, lef; };
            std::vector<Cand> cands;
            cands.reserve(vec.size());
            for (size_t i = 0; i < vec.size(); ++i) {
                const auto& st = vec[i].second;
                float ce = std::max(1.0f, c_e_map[vec[i].first]);
                float lpfe = std::log(std::max(1e-9f, st.count / cf));
                float lpef = std::log(std::max(1e-9f, st.count / ce));
                float llfe = std::log(std::max(1e-9f, st.max_lex_fe));
                float llef = std::log(std::max(1e-9f, st.max_lex_ef));
                float rk = lpfe + 0.5f * lpef + 0.5f * llfe + 0.25f * llef;
                cands.push_back({i, rk, lpfe, lpef, llfe, llef});
            }
            if (static_cast<int>(cands.size()) > max_per_src) {
                std::partial_sort(cands.begin(), cands.begin() + max_per_src, cands.end(),
                                  [](const Cand& a, const Cand& b) { return a.rk > b.rk; });
                cands.resize(max_per_src);
            } else {
                std::sort(cands.begin(), cands.end(),
                          [](const Cand& a, const Cand& b) { return a.rk > b.rk; });
            }

            HRuleSrcKey sk;
            sk.hash = sp.hash;
            sk.src_off = static_cast<uint32_t>(gr.src_pool.size());
            sk.src_len = sp.len;
            uint16_t nnt = 0;
            for (int j = 0; j < sp.len; ++j) {
                gr.src_pool.push_back(sp.w[j]);
                if (is_nt(sp.w[j])) ++nnt;
            }
            sk.n_nt = nnt;
            sk.ent_off = static_cast<uint32_t>(gr.entries.size());

            for (const auto& c : cands) {
                const auto& tp = vec[c.idx].first;
                const auto& st = vec[c.idx].second;
                HRuleEntry re;
                re.tgt_off = static_cast<uint32_t>(gr.tgt_pool.size());
                re.tgt_len = tp.len;
                re.flags = st.flags | (st.raw_cnt == 1 ? 1 : 0) | (st.raw_cnt == 2 ? 2 : 0);
                re.c_fe = st.raw_cnt;
                re.c_f = static_cast<uint32_t>(cf);
                re.log_p_fe = c.pfe;
                re.log_p_ef = c.pef;
                re.log_lex_fe = c.lfe;
                re.log_lex_ef = c.lef;
                for (int j = 0; j < tp.len; ++j) gr.tgt_pool.push_back(tp.w[j]);
                gr.entries.push_back(re);
                ++kept_rules;
            }
            sk.ent_end = static_cast<uint32_t>(gr.entries.size());
            gr.keys.push_back(sk);
            ++kept_src;
        }
    }
    gr.save(out_path);
    std::cerr << std::fixed << std::setprecision(1)
              << "Hiero grammar saved: kept_src=" << kept_src << " kept_rules=" << kept_rules
              << " in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
    return 0;
}
