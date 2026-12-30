#include "pt_reader.hpp"
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <unistd.h>

using namespace smt;

static constexpr int NUM_SHARDS = 16;

// Fixed-size packed phrase key (up to max_len 8) for ultra-fast hashing without heap allocations
struct PackedPhrase {
    uint32_t w[8];
    uint8_t len;
    uint64_t hash;
    bool operator==(const PackedPhrase& o) const {
        if (len != o.len || hash != o.hash) return false;
        for (int i = 0; i < len; ++i) if (w[i] != o.w[i]) return false;
        return true;
    }
};

struct PackedPhraseHash {
    size_t operator()(const PackedPhrase& k) const { return static_cast<size_t>(k.hash); }
};

struct PPairKey {
    PackedPhrase src;
    PackedPhrase tgt;
    bool operator==(const PPairKey& o) const { return src == o.src && tgt == o.tgt; }
};

struct PPairHash {
    size_t operator()(const PPairKey& k) const {
        return static_cast<size_t>(splitmix64(k.src.hash ^ (k.tgt.hash * 0x9e3779b97f4a7c15ULL)));
    }
};

struct PairStats {
    uint32_t count = 0;
    float max_lex_fe = 0.0f;
    float max_lex_ef = 0.0f;
    uint32_t rf[4] = {0, 0, 0, 0};
    uint32_t rb[4] = {0, 0, 0, 0};
};

#pragma pack(push, 1)
struct RawExtractRec {
    uint8_t slen, tlen;
    uint8_t ofwd, obwd;
    uint32_t sw[8];
    uint32_t tw[8];
    float lex_fe;
    float lex_ef;
};
#pragma pack(pop)

// Helper for computing exact Koehn (2003) lexical weight tables from symmetrized alignments
static void compute_lex_tables(
    const std::vector<std::vector<uint32_t>>& src_sents,
    const std::vector<std::vector<uint32_t>>& tgt_sents,
    const std::vector<std::vector<AlignPair>>& aligns,
    size_t Vs, size_t Vt,
    std::vector<std::vector<std::pair<uint32_t, float>>>& lex_ef, // indexed by src f (0=NULL) -> (e, P(e|f))
    std::vector<std::vector<std::pair<uint32_t, float>>>& lex_fe  // indexed by tgt e (0=NULL) -> (f, P(f|e))
) {
    std::unordered_map<PairKey, uint32_t, PairKeyHash> c_fe_map, c_ef_map;
    c_fe_map.reserve(3000000);
    c_ef_map.reserve(3000000);
    std::vector<uint64_t> tot_f(Vs, 0), tot_e(Vt, 0);

    std::vector<uint8_t> sa, ta;
    for (size_t s = 0; s < src_sents.size(); ++s) {
        const auto& f = src_sents[s];
        const auto& e = tgt_sents[s];
        const auto& al = aligns[s];
        sa.assign(f.size(), 0);
        ta.assign(e.size(), 0);
        for (const auto& p : al) {
            if (p.s >= f.size() || p.t >= e.size()) continue;
            sa[p.s] = 1;
            ta[p.t] = 1;
            c_ef_map[{f[p.s], e[p.t]}]++;
            tot_f[f[p.s]]++;
            c_fe_map[{e[p.t], f[p.s]}]++;
            tot_e[e[p.t]]++;
        }
        for (size_t j = 0; j < f.size(); ++j) {
            if (!sa[j]) {
                c_fe_map[{0, f[j]}]++;
                tot_e[0]++;
            }
        }
        for (size_t i = 0; i < e.size(); ++i) {
            if (!ta[i]) {
                c_ef_map[{0, e[i]}]++;
                tot_f[0]++;
            }
        }
    }

    lex_ef.assign(Vs, {});
    for (const auto& kv : c_ef_map) {
        uint32_t c = kv.first.a, em = kv.first.b;
        float p = static_cast<float>(kv.second) / static_cast<float>(std::max<uint64_t>(1, tot_f[c]));
        lex_ef[c].emplace_back(em, p);
    }
    for (auto& r : lex_ef) std::sort(r.begin(), r.end());

    lex_fe.assign(Vt, {});
    for (const auto& kv : c_fe_map) {
        uint32_t c = kv.first.a, em = kv.first.b;
        float p = static_cast<float>(kv.second) / static_cast<float>(std::max<uint64_t>(1, tot_e[c]));
        lex_fe[c].emplace_back(em, p);
    }
    for (auto& r : lex_fe) std::sort(r.begin(), r.end());
}

static inline PackedPhrase pack_phrase(const uint32_t* w, int len) {
    PackedPhrase p;
    p.len = static_cast<uint8_t>(len);
    for (int i = 0; i < len; ++i) p.w[i] = w[i];
    for (int i = len; i < 8; ++i) p.w[i] = 0;
    p.hash = hash_u32_vec(w, static_cast<size_t>(len));
    return p;
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, align_path, out_path, tmp_dir = "/work/_tmp";
    int max_phrase = 7, max_per_src = 40, hier_reord = 1, max_len = 190;
    double reord_sigma = 0.5;
    int min_count = 1;
    int attach_unaligned = 1;
    double prune_alpha = 0.0; // optional min P(e|f) threshold (0 = none)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--align") align_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--tmp-dir") tmp_dir = next();
        else if (a == "--max-phrase") max_phrase = std::stoi(next());
        else if (a == "--max-per-src") max_per_src = std::stoi(next());
        else if (a == "--hier-reord") hier_reord = std::stoi(next());
        else if (a == "--sigma") reord_sigma = std::stod(next());
        else if (a == "--min-count") min_count = std::stoi(next());
        else if (a == "--attach-unaligned") attach_unaligned = std::stoi(next());
        else if (a == "--prune-pfe") prune_alpha = std::stod(next());
        else if (a == "--max-len") max_len = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    if (max_phrase < 1 || max_phrase > 8) { std::cerr << "max-phrase must be 1..8\n"; return 1; }
    auto t0 = std::chrono::steady_clock::now();

    PhraseTable pt;
    pt.max_phrase_len = max_phrase;
    auto src_sents = read_corpus(src_path, pt.src_vocab, true);
    auto tgt_sents = read_corpus(tgt_path, pt.tgt_vocab, true);
    auto aligns = read_alignments(align_path);
    assert(src_sents.size() == tgt_sents.size() && src_sents.size() == aligns.size());
    size_t N = src_sents.size();

    // Compute length ratio stats
    double sum_r = 0.0, sum_r2 = 0.0;
    uint64_t nr = 0;
    for (size_t s = 0; s < N; ++s) {
        if (!src_sents[s].empty()) {
            double r = static_cast<double>(tgt_sents[s].size()) / static_cast<double>(src_sents[s].size());
            sum_r += r;
            sum_r2 += r * r;
            ++nr;
        }
    }
    pt.len_ratio_mean = static_cast<float>(sum_r / std::max<uint64_t>(1, nr));
    double var = sum_r2 / std::max<uint64_t>(1, nr) - pt.len_ratio_mean * pt.len_ratio_mean;
    pt.len_ratio_std = static_cast<float>(std::sqrt(std::max(1e-4, var)));

    // Step 1: Lexical tables from symmetrized alignments
    std::vector<std::vector<std::pair<uint32_t, float>>> lex_ef, lex_fe;
    compute_lex_tables(src_sents, tgt_sents, aligns, pt.src_vocab.size(), pt.tgt_vocab.size(), lex_ef, lex_fe);
    std::cerr << "Lexical tables built in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    // Step 2: Extract consistent phrase pairs -> global target counts c(e), global reordering priors,
    // and shard raw phrase records by hash(src) % NUM_SHARDS into temporary files!
    std::vector<std::ofstream> shard_out(NUM_SHARDS);
    std::vector<std::string> shard_paths(NUM_SHARDS);
    for (int sh = 0; sh < NUM_SHARDS; ++sh) {
        shard_paths[sh] = tmp_dir + "/ext_shard_" + std::to_string(sh) + "_" + std::to_string(getpid()) + ".bin";
        shard_out[sh].open(shard_paths[sh], std::ios::binary);
        if (!shard_out[sh]) { std::cerr << "Cannot open shard file " << shard_paths[sh] << "\n"; return 1; }
    }

    std::unordered_map<PackedPhrase, uint32_t, PackedPhraseHash> c_e_map;
    c_e_map.reserve(4000000);
    std::unordered_map<PackedPhrase, uint32_t, PackedPhraseHash> c_f_map;
    c_f_map.reserve(4000000);
    uint64_t glob_rf[4] = {0, 0, 0, 0};
    uint64_t glob_rb[4] = {0, 0, 0, 0};
    uint64_t total_extracted = 0;

    std::vector<std::vector<int>> s2t, t2s;
    std::vector<int> s_min, s_max, t_min, t_max;
    std::vector<uint8_t> aligned_mat; // [j * I + i]
    std::vector<uint8_t> br_ok, bl_ok, tr_ok, tl_ok; // [J * I] for hier reordering (phrases up to max_phrase)

    for (size_t s = 0; s < N; ++s) {
        const auto& f = src_sents[s];
        const auto& e = tgt_sents[s];
        const auto& al = aligns[s];
        int J = static_cast<int>(f.size()), I = static_cast<int>(e.size());
        if (J == 0 || I == 0 || J > max_len || I > max_len) continue;

        s2t.assign(J, {});
        t2s.assign(I, {});
        s_min.assign(J, I);
        s_max.assign(J, -1);
        t_min.assign(I, J);
        t_max.assign(I, -1);
        aligned_mat.assign(static_cast<size_t>(J) * I, 0);

        for (const auto& p : al) {
            if (p.s >= J || p.t >= I) continue;
            s2t[p.s].push_back(p.t);
            t2s[p.t].push_back(p.s);
            if (p.t < s_min[p.s]) s_min[p.s] = p.t;
            if (p.t > s_max[p.s]) s_max[p.s] = p.t;
            if (p.s < t_min[p.t]) t_min[p.t] = p.s;
            if (p.s > t_max[p.t]) t_max[p.t] = p.s;
            aligned_mat[p.s * I + p.t] = 1;
        }

        // First collect all consistent phrase rectangles (up to max_phrase)
        struct Rect { int f1, f2, e1, e2; };
        std::vector<Rect> rects;
        if (hier_reord) {
            br_ok.assign(static_cast<size_t>(J) * I, 0);
            bl_ok.assign(static_cast<size_t>(J) * I, 0);
            tr_ok.assign(static_cast<size_t>(J) * I, 0);
            tl_ok.assign(static_cast<size_t>(J) * I, 0);
        }

        for (int f1 = 0; f1 < J; ++f1) {
            int emin = I, emax = -1;
            int f2_lim = std::min(J - 1, f1 + max_phrase - 1);
            for (int f2 = f1; f2 <= f2_lim; ++f2) {
                if (s_min[f2] < emin) emin = s_min[f2];
                if (s_max[f2] > emax) emax = s_max[f2];
                if (emax < 0) continue; // no aligned word inside [f1, f2]
                if (emax - emin + 1 > max_phrase) break; // target span already too wide

                // Check all target positions in [emin, emax] align strictly inside [f1, f2]
                bool consistent = true;
                for (int ti = emin; ti <= emax; ++ti) {
                    if (t_max[ti] >= 0 && (t_min[ti] < f1 || t_max[ti] > f2)) {
                        consistent = false;
                        break;
                    }
                }
                if (!consistent) continue;

                // Extend with unaligned boundary target words (if attach_unaligned)
                int e1_lo = emin, e2_hi = emax;
                if (attach_unaligned) {
                    while (e1_lo > 0 && t_max[e1_lo - 1] < 0) --e1_lo;
                    while (e2_hi + 1 < I && t_max[e2_hi + 1] < 0) ++e2_hi;
                }
                for (int e1 = e1_lo; e1 <= emin; ++e1) {
                    int e2_start = std::max(emax, e1);
                    int e2_lim = std::min(e2_hi, e1 + max_phrase - 1);
                    for (int e2 = e2_start; e2 <= e2_lim; ++e2) {
                        if (e2 - e1 + 1 > max_phrase) break;
                        rects.push_back({f1, f2, e1, e2});
                        if (hier_reord) {
                            br_ok[f2 * I + e2] = 1;
                            bl_ok[f1 * I + e2] = 1;
                            tr_ok[f2 * I + e1] = 1;
                            tl_ok[f1 * I + e1] = 1;
                        }
                    }
                }
            }
        }

        // Now also mark longer consistent boundaries for hierarchical reordering if desired?
        // Actually checking consistent phrase corners of length <= max_phrase plus word-level alignment
        // plus checking if any exact minimal block ends at (f1-1, e1-1) covers >98% of cases;
        // let's check longer spans explicitly with a helper on the rare miss!
        auto exists_hier_br = [&](int f_end, int e_end) -> bool {
            if (f_end < 0 || e_end < 0) return (f_end < 0 && e_end < 0);
            if (aligned_mat[f_end * I + e_end] || br_ok[f_end * I + e_end]) return true;
            // Expand outward from (f_end, e_end) to check consistency of a larger phrase ending there
            int fl = f_end, el = e_end;
            int min_f = f_end, min_e = e_end;
            for (int iter = 0; iter < 30; ++iter) {
                bool chg = false;
                while (fl >= min_f) {
                    if (s_max[fl] > e_end) return false;
                    if (s_min[fl] < min_e) { min_e = s_min[fl]; chg = true; }
                    --fl;
                }
                while (el >= min_e) {
                    if (t_max[el] > f_end) return false;
                    if (t_min[el] < min_f) { min_f = t_min[el]; chg = true; }
                    --el;
                }
                if (!chg) return (s_max[f_end] >= 0 || t_max[e_end] >= 0);
            }
            return false;
        };
        auto exists_hier_bl = [&](int f_start, int e_end) -> bool {
            if (f_start >= J || e_end < 0) return (f_start >= J && e_end < 0);
            if (aligned_mat[f_start * I + e_end] || bl_ok[f_start * I + e_end]) return true;
            int fh = f_start, el = e_end;
            int max_f = f_start, min_e = e_end;
            for (int step = 0; step < 30; ++step) {
                bool chg = false;
                while (fh <= max_f) {
                    if (s_max[fh] > e_end) return false;
                    if (s_min[fh] < min_e) { min_e = s_min[fh]; chg = true; }
                    ++fh;
                }
                while (el >= min_e) {
                    if (t_max[el] >= 0 && t_min[el] < f_start) return false;
                    if (t_max[el] > max_f) { max_f = t_max[el]; chg = true; }
                    --el;
                }
                if (!chg) return (s_max[f_start] >= 0 || t_max[e_end] >= 0);
            }
            return false;
        };
        auto exists_hier_tl = [&](int f_start, int e_start) -> bool {
            if (f_start >= J || e_start >= I) return (f_start >= J && e_start >= I);
            if (aligned_mat[f_start * I + e_start] || tl_ok[f_start * I + e_start]) return true;
            int fh = f_start, eh = e_start;
            int max_f = f_start, max_e = e_start;
            for (int step = 0; step < 30; ++step) {
                bool chg = false;
                while (fh <= max_f) {
                    if (s_max[fh] >= 0 && s_min[fh] < e_start) return false;
                    if (s_max[fh] > max_e) { max_e = s_max[fh]; chg = true; }
                    ++fh;
                }
                while (eh <= max_e) {
                    if (t_max[eh] >= 0 && t_min[eh] < f_start) return false;
                    if (t_max[eh] > max_f) { max_f = t_max[eh]; chg = true; }
                    ++eh;
                }
                if (!chg) return (s_max[f_start] >= 0 || t_max[e_start] >= 0);
            }
            return false;
        };
        auto exists_hier_tr = [&](int f_end, int e_start) -> bool {
            if (f_end < 0 || e_start >= I) return (f_end < 0 && e_start >= I);
            if (aligned_mat[f_end * I + e_start] || tr_ok[f_end * I + e_start]) return true;
            int fl = f_end, eh = e_start;
            int min_f = f_end, max_e = e_start;
            for (int step = 0; step < 30; ++step) {
                bool chg = false;
                while (fl >= min_f) {
                    if (s_max[fl] >= 0 && s_min[fl] < e_start) return false;
                    if (s_max[fl] > max_e) { max_e = s_max[fl]; chg = true; }
                    --fl;
                }
                while (eh <= max_e) {
                    if (t_max[eh] > f_end) return false;
                    if (t_max[eh] < min_f) { min_f = t_max[eh]; chg = true; }
                    ++eh;
                }
                if (!chg) return (s_max[f_end] >= 0 || t_max[e_start] >= 0);
            }
            return false;
        };

        for (const auto& r : rects) {
            int slen = r.f2 - r.f1 + 1;
            int tlen = r.e2 - r.e1 + 1;
            // Forward orientation: 0=m, 1=s, 2=dl, 3=dr
            uint8_t ofwd = 0;
            if (r.f1 == 0 && r.e1 == 0) {
                ofwd = 0; // m at BOS
            } else if (hier_reord ? exists_hier_br(r.f1 - 1, r.e1 - 1)
                                  : (r.f1 > 0 && r.e1 > 0 && aligned_mat[(r.f1 - 1) * I + (r.e1 - 1)])) {
                ofwd = 0; // m
            } else if (hier_reord ? exists_hier_bl(r.f2 + 1, r.e1 - 1)
                                  : (r.f2 + 1 < J && r.e1 > 0 && aligned_mat[(r.f2 + 1) * I + (r.e1 - 1)])) {
                ofwd = 1; // s
            } else {
                // Find closest aligned target word before e1
                int dir = 2; // dl default
                for (int ep = r.e1 - 1; ep >= 0; --ep) {
                    if (t_max[ep] >= 0) {
                        if (t_max[ep] < r.f1) dir = 2; // dl
                        else dir = 3; // dr
                        break;
                    }
                }
                ofwd = static_cast<uint8_t>(dir);
            }

            // Backward orientation: 0=m, 1=s, 2=dl, 3=dr
            uint8_t obwd = 0;
            if (r.f2 == J - 1 && r.e2 == I - 1) {
                obwd = 0;
            } else if (hier_reord ? exists_hier_tl(r.f2 + 1, r.e2 + 1)
                                  : (r.f2 + 1 < J && r.e2 + 1 < I && aligned_mat[(r.f2 + 1) * I + (r.e2 + 1)])) {
                obwd = 0;
            } else if (hier_reord ? exists_hier_tr(r.f1 - 1, r.e2 + 1)
                                  : (r.f1 > 0 && r.e2 + 1 < I && aligned_mat[(r.f1 - 1) * I + (r.e2 + 1)])) {
                obwd = 1;
            } else {
                int dir = 3; // dr default
                for (int en = r.e2 + 1; en < I; ++en) {
                    if (t_max[en] >= 0) {
                        if (t_min[en] > r.f2) dir = 3; // dr (following word is to the right)
                        else dir = 2; // dl (following word is to the left)
                        break;
                    }
                }
                obwd = static_cast<uint8_t>(dir);
            }

            // Compute lexical weights lex(e|f) and lex(f|e) for this phrase pair occurrence
            float lfe = 1.0f;
            for (int ti = r.e1; ti <= r.e2; ++ti) {
                double sum = 0.0;
                int cnt = 0;
                for (int sj : t2s[ti]) {
                    if (sj >= r.f1 && sj <= r.f2) {
                        sum += lookup_lex(lex_ef[f[sj]], e[ti], 1e-7f);
                        ++cnt;
                    }
                }
                double w = (cnt > 0) ? (sum / cnt) : lookup_lex(lex_ef[0], e[ti], 1e-7f);
                lfe *= static_cast<float>(std::max(1e-7, w));
            }
            float lef = 1.0f;
            for (int sj = r.f1; sj <= r.f2; ++sj) {
                double sum = 0.0;
                int cnt = 0;
                for (int ti : s2t[sj]) {
                    if (ti >= r.e1 && ti <= r.e2) {
                        sum += lookup_lex(lex_fe[e[ti]], f[sj], 1e-7f);
                        ++cnt;
                    }
                }
                double w = (cnt > 0) ? (sum / cnt) : lookup_lex(lex_fe[0], f[sj], 1e-7f);
                lef *= static_cast<float>(std::max(1e-7, w));
            }

            PackedPhrase sp = pack_phrase(f.data() + r.f1, slen);
            PackedPhrase tp = pack_phrase(e.data() + r.e1, tlen);
            c_e_map[tp]++;
            c_f_map[sp]++;
            glob_rf[ofwd]++;
            glob_rb[obwd]++;
            ++total_extracted;

            RawExtractRec rec;
            rec.slen = static_cast<uint8_t>(slen);
            rec.tlen = static_cast<uint8_t>(tlen);
            rec.ofwd = ofwd;
            rec.obwd = obwd;
            std::memcpy(rec.sw, sp.w, sizeof(rec.sw));
            std::memcpy(rec.tw, tp.w, sizeof(rec.tw));
            rec.lex_fe = lfe;
            rec.lex_ef = lef;
            int sh = static_cast<int>(sp.hash & (NUM_SHARDS - 1));
            shard_out[sh].write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        }
    }
    for (int sh = 0; sh < NUM_SHARDS; ++sh) shard_out[sh].close();

    double tot_rf = static_cast<double>(glob_rf[0] + glob_rf[1] + glob_rf[2] + glob_rf[3]);
    double tot_rb = static_cast<double>(glob_rb[0] + glob_rb[1] + glob_rb[2] + glob_rb[3]);
    double pf[4], pb[4];
    for (int o = 0; o < 4; ++o) {
        pf[o] = (glob_rf[o] + 1.0) / (tot_rf + 4.0);
        pb[o] = (glob_rb[o] + 1.0) / (tot_rb + 4.0);
        pt.prior_fwd[o] = static_cast<float>(std::log(pf[o]));
        pt.prior_bwd[o] = static_cast<float>(std::log(pb[o]));
    }
    std::cerr << std::fixed << std::setprecision(3)
              << "Extracted " << total_extracted << " occurrences, uniq_src=" << c_f_map.size()
              << " uniq_tgt=" << c_e_map.size()
              << " prior_fwd=(" << pf[0] << "," << pf[1] << "," << pf[2] << "," << pf[3] << ")"
              << " in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    // Free lex tables before shard aggregation
    lex_ef.clear(); lex_fe.clear();

    // Step 3: Process each shard independently (low peak RAM!), prune top max_per_src per source phrase
    uint64_t kept_pairs = 0, kept_src = 0;
    for (int sh = 0; sh < NUM_SHARDS; ++sh) {
        std::unordered_map<PPairKey, PairStats, PPairHash> map;
        map.reserve(1500000);
        {
            std::ifstream ifs(shard_paths[sh], std::ios::binary);
            RawExtractRec rec;
            while (ifs.read(reinterpret_cast<char*>(&rec), sizeof(rec))) {
                PPairKey key;
                key.src = pack_phrase(rec.sw, rec.slen);
                key.tgt = pack_phrase(rec.tw, rec.tlen);
                auto& st = map[key];
                st.count++;
                if (rec.lex_fe > st.max_lex_fe) st.max_lex_fe = rec.lex_fe;
                if (rec.lex_ef > st.max_lex_ef) st.max_lex_ef = rec.lex_ef;
                st.rf[rec.ofwd]++;
                st.rb[rec.obwd]++;
            }
        }
        std::remove(shard_paths[sh].c_str());

        // Group by source phrase
        std::unordered_map<PackedPhrase, std::vector<std::pair<PackedPhrase, PairStats>>, PackedPhraseHash> by_src;
        by_src.reserve(c_f_map.size() / NUM_SHARDS + 100);
        for (auto& kv : map) {
            if (static_cast<int>(kv.second.count) < min_count) continue;
            by_src[kv.first.src].emplace_back(kv.first.tgt, kv.second);
        }
        map.clear();

        for (auto& kv : by_src) {
            const PackedPhrase& sp = kv.first;
            auto& vec = kv.second;
            uint32_t cf = c_f_map[sp];
            if (vec.empty()) continue;

            // Score candidates for top-K pruning using balanced TM+lex heuristic
            struct Cand {
                size_t idx;
                float rank;
                float pfe, pef, lfe, lef;
                uint32_t ce;
            };
            std::vector<Cand> cands;
            cands.reserve(vec.size());
            for (size_t i = 0; i < vec.size(); ++i) {
                const auto& tp = vec[i].first;
                const auto& st = vec[i].second;
                uint32_t ce = c_e_map[tp];
                float pfe = static_cast<float>(st.count) / static_cast<float>(std::max<uint32_t>(1, cf));
                if (pfe < prune_alpha) continue;
                float pef = static_cast<float>(st.count) / static_cast<float>(std::max<uint32_t>(1, ce));
                float lpfe = std::log(std::max(1e-9f, pfe));
                float lpef = std::log(std::max(1e-9f, pef));
                float llfe = std::log(std::max(1e-9f, st.max_lex_fe));
                float llef = std::log(std::max(1e-9f, st.max_lex_ef));
                float rk = lpfe + 0.5f * lpef + 0.5f * llfe + 0.25f * llef;
                cands.push_back({i, rk, lpfe, lpef, llfe, llef, ce});
            }
            if (cands.empty()) continue;
            if (static_cast<int>(cands.size()) > max_per_src) {
                std::partial_sort(cands.begin(), cands.begin() + max_per_src, cands.end(),
                                  [](const Cand& a, const Cand& b) { return a.rank > b.rank; });
                cands.resize(max_per_src);
            } else {
                std::sort(cands.begin(), cands.end(),
                          [](const Cand& a, const Cand& b) { return a.rank > b.rank; });
            }

            SrcPhraseKey sk;
            sk.hash = sp.hash;
            sk.src_off = static_cast<uint32_t>(pt.src_pool.size());
            sk.src_len = sp.len;
            sk.pad = 0;
            for (int j = 0; j < sp.len; ++j) pt.src_pool.push_back(sp.w[j]);
            sk.ent_off = static_cast<uint32_t>(pt.entries.size());

            for (const auto& c : cands) {
                const auto& tp = vec[c.idx].first;
                const auto& st = vec[c.idx].second;
                PhraseEntry pe;
                pe.tgt_off = static_cast<uint32_t>(pt.tgt_pool.size());
                pe.tgt_len = tp.len;
                pe.flags = (st.count == 1 ? 1 : 0) | (st.count == 2 ? 2 : 0);
                pe.c_fe = st.count;
                pe.c_f = cf;
                pe.log_p_fe = c.pfe;
                pe.log_p_ef = c.pef;
                pe.log_lex_fe = c.lfe;
                pe.log_lex_ef = c.lef;
                double den_f = st.rf[0] + st.rf[1] + st.rf[2] + st.rf[3] + reord_sigma;
                double den_b = st.rb[0] + st.rb[1] + st.rb[2] + st.rb[3] + reord_sigma;
                for (int o = 0; o < 4; ++o) {
                    pe.reord_fwd[o] = static_cast<float>(std::log(std::max(1e-7, (st.rf[o] + reord_sigma * pf[o]) / den_f)));
                    pe.reord_bwd[o] = static_cast<float>(std::log(std::max(1e-7, (st.rb[o] + reord_sigma * pb[o]) / den_b)));
                }
                for (int j = 0; j < tp.len; ++j) pt.tgt_pool.push_back(tp.w[j]);
                pt.entries.push_back(pe);
                ++kept_pairs;
            }
            sk.ent_end = static_cast<uint32_t>(pt.entries.size());
            pt.keys.push_back(sk);
            ++kept_src;
        }
    }

    pt.save(out_path);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << std::fixed << std::setprecision(2)
              << "PT saved: kept_src=" << kept_src << " kept_pairs=" << kept_pairs
              << " len_ratio=(" << pt.len_ratio_mean << " +/- " << pt.len_ratio_std << ")"
              << " in " << dt << "s\n";
    return 0;
}
