#include "common.hpp"
#include <chrono>
#include <iomanip>
#include <set>

using namespace smt;

static bool is_utf8_alpha(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < 128) {
            if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z')) return false;
        }
        // non-ASCII bytes (>=128) treated as potential alphabetic letters in lowercased corpus
    }
    return true;
}

// Count UTF-8 codepoints (so multibyte characters aren't broken during splitting!)
static std::vector<size_t> utf8_boundaries(const std::string& s) {
    std::vector<size_t> b;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c & 0xC0) != 0x80) b.push_back(i);
    }
    b.push_back(s.size());
    return b;
}

// Unsupervised interfix discovery strictly from corpus word frequencies
static std::vector<std::string> learn_interfixes(
    const std::unordered_map<std::string, uint64_t>& freq,
    int min_part_freq, int min_part_cp, int max_interfixes = 4
) {
    std::unordered_map<std::string, uint64_t> raw_cnt;
    std::unordered_map<std::string, uint64_t> bg_cnt;
    uint64_t tot_bg = 0;

    // Collect alpha words with freq >= min_part_freq
    std::vector<std::string> big_words;
    for (const auto& kv : freq) {
        if (kv.second >= 5 && is_utf8_alpha(kv.first)) {
            auto b = utf8_boundaries(kv.first);
            int ncp = static_cast<int>(b.size()) - 1;
            if (ncp >= 2 * min_part_cp + 1 && ncp <= 30) big_words.push_back(kv.first);
            for (int i = 0; i < ncp; ++i) {
                for (int l = 1; l <= 2 && i + l <= ncp; ++l) {
                    bg_cnt[kv.first.substr(b[i], b[i + l] - b[i])] += kv.second;
                    tot_bg += kv.second;
                }
            }
        }
    }

    auto ok_part = [&](const std::string& p) -> bool {
        auto it = freq.find(p);
        return it != freq.end() && static_cast<int>(it->second) >= min_part_freq;
    };

    uint64_t zero_link = 0;
    for (const auto& w : big_words) {
        auto b = utf8_boundaries(w);
        int ncp = static_cast<int>(b.size()) - 1;
        uint64_t fw = freq.at(w);
        // Require non-trivially rarer than geometric mean of parts
        for (int i = min_part_cp; i <= ncp - min_part_cp; ++i) {
            std::string lft = w.substr(0, b[i]);
            if (!ok_part(lft)) continue;
            // length 0 link
            std::string r0 = w.substr(b[i]);
            if (ok_part(r0) && std::sqrt((double)freq.at(lft) * freq.at(r0)) > fw * 1.5) zero_link++;
            // length 1..2 link
            for (int ll = 1; ll <= 2 && i + ll <= ncp - min_part_cp; ++ll) {
                std::string rgt = w.substr(b[i + ll]);
                if (!ok_part(rgt)) continue;
                // Only count if direct (no-link) split doesn't already work
                if (ok_part(w.substr(0, b[i + ll])) || ok_part(w.substr(b[i]))) continue;
                std::string mid = w.substr(b[i], b[i + ll] - b[i]);
                double gm = std::sqrt((double)freq.at(lft) * freq.at(rgt));
                if (gm > fw * 1.5) raw_cnt[mid]++;
            }
        }
    }

    // Rank candidate interfixes by count * enrichment over background substring frequency
    std::vector<std::pair<double, std::string>> scored;
    double tot_raw = 1.0;
    for (const auto& kv : raw_cnt) tot_raw += kv.second;
    for (const auto& kv : raw_cnt) {
        if (kv.second < 15) continue;
        double p_obs = kv.second / tot_raw;
        double p_bg = (bg_cnt[kv.first] + 1.0) / (tot_bg + 1.0);
        double enrich = p_obs / p_bg;
        if (enrich > 2.0) {
            scored.push_back({kv.second * std::log(enrich), kv.first});
        }
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> out;
    out.push_back(""); // always allow empty interfix
    for (size_t i = 0; i < scored.size() && static_cast<int>(out.size()) <= max_interfixes; ++i) {
        out.push_back(scored[i].second);
    }
    std::cerr << "Learned " << out.size() << " interfixes (zero_link_hits=" << zero_link
              << ", top_nonempty_hits=" << (scored.empty() ? 0 : (uint64_t)raw_cnt[scored[0].second]) << ")\n";
    return out;
}

// Recursive Koehn-Knight compound splitter with memoization
struct Splitter {
    const std::unordered_map<std::string, uint64_t>& freq;
    const std::vector<std::string>& interfixes;
    int min_part_cp = 3;
    int min_part_freq = 5;
    double split_ratio = 2.0; // required geom_mean > split_ratio * freq(w) for IN-VOCAB words
    int max_freq_to_split = 200; // never split very frequent words
    std::unordered_map<std::string, std::vector<std::string>> cache;

    std::vector<std::string> split_best_recursive(const std::string& w, int depth, double& out_prod_log, int& out_k) {
        auto b = utf8_boundaries(w);
        int ncp = static_cast<int>(b.size()) - 1;
        uint64_t fw = 0;
        auto fit = freq.find(w);
        if (fit != freq.end()) fw = fit->second;

        // Base case: whole word
        std::vector<std::string> best_parts = {w};
        double best_score = (fw >= static_cast<uint64_t>(min_part_freq)) ? std::log(static_cast<double>(fw)) : -1e20;
        double best_plog = (fw >= 1) ? std::log(static_cast<double>(fw)) : -1e20;
        int best_k = 1;

        if (depth >= 3 || ncp < 2 * min_part_cp) {
            out_prod_log = best_plog;
            out_k = best_k;
            return best_parts;
        }

        // Don't split very frequent whole words at top level unless trying subparts
        if (depth == 0 && fw > static_cast<uint64_t>(max_freq_to_split)) {
            out_prod_log = best_plog;
            out_k = 1;
            return best_parts;
        }

        for (int i = min_part_cp; i <= ncp - min_part_cp; ++i) {
            std::string lft = w.substr(0, b[i]);
            auto lit = freq.find(lft);
            if (lit == freq.end() || static_cast<int>(lit->second) < min_part_freq) continue;
            // Discourage tiny 3-char rare fragments
            if (i == 3 && lit->second < 25) continue;
            double llog = std::log(static_cast<double>(lit->second));

            for (const auto& lk : interfixes) {
                int lcp = static_cast<int>(utf8_boundaries(lk).size()) - 1;
                if (i + lcp > ncp - min_part_cp) continue;
                if (lcp > 0 && w.compare(b[i], lk.size(), lk) != 0) continue;
                // Don't strip interfix if direct split exists with high freq
                if (lcp > 0 && freq.count(w.substr(b[i]))) continue;
                std::string rgt = w.substr(b[i + lcp]);
                auto rcp = static_cast<int>(utf8_boundaries(rgt).size()) - 1;
                if (rcp == 3) {
                    auto rit = freq.find(rgt);
                    if (rit == freq.end() || rit->second < 25) continue;
                }
                double r_plog = -1e20;
                int r_k = 1;
                auto rparts = split_best_recursive(rgt, depth + 1, r_plog, r_k);
                if (r_plog < -1e10) continue;

                double tot_plog = llog + r_plog;
                int tot_k = 1 + r_k;
                double gm_log = tot_plog / tot_k;
                if (depth == 0 && fw > 0) {
                    if (gm_log <= std::log(static_cast<double>(fw) * split_ratio)) continue;
                }
                if (gm_log > best_score) {
                    best_score = gm_log;
                    best_plog = tot_plog;
                    best_k = tot_k;
                    best_parts.clear();
                    best_parts.push_back(lft);
                    best_parts.insert(best_parts.end(), rparts.begin(), rparts.end());
                }
            }
        }
        out_prod_log = best_plog;
        out_k = best_k;
        return best_parts;
    }

    std::vector<std::string> split(const std::string& w, bool also_hyphen = true, bool only_oov = false) {
        auto cit = cache.find(w);
        if (cit != cache.end()) return cit->second;

        auto fit = freq.find(w);
        bool is_oov = (fit == freq.end() || fit->second == 0);
        if (only_oov && !is_oov) {
            cache[w] = {w};
            return {w};
        }

        std::vector<std::string> res;
        // Step 1: Hyphen splitting (preserve "-" token if internal hyphen)
        if (also_hyphen && w.size() > 2 && w.find('-') != std::string::npos) {
            std::vector<std::string> hparts;
            size_t i = 0;
            bool all_ok = true;
            while (i < w.size()) {
                size_t d = w.find('-', i);
                if (d == std::string::npos) {
                    hparts.push_back(w.substr(i));
                    break;
                }
                if (d > i) hparts.push_back(w.substr(i, d - i));
                hparts.push_back("-");
                i = d + 1;
            }
            if (hparts.size() >= 3) {
                // Split only if at least one word part is known OR OOV word
                int known = 0;
                for (const auto& hp : hparts) {
                    if (hp != "-" && freq.count(hp)) ++known;
                }
                if (is_oov && known >= 1) {
                    for (const auto& hp : hparts) {
                        if (hp != "-" && !freq.count(hp) && is_utf8_alpha(hp)) {
                            double pl = 0; int k = 1;
                            auto sub = split_best_recursive(hp, 0, pl, k);
                            res.insert(res.end(), sub.begin(), sub.end());
                        } else {
                            res.push_back(hp);
                        }
                    }
                    cache[w] = res;
                    return res;
                } else if (!is_oov && fit->second <= 2 && known >= 2) {
                    cache[w] = hparts;
                    return hparts;
                }
            }
            (void)all_ok;
        }

        // Step 2: Alphabetic compound splitting
        if (is_utf8_alpha(w)) {
            auto b = utf8_boundaries(w);
            int ncp = static_cast<int>(b.size()) - 1;
            if (ncp >= 2 * min_part_cp) {
                double pl = 0; int k = 1;
                auto sub = split_best_recursive(w, 0, pl, k);
                if (k >= 2) {
                    cache[w] = sub;
                    return sub;
                }
            }
        }
        cache[w] = {w};
        return {w};
    }
};

// Learn unsupervised suffix-substitution rules from (src_vocab, t_ef) where pairs share prefix >= 4 codepoints
// and share the SAME top-1 target translation!
struct MorphRule {
    std::string s_from, s_to;
    double prob;
    int hits;
};

static std::vector<MorphRule> learn_morph_rules(
    const Vocab& sv, const Vocab& tv,
    const std::vector<std::vector<std::pair<uint32_t, float>>>& t_ef,
    const std::unordered_map<std::string, uint64_t>& freq
) {
    // Map each src word -> its top-1 target ID (if prob >= 0.25 and freq >= 2)
    std::unordered_map<std::string, uint32_t> top_tgt;
    std::unordered_map<std::string, std::vector<std::pair<std::string, uint32_t>>> by_pref;
    for (uint32_t sid = 3; sid < sv.size(); ++sid) {
        if (sid >= t_ef.size() || t_ef[sid].empty()) continue;
        const std::string& w = sv.id2tok[sid];
        if (!is_utf8_alpha(w)) continue;
        auto it = freq.find(w);
        if (it == freq.end() || it->second < 2) continue;
        uint32_t best_e = 0; float best_p = 0.0f;
        for (const auto& ep : t_ef[sid]) {
            if (ep.second > best_p) { best_p = ep.second; best_e = ep.first; }
        }
        if (best_p < 0.25f || best_e < 3) continue;
        auto b = utf8_boundaries(w);
        int ncp = static_cast<int>(b.size()) - 1;
        if (ncp < 5) continue;
        top_tgt[w] = best_e;
        // Group by stems removing 0..3 trailing codepoints (stem >= 4 codepoints)
        for (int rem = 0; rem <= 3 && ncp - rem >= 4; ++rem) {
            std::string stem = w.substr(0, b[ncp - rem]);
            std::string suf = w.substr(b[ncp - rem]);
            by_pref[stem].emplace_back(suf, best_e);
        }
    }
    std::unordered_map<std::string, std::pair<int, int>> pair_stat; // "s1|s2" -> (same_tgt, total)
    for (const auto& kv : by_pref) {
        const auto& vec = kv.second;
        if (vec.size() < 2 || vec.size() > 20) continue;
        for (size_t i = 0; i < vec.size(); ++i) {
            for (size_t j = 0; j < vec.size(); ++j) {
                if (i == j) continue;
                std::string key = vec[i].first + "|" + vec[j].first;
                auto& st = pair_stat[key];
                st.second++;
                if (vec[i].second == vec[j].second) st.first++;
            }
        }
    }
    std::vector<MorphRule> rules;
    for (const auto& kv : pair_stat) {
        int same = kv.second.first, tot = kv.second.second;
        if (same >= 8 && (double)same / tot >= 0.40) {
            size_t bar = kv.first.find('|');
            rules.push_back({kv.first.substr(0, bar), kv.first.substr(bar + 1), (double)same / tot, same});
        }
    }
    std::sort(rules.begin(), rules.end(), [](const MorphRule& a, const MorphRule& b) {
        return a.prob * std::log(1.0 + a.hits) > b.prob * std::log(1.0 + b.hits);
    });
    if (rules.size() > 150) rules.resize(150);
    std::cerr << "Learned " << rules.size() << " unsupervised morphological suffix rules\n";
    (void)tv;
    return rules;
}

int main(int argc, char** argv) {
    std::string train_src, mode = "split", out_corpus, in_corpus, out_backoff;
    std::string t_ef_path;
    std::vector<std::string> extra_apply_in, extra_apply_out;
    int min_part_freq = 5, min_part_cp = 3, max_freq_split = 200;
    int only_oov = 0, also_hyphen = 1, max_interfixes = 4;
    double split_ratio = 2.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--train-src") train_src = next();
        else if (a == "--mode") mode = next(); // split | backoff
        else if (a == "--in") extra_apply_in.push_back(next());
        else if (a == "--out") extra_apply_out.push_back(next());
        else if (a == "--t-ef") t_ef_path = next();
        else if (a == "--out-backoff") out_backoff = next();
        else if (a == "--min-part-freq") min_part_freq = std::stoi(next());
        else if (a == "--min-part-cp") min_part_cp = std::stoi(next());
        else if (a == "--max-freq-split") max_freq_split = std::stoi(next());
        else if (a == "--split-ratio") split_ratio = std::stod(next());
        else if (a == "--only-oov") only_oov = std::stoi(next());
        else if (a == "--hyphen") also_hyphen = std::stoi(next());
        else if (a == "--max-interfixes") max_interfixes = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    assert(extra_apply_in.size() == extra_apply_out.size() || mode == "backoff");

    // Count word frequencies in training source
    std::unordered_map<std::string, uint64_t> freq;
    {
        std::ifstream ifs(train_src);
        if (!ifs) { std::cerr << "Error opening " << train_src << "\n"; return 1; }
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(ifs, line)) {
            split_ws(line, toks);
            for (const auto& t : toks) freq[t]++;
        }
    }
    auto interfixes = learn_interfixes(freq, min_part_freq, min_part_cp, max_interfixes);
    Splitter sp{freq, interfixes, min_part_cp, min_part_freq, split_ratio, max_freq_split, {}};

    // Load optional t_ef table for backoff mode
    Vocab sv, tv;
    std::vector<std::vector<std::pair<uint32_t, float>>> t_ef;
    std::vector<MorphRule> mrules;
    if (!t_ef_path.empty()) {
        std::ifstream vifs(t_ef_path + ".vocab", std::ios::binary);
        sv.load(vifs);
        tv.load(vifs);
        t_ef = load_lex_table(t_ef_path);
        mrules = learn_morph_rules(sv, tv, t_ef, freq);
    }

    auto top_translations = [&](const std::string& w, int k) -> std::vector<std::pair<std::string, float>> {
        uint32_t sid = sv.get(w);
        if (sid == UNK_ID || sid >= t_ef.size() || t_ef[sid].empty()) return {};
        auto row = t_ef[sid];
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::vector<std::pair<std::string, float>> out;
        for (size_t i = 0; i < row.size() && static_cast<int>(out.size()) < k; ++i) {
            if (row[i].first < 3 || row[i].second < 0.05f) continue;
            out.emplace_back(tv.id2tok[row[i].first], row[i].second);
        }
        return out;
    };

    if (mode == "split") {
        for (size_t f = 0; f < extra_apply_in.size(); ++f) {
            std::ifstream ifs(extra_apply_in[f]);
            std::ofstream ofs(extra_apply_out[f]);
            std::string line;
            std::vector<std::string> toks;
            uint64_t tot_in = 0, tot_out = 0, n_split = 0;
            while (std::getline(ifs, line)) {
                split_ws(line, toks);
                bool first = true;
                for (const auto& t : toks) {
                    ++tot_in;
                    auto parts = sp.split(t, also_hyphen != 0, only_oov != 0);
                    if (parts.size() > 1) ++n_split;
                    for (const auto& p : parts) {
                        if (!first) ofs << ' ';
                        ofs << p;
                        first = false;
                        ++tot_out;
                    }
                }
                ofs << '\n';
            }
            std::cerr << "Split " << extra_apply_in[f] << ": in_toks=" << tot_in
                      << " out_toks=" << tot_out << " split_tokens=" << n_split
                      << " (" << std::fixed << std::setprecision(2) << (100.0 * n_split / std::max<uint64_t>(1, tot_in)) << "%)\n";
        }
    } else if (mode == "backoff") {
        // Generate backoff candidates for all unique tokens in extra_apply_in that are OOV or rare (or missing from PT)
        std::set<std::string> uniq_toks;
        for (const auto& p : extra_apply_in) {
            std::ifstream ifs(p);
            std::string line;
            std::vector<std::string> toks;
            while (std::getline(ifs, line)) {
                split_ws(line, toks);
                for (const auto& t : toks) uniq_toks.insert(t);
            }
        }
        std::ofstream ofs(out_backoff);
        uint64_t n_oov = 0, n_comp = 0, n_hyph = 0, n_morph = 0, n_invocab_fb = 0;
        for (const auto& w : uniq_toks) {
            bool is_oov = (freq.find(w) == freq.end());
            if (!is_oov) {
                // Provide mild fallback for in-vocab words in case phrase extraction missed them (only used if PT span empty!)
                auto tt = top_translations(w, 2);
                if (!tt.empty()) {
                    ++n_invocab_fb;
                    for (const auto& ep : tt) {
                        float lp = std::log(std::max(1e-5f, ep.second));
                        ofs << w << " ||| " << ep.first << " ||| " << lp << " " << lp << " " << lp << " " << lp << " 0.5\n";
                    }
                }
                continue;
            }
            ++n_oov;
            // 1. Try hyphen / compound split
            auto parts = sp.split(w, also_hyphen != 0, false);
            if (parts.size() >= 2) {
                bool is_h = (w.find('-') != std::string::npos);
                std::vector<std::string> tgt_parts;
                float sum_lp = 0.0f;
                int good = 0;
                for (const auto& p : parts) {
                    if (p == "-") { tgt_parts.push_back("-"); ++good; continue; }
                    auto tt = top_translations(p, 1);
                    if (!tt.empty()) {
                        tgt_parts.push_back(tt[0].first);
                        sum_lp += std::log(std::max(1e-4f, tt[0].second));
                        ++good;
                    } else {
                        tgt_parts.push_back(p);
                        sum_lp -= 3.0f;
                    }
                }
                if (good >= 1) {
                    if (is_h) ++n_hyph; else ++n_comp;
                    // Emit forward order (e.g. A B)
                    ofs << w << " ||| ";
                    for (size_t i = 0; i < tgt_parts.size(); ++i) { if (i) ofs << ' '; ofs << tgt_parts[i]; }
                    ofs << " ||| " << sum_lp << " " << sum_lp << " " << sum_lp << " " << sum_lp << " 0.25\n";
                    // For 2-part alpha compounds, also emit reversed order (B A — LM picks natural order!)
                    if (!is_h && tgt_parts.size() == 2) {
                        ofs << w << " ||| " << tgt_parts[1] << " " << tgt_parts[0]
                            << " ||| " << sum_lp << " " << sum_lp << " " << sum_lp << " " << sum_lp << " 0.25\n";
                    }
                }
            }
            // 2. Try unsupervised morphological suffix substitution
            if (is_utf8_alpha(w)) {
                int added = 0;
                for (const auto& r : mrules) {
                    if (w.size() <= r.s_from.size() + 3) continue;
                    if (w.compare(w.size() - r.s_from.size(), r.s_from.size(), r.s_from) != 0) continue;
                    std::string cand = w.substr(0, w.size() - r.s_from.size()) + r.s_to;
                    if (!freq.count(cand)) continue;
                    auto tt = top_translations(cand, 2);
                    if (tt.empty()) continue;
                    for (const auto& ep : tt) {
                        float lp = std::log(std::max(1e-5f, ep.second * static_cast<float>(r.prob)));
                        ofs << w << " ||| " << ep.first << " ||| " << lp << " " << lp << " " << lp << " " << lp << " 0.35\n";
                        ++added;
                    }
                    if (added >= 3) break;
                }
                if (added > 0) ++n_morph;
            }
        }
        std::cerr << "Backoff generated: oov_types=" << n_oov
                  << " comp_hit=" << n_comp << " hyph_hit=" << n_hyph
                  << " morph_hit=" << n_morph << " invocab_fb=" << n_invocab_fb << "\n";
    }
    return 0;
}
