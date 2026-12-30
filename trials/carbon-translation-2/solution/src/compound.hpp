#pragma once
#include "aligner.hpp"
#include "biling_lm.hpp"
#include "vocab.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// 100% Unsupervised Corpus-Driven Compound Splitter & Inflectional Stem Backoff (Koehn & Knight 2003).
// Zero hardcoded language-specific morphemes, interfixes, or suffixes: all linking morphemes
// and productive inflectional suffix equivalences are induced purely from corpus frequency statistics.
struct UnsupervisedMorphology {
    std::vector<std::string> interfixes; // includes ""
    std::unordered_set<std::string> valid_suf_pairs; // encoded as "s1|s2"
    struct StemEntry {
        std::string suf;
        uint32_t word_id;
        uint32_t count;
    };
    std::unordered_map<std::string, std::vector<StemEntry>> stem_index;

    static inline bool is_ascii_alpha_or_utf8_letter(const std::string& w) {
        if (w.empty()) return false;
        for (unsigned char c : w) {
            if (c < 128) {
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return false;
            }
        }
        return true;
    }

    void fit(const Vocab& v_de) {
        const uint32_t V = static_cast<uint32_t>(v_de.size());

        // 1. Induce productive 1-2 byte linking interfixes purely from frequent compound triplets L + mid + R
        std::unordered_map<std::string, uint32_t> interfix_sup;
        auto get_cnt = [&](const std::string& s) -> uint32_t {
            uint32_t id = v_de.lookup(s);
            return (id != Vocab::ID_UNK && id < V) ? v_de.counts[id] : 0U;
        };

        for (uint32_t id = 4; id < V; ++id) {
            const std::string& w = v_de.id2str[id];
            const size_t L = w.size();
            if (L < 9 || !is_ascii_alpha_or_utf8_letter(w)) continue;
            for (size_t i = 4; i + 4 <= L; ++i) {
                std::string left = w.substr(0, i);
                if (get_cnt(left) < 20) continue;
                for (size_t mlen = 1; mlen <= 2 && i + mlen + 4 <= L; ++mlen) {
                    std::string right = w.substr(i + mlen);
                    if (get_cnt(right) < 20) continue;
                    if (get_cnt(w.substr(0, i + mlen)) < 5 && get_cnt(w.substr(i)) < 5) {
                        interfix_sup[w.substr(i, mlen)]++;
                    }
                }
            }
        }

        std::vector<std::pair<uint32_t, std::string>> sorted_ifx;
        for (const auto& [m, sup] : interfix_sup) {
            if (sup >= 30) sorted_ifx.emplace_back(sup, m);
        }
        std::sort(sorted_ifx.rbegin(), sorted_ifx.rend());
        if (sorted_ifx.size() > 8) sorted_ifx.resize(8);

        interfixes.clear();
        interfixes.push_back("");
        for (const auto& [_, m] : sorted_ifx) interfixes.push_back(m);

        // 2. Induce productive inflectional suffix equivalence pairs (s1, s2) of length 0..3
        stem_index.clear();
        stem_index.reserve(V * 2);
        for (uint32_t id = 4; id < V; ++id) {
            uint32_t cw = v_de.counts[id];
            if (cw < 2) continue;
            const std::string& w = v_de.id2str[id];
            if (w.size() < 5 || !is_ascii_alpha_or_utf8_letter(w)) continue;
            for (size_t slen = 0; slen <= 3; ++slen) {
                if (w.size() - slen >= 4) {
                    stem_index[w.substr(0, w.size() - slen)].push_back({w.substr(w.size() - slen), id, cw});
                }
            }
        }

        std::unordered_map<std::string, uint32_t> pair_cnt;
        for (const auto& [st, vec] : stem_index) {
            if (vec.size() < 2 || vec.size() > 14) continue;
            for (size_t a = 0; a < vec.size(); ++a) {
                for (size_t b = 0; b < vec.size(); ++b) {
                    if (a != b && vec[a].suf != vec[b].suf) {
                        pair_cnt[vec[a].suf + "|" + vec[b].suf]++;
                    }
                }
            }
        }
        valid_suf_pairs.clear();
        for (const auto& [k, cnt] : pair_cnt) {
            if (cnt >= 120) valid_suf_pairs.insert(k);
        }
    }

    // Attempt 2-part compound split of surface string `w`: returns (part1_id, part2_id, delim_char_or_0)
    bool split_2part(const std::string& w, const Vocab& v_de, uint32_t& out_p1, uint32_t& out_p2, char& out_delim) const {
        out_delim = 0;
        // Check explicit non-alpha internal separator (e.g., hyphen) already present inside `w`
        for (size_t i = 2; i + 2 <= w.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(w[i]);
            if (c < 128 && !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))) {
                // Ensure only 1 separator for clean 2-part split
                std::string s1 = w.substr(0, i);
                std::string s2 = w.substr(i + 1);
                uint32_t id1 = v_de.lookup(s1);
                uint32_t id2 = v_de.lookup(s2);
                if (id1 != Vocab::ID_UNK && id2 != Vocab::ID_UNK) {
                    out_p1 = id1;
                    out_p2 = id2;
                    out_delim = w[i];
                    return true;
                }
            }
        }

        const size_t L = w.size();
        if (L < 8 || !is_ascii_alpha_or_utf8_letter(w)) return false;

        double best_gm = 8.0;
        uint32_t b1 = Vocab::ID_UNK, b2 = Vocab::ID_UNK;

        for (size_t i = 4; i + 4 <= L; ++i) {
            std::string left = w.substr(0, i);
            uint32_t id1 = v_de.lookup(left);
            uint32_t c1 = (id1 != Vocab::ID_UNK) ? v_de.counts[id1] : 0U;

            if (c1 < 2) {
                auto it = stem_index.find(left);
                if (it != stem_index.end()) {
                    for (const auto& se : it->second) {
                        if (se.suf.size() == 1 && se.count >= 15 && valid_suf_pairs.count("|" + se.suf)) {
                            if (se.count / 3 > c1) {
                                c1 = se.count / 3;
                                id1 = se.word_id;
                            }
                        }
                    }
                }
            }
            if (c1 < 2) continue;

            for (const std::string& mid : interfixes) {
                size_t j = i + mid.size();
                if (j + 4 > L) continue;
                if (!mid.empty() && w.compare(i, mid.size(), mid) != 0) continue;
                uint32_t id2 = v_de.lookup(w.substr(j));
                uint32_t c2 = (id2 != Vocab::ID_UNK) ? v_de.counts[id2] : 0U;
                if (c2 < 2) continue;

                double gm = std::sqrt(static_cast<double>(c1) * static_cast<double>(c2));
                if (gm > best_gm) {
                    best_gm = gm;
                    b1 = id1;
                    b2 = id2;
                }
            }
        }

        if (b1 != Vocab::ID_UNK && b2 != Vocab::ID_UNK) {
            out_p1 = b1;
            out_p2 = b2;
            return true;
        }
        return false;
    }

    // Attempt inflectional stem backoff for `w`: returns known source word ID sharing stem via productive suffix pair
    uint32_t find_inflectional_stem_peer(const std::string& w, const Vocab& /*v_de*/) const {
        if (w.size() < 5 || !is_ascii_alpha_or_utf8_letter(w)) return Vocab::ID_UNK;
        uint32_t best_id = Vocab::ID_UNK;
        uint32_t best_cnt = 2; // require count >= 3
        for (size_t slen = 0; slen <= 3; ++slen) {
            if (w.size() - slen < 4) continue;
            std::string st = w.substr(0, w.size() - slen);
            std::string s1 = w.substr(w.size() - slen);
            auto it = stem_index.find(st);
            if (it == stem_index.end()) continue;
            for (const auto& se : it->second) {
                if (se.count > best_cnt && valid_suf_pairs.count(s1 + "|" + se.suf)) {
                    best_cnt = se.count;
                    best_id = se.word_id;
                }
            }
        }
        return best_id;
    }
};
