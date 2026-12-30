#pragma once
#include "common.hpp"
#include "aligner.hpp"
#include <unordered_map>

namespace smt {

// Purely Statistical Empirical Compound Splitter & Bilingual Suffix-Paradigm Learner
// Zero hardcoded language-specific characters, suffixes, or dictionaries.
class StatisticalCompoundSplitter {
public:
    uint32_t min_part_count = 10;
    size_t min_part_bytes = 4;

    static bool is_pure_alpha_utf8(const std::string& s) {
        if (s.size() < 4) return false;
        for (unsigned char c : s) {
            if (c < 128) {
                if (!(c >= 'a' && c <= 'z')) return false;
            }
        }
        return true;
    }

    static bool is_alpha_or_internal_hyphen(const std::string& s) {
        if (s.size() < 5) return false;
        if (s.front() == '-' || s.back() == '-') return false;
        // Reject HTML entities or digits/other punctuation
        for (unsigned char c : s) {
            if (c < 128) {
                if (!((c >= 'a' && c <= 'z') || c == '-')) return false;
            }
        }
        return true;
    }

    void fit(const Vocab& src_vocab, const Vocab* raw_tgt_vocab = nullptr) {
        raw_tgt_vocab_ = raw_tgt_vocab;
        part_counts_.clear();
        infix_prob_.clear();

        for (WordId id = 5; id < src_vocab.size(); ++id) {
            uint32_t c = src_vocab.count(id);
            if (c >= min_part_count) {
                const std::string& w = src_vocab.str(id);
                if (w.size() >= min_part_bytes && is_pure_alpha_utf8(w)) {
                    part_counts_[w] = c;
                }
            }
        }

        std::unordered_map<std::string, int> infix_obs;
        int total_compound_obs = 0;

        for (WordId id = 5; id < src_vocab.size(); ++id) {
            uint32_t wc = src_vocab.count(id);
            if (wc == 0) continue;
            const std::string& w = src_vocab.str(id);
            if (w.size() < 2 * min_part_bytes || !is_alpha_or_internal_hyphen(w)) continue;

            for (size_t i = min_part_bytes; i + min_part_bytes <= w.size(); ++i) {
                if ((static_cast<unsigned char>(w[i]) & 0xC0) == 0x80) continue;
                std::string p1 = w.substr(0, i);
                if (part_counts_.find(p1) == part_counts_.end()) continue;
                for (size_t inf_len = 0; inf_len <= 2 && i + inf_len + min_part_bytes <= w.size(); ++inf_len) {
                    if ((static_cast<unsigned char>(w[i + inf_len]) & 0xC0) == 0x80) continue;
                    std::string inf = w.substr(i, inf_len);
                    std::string p2 = w.substr(i + inf_len);
                    if (part_counts_.find(p2) != part_counts_.end()) {
                        infix_obs[inf] += 1;
                        total_compound_obs += 1;
                    }
                }
            }
        }

        infix_prob_[""] = 1.0;
        if (total_compound_obs > 0) {
            int direct_cnt = std::max(1, infix_obs[""]);
            for (const auto& [inf, cnt] : infix_obs) {
                if (inf.empty()) continue;
                if (cnt >= 50 && cnt * 60 >= total_compound_obs) {
                    double rel = std::min(0.90, static_cast<double>(cnt) / static_cast<double>(direct_cnt + cnt));
                    infix_prob_[inf] = std::max(0.25, rel);
                }
            }
        }
    }

    std::vector<std::string> split_word(const std::string& w, uint32_t known_count = 0) const {
        if (w.size() < 2 * min_part_bytes) return {};

        // Never split a word that already exists verbatim as a known target vocabulary word (e.g. e-mail, wi-fi, proper nouns)
        if (known_count == 0 && raw_tgt_vocab_ != nullptr) {
            WordId tid = raw_tgt_vocab_->lookup(w);
            if (tid != UNK_ID && raw_tgt_vocab_->count(tid) >= 2) {
                return {};
            }
        }

        // Handle multi-part hyphenated OOV tokens (e.g. p1-p2 or p1-p2-p3) if empirically '-' was observed as compound joiner
        if (w.find('-') != std::string::npos && is_alpha_or_internal_hyphen(w) &&
            infix_prob_.find("-") != infix_prob_.end()) {
            std::vector<std::string> hparts;
            size_t start = 0;
            bool all_ok = true;
            int known_parts = 0;
            while (start < w.size()) {
                size_t pos = w.find('-', start);
                std::string sub = (pos == std::string::npos) ? w.substr(start) : w.substr(start, pos - start);
                if (sub.size() < 2) {
                    all_ok = false;
                    break;
                }
                if (part_counts_.find(sub) != part_counts_.end() ||
                    (raw_tgt_vocab_ && raw_tgt_vocab_->lookup(sub) != UNK_ID)) {
                    ++known_parts;
                }
                hparts.push_back(std::move(sub));
                if (pos == std::string::npos) break;
                start = pos + 1;
            }
            if (all_ok && hparts.size() >= 2 && hparts.size() <= 4 &&
                known_parts >= static_cast<int>(hparts.size()) - 1 && known_count == 0) {
                // Also try splitting any long compound sub-part inside the hyphenated token!
                std::vector<std::string> expanded;
                for (const auto& hp : hparts) {
                    if (part_counts_.find(hp) == part_counts_.end() && hp.size() >= 8) {
                        auto sp = split_pure_alpha(hp, 0);
                        if (!sp.empty()) {
                            for (auto& x : sp) expanded.push_back(std::move(x));
                            continue;
                        }
                    }
                    expanded.push_back(hp);
                }
                return expanded;
            }
        }

        return split_pure_alpha(w, known_count);
    }

    size_t num_infixes() const { return infix_prob_.size(); }

private:
    std::vector<std::string> split_pure_alpha(const std::string& w, uint32_t known_count) const {
        if (w.size() < 2 * min_part_bytes || !is_pure_alpha_utf8(w)) return {};

        double best_score = std::max(static_cast<double>(known_count) * 4.0, 15.0);
        std::vector<std::string> best_parts;

        for (size_t i = min_part_bytes; i + min_part_bytes <= w.size(); ++i) {
            if ((static_cast<unsigned char>(w[i]) & 0xC0) == 0x80) continue;
            std::string p1 = w.substr(0, i);
            auto it1 = part_counts_.find(p1);
            if (it1 == part_counts_.end()) continue;

            for (const auto& [inf, iprob] : infix_prob_) {
                if (inf == "-") continue;
                size_t j = i + inf.size();
                if (j + min_part_bytes > w.size()) continue;
                if (w.compare(i, inf.size(), inf) != 0) continue;
                std::string p2 = w.substr(j);
                auto it2 = part_counts_.find(p2);
                if (it2 != part_counts_.end()) {
                    double geom = std::sqrt(static_cast<double>(it1->second) * static_cast<double>(it2->second)) * iprob;
                    if (geom > best_score) {
                        best_score = geom;
                        best_parts = {p1, p2};
                    }
                }
            }
        }

        if (best_parts.empty() && w.size() >= 3 * min_part_bytes + 1) {
            for (size_t i = min_part_bytes; i + 2 * min_part_bytes <= w.size(); ++i) {
                if ((static_cast<unsigned char>(w[i]) & 0xC0) == 0x80) continue;
                std::string p1 = w.substr(0, i);
                auto it1 = part_counts_.find(p1);
                if (it1 == part_counts_.end()) continue;

                for (const auto& [inf1, ip1] : infix_prob_) {
                    if (inf1 == "-") continue;
                    size_t j = i + inf1.size();
                    if (j + 2 * min_part_bytes > w.size()) continue;
                    if (w.compare(i, inf1.size(), inf1) != 0) continue;

                    for (size_t k = j + min_part_bytes; k + min_part_bytes <= w.size(); ++k) {
                        if ((static_cast<unsigned char>(w[k]) & 0xC0) == 0x80) continue;
                        std::string p2 = w.substr(j, k - j);
                        auto it2 = part_counts_.find(p2);
                        if (it2 == part_counts_.end()) continue;

                        for (const auto& [inf2, ip2] : infix_prob_) {
                            if (inf2 == "-") continue;
                            size_t m = k + inf2.size();
                            if (m + min_part_bytes > w.size()) continue;
                            if (w.compare(k, inf2.size(), inf2) != 0) continue;
                            std::string p3 = w.substr(m);
                            auto it3 = part_counts_.find(p3);
                            if (it3 != part_counts_.end()) {
                                double geom = std::cbrt(static_cast<double>(it1->second) *
                                                        static_cast<double>(it2->second) *
                                                        static_cast<double>(it3->second)) * ip1 * ip2 * 0.7;
                                if (geom > best_score) {
                                    best_score = geom;
                                    best_parts = {p1, p2, p3};
                                }
                            }
                        }
                    }
                }
            }
        }
        return best_parts;
    }

    const Vocab* raw_tgt_vocab_ = nullptr;
    std::unordered_map<std::string, uint32_t> part_counts_;
    std::unordered_map<std::string, double> infix_prob_;
};

// Purely Statistical Bilingual-Verified Inflectional Suffix Paradigm Learner
// Discovers suffix substitutions (s1 -> s2) where (stem + s1) and (stem + s2) share the same
// top aligned target translation across >= 35 distinct stems in the parallel training corpus.
class StatisticalMorphBackoff {
public:
    struct SuffixRule {
        std::string s_from;
        std::string s_to;
        int support;
    };
    std::vector<SuffixRule> rules;

    void fit(const Vocab& src_vocab, size_t V_train_src, const SparseLexTable& lex_ef) {
        rules.clear();
        // Find top target translation for each training source word with count >= 3 and len >= 5
        std::vector<WordId> top_tgt(V_train_src, EPS_ID);
        std::unordered_map<std::string, std::vector<std::pair<std::string, WordId>>> stem_groups;
        stem_groups.reserve(V_train_src * 2);

        for (WordId f = 5; f < V_train_src; ++f) {
            if (src_vocab.count(f) < 3) continue;
            const std::string& w = src_vocab.str(f);
            if (w.size() < 5 || !StatisticalCompoundSplitter::is_pure_alpha_utf8(w)) continue;

            uint32_t b = lex_ef.offsets[f], e = lex_ef.offsets[f + 1];
            if (b == e) continue;
            float best_p = 0.15f; // require confident lexical translation
            WordId best_t = EPS_ID;
            for (uint32_t k = b; k < e; ++k) {
                if (lex_ef.probs[k] > best_p) {
                    best_p = lex_ef.probs[k];
                    best_t = lex_ef.y_ids[k];
                }
            }
            if (best_t == EPS_ID) continue;
            top_tgt[f] = best_t;

            // Register stems by stripping 0..3 trailing bytes (respecting UTF-8 boundaries, stem >= 5 bytes)
            for (size_t slen = 0; slen <= 3 && w.size() >= 5 + slen; ++slen) {
                size_t cut = w.size() - slen;
                if (slen > 0 && ((static_cast<unsigned char>(w[cut]) & 0xC0) == 0x80)) continue;
                stem_groups[w.substr(0, cut)].push_back({w.substr(cut), best_t});
            }
        }

        std::unordered_map<std::string, int> pair_support;
        for (const auto& [stem, forms] : stem_groups) {
            if (forms.size() < 2 || forms.size() > 12) continue;
            for (size_t i = 0; i < forms.size(); ++i) {
                for (size_t j = 0; j < forms.size(); ++j) {
                    if (i == j || forms[i].first == forms[j].first) continue;
                    if (forms[i].second == forms[j].second) {
                        pair_support[forms[i].first + "\t" + forms[j].first] += 1;
                    }
                }
            }
        }

        for (const auto& [key, sup] : pair_support) {
            if (sup >= 35) {
                size_t tab = key.find('\t');
                rules.push_back({key.substr(0, tab), key.substr(tab + 1), sup});
            }
        }
        std::sort(rules.begin(), rules.end(), [](const SuffixRule& a, const SuffixRule& b) {
            return a.support > b.support;
        });
        if (rules.size() > 80) rules.resize(80);
    }

    // Return best known training variant WordIds for an OOV word w
    std::vector<WordId> find_known_variants(const std::string& w, const Vocab& src_vocab, size_t V_train_src) const {
        std::vector<WordId> out;
        if (w.size() < 5 || !StatisticalCompoundSplitter::is_pure_alpha_utf8(w)) return out;

        for (const auto& r : rules) {
            if (w.size() < 5 + r.s_from.size()) continue;
            if (w.compare(w.size() - r.s_from.size(), r.s_from.size(), r.s_from) != 0) continue;
            std::string cand = w.substr(0, w.size() - r.s_from.size()) + r.s_to;
            WordId cid = src_vocab.lookup(cand);
            if (cid != UNK_ID && cid < V_train_src && src_vocab.count(cid) >= 3) {
                if (std::find(out.begin(), out.end(), cid) == out.end()) {
                    out.push_back(cid);
                    if (out.size() >= 3) break;
                }
            }
        }
        return out;
    }
};

} // namespace smt
