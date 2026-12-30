#pragma once
#include "common.hpp"
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <string_view>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace wrt {

static inline bool is_ascii_alpha(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static inline bool is_ascii_upper(uint8_t c) { return (c >= 'A' && c <= 'Z'); }
static inline bool is_ascii_lower(uint8_t c) { return (c >= 'a' && c <= 'z'); }
static inline bool is_ascii_digit(uint8_t c) { return (c >= '0' && c <= '9'); }
static inline uint8_t to_lower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }
static inline uint8_t to_upper(uint8_t c) { return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32) : c; }
static inline bool is_punct_like(uint8_t c) {
    return c >= 33 && c <= 126 && !is_ascii_alpha(c) && !is_ascii_digit(c);
}

// Check valid UTF-8 sequence starting at data[i], returning length 2,3,4 or 0 if invalid.
static inline int utf8_len(const uint8_t* data, size_t n, size_t i) {
    uint8_t c = data[i];
    if (c >= 0xC2 && c <= 0xDF && i + 1 < n && (data[i+1] & 0xC0) == 0x80) return 2;
    if (c >= 0xE0 && c <= 0xEF && i + 2 < n && (data[i+1] & 0xC0) == 0x80 && (data[i+2] & 0xC0) == 0x80) {
        if (c == 0xE0 && data[i+1] < 0xA0) return 0;
        if (c == 0xED && data[i+1] >= 0xA0) return 0;
        return 3;
    }
    if (c >= 0xF0 && c <= 0xF4 && i + 3 < n && (data[i+1] & 0xC0) == 0x80 &&
        (data[i+2] & 0xC0) == 0x80 && (data[i+3] & 0xC0) == 0x80) {
        if (c == 0xF0 && data[i+1] < 0x90) return 0;
        if (c == 0xF4 && data[i+1] >= 0x90) return 0;
        return 4;
    }
    return 0;
}

// Classify alpha word case: 0=lower, 1=Title(or single Upper), 2=ALLUP(len>=2), 3=mixed
static inline uint8_t classify_case(const uint8_t* w, size_t len) {
    bool any_up = false, any_lo = false;
    for (size_t i = 0; i < len; ++i) {
        if (is_ascii_upper(w[i])) any_up = true;
        else any_lo = true;
    }
    if (!any_up) return 0;
    if (len == 1) return 1;
    if (!any_lo) return 2;
    if (is_ascii_upper(w[0])) {
        bool rest_lo = true;
        for (size_t i = 1; i < len; ++i) if (is_ascii_upper(w[i])) { rest_lo = false; break; }
        if (rest_lo) return 1;
    }
    return 3;
}

static inline void apply_case(uint8_t* w, size_t len, uint8_t cf, const uint8_t* mix_bits, size_t& mix_pos) {
    if (cf == 0) return;
    if (cf == 1) { w[0] = to_upper(w[0]); return; }
    if (cf == 2) { for (size_t i = 0; i < len; ++i) w[i] = to_upper(w[i]); return; }
    for (size_t i = 0; i < len; ++i) {
        if (mix_bits[mix_pos++]) w[i] = to_upper(w[i]);
    }
}

struct Config {
    int min_word_freq = 3;
    int min_num_freq = 3;
    int min_utf8_freq = 3;
    int min_delim_tok_freq = 3;
    int min_mpunct_freq = 30;
    bool fold_spaces = true;
    bool discover_delims = true;
    bool discover_mpunct = true;
    bool split_nums = true; // false = keep digits inline as single bytes if not in dict
    int dict_cap = 131072;
};

// Generic statistical discovery of repeated bracketed delimiter pairs (op, cl).
// Scans input for ALL pairs of ASCII punctuation bytes (op != cl) with strong repetition ratio.
inline std::vector<std::pair<uint8_t, uint8_t>> discover_delimiter_pairs(const uint8_t* data, size_t n) {
    if (n < 10000) return {};
    // Gather candidate punctuation bytes with freq >= 200
    uint32_t pcnt[128] = {};
    for (size_t i = 0; i < n; ++i) if (data[i] < 128 && is_punct_like(data[i])) pcnt[data[i]]++;
    std::vector<uint8_t> cands;
    for (int c = 33; c < 127; ++c) if (is_punct_like((uint8_t)c) && pcnt[c] >= 500) cands.push_back((uint8_t)c);

    // For each candidate opening byte, track simple nearest-match closing byte stats up to len 32
    struct PairStat { uint32_t total = 0; uint64_t bytes = 0; std::unordered_map<std::string, uint32_t> uniq; };
    std::vector<std::pair<double, std::pair<uint8_t, uint8_t>>> scored;

    // Sample up to 4 MB stride if file is huge for fast discovery
    size_t step_end = std::min(n, (size_t)4000000);
    for (uint8_t op : cands) {
        // Record last matching closing byte among cands within 32 bytes (no newline, no op)
        std::unordered_map<uint8_t, PairStat> by_cl;
        for (size_t i = 0; i < step_end; ++i) {
            if (data[i] != op) continue;
            size_t lim = std::min(step_end, i + 33);
            for (size_t j = i + 2; j < lim; ++j) {
                uint8_t cj = data[j];
                if (cj == '\n' || cj == op) break;
                if (cj < 128 && pcnt[cj] >= 500 && cj != op) {
                    // Only consider tokens whose interior starts with alpha/punct/slash (avoid spaces at start)
                    if (data[i+1] == ' ' || data[j-1] == ' ') continue;
                    // Only count pairs that look like atomic tokens (no spaces inside)
                    bool has_sp = false;
                    for (size_t k = i + 1; k < j; ++k) if (data[k] == ' ' || data[k] == '\t') { has_sp = true; break; }
                    if (has_sp) break;
                    auto& ps = by_cl[cj];
                    if (ps.uniq.size() < 2000) {
                        std::string_view sv((const char*)data + i, j - i + 1);
                        ps.uniq[std::string(sv)]++;
                    }
                    ps.total++;
                    ps.bytes += (j - i + 1);
                    break;
                }
            }
        }
        for (auto& [cl, ps] : by_cl) {
            if (ps.total < 400 || ps.bytes < (uint64_t)(0.004 * step_end)) continue;
            if (ps.uniq.empty() || ps.uniq.size() >= 1500) continue;
            // Re-check strict purity: ratio of occurrences to distinct strings >= 20, and top-20 cover >= 90%
            double ratio = (double)ps.total / (double)ps.uniq.size();
            if (ratio < 20.0) continue;
            std::vector<uint32_t> freqs;
            for (auto& [k, v] : ps.uniq) freqs.push_back(v);
            std::sort(freqs.rbegin(), freqs.rend());
            uint64_t top_sum = 0;
            for (size_t t = 0; t < std::min(freqs.size(), (size_t)32); ++t) top_sum += freqs[t];
            if ((double)top_sum < 0.85 * (double)ps.total) continue;
            scored.push_back({(double)ps.bytes, {op, cl}});
        }
    }
    std::sort(scored.rbegin(), scored.rend());
    std::vector<std::pair<uint8_t, uint8_t>> chosen;
    bool used_op[128] = {}, used_cl[128] = {};
    for (auto& [sc, pr] : scored) {
        if (used_op[pr.first] || used_cl[pr.second] || used_op[pr.second] || used_cl[pr.first]) continue;
        chosen.push_back(pr);
        used_op[pr.first] = used_cl[pr.second] = true;
        if (chosen.size() >= 4) break;
    }
    return chosen;
}

// Special token IDs placed right before dictionary words (Wait: dictionary tokens are 0..V-1,
// sorted by frequency DESCENDING so 0 is the single most frequent token!)
enum TokKind : uint8_t {
    TK_ALPHA = 0, // dict alpha word (lowercase in dict, case in cap stream)
    TK_DELIM = 1, // exact bytes (delimited token, mpunct, num, utf8, single byte)
    TK_UNK_ALPHA = 2,
    TK_UNK_NUM = 3,
    TK_UNK_UTF8 = 4,
    TK_RAW = 5
};

struct EncodedDoc {
    uint32_t orig_size = 0;
    uint8_t fold_spaces = 1;
    std::vector<std::pair<uint8_t, uint8_t>> delim_pairs;

    // Vocabulary: vocab[id] = string bytes, is_alpha[id] = 1 if alpha word (gets case flag!)
    // Special tokens (fixed indices in vocab[0..3]):
    //   0 = <UNK_ALPHA>, 1 = <UNK_NUM>, 2 = <UNK_UTF8>, 3 = <RAW>
    // Actually we assign final IDs sorted by frequency descending! We store the 4 special IDs explicitly.
    int32_t id_unk_alpha = 0, id_unk_num = 1, id_unk_utf8 = 2, id_raw = 3;
    std::vector<std::string> vocab;
    std::vector<uint8_t> vocab_is_alpha;
    std::vector<uint32_t> vocab_freq;

    // Main token stream
    std::vector<int32_t> tokens;

    // Side streams (losslessly reconstruct exact original bytes!)
    std::vector<uint8_t> cap_alpha;    // 0=lower, 1=Title, 2=ALLUP, 3=mixed (for every alpha token incl UNK)
    std::vector<uint8_t> cap_mix_bits; // 0/1 bits for mixed-case alpha tokens
    std::vector<uint8_t> gap_bits;     // 0/1: single space immediately after token i (if fold_spaces && tok!=' ')
    std::vector<uint8_t> unk_alpha;    // '\0'-terminated lowercase unknown alpha words
    std::vector<uint8_t> unk_num;      // '\0'-terminated unknown digit runs
    std::vector<uint8_t> unk_utf8;     // valid UTF-8 unknown sequences concatenated (self-delimiting!)
    std::vector<uint8_t> raw_bytes;    // raw invalid-UTF8 / unusual bytes
};

inline EncodedDoc transform(const uint8_t* data, size_t n, const Config& cfg = Config{}) {
    EncodedDoc doc;
    doc.orig_size = (uint32_t)n;
    doc.fold_spaces = cfg.fold_spaces ? 1 : 0;
    if (n == 0) return doc;

    if (cfg.discover_delims) doc.delim_pairs = discover_delimiter_pairs(data, n);
    uint8_t delim_close[128] = {};
    bool is_delim_op[128] = {};
    for (auto [op, cl] : doc.delim_pairs) { is_delim_op[op] = true; delim_close[op] = cl; }

    // Helper: match a delimited token at data[i] (returns len or 0)
    auto match_delim = [&](size_t i) -> int {
        uint8_t c = data[i];
        if (c >= 128 || !is_delim_op[c]) return 0;
        uint8_t cl = delim_close[c];
        size_t lim = std::min(n, i + 33);
        for (size_t j = i + 2; j < lim; ++j) {
            uint8_t cj = data[j];
            if (cj == cl) return (int)(j - i + 1);
            if (cj == c || cj == '\n' || cj == ' ' || cj == '\t' || cj >= 128) return 0;
        }
        return 0;
    };

    // Pass 1: count candidate tokens
    std::unordered_map<std::string, uint32_t> cnt_alpha, cnt_delim, cnt_mpunct, cnt_num, cnt_utf8;
    bool byte_seen[256] = {};
    std::string tmp;
    for (size_t i = 0; i < n; ) {
        uint8_t c = data[i];
        int dl = match_delim(i);
        if (dl > 0) {
            tmp.assign((const char*)data + i, (size_t)dl);
            cnt_delim[tmp]++;
            i += dl;
            continue;
        }
        if (is_ascii_alpha(c)) {
            size_t j = i;
            tmp.clear();
            while (j < n && is_ascii_alpha(data[j])) { tmp.push_back((char)to_lower(data[j])); j++; }
            cnt_alpha[tmp]++;
            i = j;
            continue;
        }
        if (is_ascii_digit(c)) {
            if (cfg.split_nums) {
                size_t j = i;
                while (j < n && is_ascii_digit(data[j])) j++;
                tmp.assign((const char*)data + i, j - i);
                cnt_num[tmp]++;
                i = j;
                continue;
            } else {
                byte_seen[c] = true;
                i++;
                continue;
            }
        }
        if (cfg.discover_mpunct && c < 128 && is_punct_like(c)) {
            size_t j = i;
            while (j < n && j - i < 6 && data[j] == c) j++;
            if (j - i >= 2) {
                tmp.assign((const char*)data + i, j - i);
                cnt_mpunct[tmp]++;
                i = j;
                continue;
            }
        }
        if (c >= 0x80) {
            int ul = utf8_len(data, n, i);
            if (ul > 0) {
                tmp.assign((const char*)data + i, (size_t)ul);
                cnt_utf8[tmp]++;
                i += ul;
                continue;
            }
        }
        byte_seen[c] = true;
        i++;
    }

    // Build dictionary maps:
    // Ensure ALL single ASCII bytes (0..127) seen are in dict_exact (never raw).
    // Keep alpha words with freq >= min_word_freq (capped by dict_cap).
    struct DictEntry { std::string s; uint8_t is_alpha; uint32_t freq; };
    std::vector<DictEntry> entries;
    // 4 special placeholder entries
    entries.push_back({"\x01UNK_A", 0, 0}); // temp idx 0
    entries.push_back({"\x01UNK_N", 0, 0}); // temp idx 1
    entries.push_back({"\x01UNK_U", 0, 0}); // temp idx 2
    entries.push_back({"\x01RAW",   0, 0}); // temp idx 3

    std::unordered_set<std::string> alpha_set, delim_set, mpunct_set, num_set, utf8_set;
    for (auto& [s, f] : cnt_alpha) {
        if ((int)f >= cfg.min_word_freq) alpha_set.insert(s);
    }
    for (auto& [s, f] : cnt_delim) {
        if ((int)f >= cfg.min_delim_tok_freq) delim_set.insert(s);
    }
    for (auto& [s, f] : cnt_mpunct) {
        if ((int)f >= cfg.min_mpunct_freq) mpunct_set.insert(s);
    }
    for (auto& [s, f] : cnt_num) {
        if ((int)f >= cfg.min_num_freq) num_set.insert(s);
    }
    for (auto& [s, f] : cnt_utf8) {
        if ((int)f >= cfg.min_utf8_freq) utf8_set.insert(s);
    }

    // If too many alpha words exceed dict_cap, raise threshold smoothly
    if ((int)alpha_set.size() > cfg.dict_cap - 4096) {
        std::vector<std::pair<uint32_t, std::string>> al;
        al.reserve(alpha_set.size());
        for (auto& s : alpha_set) al.push_back({cnt_alpha[s], s});
        std::sort(al.rbegin(), al.rend());
        alpha_set.clear();
        size_t lim = (size_t)std::max(1000, cfg.dict_cap - 4096);
        for (size_t i = 0; i < std::min(lim, al.size()); ++i) alpha_set.insert(al[i].second);
    }

    // Add single ASCII bytes seen + non-kept punct chars
    bool ascii_in[128] = {};
    for (int c = 0; c < 128; ++c) if (byte_seen[c]) ascii_in[c] = true;
    // Also ensure bytes needed if a delim/mpunct/num wasn't kept in dict are available
    for (auto& [s, f] : cnt_delim) if (!delim_set.count(s)) for (unsigned char ch : s) if (ch < 128) ascii_in[ch] = true;
    for (auto& [s, f] : cnt_mpunct) if (!mpunct_set.count(s)) for (unsigned char ch : s) if (ch < 128) ascii_in[ch] = true;
    for (auto& [s, f] : cnt_num) if (!num_set.count(s)) for (unsigned char ch : s) if (ch < 128) ascii_in[ch] = true;
    // Also space itself may be needed when double-spaced or leading
    ascii_in[' '] = true;

    std::unordered_map<std::string, int32_t> alpha_id, exact_id;
    auto add_entry = [&](const std::string& s, uint8_t is_a) -> int32_t {
        int32_t id = (int32_t)entries.size();
        entries.push_back({s, is_a, 0});
        return id;
    };
    for (int c = 0; c < 128; ++c) {
        if (ascii_in[c]) { std::string s(1, (char)c); exact_id[s] = add_entry(s, 0); }
    }
    for (auto& s : delim_set)  exact_id[s] = add_entry(s, 0);
    for (auto& s : mpunct_set) exact_id[s] = add_entry(s, 0);
    for (auto& s : num_set)    exact_id[s] = add_entry(s, 0);
    for (auto& s : utf8_set)   exact_id[s] = add_entry(s, 0);
    for (auto& s : alpha_set)  alpha_id[s] = add_entry(s, 1);

    int32_t space_tmp_id = exact_id[" "];

    // Pass 2: emit temp token IDs and side streams
    std::vector<int32_t> tmp_toks;
    tmp_toks.reserve(n / 3);
    auto maybe_fold_space = [&](size_t& i, int32_t tid) {
        if (!cfg.fold_spaces) return;
        if (tid == space_tmp_id) { doc.gap_bits.push_back(0); return; }
        if (i < n && data[i] == ' ') {
            doc.gap_bits.push_back(1);
            i++;
        } else {
            doc.gap_bits.push_back(0);
        }
    };

    for (size_t i = 0; i < n; ) {
        uint8_t c = data[i];
        int32_t tid = -1;

        int dl = match_delim(i);
        if (dl > 0) {
            tmp.assign((const char*)data + i, (size_t)dl);
            auto it = exact_id.find(tmp);
            if (it != exact_id.end()) {
                tid = it->second;
                i += dl;
                entries[tid].freq++;
                tmp_toks.push_back(tid);
                maybe_fold_space(i, tid);
                continue;
            }
            // Not in dict: fall through to emit single byte
        }
        if (is_ascii_alpha(c)) {
            size_t j = i;
            tmp.clear();
            while (j < n && is_ascii_alpha(data[j])) { tmp.push_back((char)to_lower(data[j])); j++; }
            size_t wlen = j - i;
            uint8_t cf = classify_case(data + i, wlen);
            doc.cap_alpha.push_back(cf);
            if (cf == 3) {
                for (size_t k = 0; k < wlen; ++k) doc.cap_mix_bits.push_back(is_ascii_upper(data[i + k]) ? 1 : 0);
            }
            auto it = alpha_id.find(tmp);
            if (it != alpha_id.end()) {
                tid = it->second;
            } else {
                tid = 0; // UNK_ALPHA
                doc.unk_alpha.insert(doc.unk_alpha.end(), tmp.begin(), tmp.end());
                doc.unk_alpha.push_back(0);
            }
            i = j;
            entries[tid].freq++;
            tmp_toks.push_back(tid);
            maybe_fold_space(i, tid);
            continue;
        }
        if (is_ascii_digit(c) && cfg.split_nums) {
            size_t j = i;
            while (j < n && is_ascii_digit(data[j])) j++;
            tmp.assign((const char*)data + i, j - i);
            auto it = exact_id.find(tmp);
            if (it != exact_id.end()) {
                tid = it->second;
            } else {
                tid = 1; // UNK_NUM
                doc.unk_num.insert(doc.unk_num.end(), tmp.begin(), tmp.end());
                doc.unk_num.push_back(0);
            }
            i = j;
            entries[tid].freq++;
            tmp_toks.push_back(tid);
            maybe_fold_space(i, tid);
            continue;
        }
        if (cfg.discover_mpunct && c < 128 && is_punct_like(c)) {
            size_t j = i;
            while (j < n && j - i < 6 && data[j] == c) j++;
            if (j - i >= 2) {
                tmp.assign((const char*)data + i, j - i);
                auto it = exact_id.find(tmp);
                if (it != exact_id.end()) {
                    tid = it->second;
                    i = j;
                    entries[tid].freq++;
                    tmp_toks.push_back(tid);
                    maybe_fold_space(i, tid);
                    continue;
                }
            }
        }
        if (c >= 0x80) {
            int ul = utf8_len(data, n, i);
            if (ul > 0) {
                tmp.assign((const char*)data + i, (size_t)ul);
                auto it = exact_id.find(tmp);
                if (it != exact_id.end()) {
                    tid = it->second;
                } else {
                    tid = 2; // UNK_UTF8
                    doc.unk_utf8.insert(doc.unk_utf8.end(), tmp.begin(), tmp.end());
                }
                i += ul;
                entries[tid].freq++;
                tmp_toks.push_back(tid);
                maybe_fold_space(i, tid);
                continue;
            }
        }
        if (c < 128) {
            tmp.assign(1, (char)c);
            tid = exact_id[tmp];
        } else {
            tid = 3; // RAW
            doc.raw_bytes.push_back(c);
        }
        i++;
        entries[tid].freq++;
        tmp_toks.push_back(tid);
        maybe_fold_space(i, tid);
    }

    // Compact unused entries (except the 4 special tokens? Only keep special tokens if freq > 0!)
    // Actually keep all 4 special tokens in ID map for simplicity (just 4 entries).
    std::vector<int32_t> order;
    order.reserve(entries.size());
    for (int32_t id = 0; id < (int32_t)entries.size(); ++id) {
        if (id < 4 || entries[id].freq > 0) order.push_back(id);
    }
    // Sort by frequency descending (tie-break by string for determinism)
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (entries[a].freq != entries[b].freq) return entries[a].freq > entries[b].freq;
        if (entries[a].is_alpha != entries[b].is_alpha) return entries[a].is_alpha < entries[b].is_alpha;
        return entries[a].s < entries[b].s;
    });
    std::vector<int32_t> remap(entries.size(), -1);
    doc.vocab.resize(order.size());
    doc.vocab_is_alpha.resize(order.size());
    doc.vocab_freq.resize(order.size());
    for (int32_t nid = 0; nid < (int32_t)order.size(); ++nid) {
        int32_t oid = order[nid];
        remap[oid] = nid;
        doc.vocab[nid] = std::move(entries[oid].s);
        doc.vocab_is_alpha[nid] = entries[oid].is_alpha;
        doc.vocab_freq[nid] = entries[oid].freq;
    }
    doc.id_unk_alpha = remap[0];
    doc.id_unk_num   = remap[1];
    doc.id_unk_utf8  = remap[2];
    doc.id_raw       = remap[3];

    doc.tokens.resize(tmp_toks.size());
    for (size_t i = 0; i < tmp_toks.size(); ++i) doc.tokens[i] = remap[tmp_toks[i]];
    return doc;
}

inline std::vector<uint8_t> reconstruct(const EncodedDoc& doc) {
    if (doc.orig_size == 0) return {};
    std::vector<uint8_t> out;
    out.reserve(doc.orig_size);
    size_t p_cap = 0, p_mix = 0, p_ua = 0, p_un = 0, p_uu = 0, p_raw = 0;
    for (size_t i = 0; i < doc.tokens.size(); ++i) {
        int32_t id = doc.tokens[i];
        if (id == doc.id_unk_alpha) {
            size_t st = out.size();
            while (p_ua < doc.unk_alpha.size() && doc.unk_alpha[p_ua] != 0) {
                out.push_back(doc.unk_alpha[p_ua++]);
            }
            if (p_ua < doc.unk_alpha.size()) p_ua++;
            uint8_t cf = doc.cap_alpha[p_cap++];
            apply_case(out.data() + st, out.size() - st, cf, doc.cap_mix_bits.data(), p_mix);
        } else if (id == doc.id_unk_num) {
            while (p_un < doc.unk_num.size() && doc.unk_num[p_un] != 0) {
                out.push_back(doc.unk_num[p_un++]);
            }
            if (p_un < doc.unk_num.size()) p_un++;
        } else if (id == doc.id_unk_utf8) {
            int ul = utf8_len(doc.unk_utf8.data(), doc.unk_utf8.size(), p_uu);
            for (int k = 0; k < ul; ++k) out.push_back(doc.unk_utf8[p_uu++]);
        } else if (id == doc.id_raw) {
            out.push_back(doc.raw_bytes[p_raw++]);
        } else if (doc.vocab_is_alpha[id]) {
            size_t st = out.size();
            const std::string& w = doc.vocab[id];
            out.insert(out.end(), w.begin(), w.end());
            uint8_t cf = doc.cap_alpha[p_cap++];
            apply_case(out.data() + st, w.size(), cf, doc.cap_mix_bits.data(), p_mix);
        } else {
            const std::string& w = doc.vocab[id];
            out.insert(out.end(), w.begin(), w.end());
        }
        if (doc.fold_spaces && doc.gap_bits[i]) out.push_back(' ');
    }
    return out;
}

// ============================================================================
// Baseline byte-level WRT encoding of doc.tokens (for immediate A/B benchmark!)
// Scheme: disjoint-friendly variable-length 1/2/3-byte codes + bwt_v2!
//   1-byte:   0..47   (48 top tokens)
//   2-byte:   b0 in 48..143 (96), b1 in 144..255 (112) => 10,752 tokens
//   3-byte:   b0 in 144..255? Wait no: reserve b0=47 for 3-byte!
//             Actually: 0..46 (47 tokens), 2-byte: (48..143) x (144..255) = 10,752,
//             3-byte: (47) x (0..255) x (0..255) = 65,536 (wait what if V > 76k on 100MB?)
//             Use 0..43 (44), 2-byte: (48..143) x (144..255) = 10,752,
//             3-byte: (44..47) x (0..255) x (0..255) = 262,144 tokens! Total = 272,940!
// Better: For rev=1 (reverse BWT), put coarse byte FIRST -> (b0, b1)!
// ============================================================================
inline std::vector<uint8_t> pack_tokens_v1(const std::vector<int32_t>& tokens) {
    std::vector<uint8_t> out;
    out.reserve(tokens.size() * 2);
    for (int32_t id : tokens) {
        if (id < 44) {
            out.push_back((uint8_t)id);
        } else if (id < 44 + 96 * 112) {
            int32_t x = id - 44;
            out.push_back((uint8_t)(48 + x / 112));
            out.push_back((uint8_t)(144 + x % 112));
        } else {
            int32_t x = id - (44 + 96 * 112);
            out.push_back((uint8_t)(44 + (x >> 16)));
            out.push_back((uint8_t)((x >> 8) & 255));
            out.push_back((uint8_t)(x & 255));
        }
    }
    return out;
}

inline std::vector<int32_t> unpack_tokens_v1(const uint8_t* data, size_t sz) {
    std::vector<int32_t> toks;
    toks.reserve(sz);
    for (size_t i = 0; i < sz; ) {
        uint8_t b0 = data[i++];
        if (b0 < 44) {
            toks.push_back((int32_t)b0);
        } else if (b0 >= 48 && b0 < 144) {
            uint8_t b1 = data[i++];
            toks.push_back(44 + (int32_t)(b0 - 48) * 112 + (int32_t)(b1 - 144));
        } else {
            uint8_t b1 = data[i++];
            uint8_t b2 = data[i++];
            toks.push_back(44 + 96 * 112 + (((int32_t)(b0 - 44)) << 16) + ((int32_t)b1 << 8) + (int32_t)b2);
        }
    }
    return toks;
}

// Front-coded dictionary serialization (sorted lexicographically, plus 1-bit is_alpha + freq-order index!)
inline std::vector<uint8_t> serialize_dict(const EncodedDoc& doc) {
    int32_t V = (int32_t)doc.vocab.size();
    std::vector<int32_t> alpha_ids, exact_ids;
    for (int32_t id = 0; id < V; ++id) {
        if (id == doc.id_unk_alpha || id == doc.id_unk_num || id == doc.id_unk_utf8 || id == doc.id_raw) continue;
        if (doc.vocab_is_alpha[id]) alpha_ids.push_back(id);
        else exact_ids.push_back(id);
    }
    auto by_str = [&](int32_t a, int32_t b) { return doc.vocab[a] < doc.vocab[b]; };
    std::sort(alpha_ids.begin(), alpha_ids.end(), by_str);
    std::sort(exact_ids.begin(), exact_ids.end(), by_str);

    // Just write raw front-coded bytes (to be compressed with bwt_v2)
    // Wait: to recover freq-order IDs cleanly without huge permutation table,
    // either store rank order inside the vocab table, OR store vocab sorted by (length, string)
    // No — even cheaper! Pack exact words in freq-order? No, front-coding beats raw words by 3x!
    // And storing freq-rank (varint delta? No, 16-bit perm is ~2*V bytes = 50KB for 25k words!)
    // WAIT: We can assign final token IDs sorted by (suffix/len/freq)? Wait — measuring cost first!
    std::vector<uint8_t> out;
    auto push_var = [&](uint32_t x) {
        while (x >= 128) { out.push_back((uint8_t)((x & 127) | 128)); x >>= 7; }
        out.push_back((uint8_t)x);
    };
    push_var((uint32_t)alpha_ids.size());
    std::string prev;
    for (int32_t id : alpha_ids) {
        const std::string& w = doc.vocab[id];
        size_t lcp = 0;
        while (lcp < prev.size() && lcp < w.size() && prev[lcp] == w[lcp]) lcp++;
        size_t suf = w.size() - lcp;
        push_var((uint32_t)lcp);
        push_var((uint32_t)suf);
        out.insert(out.end(), w.begin() + lcp, w.end());
        prev = w;
    }
    push_var((uint32_t)exact_ids.size());
    for (int32_t id : exact_ids) {
        const std::string& w = doc.vocab[id];
        push_var((uint32_t)w.size());
        out.insert(out.end(), w.begin(), w.end());
    }
    return out;
}

// Fast conditional bit-stream encoder for cap_alpha and gap_bits using FULL decoded word stream!
// Uses strictly empirical (n0, n1) binary counts + HMM-BMA (zero GD, zero NN!).
template <bool ENC>
inline void code_gap_stream(RangeEnc* enc, RangeDec* dec, const EncodedDoc& doc, std::vector<uint8_t>& gaps) {
    size_t M = doc.tokens.size();
    if (!ENC) gaps.resize(M, 0);
    // Pure empirical count tables conditioned on (prev_tok, cur_tok, next_tok) and token classes!
    auto tok_cls = [&](int32_t id) -> int {
        if (id < 0) return 0;
        if (id == doc.id_unk_alpha || doc.vocab_is_alpha[id]) return 1;
        if (id == doc.id_unk_num) return 2;
        if (id == doc.id_unk_utf8) return 3;
        if (id == doc.id_raw) return 4;
        const std::string& s = doc.vocab[id];
        if (s.size() == 1) {
            uint8_t c = (uint8_t)s[0];
            if (is_ascii_digit(c)) return 2;
            if (c == '\n') return 5;
            if (c == ' ') return 6;
            if (c == '.') return 7;
            if (c == ',') return 8;
            return 9 + (c & 15);
        }
        if (is_ascii_digit((uint8_t)s[0])) return 2;
        return 25 + ((uint8_t)s[0] & 3);
    };
    static constexpr uint32_t H = 1 << 18;
    std::vector<FastBinCnt> m0(H), m1(H), m2(H), m3(H), m4(H), m5(32 * 32);
    HmmBma<6> bma(0.005);
    int prev_g = 0;
    for (size_t i = 0; i < M; ++i) {
        int32_t t = doc.tokens[i];
        int32_t tn = (i + 1 < M) ? doc.tokens[i + 1] : -1;
        int32_t tp = (i > 0) ? doc.tokens[i - 1] : -1;
        if (t < (int32_t)doc.vocab.size() && doc.vocab[t] == " ") {
            if constexpr (!ENC) gaps[i] = 0;
            prev_g = 0;
            continue;
        }
        int ct = tok_cls(t), cn = tok_cls(tn);
        uint32_t i0 = (uint32_t)((t * 2654435761u ^ tn * 2246822519u) & (H - 1));
        uint32_t i1 = (uint32_t)((t * 3266489917u ^ cn * 668265263u ^ prev_g * 1315423911u) & (H - 1));
        uint32_t i2 = (uint32_t)((tn * 2246822519u ^ ct * 2654435761u ^ prev_g * 40503u) & (H - 1));
        uint32_t i3 = (uint32_t)((tp * 668265263u ^ t * 2654435761u ^ tn * 2246822519u) & (H - 1));
        uint32_t i4 = (uint32_t)((t * 1315423911u ^ cn * 40503u) & (H - 1));
        uint32_t i5 = (uint32_t)(ct * 32 + cn);
        uint32_t ps[6] = { m0[i0].prob1(), m1[i1].prob1(), m2[i2].prob1(), m3[i3].prob1(), m4[i4].prob1(), m5[i5].prob1() };
        uint32_t pm = bma.mix(ps);
        int bit;
        if constexpr (ENC) { bit = doc.gap_bits[i]; enc->enc_bit(bit, pm); }
        else { bit = dec->dec_bit(pm); gaps[i] = (uint8_t)bit; }
        bma.update(bit, ps);
        m0[i0].update(bit, 2048); m1[i1].update(bit, 2048); m2[i2].update(bit, 2048);
        m3[i3].update(bit, 1024); m4[i4].update(bit, 4096); m5[i5].update(bit, 4096);
        prev_g = bit;
    }
}

// Fast conditional encoder for cap_alpha (uses FULL bidirectional context + per-word local cache!)
template <bool ENC>
inline void code_cap_stream(RangeEnc* enc, RangeDec* dec, const EncodedDoc& doc, std::vector<uint8_t>& caps) {
    size_t M = doc.tokens.size();
    size_t V = doc.vocab.size();
    std::vector<uint8_t> is_a(V, 0);
    for (size_t i = 0; i < V; ++i) is_a[i] = doc.vocab_is_alpha[i];
    is_a[doc.id_unk_alpha] = 1;

    static constexpr uint32_t H = 1 << 18;
    // Per-bit binary model: bit0 = (cf > 0) i.e. not lowercase; bit1 = (cf == 1) Title vs >=2; bit2 = (cf == 2) ALLUP vs mixed
    // Conditioned on exact word, (word, prev_tok), (prev_tok, prev2_tok), (prev_cap, cur_len_b), next_tok, line_start!
    std::vector<FastBinCnt> w_cnt(V * 3);          // exact word global cap stats
    std::vector<FastBinCnt> w_last_ctx(V * 3 * 2); // (word, last_seen_cap_of_this_word) -> doc-local coherence!
    std::vector<int8_t> w_last_cap(V, 0);
    std::vector<FastBinCnt> h_wp(H), h_p2(H), h_wn(H), h_ctx(H), h_s(H);
    HmmBma<7> bma_b0(0.004), bma_b1(0.006), bma_b2(0.006);

    int prev_cf = 0, prev2_cf = 0;
    int since_nl = 0;
    int since_dot = 10;
    size_t p_cap = 0;
    if (!ENC) caps.clear();

    auto is_sent_end = [&](int32_t id) -> bool {
        if (id < 0 || id >= (int32_t)V) return false;
        const std::string& s = doc.vocab[id];
        return s.size() == 1 && (s[0] == '.' || s[0] == '!' || s[0] == '?' || s[0] == '\n');
    };
    auto is_nl = [&](int32_t id) -> bool {
        if (id < 0 || id >= (int32_t)V) return false;
        return doc.vocab[id] == "\n";
    };

    for (size_t i = 0; i < M; ++i) {
        int32_t t = doc.tokens[i];
        if (!is_a[t]) {
            if (is_nl(t)) since_nl = 0; else since_nl++;
            if (is_sent_end(t)) since_dot = 0; else if (since_dot < 10) since_dot++;
            continue;
        }
        int32_t tp = (i > 0) ? doc.tokens[i - 1] : -1;
        int32_t tp2 = (i > 1) ? doc.tokens[i - 2] : -1;
        int32_t tn = (i + 1 < M) ? doc.tokens[i + 1] : -1;
        int is_len1 = (t != doc.id_unk_alpha && doc.vocab[t].size() == 1) ? 1 : 0;
        int sd_b = since_dot == 0 ? 0 : since_dot == 1 ? 1 : since_dot <= 3 ? 2 : 3;
        int snl_b = since_nl == 0 ? 0 : since_nl == 1 ? 1 : since_nl <= 3 ? 2 : 3;
        int lcap = w_last_cap[t];

        auto code_bit = [&](int stg, int bit_in, HmmBma<7>& bma) -> int {
            uint32_t iw = (uint32_t)(t * 3 + stg);
            uint32_t il = (uint32_t)((t * 3 + stg) * 2 + (lcap > 0 ? 1 : 0));
            uint32_t i1 = (uint32_t)((t * 2654435761u ^ tp * 2246822519u ^ stg * 40503u) & (H - 1));
            uint32_t i2 = (uint32_t)((tp * 3266489917u ^ tp2 * 668265263u ^ stg * 1315423911u ^ sd_b * 17u) & (H - 1));
            uint32_t i3 = (uint32_t)((t * 2246822519u ^ tn * 668265263u ^ stg * 97u) & (H - 1));
            uint32_t i4 = (uint32_t)((prev_cf * 1315423911u ^ prev2_cf * 40503u ^ sd_b * 2654435761u ^ snl_b * 2246822519u ^ stg * 31u ^ is_len1 * 7u) & (H - 1));
            uint32_t i5 = (uint32_t)((tp * 1315423911u ^ lcap * 40503u ^ prev_cf * 2246822519u ^ stg * 13u ^ sd_b * 3u) & (H - 1));
            uint32_t ps[7] = {
                w_cnt[iw].prob1(), w_last_ctx[il].prob1(),
                h_wp[i1].prob1(), h_p2[i2].prob1(), h_wn[i3].prob1(), h_ctx[i4].prob1(), h_s[i5].prob1()
            };
            uint32_t pm = bma.mix(ps);
            int bit;
            if constexpr (ENC) { bit = bit_in; enc->enc_bit(bit, pm); }
            else { bit = dec->dec_bit(pm); }
            bma.update(bit, ps);
            w_cnt[iw].update(bit, 4096);
            w_last_ctx[il].update(bit, 2048);
            h_wp[i1].update(bit, 1024); h_p2[i2].update(bit, 1024);
            h_wn[i3].update(bit, 1024); h_ctx[i4].update(bit, 2048); h_s[i5].update(bit, 2048);
            return bit;
        };

        uint8_t cf = 0;
        if constexpr (ENC) cf = doc.cap_alpha[p_cap++];
        int b0 = code_bit(0, cf > 0 ? 1 : 0, bma_b0);
        if (b0 == 0) {
            cf = 0;
        } else if (is_len1) {
            cf = 1;
        } else {
            int b1 = code_bit(1, cf == 1 ? 1 : 0, bma_b1);
            if (b1 == 1) cf = 1;
            else {
                int b2 = code_bit(2, cf == 2 ? 1 : 0, bma_b2);
                cf = b2 ? 2 : 3;
            }
        }
        if constexpr (!ENC) caps.push_back(cf);
        w_last_cap[t] = (int8_t)cf;
        prev2_cf = prev_cf;
        prev_cf = cf;
        since_nl++;
        if (since_dot < 10) since_dot++;
    }
}

} // namespace wrt
