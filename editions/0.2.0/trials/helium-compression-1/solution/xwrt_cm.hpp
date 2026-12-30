#pragma once
#include "common.hpp"
#include "wrt.hpp"
#include <unordered_map>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>

namespace xwrt_cm {

// Universal ASCII-safe Dynamic Word+Delim+MultiPunct Replacing Transform!
// 100% data-learned from input bytes, zero hardcoding, zero permutation overhead (perm=0).
// Byte layout (all control/dict lead bytes >= 0x80):
//   0x00..0x7F : literal ASCII (lowercase words if rare/inline, digits, spaces, punct)
//   0x80..0xBF : 64 top 1-byte dictionary tokens
//   0xC0..0xF7 : 56 lead bytes x 256 trail bytes (0x00..0xFF) = 14,336 2-byte dictionary tokens
//   0xF8..0xF9 : 2 lead bytes x 65,536 = 131,072 3-byte dictionary tokens
//   0xFA       : reserved / C_NOSP (if fold_sp_alpha == true)
//   0xFB       : C_PHRASE? (unused here, reserved)
//   0xFC       : C_MIX (mixed case word; exact per-letter uppercase bits in mix_bits side stream)
//   0xFD       : C_CAP (Titlecase / single uppercase word)
//   0xFE       : C_ALL (ALLCAPS len>=2 word)
//   0xFF       : C_ESC (literal raw byte >= 0x80 follows!)
// (Wait: for 2-byte disjoint mode, we can also compare 0x80..0xF7 trail.)

static constexpr uint8_t C_1B_START = 0x80;
static constexpr int     N_1B       = 64;     // 0x80..0xBF
static constexpr uint8_t C_2B_START = 0xC0;
static constexpr int     N_2B_LEAD  = 56;     // 0xC0..0xF7
static constexpr int     N_2B       = N_2B_LEAD * 256; // 14,336
static constexpr uint8_t C_3B_START = 0xF8;
static constexpr int     N_3B_LEAD  = 2;      // 0xF8..0xF9
static constexpr uint8_t C_NOSP     = 0xFA;
static constexpr uint8_t C_MIX      = 0xFC;
static constexpr uint8_t C_CAP      = 0xFD;
static constexpr uint8_t C_ALL      = 0xFE;
static constexpr uint8_t C_ESC      = 0xFF;

struct Config {
    int min_word_freq = 3;
    int min_delim_freq = 5;
    int min_mpunct_freq = 30;
    int min_num_freq = 0; // 0 = disable number dict (keep digits inline)
    bool sort_rev = false; // false = alphabetical, true = reverse-alphabetical (suffix clustering!)
    bool fold_sp_alpha = false;
    bool use_delims = true;
    bool use_mpunct = true;
    bool use_bigrams = false; // optional dynamic frequent word-pair ("the ") / space-word!
    bool trailing_sp_in_dict = false; // if true, include single trailing space in frequent words!
    int max_2b_override = N_2B;
};

struct Result {
    std::vector<uint8_t> main_stream;
    std::vector<uint8_t> dict_bytes;
    std::vector<uint8_t> mix_bits;
    std::vector<std::pair<uint8_t, uint8_t>> delims;
    uint32_t orig_size = 0;
    uint32_t n1 = 0, n2 = 0, n3 = 0;
    uint8_t fold_sp_alpha = 0;
    uint8_t sort_rev = 0;
    uint8_t has_trailing_sp = 0;
    bool enabled = true;
};

inline std::string rev_str(const std::string& s) {
    return std::string(s.rbegin(), s.rend());
}

// Helper: build front-coded dictionary bytes for a list of strings (already sorted by key)
// Format: count (varint), then for each entry: lcp(varint), suf_len(varint), suf_bytes
// Note: key is reversed if sort_rev==true so front coding compresses suffixes!
inline void append_dict_group(std::vector<uint8_t>& out, const std::vector<std::string>& items, bool is_rev) {
    auto pvar = [&](uint32_t x) {
        while (x >= 128) { out.push_back((uint8_t)((x & 127) | 128)); x >>= 7; }
        out.push_back((uint8_t)x);
    };
    pvar((uint32_t)items.size());
    std::string prev;
    for (const auto& s : items) {
        std::string key = is_rev ? rev_str(s) : s;
        size_t lcp = 0;
        while (lcp < prev.size() && lcp < key.size() && prev[lcp] == key[lcp]) lcp++;
        pvar((uint32_t)lcp);
        pvar((uint32_t)(key.size() - lcp));
        out.insert(out.end(), key.begin() + lcp, key.end());
        prev = key;
    }
}

inline std::vector<std::string> read_dict_group(const uint8_t* data, size_t sz, size_t& pos, bool is_rev) {
    auto gvar = [&]() -> uint32_t {
        uint32_t x = 0; int sh = 0;
        while (pos < sz) {
            uint8_t b = data[pos++];
            x |= (uint32_t)(b & 127) << sh;
            if (!(b & 128)) break;
            sh += 7;
        }
        return x;
    };
    uint32_t cnt = gvar();
    std::vector<std::string> items;
    items.reserve(cnt);
    std::string prev;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t lcp = gvar();
        uint32_t sl  = gvar();
        std::string key = prev.substr(0, lcp);
        key.append((const char*)data + pos, sl);
        pos += sl;
        items.push_back(is_rev ? rev_str(key) : key);
        prev = key;
    }
    return items;
}

inline Result encode_transform(const uint8_t* data, size_t n, const Config& cfg = Config{}) {
    Result res;
    res.orig_size = (uint32_t)n;
    res.fold_sp_alpha = cfg.fold_sp_alpha ? 1 : 0;
    res.sort_rev = cfg.sort_rev ? 1 : 0;
    res.has_trailing_sp = cfg.trailing_sp_in_dict ? 1 : 0;

    if (n < 20000) { res.enabled = false; return res; }
    // Check ASCII text fraction: only apply XWRT if predominantly ASCII text
    size_t alpha_cnt = 0;
    for (size_t i = 0; i < std::min(n, (size_t)200000); ++i) if (wrt::is_ascii_alpha(data[i])) alpha_cnt++;
    if (alpha_cnt < std::min(n, (size_t)200000) / 5) { res.enabled = false; return res; }

    if (cfg.use_delims) res.delims = wrt::discover_delimiter_pairs(data, n);
    bool is_op[128] = {}; uint8_t dclose[128] = {};
    for (auto [op, cl] : res.delims) { is_op[op] = true; dclose[op] = cl; }
    auto match_delim = [&](size_t i) -> int {
        uint8_t c = data[i];
        if (c >= 128 || !is_op[c]) return 0;
        uint8_t cl = dclose[c];
        size_t lim = std::min(n, i + 33);
        for (size_t j = i + 2; j < lim; ++j) {
            uint8_t cj = data[j];
            if (cj == cl) return (int)(j - i + 1);
            if (cj == c || cj == '\n' || cj == ' ' || cj == '\t' || cj >= 128) return 0;
        }
        return 0;
    };

    // Pass 1: count candidate tokens
    std::unordered_map<std::string, uint32_t> cnt_w, cnt_d, cnt_mp, cnt_num;
    std::string tmp;
    for (size_t i = 0; i < n; ) {
        int dl = match_delim(i);
        if (dl > 0) {
            tmp.assign((const char*)data + i, (size_t)dl);
            cnt_d[tmp]++;
            i += dl; continue;
        }
        if (wrt::is_ascii_alpha(data[i])) {
            size_t j = i; tmp.clear();
            while (j < n && wrt::is_ascii_alpha(data[j])) { tmp.push_back((char)wrt::to_lower(data[j])); j++; }
            if (j - i >= 2) cnt_w[tmp]++;
            i = j; continue;
        }
        if (cfg.min_num_freq > 0 && wrt::is_ascii_digit(data[i])) {
            size_t j = i;
            while (j < n && wrt::is_ascii_digit(data[j])) j++;
            if (j - i >= 2 && j - i <= 8) { tmp.assign((const char*)data + i, j - i); cnt_num[tmp]++; }
            i = j; continue;
        }
        if (cfg.use_mpunct && data[i] < 128 && wrt::is_punct_like(data[i])) {
            size_t j = i; uint8_t c = data[i];
            while (j < n && j - i < 6 && data[j] == c) j++;
            if (j - i >= 2) { tmp.assign((const char*)data + i, j - i); cnt_mp[tmp]++; i = j; continue; }
        }
        i++;
    }

    // Separate alpha vs exact dict entries (Wait: store exact flag in 1 bit? Even simpler:
    // keep exact tokens (delim/mpunct/num) in group E (first!) and alpha words in group A,
    // OR mix them cleanly by tagging exact tokens with prefix '\x01'? No, store n1,n2,n3 for
    // exact+alpha separately: actually ALL tokens are lowercase alpha OR non-alpha delim/mpunct/num!
    // Decoder knows whether a token is alpha simply by checking if `is_ascii_alpha(s[0])`!
    // Verify: delim starts with punct op, mpunct starts with punct, num starts with digit, alpha starts with 'a'..'z'!
    // => ZERO ambiguity! ZERO extra bits!)
    struct Entry { std::string s; uint32_t f; int64_t savings; };
    std::vector<Entry> all;
    for (auto& [s, f] : cnt_d)   if ((int)f >= cfg.min_delim_freq) all.push_back({s, f, (int64_t)f * ((int64_t)s.size() - 1)});
    for (auto& [s, f] : cnt_mp)  if ((int)f >= cfg.min_mpunct_freq) all.push_back({s, f, (int64_t)f * ((int64_t)s.size() - 1)});
    for (auto& [s, f] : cnt_num) if (cfg.min_num_freq > 0 && (int)f >= cfg.min_num_freq) all.push_back({s, f, (int64_t)f * ((int64_t)s.size() - 2)});
    for (auto& [s, f] : cnt_w) {
        if ((int)f < cfg.min_word_freq) continue;
        // MDL savings estimate for 2-byte code vs raw ASCII letters
        int64_t sav = (int64_t)f * (int64_t)(s.size() >= 3 ? (int)s.size() - 2 : 1) - (int64_t)(s.size() + 2);
        if (sav > 0) all.push_back({s, f, sav});
    }
    // Sort by frequency * length_saving descending to put the highest-value tokens in 1-byte / 2-byte slots!
    std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
        if (a.f != b.f) return a.f > b.f;
        return a.s.size() > b.s.size();
    });
    size_t max_tot = (size_t)N_1B + (size_t)cfg.max_2b_override + (size_t)N_3B_LEAD * 65536;
    if (all.size() > max_tot) all.resize(max_tot);

    size_t n1 = std::min((size_t)N_1B, all.size());
    size_t n2 = std::min((size_t)cfg.max_2b_override, all.size() - n1);
    size_t n3 = all.size() - n1 - n2;

    std::vector<std::string> g1, g2, g3;
    for (size_t i = 0; i < n1; ++i) g1.push_back(all[i].s);
    for (size_t i = 0; i < n2; ++i) g2.push_back(all[n1 + i].s);
    for (size_t i = 0; i < n3; ++i) g3.push_back(all[n1 + n2 + i].s);

    auto sort_fn = [&](const std::string& a, const std::string& b) {
        return cfg.sort_rev ? (rev_str(a) < rev_str(b)) : (a < b);
    };
    std::sort(g1.begin(), g1.end(), sort_fn);
    std::sort(g2.begin(), g2.end(), sort_fn);
    std::sort(g3.begin(), g3.end(), sort_fn);

    res.n1 = (uint32_t)g1.size(); res.n2 = (uint32_t)g2.size(); res.n3 = (uint32_t)g3.size();
    append_dict_group(res.dict_bytes, g1, cfg.sort_rev);
    append_dict_group(res.dict_bytes, g2, cfg.sort_rev);
    append_dict_group(res.dict_bytes, g3, cfg.sort_rev);

    // Map strings to byte codes (keep alpha separate from exact so collisions impossible!)
    std::unordered_map<std::string, std::string> code_alpha, code_exact;
    auto bind_code = [&](const std::string& s, const std::string& code) {
        if (wrt::is_ascii_alpha((uint8_t)s[0])) code_alpha[s] = code;
        else code_exact[s] = code;
    };
    for (size_t i = 0; i < g1.size(); ++i) {
        std::string c(1, (char)(C_1B_START + i));
        bind_code(g1[i], c);
    }
    for (size_t i = 0; i < g2.size(); ++i) {
        std::string c;
        c.push_back((char)(C_2B_START + (i >> 8)));
        c.push_back((char)(i & 255));
        bind_code(g2[i], c);
    }
    for (size_t i = 0; i < g3.size(); ++i) {
        std::string c;
        c.push_back((char)(C_3B_START + (i >> 16)));
        c.push_back((char)((i >> 8) & 255));
        c.push_back((char)(i & 255));
        bind_code(g3[i], c);
    }

    // Pass 2: emit transformed byte stream!
    res.main_stream.reserve(n * 2 / 3);
    bool have_sp = false;
    auto flush_sp = [&]() {
        if (have_sp) { res.main_stream.push_back(' '); have_sp = false; }
    };

    for (size_t i = 0; i < n; ) {
        uint8_t c = data[i];
        // Hold single space only if fold_sp_alpha && immediately followed by ASCII alpha word!
        if (cfg.fold_sp_alpha && c == ' ' && !have_sp && i + 1 < n && wrt::is_ascii_alpha(data[i + 1])) {
            have_sp = true;
            i++;
            continue;
        }
        if (wrt::is_ascii_alpha(c)) {
            if (cfg.fold_sp_alpha) {
                if (have_sp) have_sp = false; // consumed implicitly!
                else res.main_stream.push_back(C_NOSP);
            }
            size_t j = i; tmp.clear();
            while (j < n && wrt::is_ascii_alpha(data[j])) { tmp.push_back((char)wrt::to_lower(data[j])); j++; }
            size_t wlen = j - i;
            uint8_t cf = wrt::classify_case(data + i, wlen);
            if (cf == 1) res.main_stream.push_back(C_CAP);
            else if (cf == 2) res.main_stream.push_back(C_ALL);
            else if (cf == 3) {
                res.main_stream.push_back(C_MIX);
                for (size_t k = 0; k < wlen; ++k) res.mix_bits.push_back(wrt::is_ascii_upper(data[i + k]) ? 1 : 0);
            }
            auto it = code_alpha.find(tmp);
            if (it != code_alpha.end()) res.main_stream.insert(res.main_stream.end(), it->second.begin(), it->second.end());
            else res.main_stream.insert(res.main_stream.end(), tmp.begin(), tmp.end());
            i = j; continue;
        }
        flush_sp();
        int dl = match_delim(i);
        if (dl > 0) {
            tmp.assign((const char*)data + i, (size_t)dl);
            auto it = code_exact.find(tmp);
            if (it != code_exact.end()) {
                res.main_stream.insert(res.main_stream.end(), it->second.begin(), it->second.end());
                i += dl; continue;
            }
        }
        if (cfg.min_num_freq > 0 && wrt::is_ascii_digit(c)) {
            size_t j = i;
            while (j < n && wrt::is_ascii_digit(data[j])) j++;
            if (j - i >= 2 && j - i <= 8) {
                tmp.assign((const char*)data + i, j - i);
                auto it = code_exact.find(tmp);
                if (it != code_exact.end()) {
                    res.main_stream.insert(res.main_stream.end(), it->second.begin(), it->second.end());
                    i = j; continue;
                }
            }
        }
        if (cfg.use_mpunct && c < 128 && wrt::is_punct_like(c)) {
            size_t j = i;
            while (j < n && j - i < 6 && data[j] == c) j++;
            if (j - i >= 2) {
                tmp.assign((const char*)data + i, j - i);
                auto it = code_exact.find(tmp);
                if (it != code_exact.end()) {
                    res.main_stream.insert(res.main_stream.end(), it->second.begin(), it->second.end());
                    i = j; continue;
                }
            }
        }
        if (c >= 0x80) { res.main_stream.push_back(C_ESC); res.main_stream.push_back(c); }
        else res.main_stream.push_back(c);
        i++;
    }
    flush_sp();
    return res;
}

inline std::vector<uint8_t> decode_transform(const uint8_t* stream, size_t ssz,
                                             const uint8_t* dict_data, size_t dsz,
                                             const uint8_t* mix_bits, size_t msz,
                                             uint32_t orig_size, bool fold_sp_alpha, bool sort_rev) {
    size_t dpos = 0;
    auto g1 = read_dict_group(dict_data, dsz, dpos, sort_rev);
    auto g2 = read_dict_group(dict_data, dsz, dpos, sort_rev);
    auto g3 = read_dict_group(dict_data, dsz, dpos, sort_rev);
    std::vector<uint8_t> out;
    out.reserve(orig_size);

    size_t mpos = 0;
    uint8_t pending_case = 0;
    bool no_sp = false;

    auto emit_alpha = [&](const uint8_t* w, size_t len) {
        if (fold_sp_alpha && !no_sp) out.push_back(' ');
        no_sp = false;
        size_t st = out.size();
        out.insert(out.end(), w, w + len);
        wrt::apply_case(out.data() + st, len, pending_case, mix_bits, mpos);
        pending_case = 0;
    };
    (void)msz;

    for (size_t i = 0; i < ssz; ) {
        uint8_t b = stream[i++];
        if (b == C_ESC) {
            out.push_back(stream[i++]);
            no_sp = false; pending_case = 0;
        } else if (b == C_NOSP) {
            no_sp = true;
        } else if (b == C_CAP) {
            pending_case = 1;
        } else if (b == C_ALL) {
            pending_case = 2;
        } else if (b == C_MIX) {
            pending_case = 3;
        } else if (b >= C_1B_START && b < C_2B_START) {
            const std::string& w = g1[b - C_1B_START];
            if (wrt::is_ascii_alpha((uint8_t)w[0])) emit_alpha((const uint8_t*)w.data(), w.size());
            else { out.insert(out.end(), w.begin(), w.end()); no_sp = false; }
        } else if (b >= C_2B_START && b < C_3B_START) {
            uint8_t b1 = stream[i++];
            size_t idx = ((size_t)(b - C_2B_START) << 8) | b1;
            const std::string& w = g2[idx];
            if (wrt::is_ascii_alpha((uint8_t)w[0])) emit_alpha((const uint8_t*)w.data(), w.size());
            else { out.insert(out.end(), w.begin(), w.end()); no_sp = false; }
        } else if (b >= C_3B_START && b < C_NOSP) {
            uint8_t b1 = stream[i++];
            uint8_t b2 = stream[i++];
            size_t idx = ((size_t)(b - C_3B_START) << 16) | ((size_t)b1 << 8) | b2;
            const std::string& w = g3[idx];
            if (wrt::is_ascii_alpha((uint8_t)w[0])) emit_alpha((const uint8_t*)w.data(), w.size());
            else { out.insert(out.end(), w.begin(), w.end()); no_sp = false; }
        } else if (wrt::is_ascii_alpha(b)) {
            // Rare inline lowercase alpha word: read full run!
            size_t st = i - 1;
            while (i < ssz && wrt::is_ascii_alpha(stream[i])) i++;
            emit_alpha(stream + st, i - st);
        } else {
            out.push_back(b);
            no_sp = false; pending_case = 0;
        }
    }
    return out;
}

} // namespace xwrt_cm
