// Lossless purely data-driven Dynamic WRT v3:
//  - Discovers unused ASCII control bytes [0..31] dynamically as extra 1-byte code slots
//  - Auto-shrinks pref2 to exact minimum needed for dictionary size (maximizes 1-byte code slots!)
//  - Discovers XML tags <...>, entities &...;, case-folded words [a-zA-Z]+, repeated punct runs
//  - Combines NOSP+CAP and NOSP+ALL into single 1-byte escapes
//  - Space elision before dictionary words (exact round-trip via prev_lit_sp tracking)
//  - Alpha-sorted within each tier for compact front-coded dictionary header
// Zero hardcoded words, tags, or entities. 100% lossless for any byte sequence 0..255.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace wrt {

static inline bool is_lo(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline bool is_up(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_al(uint8_t c) { return is_lo(c) || is_up(c); }
static inline bool is_dg(uint8_t c) { return c >= '0' && c <= '9'; }
static inline uint8_t to_lo(uint8_t c) { return is_up(c) ? uint8_t(c + 32) : c; }
static inline uint8_t to_up(uint8_t c) { return is_lo(c) ? uint8_t(c - 32) : c; }

struct Codec {
    std::vector<uint8_t> ctrl_slots;
    uint8_t e_raw = 128, e_cap = 129, e_all = 130, e_nosp = 131, e_w3 = 132, e_nc = 133, e_na = 134;
    uint8_t role_of[256]; // 0=lit, 1=1B_dict, 2=2B_lead, 3=e_raw, 4=flag_esc, 5=e_w3
    int id_of_1b[256];
    int p2_idx[256];
    uint8_t is_res[256];
    std::vector<uint8_t> s1, s2;
    int pref2 = 80, N1 = 0, N2 = 0;

    void init(const std::vector<uint8_t>& ctrl, int p2) {
        ctrl_slots = ctrl;
        std::vector<uint8_t> slots = ctrl;
        for (int b = 128; b < 256; ++b) slots.push_back(uint8_t(b));
        int si = 0;
        e_raw = slots[si++]; e_cap = slots[si++]; e_all = slots[si++];
        e_nosp = slots[si++]; e_w3 = slots[si++]; e_nc = slots[si++]; e_na = slots[si++];
        int rem = int(slots.size()) - si;
        pref2 = std::clamp(p2, 0, rem - 10);
        N1 = rem - pref2;
        N2 = pref2 * 256;
        s1.assign(slots.begin() + si, slots.begin() + si + N1);
        s2.assign(slots.begin() + si + N1, slots.end());
        memset(role_of, 0, 256);
        memset(is_res, 0, 256);
        for (int i = 0; i < 256; ++i) { id_of_1b[i] = -1; p2_idx[i] = -1; }
        for (uint8_t b : slots) is_res[b] = 1;
        role_of[e_raw] = 3;
        role_of[e_cap] = role_of[e_all] = role_of[e_nosp] = role_of[e_nc] = role_of[e_na] = 4;
        role_of[e_w3] = 5;
        for (int i = 0; i < N1; ++i) { role_of[s1[i]] = 1; id_of_1b[s1[i]] = i; }
        for (int i = 0; i < pref2; ++i) { role_of[s2[i]] = 2; p2_idx[s2[i]] = i; }
    }
};

struct Encoded {
    Codec codec;
    std::vector<std::string> dict;
    std::vector<uint8_t> dict_packed;
    std::vector<uint8_t> stream;
    std::vector<uint8_t> code_b0, code_b1, code_len;
    uint32_t n1 = 0, n2 = 0, n3 = 0;
};

static inline void pack_dict_tier(const std::vector<std::string>& dict, int s, int e, std::vector<uint8_t>& out) {
    std::string prev;
    for (int i = s; i < e; ++i) {
        const std::string& w = dict[i];
        size_t lcp = 0;
        while (lcp < prev.size() && lcp < w.size() && prev[lcp] == w[lcp] && lcp < 254) lcp++;
        out.push_back(uint8_t(lcp));
        out.push_back(uint8_t(w.size() - lcp));
        out.insert(out.end(), w.begin() + lcp, w.end());
        prev = w;
    }
}

static inline bool unpack_dict_tier(const uint8_t* data, size_t& pos, size_t end, uint32_t count, std::vector<std::string>& dict) {
    std::string prev;
    for (uint32_t i = 0; i < count; ++i) {
        if (pos + 2 > end) return false;
        size_t lcp = data[pos++];
        size_t len = data[pos++];
        if (pos + len > end) return false;
        size_t cl = std::min(lcp, prev.size());
        std::string w;
        w.reserve(cl + len);
        w.append(prev.data(), cl);
        w.append(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        dict.push_back(w);
        prev = std::move(w);
    }
    return true;
}

static inline Encoded encode(const uint8_t* data, size_t n, int min_freq = 24, int max_pref2 = 80, int max_dict = 65000) {
    Encoded enc;
    uint8_t used[128] = {0};
    for (size_t i = 0; i < n; ++i) if (data[i] < 128) used[data[i]] = 1;
    std::vector<uint8_t> ctrl;
    for (int b = 0; b < 32; ++b) if (!used[b]) ctrl.push_back(uint8_t(b));
    int rem_slots = int(ctrl.size()) + 128 - 7;

    std::unordered_map<std::string, uint32_t> tag_c, ent_c, word_c, punct_c;
    word_c.reserve(std::min<size_t>(n / 16 + 1024, 1000000));
    for (size_t i = 0; i < n; ) {
        uint8_t c = data[i];
        if (c == '<') {
            size_t j = i + 1;
            while (j < n && j - i <= 80 && data[j] != '>' && data[j] != '\n' && data[j] != '<') j++;
            if (j < n && data[j] == '>') {
                tag_c[std::string(reinterpret_cast<const char*>(data + i), j - i + 1)]++;
                i = j + 1; continue;
            }
        }
        if (c == '&') {
            size_t j = i + 1;
            while (j < n && j - i <= 12 && ((data[j]>='a'&&data[j]<='z')||(data[j]>='A'&&data[j]<='Z')||(data[j]>='0'&&data[j]<='9')||data[j]=='#')) j++;
            if (j < n && j > i + 1 && data[j] == ';') {
                ent_c[std::string(reinterpret_cast<const char*>(data + i), j - i + 1)]++;
                i = j + 1; continue;
            }
        }
        if (is_al(c)) {
            size_t j = i;
            bool al = true, fu = is_up(c), rl = true, au = is_up(c);
            while (j < n && is_al(data[j])) {
                uint8_t ch = data[j];
                if (is_up(ch)) { al = false; if (j > i) rl = false; } else au = false;
                j++;
            }
            size_t len = j - i;
            if (len >= 2 && len <= 128 && (al || (fu && rl) || au)) {
                std::string s(len, 0);
                for (size_t k = i; k < j; ++k) s[k - i] = char(to_lo(data[k]));
                word_c[s]++;
            }
            i = j; continue;
        }
        if (!is_dg(c) && c != ' ' && c != '\n' && c != '<' && c != '&' && c < 128) {
            size_t j = i;
            while (j < n && j - i < 4 && data[j] == c) j++;
            if (j - i >= 2) {
                punct_c[std::string(reinterpret_cast<const char*>(data + i), j - i)]++;
                i = j; continue;
            }
        }
        i++;
    }

    struct Cand { std::string s; uint32_t f; int64_t save; };
    std::vector<Cand> cands;
    auto push = [&](const std::unordered_map<std::string, uint32_t>& mp, int mf) {
        for (const auto& kv : mp) {
            int64_t l = int64_t(kv.first.size());
            if (kv.second < uint32_t(mf) || l < 2 || l > 128) continue;
            int64_t sv = int64_t(kv.second) * (l - 1) - (l + 3);
            if (sv > 0) cands.push_back({kv.first, kv.second, sv});
        }
    };
    push(tag_c, std::min(min_freq, 4));
    push(ent_c, std::min(min_freq, 4));
    push(word_c, min_freq);
    push(punct_c, 30);

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.f != b.f) return a.f > b.f;
        return a.save > b.save;
    });

    // Auto-select smallest pref2 that fits cands without wasting 1-byte code slots!
    int p2_cap = std::min(max_pref2, rem_slots - 10);
    int D = std::min(int(cands.size()), max_dict);
    int pref2 = p2_cap;
    for (int p = 0; p <= p2_cap; ++p) {
        if ((rem_slots - p) + p * 256 >= D) { pref2 = p; break; }
    }
    enc.codec.init(ctrl, pref2);
    const auto& cd = enc.codec;

    int cap = std::min(max_dict, cd.N1 + cd.N2 + 65536);
    if (int(cands.size()) > cap) cands.resize(cap);
    int e1 = std::min(cd.N1, int(cands.size()));
    int e2 = std::min(cd.N1 + cd.N2, int(cands.size()));
    int e3 = int(cands.size());
    enc.n1 = uint32_t(e1); enc.n2 = uint32_t(e2 - e1); enc.n3 = uint32_t(e3 - e2);

    std::sort(cands.begin(), cands.begin() + e1, [](const Cand& a, const Cand& b){ return a.s < b.s; });
    if (e2 > e1) std::sort(cands.begin() + e1, cands.begin() + e2, [](const Cand& a, const Cand& b){ return a.s < b.s; });
    if (e3 > e2) std::sort(cands.begin() + e2, cands.begin() + e3, [](const Cand& a, const Cand& b){ return a.s < b.s; });

    std::unordered_map<std::string, int> idm;
    idm.reserve(e3 * 2 + 16);
    enc.dict.reserve(e3);
    enc.code_b0.resize(e3); enc.code_b1.resize(e3); enc.code_len.resize(e3);
    for (int i = 0; i < e3; ++i) {
        enc.dict.push_back(cands[i].s);
        idm[cands[i].s] = i;
        if (i < cd.N1) { enc.code_b0[i] = cd.s1[i]; enc.code_b1[i] = 0; enc.code_len[i] = 1; }
        else if (i < cd.N1 + cd.N2) { int x = i - cd.N1; enc.code_b0[i] = cd.s2[x >> 8]; enc.code_b1[i] = uint8_t(x & 255); enc.code_len[i] = 2; }
        else { int x = i - cd.N1 - cd.N2; enc.code_b0[i] = cd.e_w3; enc.code_b1[i] = uint8_t((x >> 8) & 255); enc.code_len[i] = 3; }
    }
    pack_dict_tier(enc.dict, 0, e1, enc.dict_packed);
    pack_dict_tier(enc.dict, e1, e2, enc.dict_packed);
    pack_dict_tier(enc.dict, e2, e3, enc.dict_packed);

    auto& out = enc.stream;
    out.reserve(n / 2 + 1024);
    bool pls = false;
    auto eid = [&](int id) {
        if (id < cd.N1) out.push_back(cd.s1[id]);
        else if (id < cd.N1 + cd.N2) { int x = id - cd.N1; out.push_back(cd.s2[x >> 8]); out.push_back(uint8_t(x & 255)); }
        else { int x = id - cd.N1 - cd.N2; out.push_back(cd.e_w3); out.push_back(uint8_t((x >> 8) & 255)); out.push_back(uint8_t(x & 255)); }
        pls = false;
    };
    auto er = [&](uint8_t c) {
        if (cd.is_res[c]) { out.push_back(cd.e_raw); out.push_back(c); pls = false; }
        else { out.push_back(c); pls = (c == ' '); }
    };
    for (size_t i = 0; i < n; ) {
        uint8_t c = data[i];
        if (c == '<') {
            size_t j = i + 1;
            while (j < n && j - i <= 80 && data[j] != '>' && data[j] != '\n' && data[j] != '<') j++;
            if (j < n && data[j] == '>') {
                auto it = idm.find(std::string(reinterpret_cast<const char*>(data + i), j - i + 1));
                if (it != idm.end()) { eid(it->second); i = j + 1; continue; }
            }
        }
        if (c == '&') {
            size_t j = i + 1;
            while (j < n && j - i <= 12 && ((data[j]>='a'&&data[j]<='z')||(data[j]>='A'&&data[j]<='Z')||(data[j]>='0'&&data[j]<='9')||data[j]=='#')) j++;
            if (j < n && j > i + 1 && data[j] == ';') {
                auto it = idm.find(std::string(reinterpret_cast<const char*>(data + i), j - i + 1));
                if (it != idm.end()) { eid(it->second); i = j + 1; continue; }
            }
        }
        if (is_al(c)) {
            size_t j = i;
            bool al = true, fu = is_up(c), rl = true, au = is_up(c);
            while (j < n && is_al(data[j])) {
                uint8_t ch = data[j];
                if (is_up(ch)) { al = false; if (j > i) rl = false; } else au = false;
                j++;
            }
            size_t len = j - i;
            if (len >= 2 && len <= 128 && (al || (fu && rl) || au)) {
                int cf = al ? 0 : (fu && rl ? 1 : 2);
                std::string s(len, 0);
                for (size_t k = i; k < j; ++k) s[k - i] = char(to_lo(data[k]));
                auto it = idm.find(s);
                if (it != idm.end()) {
                    bool nosp = false;
                    if (pls) { out.pop_back(); pls = false; } else nosp = true;
                    if (nosp && cf == 1) out.push_back(cd.e_nc);
                    else if (nosp && cf == 2) out.push_back(cd.e_na);
                    else {
                        if (nosp) out.push_back(cd.e_nosp);
                        if (cf == 1) out.push_back(cd.e_cap);
                        else if (cf == 2) out.push_back(cd.e_all);
                    }
                    eid(it->second); i = j; continue;
                }
            }
            for (size_t k = i; k < j; ++k) er(data[k]);
            i = j; continue;
        }
        if (!is_dg(c) && c != ' ' && c != '\n' && c != '<' && c != '&' && c < 128) {
            size_t j = i;
            while (j < n && j - i < 4 && data[j] == c) j++;
            if (j - i >= 2) {
                auto it = idm.find(std::string(reinterpret_cast<const char*>(data + i), j - i));
                if (it != idm.end()) { eid(it->second); i = j; continue; }
            }
        }
        er(c); i++;
    }
    return enc;
}

static inline std::vector<uint8_t> decode(const uint8_t* stream, size_t slen,
                                          const std::vector<std::string>& dict, const Codec& cd) {
    std::vector<uint8_t> out;
    out.reserve(slen * 2 + 1024);
    bool no_sp = false;
    int case_mode = 0;
    for (size_t i = 0; i < slen; ) {
        uint8_t b = stream[i++];
        int r = cd.role_of[b];
        if (r == 0) { out.push_back(b); continue; }
        if (r == 3) { if (i < slen) out.push_back(stream[i++]); continue; }
        if (r == 4) {
            if (b == cd.e_nosp) no_sp = true;
            else if (b == cd.e_cap) case_mode = 1;
            else if (b == cd.e_all) case_mode = 2;
            else if (b == cd.e_nc) { no_sp = true; case_mode = 1; }
            else if (b == cd.e_na) { no_sp = true; case_mode = 2; }
            continue;
        }
        int id = -1;
        if (r == 1) id = cd.id_of_1b[b];
        else if (r == 2) { if (i < slen) id = cd.N1 + (cd.p2_idx[b] << 8) + int(stream[i++]); }
        else if (r == 5) { if (i + 1 < slen) { int x = (int(stream[i]) << 8) | int(stream[i + 1]); i += 2; id = cd.N1 + cd.N2 + x; } }
        if (id >= 0 && id < int(dict.size())) {
            const std::string& w = dict[id];
            bool is_word = (!w.empty() && is_al(uint8_t(w[0])));
            if (is_word && !no_sp) out.push_back(' ');
            if (case_mode == 1 && !w.empty()) {
                out.push_back(to_up(uint8_t(w[0])));
                out.insert(out.end(), w.begin() + 1, w.end());
            } else if (case_mode == 2) {
                for (char ch : w) out.push_back(to_up(uint8_t(ch)));
            } else {
                out.insert(out.end(), w.begin(), w.end());
            }
            no_sp = false;
            case_mode = 0;
        }
    }
    return out;
}

} // namespace wrt
