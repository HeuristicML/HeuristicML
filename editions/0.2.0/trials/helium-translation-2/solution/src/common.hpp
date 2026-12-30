#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smt {

static constexpr uint32_t UNK_ID = 0;
static constexpr uint32_t BOS_ID = 1;
static constexpr uint32_t EOS_ID = 2;
static constexpr float NEG_INF = -1e30f;

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_u32_vec(const uint32_t* data, size_t n, uint64_t seed = 0) {
    uint64_t h = seed ^ (n * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < n; ++i) {
        h = splitmix64(h ^ (static_cast<uint64_t>(data[i]) + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2)));
    }
    return h;
}

inline void split_ws(const std::string& line, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        out.emplace_back(line.data() + i, j - i);
        i = j;
    }
}

struct Vocab {
    std::vector<std::string> id2tok;
    std::unordered_map<std::string, uint32_t> tok2id;
    std::vector<uint64_t> counts;

    Vocab() {
        add_special("<unk>");
        add_special("<s>");
        add_special("</s>");
    }

    uint32_t add_special(const std::string& s) {
        auto it = tok2id.find(s);
        if (it != tok2id.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(id2tok.size());
        id2tok.push_back(s);
        tok2id[s] = id;
        counts.push_back(0);
        return id;
    }

    uint32_t add(const std::string& s) {
        auto it = tok2id.find(s);
        if (it != tok2id.end()) {
            counts[it->second]++;
            return it->second;
        }
        uint32_t id = static_cast<uint32_t>(id2tok.size());
        id2tok.push_back(s);
        tok2id[s] = id;
        counts.push_back(1);
        return id;
    }

    uint32_t get(const std::string& s) const {
        auto it = tok2id.find(s);
        return it == tok2id.end() ? UNK_ID : it->second;
    }

    size_t size() const { return id2tok.size(); }

    void save(std::ostream& os) const {
        uint32_t n = static_cast<uint32_t>(id2tok.size());
        os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t len = static_cast<uint32_t>(id2tok[i].size());
            os.write(reinterpret_cast<const char*>(&len), sizeof(len));
            os.write(id2tok[i].data(), len);
            os.write(reinterpret_cast<const char*>(&counts[i]), sizeof(counts[i]));
        }
    }

    void load(std::istream& is) {
        uint32_t n = 0;
        is.read(reinterpret_cast<char*>(&n), sizeof(n));
        id2tok.resize(n);
        counts.resize(n);
        tok2id.clear();
        tok2id.reserve(n * 2);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t len = 0;
            is.read(reinterpret_cast<char*>(&len), sizeof(len));
            id2tok[i].resize(len);
            is.read(&id2tok[i][0], len);
            is.read(reinterpret_cast<char*>(&counts[i]), sizeof(counts[i]));
            tok2id[id2tok[i]] = i;
        }
    }
};

inline std::vector<std::vector<uint32_t>> read_corpus(const std::string& path, Vocab& vocab, bool add_toks) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Error opening corpus: " << path << "\n";
        std::exit(1);
    }
    std::vector<std::vector<uint32_t>> sents;
    std::string line;
    std::vector<std::string> toks;
    while (std::getline(ifs, line)) {
        split_ws(line, toks);
        std::vector<uint32_t> ids;
        ids.reserve(toks.size());
        for (const auto& t : toks) {
            ids.push_back(add_toks ? vocab.add(t) : vocab.get(t));
        }
        sents.push_back(std::move(ids));
    }
    return sents;
}

// Fast accurate digamma function for Variational Bayes EM
inline double digamma_fast(double x) {
    double r = 0.0;
    while (x < 6.0) {
        r -= 1.0 / x;
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    r += std::log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
    return r;
}

struct AlignPair {
    uint16_t s;
    uint16_t t;
    bool operator==(const AlignPair& o) const { return s == o.s && t == o.t; }
};

inline std::vector<std::vector<AlignPair>> read_alignments(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Error opening alignments: " << path << "\n";
        std::exit(1);
    }
    std::vector<std::vector<AlignPair>> all;
    std::string line;
    std::vector<std::string> toks;
    while (std::getline(ifs, line)) {
        split_ws(line, toks);
        std::vector<AlignPair> a;
        a.reserve(toks.size());
        for (const auto& tok : toks) {
            size_t dash = tok.find('-');
            if (dash == std::string::npos) continue;
            uint16_t s = static_cast<uint16_t>(std::stoi(tok.substr(0, dash)));
            uint16_t t = static_cast<uint16_t>(std::stoi(tok.substr(dash + 1)));
            a.push_back({s, t});
        }
        all.push_back(std::move(a));
    }
    return all;
}

// Lightweight sparse float/double dictionary for lexical tables (u32 -> u32 -> float)
struct PairKey {
    uint32_t a, b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};

struct PairKeyHash {
    size_t operator()(const PairKey& k) const {
        return static_cast<size_t>(splitmix64((static_cast<uint64_t>(k.a) << 32) | k.b));
    }
};

struct StrVecKey {
    std::vector<uint32_t> v;
    uint64_t h;
    bool operator==(const StrVecKey& o) const { return h == o.h && v == o.v; }
};

struct StrVecKeyHash {
    size_t operator()(const StrVecKey& k) const { return static_cast<size_t>(k.h); }
};

inline void save_lex_table(const std::string& path,
                           const std::vector<std::vector<std::pair<uint32_t, float>>>& tbl) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) { std::cerr << "Error writing " << path << "\n"; std::exit(1); }
    uint32_t n = static_cast<uint32_t>(tbl.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t m = static_cast<uint32_t>(tbl[i].size());
        ofs.write(reinterpret_cast<const char*>(&m), sizeof(m));
        if (m > 0) ofs.write(reinterpret_cast<const char*>(tbl[i].data()), m * sizeof(std::pair<uint32_t, float>));
    }
}

inline std::vector<std::vector<std::pair<uint32_t, float>>> load_lex_table(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Error reading " << path << "\n"; std::exit(1); }
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    std::vector<std::vector<std::pair<uint32_t, float>>> tbl(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t m = 0;
        ifs.read(reinterpret_cast<char*>(&m), sizeof(m));
        tbl[i].resize(m);
        if (m > 0) ifs.read(reinterpret_cast<char*>(tbl[i].data()), m * sizeof(std::pair<uint32_t, float>));
    }
    return tbl;
}

inline float lookup_lex(const std::vector<std::pair<uint32_t, float>>& row, uint32_t k, float def_val) {
    auto it = std::lower_bound(row.begin(), row.end(), k,
                               [](const std::pair<uint32_t, float>& p, uint32_t val) { return p.first < val; });
    if (it != row.end() && it->first == k) return it->second;
    return def_val;
}

} // namespace smt
