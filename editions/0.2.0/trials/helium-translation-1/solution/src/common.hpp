#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smt {

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_bytes(const char* s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint8_t>(s[i]);
        h *= 0x100000001b3ULL;
    }
    return splitmix64(h);
}

static inline uint64_t hash_u64_pair(uint64_t a, uint64_t b) {
    return splitmix64(a ^ splitmix64(b + 0x9e3779b97f4a7c15ULL));
}

static inline int get_num_threads(int def = 4) {
    const char* env = std::getenv("NUM_THREADS");
    if (env && *env) {
        int t = std::atoi(env);
        if (t >= 1 && t <= 64) return t;
    }
    return def;
}

template <typename Fn>
inline void parallel_for(size_t n, int num_threads, Fn&& fn) {
    if (n == 0) return;
    if (num_threads <= 1 || n < 64) {
        fn(0, n, 0);
        return;
    }
    int nt = std::min<int>(num_threads, static_cast<int>(n));
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (int tid = 0; tid < nt; ++tid) {
        size_t start = (n * tid) / nt;
        size_t end = (n * (tid + 1)) / nt;
        threads.emplace_back([start, end, tid, &fn]() { fn(start, end, tid); });
    }
    for (auto& th : threads) th.join();
}

template <typename Fn>
inline void parallel_for_dynamic(size_t n, int num_threads, Fn&& fn, size_t chunk = 64) {
    if (n == 0) return;
    if (num_threads <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int tid = 0; tid < num_threads; ++tid) {
        threads.emplace_back([&, tid]() {
            while (true) {
                size_t s = next.fetch_add(chunk, std::memory_order_relaxed);
                if (s >= n) break;
                size_t e = std::min(n, s + chunk);
                for (size_t i = s; i < e; ++i) fn(i, tid);
            }
        });
    }
    for (auto& th : threads) th.join();
}

inline void split_ws(const std::string& line, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        out.emplace_back(line, i, j - i);
        i = j;
    }
}

struct Vocab {
    static constexpr uint32_t UNK = 0;
    static constexpr uint32_t BOS = 1;
    static constexpr uint32_t EOS = 2;
    std::vector<std::string> id2str;
    std::unordered_map<std::string, uint32_t> str2id;

    Vocab() {
        clear();
    }
    void clear() {
        id2str.clear();
        str2id.clear();
        add("<unk>");
        add("<s>");
        add("</s>");
    }
    uint32_t add(const std::string& s) {
        auto it = str2id.find(s);
        if (it != str2id.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(id2str.size());
        id2str.push_back(s);
        str2id.emplace(s, id);
        return id;
    }
    uint32_t get(const std::string& s) const {
        auto it = str2id.find(s);
        return it == str2id.end() ? UNK : it->second;
    }
    size_t size() const { return id2str.size(); }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::cerr << "Failed to write vocab: " << path << "\n";
            std::exit(1);
        }
        uint32_t n = static_cast<uint32_t>(id2str.size());
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (const auto& s : id2str) {
            uint32_t len = static_cast<uint32_t>(s.size());
            out.write(reinterpret_cast<const char*>(&len), sizeof(len));
            out.write(s.data(), len);
        }
    }
    void load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            std::cerr << "Failed to read vocab: " << path << "\n";
            std::exit(1);
        }
        id2str.clear();
        str2id.clear();
        uint32_t n = 0;
        in.read(reinterpret_cast<char*>(&n), sizeof(n));
        id2str.reserve(n);
        str2id.reserve(n * 2);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t len = 0;
            in.read(reinterpret_cast<char*>(&len), sizeof(len));
            std::string s(len, '\0');
            in.read(&s[0], len);
            id2str.push_back(s);
            str2id.emplace(s, i);
        }
    }
};

// Simple collision-free open-addressing hash map for uint64_t keys (EMPTY = UINT64_MAX)
template <typename V>
struct U64Map {
    static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> keys;
    std::vector<V> vals;
    size_t mask = 0;
    size_t count = 0;

    U64Map() = default;
    explicit U64Map(size_t cap_hint) { init(cap_hint); }

    void init(size_t cap_hint) {
        size_t cap = 16;
        while (cap < cap_hint) cap <<= 1;
        keys.assign(cap, EMPTY);
        vals.assign(cap, V{});
        mask = cap - 1;
        count = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<uint64_t> old_k = std::move(keys);
        std::vector<V> old_v = std::move(vals);
        keys.assign(new_cap, EMPTY);
        vals.assign(new_cap, V{});
        mask = new_cap - 1;
        count = 0;
        for (size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i] != EMPTY) {
                size_t idx = splitmix64(old_k[i]) & mask;
                while (keys[idx] != EMPTY) idx = (idx + 1) & mask;
                keys[idx] = old_k[i];
                vals[idx] = std::move(old_v[i]);
                ++count;
            }
        }
    }

    V& get_or_insert(uint64_t k, bool* inserted = nullptr) {
        if ((count + 1) * 10 >= keys.size() * 7) {
            rehash(keys.empty() ? 16 : keys.size() * 2);
        }
        size_t idx = splitmix64(k) & mask;
        while (true) {
            if (keys[idx] == EMPTY) {
                keys[idx] = k;
                vals[idx] = V{};
                ++count;
                if (inserted) *inserted = true;
                return vals[idx];
            }
            if (keys[idx] == k) {
                if (inserted) *inserted = false;
                return vals[idx];
            }
            idx = (idx + 1) & mask;
        }
    }

    const V* find(uint64_t k) const {
        if (keys.empty()) return nullptr;
        size_t idx = splitmix64(k) & mask;
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) return &vals[idx];
            if (cur == EMPTY) return nullptr;
            idx = (idx + 1) & mask;
        }
    }

    V* find_mut(uint64_t k) {
        if (keys.empty()) return nullptr;
        size_t idx = splitmix64(k) & mask;
        while (true) {
            uint64_t cur = keys[idx];
            if (cur == k) return &vals[idx];
            if (cur == EMPTY) return nullptr;
            idx = (idx + 1) & mask;
        }
    }

    void shrink_to_fit() {
        size_t cap = 16;
        while (cap * 7 < (count + 1) * 10) cap <<= 1;
        if (cap < keys.size()) rehash(cap);
    }

    void save(std::ostream& out) const {
        uint64_t sz = keys.size();
        uint64_t cnt = count;
        out.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        out.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
        out.write(reinterpret_cast<const char*>(keys.data()), sz * sizeof(uint64_t));
        out.write(reinterpret_cast<const char*>(vals.data()), sz * sizeof(V));
    }

    void load(std::istream& in) {
        uint64_t sz = 0, cnt = 0;
        in.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        in.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
        keys.resize(sz);
        vals.resize(sz);
        mask = sz > 0 ? sz - 1 : 0;
        count = cnt;
        in.read(reinterpret_cast<char*>(keys.data()), sz * sizeof(uint64_t));
        in.read(reinterpret_cast<char*>(vals.data()), sz * sizeof(V));
    }
};

struct BleuStats {
    uint64_t match[4] = {0, 0, 0, 0};
    uint64_t total[4] = {0, 0, 0, 0};
    uint64_t hyp_len = 0;
    uint64_t ref_len = 0;

    void add(const BleuStats& o) {
        for (int i = 0; i < 4; ++i) {
            match[i] += o.match[i];
            total[i] += o.total[i];
        }
        hyp_len += o.hyp_len;
        ref_len += o.ref_len;
    }

    double bleu() const {
        if (hyp_len == 0) return 0.0;
        double log_p = 0.0;
        for (int i = 0; i < 4; ++i) {
            if (total[i] == 0 || match[i] == 0) return 0.0;
            log_p += std::log(static_cast<double>(match[i]) / static_cast<double>(total[i]));
        }
        double bp = 1.0;
        if (hyp_len < ref_len) {
            bp = std::exp(1.0 - static_cast<double>(ref_len) / static_cast<double>(hyp_len));
        }
        return 100.0 * bp * std::exp(0.25 * log_p);
    }

    double smooth_sent_bleu() const {
        if (hyp_len == 0 || ref_len == 0) return 0.0;
        double log_p = 0.0;
        for (int i = 0; i < 4; ++i) {
            double num = static_cast<double>(match[i]) + (i == 0 ? 0.0 : 1.0);
            double den = static_cast<double>(total[i]) + (i == 0 ? 0.0 : 1.0);
            if (den <= 0.0 || num <= 0.0) return 0.0;
            log_p += std::log(num / den);
        }
        double bp = 1.0;
        if (hyp_len < ref_len) {
            bp = std::exp(1.0 - static_cast<double>(ref_len) / static_cast<double>(hyp_len));
        }
        return bp * std::exp(0.25 * log_p);
    }
};

// Compute n-gram hash for tokens [l..r)
inline uint64_t ngram_hash_tok(const std::vector<uint32_t>& seq, size_t l, size_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ len;
    for (size_t i = 0; i < len; ++i) {
        h = splitmix64(h * 1000003ULL + static_cast<uint64_t>(seq[l + i]) + 17ULL);
    }
    return h;
}

inline BleuStats compute_sent_bleu_stats(const std::vector<uint32_t>& hyp,
                                         const std::vector<uint32_t>& ref) {
    BleuStats s;
    s.hyp_len = hyp.size();
    s.ref_len = ref.size();
    // Small vector linear matching is super fast for typical sentence lengths (<80)
    // Use sorted hashes for each order
    thread_local std::vector<uint64_t> hh, rh;
    for (int n = 1; n <= 4; ++n) {
        if (hyp.size() < static_cast<size_t>(n)) continue;
        size_t hn = hyp.size() - n + 1;
        s.total[n - 1] = hn;
        if (ref.size() < static_cast<size_t>(n)) continue;
        size_t rn = ref.size() - n + 1;
        hh.resize(hn);
        rh.resize(rn);
        for (size_t i = 0; i < hn; ++i) hh[i] = ngram_hash_tok(hyp, i, n);
        for (size_t i = 0; i < rn; ++i) rh[i] = ngram_hash_tok(ref, i, n);
        std::sort(hh.begin(), hh.end());
        std::sort(rh.begin(), rh.end());
        size_t a = 0, b = 0, m = 0;
        while (a < hn && b < rn) {
            if (hh[a] == rh[b]) { ++m; ++a; ++b; }
            else if (hh[a] < rh[b]) ++a;
            else ++b;
        }
        s.match[n - 1] = m;
    }
    return s;
}

}  // namespace smt
