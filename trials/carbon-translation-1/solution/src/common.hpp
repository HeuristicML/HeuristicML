#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <vector>
#include <omp.h>

namespace smt {

using WordId = uint32_t;
constexpr WordId EPS_ID = 0;
constexpr WordId BOS_ID = 1;
constexpr WordId EOS_ID = 2;
constexpr WordId UNK_ID = 3;
constexpr WordId GAP_ID = 4;

inline double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// SplitMix64 fast deterministic hash & RNG
inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_combine(uint64_t h, uint64_t v) {
    return mix64(h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
}

inline uint64_t hash_span(const WordId* ptr, size_t len, uint64_t seed = 0x517cc1b727220a95ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h = mix64(h ^ (static_cast<uint64_t>(ptr[i]) + 0x9e3779b97f4a7c15ULL));
    }
    return h == 0 ? 1ULL : (h == ~0ULL ? ~1ULL : h);
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed = 42) : state(seed ? seed : 42) {}
    uint64_t next_u64() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_uniform() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double next_normal() {
        double u1 = std::max(1e-12, next_uniform());
        double u2 = next_uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
};

// Fast open-addressing hash map for uint64_t keys (0 and ~0ULL reserved as empty)
template <typename V>
class FlatMap {
public:
    static constexpr uint64_t EMPTY = 0ULL;

    FlatMap() : mask_(0), size_(0) {}
    explicit FlatMap(size_t expected) { reserve(expected); }

    void clear() {
        std::fill(keys_.begin(), keys_.end(), EMPTY);
        size_ = 0;
    }

    void reserve(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        if (cap <= keys_.size()) return;
        rehash(cap);
    }

    size_t size() const { return size_; }
    size_t capacity() const { return keys_.size(); }

    V* find(uint64_t key) {
        if (keys_.empty()) return nullptr;
        if (key == EMPTY) key = 1ULL;
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == EMPTY) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    const V* find(uint64_t key) const {
        if (keys_.empty()) return nullptr;
        if (key == EMPTY) key = 1ULL;
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return &vals_[idx];
            if (k == EMPTY) return nullptr;
            idx = (idx + 1) & mask_;
        }
    }

    V& operator[](uint64_t key) {
        if (key == EMPTY) key = 1ULL;
        if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.empty() ? 64 : keys_.size() * 2);
        }
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return vals_[idx];
            if (k == EMPTY) {
                keys_[idx] = key;
                vals_[idx] = V{};
                ++size_;
                return vals_[idx];
            }
            idx = (idx + 1) & mask_;
        }
    }

    // Returns {ptr_to_val, inserted_new}
    std::pair<V*, bool> insert(uint64_t key, const V& val) {
        if (key == EMPTY) key = 1ULL;
        if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.empty() ? 64 : keys_.size() * 2);
        }
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return {&vals_[idx], false};
            if (k == EMPTY) {
                keys_[idx] = key;
                vals_[idx] = val;
                ++size_;
                return {&vals_[idx], true};
            }
            idx = (idx + 1) & mask_;
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] != EMPTY) fn(keys_[i], vals_[i]);
        }
    }

    template <typename Fn>
    void for_each_mut(Fn&& fn) {
        for (size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] != EMPTY) fn(keys_[i], vals_[i]);
        }
    }

private:
    void rehash(size_t new_cap) {
        std::vector<uint64_t> old_keys = std::move(keys_);
        std::vector<V> old_vals = std::move(vals_);
        keys_.assign(new_cap, EMPTY);
        vals_.resize(new_cap);
        mask_ = new_cap - 1;
        size_ = 0;
        for (size_t i = 0; i < old_keys.size(); ++i) {
            if (old_keys[i] != EMPTY) {
                uint64_t key = old_keys[i];
                size_t idx = mix64(key) & mask_;
                while (keys_[idx] != EMPTY) idx = (idx + 1) & mask_;
                keys_[idx] = key;
                vals_[idx] = std::move(old_vals[i]);
                ++size_;
            }
        }
    }

    std::vector<uint64_t> keys_;
    std::vector<V> vals_;
    size_t mask_;
    size_t size_;
};

class FlatSet {
public:
    static constexpr uint64_t EMPTY = 0ULL;
    FlatSet() : mask_(0), size_(0) {}
    explicit FlatSet(size_t expected) { reserve(expected); }

    void reserve(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        if (cap <= keys_.size()) return;
        rehash(cap);
    }

    bool contains(uint64_t key) const {
        if (keys_.empty()) return false;
        if (key == EMPTY) key = 1ULL;
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return true;
            if (k == EMPTY) return false;
            idx = (idx + 1) & mask_;
        }
    }

    bool insert(uint64_t key) {
        if (key == EMPTY) key = 1ULL;
        if ((size_ + 1) * 10 >= keys_.size() * 7) {
            rehash(keys_.empty() ? 64 : keys_.size() * 2);
        }
        size_t idx = mix64(key) & mask_;
        while (true) {
            uint64_t k = keys_[idx];
            if (k == key) return false;
            if (k == EMPTY) {
                keys_[idx] = key;
                ++size_;
                return true;
            }
            idx = (idx + 1) & mask_;
        }
    }

    size_t size() const { return size_; }

private:
    void rehash(size_t new_cap) {
        std::vector<uint64_t> old = std::move(keys_);
        keys_.assign(new_cap, EMPTY);
        mask_ = new_cap - 1;
        size_ = 0;
        for (uint64_t k : old) {
            if (k != EMPTY) {
                size_t idx = mix64(k) & mask_;
                while (keys_[idx] != EMPTY) idx = (idx + 1) & mask_;
                keys_[idx] = k;
                ++size_;
            }
        }
    }
    std::vector<uint64_t> keys_;
    size_t mask_;
    size_t size_;
};

// 256-bit coverage bitmask for source sentences up to 256 tokens
struct BitSet256 {
    uint64_t w[4] = {0, 0, 0, 0};

    bool operator==(const BitSet256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    bool test(int pos) const {
        return (w[pos >> 6] >> (pos & 63)) & 1ULL;
    }
    void set(int pos) {
        w[pos >> 6] |= (1ULL << (pos & 63));
    }
    void set_range(int l, int r) { // [l, r)
        for (int i = l; i < r; ++i) set(i);
    }
    bool any_in_range(int l, int r) const { // [l, r)
        for (int i = l; i < r; ++i) {
            if (test(i)) return true;
        }
        return false;
    }
    int count() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
               __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
    int first_unset(int len) const {
        for (int b = 0; b < 4; ++b) {
            uint64_t inv = ~w[b];
            if (inv != 0) {
                int pos = (b << 6) + __builtin_ctzll(inv);
                return pos < len ? pos : len;
            }
        }
        return len;
    }
    uint64_t hash() const {
        uint64_t h = mix64(w[0]);
        h = hash_combine(h, w[1]);
        h = hash_combine(h, w[2]);
        h = hash_combine(h, w[3]);
        return h;
    }
};

inline std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> out;
    size_t n = line.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
        out.emplace_back(line.substr(i, j - i));
        i = j;
    }
    return out;
}

class Vocab {
public:
    Vocab() {
        add("<eps>"); // 0
        add("<s>");   // 1
        add("</s>");  // 2
        add("<unk>"); // 3
        add("<gap>"); // 4
    }

    WordId add(const std::string& w) {
        uint64_t h = str_hash(w);
        if (auto* p = str2id_.find(h)) {
            // Verify exact string (handle theoretical 64-bit hash collision safely)
            if (id2str_[*p] == w) {
                counts_[*p]++;
                return *p;
            }
        }
        // Fallback linear check only on collision
        auto it_exact = collision_map_.find(w);
        if (it_exact != collision_map_.end()) {
            counts_[it_exact->second]++;
            return it_exact->second;
        }
        WordId id = static_cast<WordId>(id2str_.size());
        id2str_.push_back(w);
        counts_.push_back(1);
        if (!str2id_.find(h)) {
            str2id_.insert(h, id);
        } else {
            collision_map_[w] = id;
        }
        return id;
    }

    WordId lookup(const std::string& w) const {
        uint64_t h = str_hash(w);
        if (const auto* p = str2id_.find(h)) {
            if (id2str_[*p] == w) return *p;
        }
        auto it = collision_map_.find(w);
        if (it != collision_map_.end()) return it->second;
        return UNK_ID;
    }

    // Add without incrementing corpus token count (e.g. for test OOV symbols)
    WordId intern_oov(const std::string& w) {
        WordId existing = lookup(w);
        if (existing != UNK_ID) return existing;
        uint64_t h = str_hash(w);
        WordId id = static_cast<WordId>(id2str_.size());
        id2str_.push_back(w);
        counts_.push_back(0);
        if (!str2id_.find(h)) {
            str2id_.insert(h, id);
        } else {
            collision_map_[w] = id;
        }
        return id;
    }

    const std::string& str(WordId id) const { return id2str_[id]; }
    uint32_t count(WordId id) const { return id < counts_.size() ? counts_[id] : 0; }
    size_t size() const { return id2str_.size(); }

    static uint64_t str_hash(std::string_view s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return mix64(h) == 0 ? 1ULL : mix64(h);
    }

private:
    std::vector<std::string> id2str_;
    std::vector<uint32_t> counts_;
    FlatMap<WordId> str2id_;
    std::unordered_map<std::string, WordId> collision_map_;
};

// Corpus reading helpers
inline std::vector<std::vector<std::string>> read_tokenized_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: Cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<std::vector<std::string>> res;
    std::string line;
    while (std::getline(in, line)) {
        res.push_back(split_ws(line));
    }
    return res;
}

// BLEU-4 sufficient statistics for a single sentence candidate against reference
struct BleuStats {
    int match[4] = {0, 0, 0, 0};
    int total[4] = {0, 0, 0, 0};
    int hyp_len = 0;
    int ref_len = 0;

    void add(const BleuStats& o) {
        for (int n = 0; n < 4; ++n) {
            match[n] += o.match[n];
            total[n] += o.total[n];
        }
        hyp_len += o.hyp_len;
        ref_len += o.ref_len;
    }
    void sub(const BleuStats& o) {
        for (int n = 0; n < 4; ++n) {
            match[n] -= o.match[n];
            total[n] -= o.total[n];
        }
        hyp_len -= o.hyp_len;
        ref_len -= o.ref_len;
    }
};

// Exact corpus BLEU-4 (0..100 scale, -tok none -s none)
inline double compute_corpus_bleu(const BleuStats& s) {
    if (s.hyp_len <= 0) return 0.0;
    double log_prec = 0.0;
    for (int n = 0; n < 4; ++n) {
        if (s.match[n] <= 0 || s.total[n] <= 0) return 0.0;
        log_prec += 0.25 * (std::log(static_cast<double>(s.match[n])) -
                            std::log(static_cast<double>(s.total[n])));
    }
    double bp = (s.hyp_len >= s.ref_len)
                    ? 1.0
                    : std::exp(1.0 - static_cast<double>(s.ref_len) / static_cast<double>(s.hyp_len));
    return 100.0 * bp * std::exp(log_prec);
}

// Precomputed reference n-gram multiset for fast sentence BLEU sufficient stats
struct PrecomputedRef {
    int len = 0;
    FlatMap<int> ngram_counts[4];
};

inline PrecomputedRef precompute_ref_ngrams(const std::vector<WordId>& ref) {
    PrecomputedRef pr;
    pr.len = static_cast<int>(ref.size());
    for (int n = 1; n <= 4; ++n) {
        if (pr.len >= n) {
            pr.ngram_counts[n - 1].reserve(static_cast<size_t>(pr.len - n + 1));
            for (int i = 0; i <= pr.len - n; ++i) {
                uint64_t h = hash_span(&ref[i], n);
                pr.ngram_counts[n - 1][h] += 1;
            }
        }
    }
    return pr;
}

inline BleuStats sentence_bleu_stats(const std::vector<WordId>& hyp, const PrecomputedRef& ref) {
    BleuStats st;
    st.hyp_len = static_cast<int>(hyp.size());
    st.ref_len = ref.len;
    FlatMap<int> hyp_cnt;
    for (int n = 1; n <= 4; ++n) {
        int tot = std::max(0, st.hyp_len - n + 1);
        st.total[n - 1] = tot;
        if (tot == 0 || ref.ngram_counts[n - 1].size() == 0) continue;
        hyp_cnt.clear();
        hyp_cnt.reserve(static_cast<size_t>(tot));
        for (int i = 0; i < tot; ++i) {
            uint64_t h = hash_span(&hyp[i], n);
            if (ref.ngram_counts[n - 1].find(h) != nullptr) {
                hyp_cnt[h] += 1;
            }
        }
        int m = 0;
        hyp_cnt.for_each([&](uint64_t h, int c) {
            const int* rc = ref.ngram_counts[n - 1].find(h);
            if (rc) m += std::min(c, *rc);
        });
        st.match[n - 1] = m;
    }
    return st;
}

// Smoothed sentence-level BLEU+1 (Lin & Och 2004) for MBR pairwise expected gain
inline double smoothed_sentence_bleu(const BleuStats& st) {
    if (st.hyp_len == 0) return 0.0;
    double log_p = 0.0;
    for (int n = 0; n < 4; ++n) {
        double num = (n == 0) ? static_cast<double>(st.match[n]) : (st.match[n] + 1.0);
        double den = (n == 0) ? std::max(1.0, static_cast<double>(st.total[n])) : (st.total[n] + 1.0);
        if (num <= 0.0) return 0.0;
        log_p += 0.25 * std::log(num / den);
    }
    double bp = (st.hyp_len >= st.ref_len)
                    ? 1.0
                    : std::exp(1.0 - static_cast<double>(st.ref_len) / static_cast<double>(st.hyp_len));
    return bp * std::exp(log_p);
}

} // namespace smt
