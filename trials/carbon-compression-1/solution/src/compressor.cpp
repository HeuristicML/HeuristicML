#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

// ============================================================================
// 64-bit Carry Range Coder (exact 16-bit cumulative frequency coding)
// ============================================================================
static constexpr uint32_t RC_TOT_BITS = 16;
static constexpr uint32_t RC_TOT      = 1U << RC_TOT_BITS; // 65536
static constexpr uint32_t RC_TOP      = 1U << 24;

struct RangeEncoder {
    uint64_t low        = 0;
    uint32_t range      = 0xFFFFFFFFU;
    uint8_t  cache      = 0;
    uint64_t ff_count   = 0;
    bool     first_byte = true;
    std::vector<uint8_t> out;

    explicit RangeEncoder(size_t reserve_bytes = 1 << 20) {
        out.reserve(reserve_bytes);
    }

    inline void shift_low() {
        if (low < 0xFF000000ULL || low >= 0x100000000ULL) {
            uint8_t carry = static_cast<uint8_t>(low >> 32);
            if (!first_byte) {
                out.push_back(static_cast<uint8_t>(cache + carry));
            }
            first_byte = false;
            while (ff_count > 0) {
                out.push_back(static_cast<uint8_t>(0xFF + carry));
                --ff_count;
            }
            cache = static_cast<uint8_t>((low >> 24) & 0xFFU);
        } else {
            ++ff_count;
        }
        low = (low & 0x00FFFFFFULL) << 8;
    }

    inline void encode(uint32_t cum, uint32_t freq) {
        uint32_t r = range >> RC_TOT_BITS;
        low += static_cast<uint64_t>(cum) * r;
        if (cum + freq < RC_TOT) {
            range = freq * r;
        } else {
            range -= cum * r;
        }
        while (range < RC_TOP) {
            range <<= 8;
            shift_low();
        }
    }

    void finish() {
        for (int i = 0; i < 5; ++i) {
            shift_low();
        }
    }
};

struct RangeDecoder {
    const uint8_t* data = nullptr;
    size_t         size = 0;
    size_t         pos  = 0;
    uint32_t       range = 0xFFFFFFFFU;
    uint32_t       code  = 0;

    RangeDecoder(const uint8_t* d, size_t s) : data(d), size(s), pos(0) {
        for (int i = 0; i < 4; ++i) {
            code = (code << 8) | next_byte();
        }
    }

    inline uint8_t next_byte() {
        return (pos < size) ? data[pos++] : 0;
    }

    inline uint32_t get_target() const {
        uint32_t r = range >> RC_TOT_BITS;
        uint32_t t = code / r;
        return (t >= RC_TOT) ? (RC_TOT - 1) : t;
    }

    inline void consume(uint32_t cum, uint32_t freq) {
        uint32_t r = range >> RC_TOT_BITS;
        code -= cum * r;
        if (cum + freq < RC_TOT) {
            range = freq * r;
        } else {
            range -= cum * r;
        }
        while (range < RC_TOP) {
            range <<= 8;
            code = (code << 8) | next_byte();
        }
    }
};

// ============================================================================
// Edge Slab Pool for Multi-Symbol Contexts (num_syms >= 2)
// Each edge is uint32_t: (count << 8) | sym
// Size classes: 0->2, 1->4, 2->8, 3->16, 4->32, 5->64, 6->128, 7->256
// ============================================================================
struct EdgePool {
    std::vector<uint32_t> mem;
    uint32_t free_head[8];

    EdgePool() {
        std::memset(free_head, 0xFF, sizeof(free_head));
        mem.reserve(1 << 24);
        mem.push_back(0); // index 0 reserved
    }

    static inline int size_class(uint32_t cap) {
        if (cap <= 2) return 0;
        if (cap <= 4) return 1;
        if (cap <= 8) return 2;
        if (cap <= 16) return 3;
        if (cap <= 32) return 4;
        if (cap <= 64) return 5;
        if (cap <= 128) return 6;
        return 7;
    }

    static inline uint32_t class_cap(int cls) {
        return 2U << cls;
    }

    uint32_t alloc_block(int cls) {
        if (free_head[cls] != 0xFFFFFFFFU) {
            uint32_t idx = free_head[cls];
            free_head[cls] = mem[idx];
            return idx;
        }
        uint32_t cap = class_cap(cls);
        uint32_t idx = static_cast<uint32_t>(mem.size());
        mem.resize(mem.size() + cap, 0);
        return idx;
    }

    void free_block(uint32_t idx, int cls) {
        mem[idx] = free_head[cls];
        free_head[cls] = idx;
    }
};

// ============================================================================
// 16-byte Context Node
// ============================================================================
struct CtxNode {
    uint32_t tag;        // hash verification tag (0 = empty)
    uint32_t data_idx;   // if num_syms == 1: last occurrence pos in raw[]; if >= 2: EdgePool index
    uint32_t total_cnt;  // sum of symbol counts
    uint16_t num_syms;   // distinct symbols (1..256)
    uint8_t  inline_sym; // single symbol when num_syms == 1
    uint8_t  sing_cnt;   // approximate count of singleton symbols (capped at 255)
};
static_assert(sizeof(CtxNode) == 16, "CtxNode must be 16 bytes");

struct alignas(64) HashBucket {
    CtxNode slots[4];
};
static_assert(sizeof(HashBucket) == 64, "HashBucket must be 64 bytes (1 cache line)");

// ============================================================================
// SEE2 Empirical Escape Counter Cell
// ============================================================================
struct EmpiricalBin {
    uint16_t esc;
    uint16_t tot;

    inline void init(uint16_t e0, uint16_t t0) {
        esc = e0;
        tot = t0;
    }

    inline void update(bool escaped, uint16_t limit = 2048) {
        tot++;
        if (escaped) esc++;
        if (tot >= limit) {
            esc = (esc + 1) >> 1;
            tot = (tot + 1) >> 1;
            if (esc == 0) esc = 1;
            if (esc >= tot) tot = esc + 1;
        }
    }
};

// ============================================================================
// Unified High-Order Excluded PPM* + Long-Range Match Statistical Model
// ============================================================================
static constexpr int NUM_HASH_ORDERS = 7;
static constexpr int HASH_ORDER_LENS[NUM_HASH_ORDERS] = {3, 4, 5, 6, 8, 10, 13};
static constexpr int TOTAL_ORDERS = 3 + NUM_HASH_ORDERS; // 0, 1, 2, 3, 4, 5, 6, 8, 10, 13

struct StatisticalModel {
    size_t N;
    EdgePool pool;

    // Order 0
    uint32_t cnt0[256];
    uint32_t tot0 = 0;
    uint32_t uniq0 = 0;

    // Order 1
    uint32_t cnt1[256][256];
    uint32_t tot1[256];
    uint16_t uniq1[256];
    uint16_t sing1[256];

    // Order 2 (exact 65536 contexts)
    std::vector<CtxNode> o2;

    // Higher Orders (4-way set-associative cache-line hash table)
    uint64_t num_buckets = 0;
    uint64_t bucket_mask = 0;
    std::vector<HashBucket> htable;

    // Rolling hash powers for HASH_ORDER_LENS
    static constexpr uint64_t RK_BASE = 0x9E3779B185EBCA87ULL;
    uint64_t rk_pow[16];
    uint64_t rk_hash[NUM_HASH_ORDERS];

    // SEE2 empirical escape table: [order_idx][uniq_b][ratio_b][sing_b]
    EmpiricalBin see[TOTAL_ORDERS][8][8][4];

    // Long-range 8-byte & 5-byte Exact Match Finder
    static constexpr uint32_t MATCH8_BITS = 23; // 8M heads = 32 MB
    static constexpr uint32_t MATCH8_SIZE = 1U << MATCH8_BITS;
    static constexpr uint32_t MATCH8_MASK = MATCH8_SIZE - 1;
    std::vector<uint32_t> head8;
    std::vector<uint32_t> prev8;

    static constexpr uint32_t MATCH5_BITS = 21; // 2M heads = 8 MB
    static constexpr uint32_t MATCH5_SIZE = 1U << MATCH5_BITS;
    static constexpr uint32_t MATCH5_MASK = MATCH5_SIZE - 1;
    std::vector<uint32_t> head5;

    // Active long match state (carried step-to-step in O(1) when continuing!)
    uint32_t active_match_pos = 0;
    uint32_t active_match_len = 0;

    // Match empirical accuracy table: [len_bucket (16)][ppm_top_agrees (2)][ppm_max_ord_b (4)]
    EmpiricalBin match_cal[16][2][4];

    explicit StatisticalModel(size_t input_size) : N(input_size) {
        std::memset(cnt0, 0, sizeof(cnt0));
        std::memset(cnt1, 0, sizeof(cnt1));
        std::memset(tot1, 0, sizeof(tot1));
        std::memset(uniq1, 0, sizeof(uniq1));
        std::memset(sing1, 0, sizeof(sing1));

        o2.resize(65536);
        std::memset(o2.data(), 0, 65536 * sizeof(CtxNode));

        // Choose hash table size dynamically based on N to stay well within 16 GiB RAM
        // Each HashBucket is 64 bytes (4 nodes).
        // For N <= 15M: 1<<23 buckets = 8.38M buckets = 33.5M nodes = 512 MiB
        // For N <= 50M: 1<<25 buckets = 33.5M buckets = 134M nodes = 2 GiB
        // For N >  50M: 1<<26 buckets = 67.1M buckets = 268M nodes = 4 GiB
        if (N <= 15000000ULL) {
            num_buckets = 1ULL << 23;
        } else if (N <= 50000000ULL) {
            num_buckets = 1ULL << 25;
        } else {
            num_buckets = 1ULL << 26;
        }
        bucket_mask = num_buckets - 1;
        htable.resize(num_buckets);
        std::memset(htable.data(), 0, num_buckets * sizeof(HashBucket));

        rk_pow[0] = 1ULL;
        for (int i = 1; i < 16; ++i) {
            rk_pow[i] = rk_pow[i - 1] * RK_BASE;
        }
        std::memset(rk_hash, 0, sizeof(rk_hash));

        // Initialize SEE2 with reasonable Beta priors
        for (int o = 0; o < TOTAL_ORDERS; ++o) {
            for (int u = 0; u < 8; ++u) {
                for (int r = 0; r < 8; ++r) {
                    for (int s = 0; s < 4; ++s) {
                        // Higher ratio r means higher total_cnt / num_syms => lower escape prior
                        uint16_t init_tot = 32;
                        uint16_t init_esc = static_cast<uint16_t>(
                            std::max(2, std::min(28, 22 - r * 3 + s * 2 - (o >= 4 ? 2 : 0))));
                        see[o][u][r][s].init(init_esc, init_tot);
                    }
                }
            }
        }

        // Initialize match tables
        head8.assign(MATCH8_SIZE, 0xFFFFFFFFU);
        prev8.assign(N > 0 ? N : 1, 0xFFFFFFFFU);
        head5.assign(MATCH5_SIZE, 0xFFFFFFFFU);

        // Note: in match_cal, `esc` stores HITS (match correct), `tot` stores TOTAL
        for (int lb = 0; lb < 16; ++lb) {
            for (int ag = 0; ag < 2; ++ag) {
                for (int ob = 0; ob < 4; ++ob) {
                    uint16_t t0 = 32;
                    int base_hit = 10 + lb + (ag ? 8 : -2);
                    uint16_t h0 = static_cast<uint16_t>(std::max(2, std::min(30, base_hit)));
                    match_cal[lb][ag][ob].init(h0, t0);
                }
            }
        }
    }

    static inline uint64_t mix64(uint64_t h) {
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return h;
    }

    static inline int uniq_bucket(uint32_t u) {
        if (u <= 1) return 0;
        if (u == 2) return 1;
        if (u <= 4) return 2;
        if (u <= 8) return 3;
        if (u <= 16) return 4;
        if (u <= 32) return 5;
        if (u <= 64) return 6;
        return 7;
    }

    static inline int ratio_bucket(uint32_t tot, uint32_t u) {
        if (tot <= u) return 0;
        uint32_t r = tot / (u ? u : 1);
        if (r <= 1) return 1;
        if (r == 2) return 2;
        if (r <= 4) return 3;
        if (r <= 8) return 4;
        if (r <= 16) return 5;
        if (r <= 64) return 6;
        return 7;
    }

    static inline int match_len_bucket(uint32_t len) {
        if (len < 5) return 0;
        if (len == 5) return 1;
        if (len == 6) return 2;
        if (len == 7) return 3;
        if (len == 8) return 4;
        if (len == 9) return 5;
        if (len <= 11) return 6;
        if (len <= 13) return 7;
        if (len <= 16) return 8;
        if (len <= 20) return 9;
        if (len <= 26) return 10;
        if (len <= 35) return 11;
        if (len <= 50) return 12;
        if (len <= 80) return 13;
        if (len <= 150) return 14;
        return 15;
    }

    inline CtxNode* find_hash_node(int ord_idx, uint64_t h_mixed, uint32_t& out_tag) {
        uint64_t b = h_mixed & bucket_mask;
        uint32_t tag = static_cast<uint32_t>((h_mixed >> 32) ^ (static_cast<uint64_t>(ord_idx + 1) * 0x9E3779B1U));
        if (tag == 0) tag = 1;
        out_tag = tag;
        HashBucket& bucket = htable[b];
        for (int i = 0; i < 4; ++i) {
            if (bucket.slots[i].tag == tag) {
                return &bucket.slots[i];
            }
        }
        return nullptr;
    }

    inline CtxNode* insert_hash_node(uint64_t h_mixed, uint32_t tag, uint8_t sym, uint32_t pos) {
        uint64_t b = h_mixed & bucket_mask;
        HashBucket& bucket = htable[b];
        for (int i = 0; i < 4; ++i) {
            if (bucket.slots[i].tag == 0) {
                CtxNode& nd = bucket.slots[i];
                nd.tag = tag;
                nd.data_idx = pos;
                nd.total_cnt = 1;
                nd.num_syms = 1;
                nd.inline_sym = sym;
                nd.sing_cnt = 1;
                return &nd;
            }
        }
        // Look for an evictable singleton slot (num_syms == 1 && total_cnt == 1)
        for (int i = 3; i >= 0; --i) {
            if (bucket.slots[i].num_syms == 1 && bucket.slots[i].total_cnt == 1) {
                CtxNode& nd = bucket.slots[i];
                nd.tag = tag;
                nd.data_idx = pos;
                nd.total_cnt = 1;
                nd.num_syms = 1;
                nd.inline_sym = sym;
                nd.sing_cnt = 1;
                return &nd;
            }
        }
        // If all 4 slots have total_cnt >= 2, preserve existing high-count nodes
        return nullptr;
    }

    inline void update_ctx_node(CtxNode& nd, uint8_t sym, uint32_t pos) {
        if (nd.num_syms == 0) {
            nd.tag = 1;
            nd.data_idx = pos;
            nd.total_cnt = 1;
            nd.num_syms = 1;
            nd.inline_sym = sym;
            nd.sing_cnt = 1;
            return;
        }
        if (nd.num_syms == 1) {
            if (nd.inline_sym == sym) {
                nd.total_cnt++;
                nd.data_idx = pos; // refresh UP-pointer to most recent occurrence!
                nd.sing_cnt = 0;
                return;
            }
            // Split inline 1-symbol node into a 2-element EdgePool block
            uint32_t blk = pool.alloc_block(0); // cap = 2
            uint32_t c0 = std::min<uint32_t>(nd.total_cnt, 0x00FFFFFFU);
            pool.mem[blk]     = (c0 << 8) | nd.inline_sym;
            pool.mem[blk + 1] = (1U << 8) | sym;
            nd.data_idx = blk;
            nd.total_cnt = c0 + 1;
            nd.num_syms = 2;
            nd.sing_cnt = (c0 == 1) ? 2 : 1;
            return;
        }

        // num_syms >= 2: search edge array
        int cls = EdgePool::size_class(nd.num_syms);
        uint32_t blk = nd.data_idx;
        uint32_t n = nd.num_syms;
        uint32_t* edges = &pool.mem[blk];
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t e = edges[i];
            if ((e & 0xFFU) == sym) {
                uint32_t old_c = e >> 8;
                if (old_c == 1 && nd.sing_cnt > 0) nd.sing_cnt--;
                if (old_c < 0x00FFFFFEU) {
                    edges[i] = ((old_c + 1) << 8) | sym;
                    nd.total_cnt++;
                }
                // Move-to-front swap if higher count than predecessor to speed future searches
                if (i > 0 && (edges[i] >> 8) > (edges[i - 1] >> 8)) {
                    std::swap(edges[i], edges[i - 1]);
                }
                return;
            }
        }

        // Symbol not found: append new edge
        uint32_t cap = EdgePool::class_cap(cls);
        if (n == cap) {
            int new_cls = cls + 1;
            uint32_t new_blk = pool.alloc_block(new_cls);
            // Re-fetch pointer after possible vector resize!
            std::memcpy(&pool.mem[new_blk], &pool.mem[blk], n * sizeof(uint32_t));
            pool.free_block(blk, cls);
            blk = new_blk;
            nd.data_idx = blk;
        }
        pool.mem[blk + n] = (1U << 8) | sym;
        nd.num_syms = static_cast<uint16_t>(n + 1);
        nd.total_cnt++;
        if (nd.sing_cnt < 255) nd.sing_cnt++;

        // Rescale if total_cnt grows very large to track local statistics cleanly
        if (nd.total_cnt > 32768U) {
            uint32_t* ed = &pool.mem[nd.data_idx];
            uint32_t new_tot = 0;
            uint32_t new_sing = 0;
            for (uint32_t i = 0; i < nd.num_syms; ++i) {
                uint32_t s = ed[i] & 0xFFU;
                uint32_t c = ((ed[i] >> 8) + 1) >> 1;
                if (c == 0) c = 1;
                if (c == 1) new_sing++;
                ed[i] = (c << 8) | s;
                new_tot += c;
            }
            nd.total_cnt = new_tot;
            nd.sing_cnt = static_cast<uint8_t>(std::min<uint32_t>(255, new_sing));
        }
    }

    // Active matched nodes saved during predict() so update() reuses them cleanly
    CtxNode* matched_nodes[NUM_HASH_ORDERS];
    uint64_t mixed_hashes[NUM_HASH_ORDERS];
    uint32_t mixed_tags[NUM_HASH_ORDERS];
    int      max_matched_ord_idx = 0; // 0..(TOTAL_ORDERS - 1)
    bool     has_match = false;
    uint8_t  match_byte = 0;
    int      cur_match_lb = 0;
    int      cur_match_ag = 0;
    int      cur_match_ob = 0;

    // SEE tracking for exact causal escape updates
    struct SeeRef {
        EmpiricalBin* bin;
        CtxNode*      node; // nullptr for order 0 and 1
        int           ord;
    };
    SeeRef active_see[TOTAL_ORDERS];
    int    num_active_see = 0;

    // Predict cumulative frequencies cum[0..256] summing to RC_TOT (65536)
    void predict(const uint8_t* raw, size_t t, uint32_t* cum) {
        static constexpr uint64_t PROB_SCALE = 1ULL << 30;
        uint64_t P[256];

        // Prefetch all higher-order hash buckets in parallel!
        for (int i = 0; i < NUM_HASH_ORDERS; ++i) {
            int len = HASH_ORDER_LENS[i];
            if (t >= static_cast<size_t>(len)) {
                uint64_t hm = mix64(rk_hash[i] ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL));
                mixed_hashes[i] = hm;
                __builtin_prefetch(&htable[hm & bucket_mask], 0, 1);
            } else {
                mixed_hashes[i] = 0;
            }
            matched_nodes[i] = nullptr;
            mixed_tags[i] = 0;
        }

        // Long-range match lookup/continuation
        has_match = false;
        if (active_match_len >= 5 && active_match_pos < t) {
            has_match = true;
            match_byte = raw[active_match_pos];
        } else {
            active_match_len = 0;
            if (t >= 8) {
                uint64_t v8;
                std::memcpy(&v8, raw + t - 8, 8);
                uint32_t h8 = static_cast<uint32_t>(mix64(v8) & MATCH8_MASK);
                uint32_t cand = head8[h8];
                uint32_t best_len = 0;
                uint32_t best_pos = 0;
                int steps = 0;
                while (cand != 0xFFFFFFFFU && steps < 12) {
                    ++steps;
                    uint64_t cv8;
                    std::memcpy(&cv8, raw + cand - 8, 8);
                    if (cv8 == v8) {
                        uint32_t l = 8;
                        uint32_t max_l = static_cast<uint32_t>(std::min<size_t>(256, cand));
                        while (l < max_l && raw[cand - 1 - l] == raw[t - 1 - l]) {
                            ++l;
                        }
                        if (l > best_len) {
                            best_len = l;
                            best_pos = cand;
                            if (l >= 64) break;
                        }
                    }
                    cand = prev8[cand];
                }
                if (best_len >= 8) {
                    active_match_len = best_len;
                    active_match_pos = best_pos;
                    has_match = true;
                    match_byte = raw[best_pos];
                }
            }
            if (!has_match && t >= 5) {
                uint32_t v4;
                std::memcpy(&v4, raw + t - 4, 4);
                uint64_t v5 = (static_cast<uint64_t>(v4) << 8) | raw[t - 5];
                uint32_t h5 = static_cast<uint32_t>(mix64(v5) & MATCH5_MASK);
                uint32_t cand = head5[h5];
                if (cand != 0xFFFFFFFFU && cand >= 5) {
                    if (std::memcmp(raw + cand - 5, raw + t - 5, 5) == 0) {
                        uint32_t l = 5;
                        uint32_t max_l = static_cast<uint32_t>(std::min<size_t>(64, cand));
                        while (l < max_l && raw[cand - 1 - l] == raw[t - 1 - l]) {
                            ++l;
                        }
                        active_match_len = l;
                        active_match_pos = cand;
                        has_match = true;
                        match_byte = raw[cand];
                    }
                }
            }
        }

        num_active_see = 0;
        max_matched_ord_idx = 0;

        // --------------------------------------------------------------------
        // Order -1 -> Order 0 (Interpolated Dirichlet / Escape)
        // --------------------------------------------------------------------
        if (tot0 == 0) {
            uint64_t uni = PROB_SCALE >> 8;
            for (int s = 0; s < 256; ++s) P[s] = uni;
        } else {
            // Order 0 escape mass to unseen symbols
            uint32_t unseen0 = 256 - uniq0;
            uint64_t esc_mass0 = 0;
            if (unseen0 > 0) {
                // Empirical Good-Turing / Laplace escape at order 0
                uint64_t num = static_cast<uint64_t>(uniq0 + 1) * PROB_SCALE;
                uint64_t den = static_cast<uint64_t>(tot0 + uniq0 + 2);
                esc_mass0 = num / den;
                if (esc_mass0 > (PROB_SCALE >> 1)) esc_mass0 = PROB_SCALE >> 1;
                if (esc_mass0 < 256) esc_mass0 = 256;
            }
            uint64_t seen_mass0 = PROB_SCALE - esc_mass0;
            uint64_t unseen_each = (unseen0 > 0) ? (esc_mass0 / unseen0) : 0;
            if (unseen0 > 0 && unseen_each == 0) unseen_each = 1;

            for (int s = 0; s < 256; ++s) {
                if (cnt0[s] > 0) {
                    P[s] = (seen_mass0 * cnt0[s]) / tot0;
                    if (P[s] == 0) P[s] = 1;
                } else {
                    P[s] = unseen_each;
                }
            }
        }

        // --------------------------------------------------------------------
        // Order 1 (Exact table)
        // --------------------------------------------------------------------
        if (t >= 1) {
            uint8_t c1 = raw[t - 1];
            uint32_t t1 = tot1[c1];
            if (t1 > 0) {
                max_matched_ord_idx = 1;
                uint32_t u1 = uniq1[c1];
                uint32_t s1 = sing1[c1];
                int ub = uniq_bucket(u1);
                int rb = ratio_bucket(t1, u1);
                int sb = (s1 == 0) ? 0 : (s1 * 2 <= u1 ? 1 : (s1 < u1 ? 2 : 3));
                EmpiricalBin& sbin = see[1][ub][rb][sb];
                active_see[num_active_see++] = {&sbin, nullptr, 1};

                if (u1 < 256) {
                    // Escape probability from SEE2 blended with Kneser-Ney count formula
                    uint64_t gamma_see = (static_cast<uint64_t>(sbin.esc) << 20) / sbin.tot;
                    uint64_t gamma_kn  = (static_cast<uint64_t>(u1) << 20) / (t1 + u1 + 1);
                    uint64_t gamma     = (gamma_see * 3 + gamma_kn) >> 2; // in [1 .. 2^20-1]
                    if (gamma < 64) gamma = 64;
                    if (gamma > (1ULL << 20) - 64) gamma = (1ULL << 20) - 64;

                    const uint32_t* row = cnt1[c1];
                    uint64_t z_seen = 0;
                    for (int s = 0; s < 256; ++s) {
                        if (row[s] > 0) z_seen += P[s];
                    }
                    uint64_t z_unseen = (PROB_SCALE > z_seen) ? (PROB_SCALE - z_seen) : 1;
                    // Modified Kneser-Ney discount (in 1/16ths of a count): d1=10/16, d2+=13/16
                    // Inherit alpha = 8/16 count distributed by P[s]/z_seen
                    uint64_t w_sum = 0;
                    uint64_t w_seen[256];
                    for (int s = 0; s < 256; ++s) {
                        uint32_t c = row[s];
                        if (c > 0) {
                            uint64_t disc_c = (c == 1) ? 6ULL : (static_cast<uint64_t>(c) * 16ULL - 13ULL);
                            uint64_t inh = (z_seen > 0) ? ((8ULL * P[s] * 1024ULL) / z_seen) : 0;
                            uint64_t w = (disc_c << 10) + inh;
                            w_seen[s] = w;
                            w_sum += w;
                        }
                    }
                    if (w_sum == 0) w_sum = 1;
                    uint64_t non_esc_mass = ((1ULL << 20) - gamma) << 10; // out of 2^30
                    uint64_t esc_mass     = gamma << 10;                  // out of 2^30
                    for (int s = 0; s < 256; ++s) {
                        if (row[s] > 0) {
                            P[s] = ( static_cast<__uint128_t>(non_esc_mass) * w_seen[s] ) / w_sum;
                            if (P[s] == 0) P[s] = 1;
                        } else {
                            P[s] = ( static_cast<__uint128_t>(esc_mass) * P[s] ) / z_unseen;
                            if (P[s] == 0) P[s] = 1;
                        }
                    }
                } else {
                    // All 256 symbols seen in Order 1! No escape possible.
                    const uint32_t* row = cnt1[c1];
                    for (int s = 0; s < 256; ++s) {
                        P[s] = (PROB_SCALE * row[s]) / t1;
                        if (P[s] == 0) P[s] = 1;
                    }
                }
            }
        }

        // Helper lambda to apply a CtxNode (used by Order 2 and Orders 3..13)
        auto apply_node = [&](CtxNode* nd, int ord_idx, int ord_len, bool is_deepest_candidate) {
            uint32_t tot = nd->total_cnt;
            uint32_t u   = nd->num_syms;
            if (tot == 0 || u == 0) return;

            max_matched_ord_idx = ord_idx;
            int ub = uniq_bucket(u);
            int rb = ratio_bucket(tot, u);
            int sb = (nd->sing_cnt == 0) ? 0 : (nd->sing_cnt * 2 <= u ? 1 : (nd->sing_cnt < u ? 2 : 3));

            // Check UP-pointer match extension when num_syms == 1!
            uint32_t ext_bonus = 0;
            if (u == 1 && is_deepest_candidate) {
                uint32_t ref_pos = nd->data_idx;
                if (ref_pos < t && ref_pos >= static_cast<uint32_t>(ord_len)) {
                    // Verify exact match of context & count extra matching bytes beyond ord_len
                    if (std::memcmp(raw + ref_pos - ord_len, raw + t - ord_len, ord_len) == 0) {
                        uint32_t extra = 0;
                        uint32_t max_e = static_cast<uint32_t>(std::min<size_t>(48, ref_pos - ord_len));
                        max_e = static_cast<uint32_t>(std::min<size_t>(max_e, t - ord_len));
                        while (extra < max_e &&
                               raw[ref_pos - ord_len - 1 - extra] == raw[t - ord_len - 1 - extra]) {
                            ++extra;
                        }
                        ext_bonus = extra;
                    }
                }
            }

            EmpiricalBin& sbin = see[ord_idx][ub][rb][sb];
            active_see[num_active_see++] = {&sbin, nd, ord_idx};

            if (u >= 256) return;

            uint64_t gamma_see = (static_cast<uint64_t>(sbin.esc) << 20) / sbin.tot;
            uint64_t eff_tot   = tot + ext_bonus * 2;
            uint64_t gamma_kn  = (static_cast<uint64_t>(u) << 20) / (eff_tot + u + 1);
            uint64_t gamma     = (ext_bonus > 0)
                                   ? ((gamma_see + gamma_kn * 2) / 3)
                                   : ((gamma_see * 3 + gamma_kn) >> 2);
            if (gamma < 32) gamma = 32;
            if (gamma > (1ULL << 20) - 64) gamma = (1ULL << 20) - 64;

            if (u == 1) {
                uint8_t sym = nd->inline_sym;
                uint64_t p_sym = P[sym];
                uint64_t cur_sum = 0;
                for (int s = 0; s < 256; ++s) cur_sum += P[s];
                uint64_t z_unseen = (cur_sum > p_sym) ? (cur_sum - p_sym) : 1;
                uint64_t esc_mass = gamma << 10;
                uint64_t non_esc_mass = ((1ULL << 20) - gamma) << 10;
                for (int s = 0; s < 256; ++s) {
                    P[s] = (static_cast<__uint128_t>(esc_mass) * P[s]) / z_unseen;
                    if (P[s] == 0) P[s] = 1;
                }
                P[sym] = non_esc_mass;
            } else {
                const uint32_t* edges = &pool.mem[nd->data_idx];
                uint64_t cur_sum = 0;
                for (int s = 0; s < 256; ++s) cur_sum += P[s];
                uint64_t z_seen = 0;
                for (uint32_t i = 0; i < u; ++i) {
                    z_seen += P[edges[i] & 0xFFU];
                }
                uint64_t z_unseen = (cur_sum > z_seen) ? (cur_sum - z_seen) : 1;

                // Compute weights for the u seen symbols only!
                uint64_t w_seen[256];
                uint64_t w_sum = 0;
                uint64_t alpha_16 = (ord_idx >= 5) ? 12ULL : 8ULL; // stronger inheritance at high orders!
                for (uint32_t i = 0; i < u; ++i) {
                    uint32_t e = edges[i];
                    uint8_t s  = static_cast<uint8_t>(e & 0xFFU);
                    uint32_t c = e >> 8;
                    uint64_t disc_c = (c == 1) ? 5ULL : ((c == 2) ? 19ULL : (static_cast<uint64_t>(c) * 16ULL - 14ULL));
                    uint64_t inh = (z_seen > 0) ? ((alpha_16 * P[s] * 1024ULL) / z_seen) : 0;
                    uint64_t w = (disc_c << 10) + inh;
                    w_seen[i] = w;
                    w_sum += w;
                }
                if (w_sum == 0) w_sum = 1;

                uint64_t esc_mass     = gamma << 10;
                uint64_t non_esc_mass = ((1ULL << 20) - gamma) << 10;

                // Scale all 256 symbols as unseen first (fast vectorizable loop!)
                for (int s = 0; s < 256; ++s) {
                    P[s] = (static_cast<__uint128_t>(esc_mass) * P[s]) / z_unseen;
                    if (P[s] == 0) P[s] = 1;
                }
                // Overwrite the u seen symbols (exact Full Exclusion!)
                for (uint32_t i = 0; i < u; ++i) {
                    uint8_t s = static_cast<uint8_t>(edges[i] & 0xFFU);
                    uint64_t ps = (static_cast<__uint128_t>(non_esc_mass) * w_seen[i]) / w_sum;
                    P[s] = (ps > 0) ? ps : 1;
                }
            }
        };

        // Look up all higher-order nodes first so we know which one is deepest!
        int deepest_hash_i = -1;
        for (int i = 0; i < NUM_HASH_ORDERS; ++i) {
            int len = HASH_ORDER_LENS[i];
            if (t >= static_cast<size_t>(len)) {
                matched_nodes[i] = find_hash_node(i, mixed_hashes[i], mixed_tags[i]);
                if (matched_nodes[i] != nullptr) {
                    deepest_hash_i = i;
                }
            }
        }

        // Apply Order 2
        if (t >= 2) {
            uint32_t idx2 = (static_cast<uint32_t>(raw[t - 2]) << 8) | raw[t - 1];
            CtxNode& nd2 = o2[idx2];
            if (nd2.num_syms > 0) {
                apply_node(&nd2, 2, 2, deepest_hash_i == -1);
            }
        }

        // Apply Orders 3, 4, 5, 6, 8, 10, 13 in ascending order
        for (int i = 0; i < NUM_HASH_ORDERS; ++i) {
            if (matched_nodes[i] != nullptr) {
                apply_node(matched_nodes[i], 3 + i, HASH_ORDER_LENS[i], i == deepest_hash_i);
            }
        }

        // --------------------------------------------------------------------
        // Blend Long-Range Exact Match Model via Empirical Accuracy Calibration
        // --------------------------------------------------------------------
        if (has_match) {
            cur_match_lb = match_len_bucket(active_match_len);
            // Check if PPM top predicted symbol agrees with match_byte
            uint8_t ppm_top = 0;
            uint64_t ppm_max_p = P[0];
            uint64_t ppm_sum = P[0];
            for (int s = 1; s < 256; ++s) {
                ppm_sum += P[s];
                if (P[s] > ppm_max_p) {
                    ppm_max_p = P[s];
                    ppm_top = static_cast<uint8_t>(s);
                }
            }
            cur_match_ag = (ppm_top == match_byte) ? 1 : 0;
            cur_match_ob = (max_matched_ord_idx <= 2) ? 0
                         : (max_matched_ord_idx <= 5) ? 1
                         : (max_matched_ord_idx <= 7) ? 2 : 3;

            const EmpiricalBin& mbin = match_cal[cur_match_lb][cur_match_ag][cur_match_ob];
            // Empirical probability that raw[t] == match_byte
            uint64_t p_hit = (static_cast<uint64_t>(mbin.esc) * PROB_SCALE) / mbin.tot;
            // Match weight grows when match length exceeds matched PPM order!
            int max_ppm_len = (max_matched_ord_idx < 3)
                                ? max_matched_ord_idx
                                : HASH_ORDER_LENS[max_matched_ord_idx - 3];
            uint32_t blend_w = (active_match_len > static_cast<uint32_t>(max_ppm_len + 2)) ? 10U
                             : (active_match_len >= static_cast<uint32_t>(max_ppm_len))    ? 5U : 2U;
            // Blend: P_final = (16 - blend_w)/16 * P_ppm + blend_w/16 * P_match
            // where P_match gives p_hit to match_byte and (1 - p_hit) proportional to P_ppm on s != match_byte
            uint64_t p_mb_ppm = (P[match_byte] * PROB_SCALE) / (ppm_sum ? ppm_sum : 1);
            uint64_t p_mb_target = ((16ULL - blend_w) * p_mb_ppm + blend_w * p_hit) >> 4;
            if (p_mb_target < 64) p_mb_target = 64;
            if (p_mb_target > PROB_SCALE - 256) p_mb_target = PROB_SCALE - 256;

            uint64_t other_sum = (ppm_sum > P[match_byte]) ? (ppm_sum - P[match_byte]) : 1;
            uint64_t rem_target = PROB_SCALE - p_mb_target;
            for (int s = 0; s < 256; ++s) {
                if (s == match_byte) continue;
                P[s] = (static_cast<__uint128_t>(P[s]) * rem_target) / other_sum;
                if (P[s] == 0) P[s] = 1;
            }
            P[match_byte] = p_mb_target;
        }

        // --------------------------------------------------------------------
        // Exact Bresenham Cumulative Quantization to [0 .. 65536] with freq >= 1
        // --------------------------------------------------------------------
        uint64_t cumP[257];
        cumP[0] = 0;
        for (int s = 0; s < 256; ++s) {
            cumP[s + 1] = cumP[s] + P[s];
        }
        uint64_t totalP = cumP[256];
        static constexpr uint64_t FREE_UNITS = RC_TOT - 256; // 65280
        cum[0] = 0;
        for (int s = 1; s < 256; ++s) {
            cum[s] = static_cast<uint32_t>(s) +
                     static_cast<uint32_t>((static_cast<__uint128_t>(cumP[s]) * FREE_UNITS) / totalP);
        }
        cum[256] = RC_TOT;
    }

    // Causal state update after observing/decoding sym = raw[t]
    void update(const uint8_t* raw, size_t t, uint8_t sym) {
        // 1. Update match calibration & active match continuation
        if (has_match) {
            bool hit = (sym == match_byte);
            match_cal[cur_match_lb][cur_match_ag][cur_match_ob].update(hit, 2048);
            if (hit) {
                active_match_pos++;
                active_match_len++;
            } else {
                active_match_len = 0;
            }
        }

        // 2. Update SEE2 empirical escape counters from deepest active context down
        //    until the first context that ALREADY contained `sym`!
        for (int idx = num_active_see - 1; idx >= 0; --idx) {
            const SeeRef& sr = active_see[idx];
            bool contained = false;
            if (sr.ord == 1) {
                contained = (cnt1[raw[t - 1]][sym] > 0);
            } else if (sr.node != nullptr) {
                const CtxNode& nd = *sr.node;
                if (nd.num_syms == 1) {
                    contained = (nd.inline_sym == sym);
                } else {
                    const uint32_t* ed = &pool.mem[nd.data_idx];
                    for (uint32_t i = 0; i < nd.num_syms; ++i) {
                        if ((ed[i] & 0xFFU) == sym) {
                            contained = true;
                            break;
                        }
                    }
                }
            }
            sr.bin->update(!contained, 2048);
            if (contained) {
                break; // higher order predicted sym without escaping further down!
            }
        }

        // 3. Update Order 0
        if (cnt0[sym] == 0) uniq0++;
        cnt0[sym]++;
        tot0++;
        if (tot0 > 65536U) {
            tot0 = 0;
            uniq0 = 0;
            for (int s = 0; s < 256; ++s) {
                if (cnt0[s] > 0) {
                    cnt0[s] = (cnt0[s] + 1) >> 1;
                    tot0 += cnt0[s];
                    uniq0++;
                }
            }
        }

        // 4. Update Order 1
        if (t >= 1) {
            uint8_t c1 = raw[t - 1];
            uint32_t old_c = cnt1[c1][sym];
            if (old_c == 0) {
                uniq1[c1]++;
                sing1[c1]++;
            } else if (old_c == 1 && sing1[c1] > 0) {
                sing1[c1]--;
            }
            cnt1[c1][sym]++;
            tot1[c1]++;
            if (tot1[c1] > 32768U) {
                uint32_t nt = 0;
                uint16_t ns = 0;
                for (int s = 0; s < 256; ++s) {
                    uint32_t c = cnt1[c1][s];
                    if (c > 0) {
                        c = (c + 1) >> 1;
                        cnt1[c1][s] = c;
                        nt += c;
                        if (c == 1) ns++;
                    }
                }
                tot1[c1] = nt;
                sing1[c1] = ns;
            }
        }

        // 5. Update Order 2
        if (t >= 2) {
            uint32_t idx2 = (static_cast<uint32_t>(raw[t - 2]) << 8) | raw[t - 1];
            update_ctx_node(o2[idx2], sym, static_cast<uint32_t>(t));
        }

        // 6. Update Higher Orders (PPM* Frontier Insertion: insert at most 2 unseen deeper orders!)
        int unseen_inserted = 0;
        for (int i = 0; i < NUM_HASH_ORDERS; ++i) {
            int len = HASH_ORDER_LENS[i];
            if (t >= static_cast<size_t>(len)) {
                if (matched_nodes[i] != nullptr) {
                    update_ctx_node(*matched_nodes[i], sym, static_cast<uint32_t>(t));
                } else if (unseen_inserted < 2) {
                    insert_hash_node(mixed_hashes[i], mixed_tags[i], sym, static_cast<uint32_t>(t));
                    unseen_inserted++;
                }
            }
        }

        // 7. Insert current position `t` into 8-byte and 5-byte match tables
        if (t >= 8) {
            uint64_t v8;
            std::memcpy(&v8, raw + t - 8, 8);
            uint32_t h8 = static_cast<uint32_t>(mix64(v8) & MATCH8_MASK);
            prev8[t] = head8[h8];
            head8[h8] = static_cast<uint32_t>(t);
        }
        if (t >= 5) {
            uint32_t v4;
            std::memcpy(&v4, raw + t - 4, 4);
            uint64_t v5 = (static_cast<uint64_t>(v4) << 8) | raw[t - 5];
            uint32_t h5 = static_cast<uint32_t>(mix64(v5) & MATCH5_MASK);
            head5[h5] = static_cast<uint32_t>(t);
        }

        // 8. Advance rolling context hashes to include `sym = raw[t]` for step t + 1
        for (int i = 0; i < NUM_HASH_ORDERS; ++i) {
            int len = HASH_ORDER_LENS[i];
            uint64_t h = rk_hash[i] * RK_BASE + (static_cast<uint64_t>(sym) + 1ULL);
            if (t + 1 > static_cast<size_t>(len)) {
                uint64_t old_sym = static_cast<uint64_t>(raw[t + 1 - len - 1]) + 1ULL;
                h -= old_sym * rk_pow[len];
            }
            rk_hash[i] = h;
        }
    }
};

// ============================================================================
// Archive Format:
//   4 bytes magic: "PPM1"
//   8 bytes little-endian uint64_t: original uncompressed byte length N
//   Followed by RangeEncoder payload
// ============================================================================
static void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFU));
    }
}

static uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

static int compress_file(const char* in_path, const char* out_path) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Failed to open input: " << in_path << "\n";
        return 1;
    }
    size_t N = static_cast<size_t>(fin.tellg());
    fin.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(N);
    if (N > 0 && !fin.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(N))) {
        std::cerr << "Failed to read input\n";
        return 1;
    }
    fin.close();

    std::vector<uint8_t> header;
    header.push_back('P');
    header.push_back('P');
    header.push_back('M');
    header.push_back('1');
    write_u64_le(header, static_cast<uint64_t>(N));

    RangeEncoder enc(N / 3 + 1024);
    if (N > 0) {
        StatisticalModel model(N);
        uint32_t cum[257];
        const uint8_t* ptr = raw.data();
        for (size_t t = 0; t < N; ++t) {
            model.predict(ptr, t, cum);
            uint8_t sym = ptr[t];
            enc.encode(cum[sym], cum[sym + 1] - cum[sym]);
            model.update(ptr, t, sym);
        }
        enc.finish();
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::cerr << "Failed to open output: " << out_path << "\n";
        return 1;
    }
    fout.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!enc.out.empty()) {
        fout.write(reinterpret_cast<const char*>(enc.out.data()), static_cast<std::streamsize>(enc.out.size()));
    }
    fout.close();
    return 0;
}

static int decompress_file(const char* in_path, const char* out_path) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Failed to open archive: " << in_path << "\n";
        return 1;
    }
    size_t arch_size = static_cast<size_t>(fin.tellg());
    if (arch_size < 12) {
        std::cerr << "Invalid archive size\n";
        return 1;
    }
    fin.seekg(0, std::ios::beg);
    std::vector<uint8_t> arch(arch_size);
    if (!fin.read(reinterpret_cast<char*>(arch.data()), static_cast<std::streamsize>(arch_size))) {
        std::cerr << "Failed to read archive\n";
        return 1;
    }
    fin.close();

    if (arch[0] != 'P' || arch[1] != 'P' || arch[2] != 'M' || arch[3] != '1') {
        std::cerr << "Bad archive magic\n";
        return 1;
    }
    size_t N = static_cast<size_t>(read_u64_le(arch.data() + 4));
    std::vector<uint8_t> raw(N);

    if (N > 0) {
        RangeDecoder dec(arch.data() + 12, arch_size - 12);
        StatisticalModel model(N);
        uint32_t cum[257];
        uint8_t* ptr = raw.data();
        for (size_t t = 0; t < N; ++t) {
            model.predict(ptr, t, cum);
            uint32_t target = dec.get_target();
            // Binary search for sym in [0..255] such that cum[sym] <= target < cum[sym + 1]
            int lo = 0, hi = 255;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (cum[mid] <= target) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            uint8_t sym = static_cast<uint8_t>(lo);
            dec.consume(cum[sym], cum[sym + 1] - cum[sym]);
            ptr[t] = sym;
            model.update(ptr, t, sym);
        }
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::cerr << "Failed to open restored output: " << out_path << "\n";
        return 1;
    }
    if (N > 0) {
        fout.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(N));
    }
    fout.close();
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check") == 0) return 0;
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <e|d> <in> <out>\n";
        return 1;
    }
    if (argv[1][0] == 'e') {
        return compress_file(argv[2], argv[3]);
    } else if (argv[1][0] == 'd') {
        return decompress_file(argv[2], argv[3]);
    }
    std::cerr << "Unknown mode\n";
    return 1;
}
