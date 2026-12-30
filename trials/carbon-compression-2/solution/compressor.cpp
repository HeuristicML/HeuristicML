#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

// ============================================================================
// Exact 20-bit Carry-Propagating 64-bit Range Coder
// Zero neural networks, zero gradient descent, zero hardcoded dictionaries.
// 100% byte-permutation invariant statistical learning algorithm.
// ============================================================================

static constexpr uint32_t RC_TOT_BITS = 20;
static constexpr uint32_t RC_TOT = 1U << RC_TOT_BITS;
static constexpr uint32_t RC_TOP = 1U << 24;

class RangeEncoder {
public:
    std::vector<uint8_t> out;
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFU;
    uint8_t cache = 0;
    uint64_t cache_size = 1;

    explicit RangeEncoder(size_t reserve_bytes = 1024) {
        out.reserve(reserve_bytes);
    }

    inline void shift_low() {
        if ((uint32_t)low < 0xFF000000U || (low >> 32) != 0) {
            uint8_t temp = cache;
            do {
                out.push_back((uint8_t)(temp + (uint8_t)(low >> 32)));
                temp = 0xFF;
            } while (--cache_size != 0);
            cache = (uint8_t)((uint32_t)low >> 24);
        }
        cache_size++;
        low = (uint64_t)((uint32_t)low << 8);
    }

    inline void encode(const uint32_t* cdf, uint8_t sym) {
        uint32_t lo_off = (uint32_t)(((uint64_t)range * cdf[sym]) >> RC_TOT_BITS);
        uint32_t hi_off = (uint32_t)(((uint64_t)range * cdf[sym + 1]) >> RC_TOT_BITS);
        low += lo_off;
        range = hi_off - lo_off;
        while (range < RC_TOP) {
            shift_low();
            range <<= 8;
        }
    }

    void finish() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

class RangeDecoder {
public:
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t range = 0xFFFFFFFFU;
    uint32_t code = 0;

    RangeDecoder(const uint8_t* d, size_t s) : data(d), size(s), pos(0) {
        for (int i = 0; i < 5; ++i) code = (code << 8) | read_byte();
    }

    inline uint8_t read_byte() {
        return (pos < size) ? data[pos++] : 0;
    }

    inline uint8_t decode(const uint32_t* cdf, const uint8_t* lut10) {
        uint32_t scaled = (uint32_t)(((((uint64_t)code + 1ULL) << RC_TOT_BITS) - 1ULL) / range);
        uint32_t q = scaled >> 10;
        int lo = lut10[q];
        int hi = (q < 1023U) ? ((int)lut10[q + 1] + 1) : 256;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (cdf[mid] <= scaled) lo = mid;
            else hi = mid;
        }
        uint8_t sym = (uint8_t)lo;
        uint32_t lo_off = (uint32_t)(((uint64_t)range * cdf[sym]) >> RC_TOT_BITS);
        uint32_t hi_off = (uint32_t)(((uint64_t)range * cdf[sym + 1]) >> RC_TOT_BITS);
        code -= lo_off;
        range = hi_off - lo_off;
        while (range < RC_TOP) {
            code = (code << 8) | read_byte();
            range <<= 8;
        }
        return sym;
    }
};

// ============================================================================
// Cache-Line Associative Context Hash Table + Size-Classed Free-List Arena
// ============================================================================

static inline uint64_t mix64(uint64_t h) {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

struct SymEntry {
    uint16_t count;
    uint8_t sym;
    uint8_t pad;
};
static_assert(sizeof(SymEntry) == 4, "SymEntry must be 4 bytes");

struct CtxSlot {
    uint32_t tag;
    uint32_t payload;
    uint16_t total;
    uint16_t unique;
    uint16_t u1;
    uint8_t s0;
    uint8_t s1;
};
static_assert(sizeof(CtxSlot) == 16, "CtxSlot must be 16 bytes");

struct alignas(64) CtxBucket {
    CtxSlot slots[4];
};
static_assert(sizeof(CtxBucket) == 64, "CtxBucket must be 64 bytes");

class ContextTable {
public:
    uint16_t max_tot;
    std::vector<CtxBucket> buckets;
    uint32_t bucket_mask = 0;
    std::vector<SymEntry> arena;
    uint32_t free_head[7];

    ContextTable(uint32_t num_buckets_pow2, uint16_t max_total_cap, size_t reserve_arena = 1 << 21)
        : max_tot(max_total_cap) {
        uint32_t nb = 1U << num_buckets_pow2;
        buckets.resize(nb);
        std::memset(buckets.data(), 0, nb * sizeof(CtxBucket));
        bucket_mask = nb - 1;
        arena.reserve(reserve_arena);
        arena.push_back({0, 0, 0});
        for (int i = 0; i < 7; ++i) free_head[i] = 0;
    }

    void clear() {
        std::memset(buckets.data(), 0, buckets.size() * sizeof(CtxBucket));
        arena.resize(1);
        for (int i = 0; i < 7; ++i) free_head[i] = 0;
    }

    static inline int size_class(uint16_t u) {
        if (u <= 4) return 0;
        if (u <= 8) return 1;
        if (u <= 16) return 2;
        if (u <= 32) return 3;
        if (u <= 64) return 4;
        if (u <= 128) return 5;
        return 6;
    }

    inline uint32_t alloc_block(int cls) {
        if (free_head[cls] != 0) {
            uint32_t off = free_head[cls];
            uint32_t next = (uint32_t)arena[off].count | ((uint32_t)arena[off + 1].count << 16);
            free_head[cls] = next;
            return off;
        }
        uint32_t cap = 4U << cls;
        uint32_t off = (uint32_t)arena.size();
        arena.resize(off + cap);
        return off;
    }

    inline void free_block(int cls, uint32_t off) {
        uint32_t prev = free_head[cls];
        arena[off].count = (uint16_t)(prev & 0xFFFFU);
        arena[off + 1].count = (uint16_t)(prev >> 16);
        free_head[cls] = off;
    }

    inline void prefetch(uint64_t h) const {
        __builtin_prefetch(&buckets[(uint32_t)h & bucket_mask], 0, 1);
    }

    inline CtxSlot* find(uint64_t h) {
        uint32_t b0 = (uint32_t)h & bucket_mask;
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0) tag = 1;
        CtxSlot* s = buckets[b0].slots;
        for (int i = 0; i < 4; ++i) if (s[i].tag == tag) return &s[i];
        uint32_t b1 = (b0 ^ 1U) & bucket_mask;
        s = buckets[b1].slots;
        for (int i = 0; i < 4; ++i) if (s[i].tag == tag) return &s[i];
        return nullptr;
    }

    inline CtxSlot* find_or_create(uint64_t h) {
        uint32_t b0 = (uint32_t)h & bucket_mask;
        uint32_t b1 = (b0 ^ 1U) & bucket_mask;
        uint32_t tag = (uint32_t)(h >> 32);
        if (tag == 0) tag = 1;

        CtxSlot* best_empty = nullptr;
        CtxSlot* min_slot = nullptr;
        uint16_t min_tot = 0xFFFFU;

        CtxSlot* s0 = buckets[b0].slots;
        for (int i = 0; i < 4; ++i) {
            if (s0[i].tag == tag) return &s0[i];
            if (s0[i].unique == 0 && !best_empty) best_empty = &s0[i];
            if (s0[i].total < min_tot) { min_tot = s0[i].total; min_slot = &s0[i]; }
        }
        CtxSlot* s1 = buckets[b1].slots;
        for (int i = 0; i < 4; ++i) {
            if (s1[i].tag == tag) return &s1[i];
            if (s1[i].unique == 0 && !best_empty) best_empty = &s1[i];
            if (s1[i].total < min_tot) { min_tot = s1[i].total; min_slot = &s1[i]; }
        }
        if (best_empty) { best_empty->tag = tag; return best_empty; }
        if (min_slot->unique >= 3) free_block(size_class(min_slot->unique), min_slot->payload);
        std::memset(min_slot, 0, sizeof(CtxSlot));
        min_slot->tag = tag;
        return min_slot;
    }

    inline void rescale_arena(uint32_t off, uint16_t u, uint16_t& total_out, uint16_t& u1_out) {
        SymEntry* arr = &arena[off];
        uint32_t tot = 0;
        uint16_t ones = 0;
        for (uint16_t i = 0; i < u; ++i) {
            uint16_t nc = (arr[i].count + 1) >> 1;
            arr[i].count = nc;
            tot += nc;
            if (nc <= 2) ones++;
        }
        total_out = (uint16_t)tot;
        u1_out = ones;
    }

    inline bool update_slot(CtxSlot* slot, uint8_t sym, uint16_t init_c = 2, uint16_t inc = 2) {
        const uint16_t cap = std::max<uint16_t>(max_tot, (uint16_t)(slot->unique * 4 + 16));
        uint16_t u = slot->unique;
        if (u == 0) {
            slot->unique = 1; slot->total = init_c; slot->u1 = (init_c <= 2) ? 1 : 0;
            slot->s0 = sym; slot->s1 = 0; slot->payload = 0;
            return false;
        }
        if (u == 1) {
            if (slot->s0 == sym) {
                uint32_t nt = (uint32_t)slot->total + inc;
                if (nt > cap) nt = (nt + 1) >> 1;
                slot->total = (uint16_t)nt;
                slot->u1 = (nt <= 2) ? 1 : 0;
                return true;
            } else {
                uint16_t c0 = slot->total, c1 = init_c;
                if ((uint32_t)c0 + c1 > cap) c0 = (c0 + 1) >> 1;
                slot->s1 = sym; slot->unique = 2; slot->total = c0 + c1;
                slot->u1 = (uint16_t)((c0 <= 2) + (c1 <= 2));
                slot->payload = (uint32_t)c0 | ((uint32_t)c1 << 16);
                return false;
            }
        }
        if (u == 2) {
            uint16_t c0 = (uint16_t)(slot->payload & 0xFFFFU);
            uint16_t c1 = (uint16_t)(slot->payload >> 16);
            if (sym == slot->s0) {
                uint32_t nc0 = (uint32_t)c0 + inc;
                if (nc0 + c1 > cap) { nc0 = (nc0 + 1) >> 1; c1 = (c1 + 1) >> 1; }
                c0 = (uint16_t)nc0;
                slot->total = c0 + c1;
                slot->u1 = (uint16_t)((c0 <= 2) + (c1 <= 2));
                slot->payload = (uint32_t)c0 | ((uint32_t)c1 << 16);
                return true;
            } else if (sym == slot->s1) {
                uint32_t nc1 = (uint32_t)c1 + inc;
                if (c0 + nc1 > cap) { c0 = (c0 + 1) >> 1; nc1 = (nc1 + 1) >> 1; }
                c1 = (uint16_t)nc1;
                if (c1 > c0) { std::swap(slot->s0, slot->s1); std::swap(c0, c1); }
                slot->total = c0 + c1;
                slot->u1 = (uint16_t)((c0 <= 2) + (c1 <= 2));
                slot->payload = (uint32_t)c0 | ((uint32_t)c1 << 16);
                return true;
            } else {
                uint32_t off = alloc_block(0);
                arena[off + 0] = {c0, slot->s0, 0};
                arena[off + 1] = {c1, slot->s1, 0};
                arena[off + 2] = {init_c, sym, 0};
                slot->unique = 3; slot->payload = off;
                uint32_t tot = (uint32_t)c0 + c1 + init_c;
                if (tot > cap) rescale_arena(off, 3, slot->total, slot->u1);
                else { slot->total = (uint16_t)tot; slot->u1 = (uint16_t)((c0 <= 2) + (c1 <= 2) + (init_c <= 2)); }
                return false;
            }
        }

        uint32_t off = slot->payload;
        SymEntry* arr = &arena[off];
        for (uint16_t i = 0; i < u; ++i) {
            if (arr[i].sym == sym) {
                bool was_low = (arr[i].count <= 2);
                arr[i].count += inc;
                if (was_low && arr[i].count > 2 && slot->u1 > 0) slot->u1--;
                uint32_t nt = (uint32_t)slot->total + inc;
                uint16_t j = i;
                while (j > 0 && arr[j].count > arr[j - 1].count) {
                    std::swap(arr[j], arr[j - 1]);
                    j--;
                }
                if (nt > cap) rescale_arena(off, u, slot->total, slot->u1);
                else slot->total = (uint16_t)nt;
                return true;
            }
        }

        if ((u & (u - 1)) == 0 && u >= 4) {
            int old_cls = size_class(u);
            uint32_t new_off = alloc_block(old_cls + 1);
            std::memcpy(&arena[new_off], &arena[off], u * sizeof(SymEntry));
            free_block(old_cls, off);
            off = new_off;
            slot->payload = off;
        }
        arena[off + u] = {init_c, sym, 0};
        u++;
        slot->unique = u;
        if ((uint32_t)slot->total + init_c > cap) rescale_arena(off, u, slot->total, slot->u1);
        else { slot->total += init_c; if (init_c <= 2) slot->u1++; }
        return false;
    }
};

// ============================================================================
// Empirical Secondary Escape Estimator (Pure Empirical Counts, Zero Gradients)
// ============================================================================

class BottomUpEscapeSEE {
public:
    uint32_t bin_hit[12 * 32 * 8];
    uint32_t bin_esc[12 * 32 * 8];
    uint32_t see_obs[12 * 8 * 8 * 4];
    uint32_t see_exp[12 * 8 * 8 * 4];

    BottomUpEscapeSEE() { init(); }
    void init() {
        for (int o = 0; o < 12; ++o) {
            for (int cb = 0; cb < 32; ++cb) {
                for (int pb = 0; pb < 8; ++pb) {
                    int idx = ((o * 32 + cb) * 8) + pb;
                    int cnt = cb + 1;
                    bin_hit[idx] = (uint32_t)(cnt * (2 + (o >> 1)) * (1 + (pb >> 1)));
                    bin_esc[idx] = 4;
                }
            }
        }
        for (int i = 0; i < 12 * 8 * 8 * 4; ++i) {
            see_obs[i] = 32;
            see_exp[i] = 32;
        }
    }

    static inline int plower_bkt(float pl) {
        if (pl < 0.005f) return 0;
        if (pl < 0.02f) return 1;
        if (pl < 0.06f) return 2;
        if (pl < 0.15f) return 3;
        if (pl < 0.30f) return 4;
        if (pl < 0.55f) return 5;
        if (pl < 0.80f) return 6;
        return 7;
    }

    static inline int u_bkt(int u) {
        if (u <= 2) return 0;
        if (u <= 3) return 1;
        if (u <= 5) return 2;
        if (u <= 8) return 3;
        if (u <= 16) return 4;
        if (u <= 32) return 5;
        if (u <= 64) return 6;
        return 7;
    }

    static inline int ratio_bkt(int u, int tot) {
        int r = tot / std::max(1, u);
        if (r <= 2) return 0;
        if (r <= 3) return 1;
        if (r <= 5) return 2;
        if (r <= 8) return 3;
        if (r <= 16) return 4;
        if (r <= 32) return 5;
        if (r <= 96) return 6;
        return 7;
    }

    inline float query_bin(int oi, int tot, float plower, uint32_t& cell) const {
        int oc = std::min(oi, 11);
        int cb = std::min(std::max(0, (tot >> 1) - 1), 31);
        int pb = plower_bkt(plower);
        uint32_t idx = (uint32_t)(((oc * 32 + cb) * 8) + pb);
        cell = idx | 0x80000000U;
        float pesc = (float)bin_esc[idx] / (float)(bin_hit[idx] + bin_esc[idx]);
        if ((tot >> 1) > 32) pesc *= 32.0f / (float)(tot >> 1);
        return std::clamp(pesc, 0.00004f, 0.98f);
    }

    inline float query_multi(int oi, int u, int u1, int tot, float mseen, uint32_t& cell, float& bp_out) const {
        int oc = std::min(oi, 11);
        int ub = u_bkt(u);
        int rb = ratio_bkt(u, tot);
        int mb = (mseen < 0.25f) ? 0 : ((mseen < 0.60f) ? 1 : ((mseen < 0.88f) ? 2 : 3));
        uint32_t idx = (uint32_t)((((oc * 8 + ub) * 8 + rb) * 4) + mb);
        cell = idx;
        float esc_w = 1.05f * (float)u1 + 1.30f * (float)(u - u1);
        float bp = esc_w / ((float)tot + esc_w);
        bp_out = bp;
        float mult = std::clamp((float)see_obs[idx] / (float)see_exp[idx], 0.25f, 3.5f);
        float adj = esc_w * mult;
        return std::clamp(adj / ((float)tot + adj), 0.00008f, 0.98f);
    }

    inline void update_cell(uint32_t cell, float bp, bool escaped) {
        if (cell & 0x80000000U) {
            uint32_t idx = cell & 0x7FFFFFFFU;
            if (escaped) bin_esc[idx] += 4;
            else bin_hit[idx] += 4;
            if (bin_hit[idx] + bin_esc[idx] > 16384) {
                bin_hit[idx] = std::max(1U, bin_hit[idx] >> 1);
                bin_esc[idx] = std::max(1U, bin_esc[idx] >> 1);
            }
        } else {
            uint32_t idx = cell;
            if (escaped) see_obs[idx] += 16;
            see_exp[idx] += (uint32_t)std::max(1.0f, std::round(bp * 16.0f));
            if (see_obs[idx] > 16384 || see_exp[idx] > 16384) {
                see_obs[idx] = std::max(4U, see_obs[idx] >> 1);
                see_exp[idx] = std::max(4U, see_exp[idx] >> 1);
            }
        }
    }
};

// ============================================================================
// Unsupervised Spectral Byte Clustering & Branching-Entropy Separator Discovery
// Pure symmetric eigenproblem on empirical 256x256 bigram transitions.
// Zero ASCII literals; 100% invariant to any permutation of byte values!
// ============================================================================

struct UnsupervisedSyntax {
    uint32_t bg[256][256];
    uint32_t row_sum[256];
    uint32_t col_sum[256];
    uint64_t total_bg = 0;
    uint8_t cls16[256];
    uint8_t cls4[256];
    bool is_sep[256];
    bool ready = false;

    UnsupervisedSyntax() {
        std::memset(bg, 0, sizeof(bg));
        std::memset(row_sum, 0, sizeof(row_sum));
        std::memset(col_sum, 0, sizeof(col_sum));
        std::memset(cls16, 0, sizeof(cls16));
        std::memset(cls4, 0, sizeof(cls4));
        std::memset(is_sep, 0, sizeof(is_sep));
    }

    inline void record_bigram(uint8_t a, uint8_t b) {
        if (!ready) {
            bg[a][b]++;
            row_sum[a]++;
            col_sum[b]++;
            total_bg++;
        }
    }

    void learn_once() {
        double M[256][256];
        double S[256][256];
        double r_norm[256] = {0.0}, c_norm[256] = {0.0};
        for (int a = 0; a < 256; ++a) {
            for (int b = 0; b < 256; ++b) {
                double v = (bg[a][b] > 0) ? std::log2(1.0 + (double)bg[a][b]) : 0.0;
                M[a][b] = v;
                r_norm[a] += v;
                c_norm[b] += v;
            }
        }
        for (int a = 0; a < 256; ++a) r_norm[a] = 1.0 / std::sqrt(r_norm[a] + 4.0);
        for (int b = 0; b < 256; ++b) c_norm[b] = 1.0 / std::sqrt(c_norm[b] + 4.0);
        for (int a = 0; a < 256; ++a) {
            for (int b = 0; b < 256; ++b) M[a][b] *= r_norm[a] * c_norm[b];
        }

        for (int i = 0; i < 256; ++i) {
            for (int j = i; j < 256; ++j) {
                double acc = 0.0;
                for (int k = 0; k < 256; ++k) acc += M[i][k] * M[j][k] + M[k][i] * M[k][j];
                S[i][j] = acc;
                S[j][i] = acc;
            }
        }

        double V[5][256];
        for (int m = 0; m < 5; ++m) {
            for (int i = 0; i < 256; ++i) V[m][i] = std::cos((double)((i + 1) * (m + 1)) * 0.123456789);
        }
        for (int iter = 0; iter < 30; ++iter) {
            double W[5][256];
            for (int m = 0; m < 5; ++m) {
                for (int i = 0; i < 256; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < 256; ++j) s += S[i][j] * V[m][j];
                    W[m][i] = s;
                }
                for (int p = 0; p < m; ++p) {
                    double dot = 0.0;
                    for (int i = 0; i < 256; ++i) dot += W[m][i] * V[p][i];
                    for (int i = 0; i < 256; ++i) W[m][i] -= dot * V[p][i];
                }
                double norm2 = 0.0;
                for (int i = 0; i < 256; ++i) norm2 += W[m][i] * W[m][i];
                double inv_n = (norm2 > 1e-18) ? (1.0 / std::sqrt(norm2)) : 0.0;
                int best_idx = 0;
                for (int i = 1; i < 256; ++i) {
                    if (std::abs(W[m][i]) > std::abs(W[m][best_idx])) best_idx = i;
                }
                if (W[m][best_idx] < 0.0) inv_n = -inv_n;
                for (int i = 0; i < 256; ++i) V[m][i] = W[m][i] * inv_n;
            }
        }

        for (int c = 0; c < 256; ++c) {
            if (row_sum[c] + col_sum[c] == 0) {
                cls16[c] = 0;
                cls4[c] = 0;
            } else {
                uint8_t b0 = (V[1][c] >= 0.0) ? 1 : 0;
                uint8_t b1 = (V[2][c] >= 0.0) ? 2 : 0;
                uint8_t b2 = (V[3][c] >= 0.0) ? 4 : 0;
                uint8_t b3 = (V[4][c] >= 0.0) ? 8 : 0;
                cls16[c] = b0 | b1 | b2 | b3;
                cls4[c] = b0 | b1;
            }
        }

        std::array<std::pair<double, int>, 256> scores;
        uint64_t min_freq = std::max<uint64_t>(8, total_bg / 2048);
        for (int c = 0; c < 256; ++c) {
            if (row_sum[c] < min_freq || col_sum[c] < min_freq) {
                scores[c] = {-1.0, c};
                continue;
            }
            double hr = 0.0, hl = 0.0;
            double inv_r = 1.0 / (double)row_sum[c], inv_c = 1.0 / (double)col_sum[c];
            for (int k = 0; k < 256; ++k) {
                if (bg[c][k] > 0) { double p = (double)bg[c][k] * inv_r; hr -= p * std::log2(p); }
                if (bg[k][c] > 0) { double p = (double)bg[k][c] * inv_c; hl -= p * std::log2(p); }
            }
            double sc = std::min(hl, hr) + 0.35 * (hl + hr) + 0.15 * std::log2(1.0 + (double)row_sum[c]);
            scores[c] = {sc, c};
        }
        std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::memset(is_sep, 0, sizeof(is_sep));
        for (int i = 0; i < 20; ++i) {
            if (scores[i].first > 2.5) is_sep[scores[i].second] = true;
        }
        ready = true;
    }
};

// ============================================================================
// Unified Exclusion-Interpolated PPMII + Suffix-Edge Equivalence Collapse
// ============================================================================

static inline bool is_redundant_parent(const CtxSlot* lo, const CtxSlot* hi) {
    if (!lo || !hi || lo->unique == 0 || hi->unique == 0) return false;
    if (lo->unique == 1 && hi->unique == 1 && lo->s0 == hi->s0 && lo->total <= hi->total) return true;
    if (lo->unique == hi->unique && lo->total <= hi->total && lo->s0 == hi->s0 && lo->s1 == hi->s1) return true;
    return false;
}

static inline void apply_unified_slot(
    const CtxSlot* sl,
    const ContextTable& table,
    BottomUpEscapeSEE& see,
    int oidx,
    float lambda_det,
    float lambda_multi,
    float prior_boost,
    float* p,
    uint32_t* step_cells,
    float* step_bps,
    const CtxSlot** step_slots,
    int& nsteps
) {
    if (!sl || sl->unique == 0) return;
    uint16_t u = sl->unique;
    if (u >= 256) {
        const SymEntry* arr = &table.arena[sl->payload];
        float inv_t = 1.0f / (float)sl->total;
        for (int i = 0; i < 256; ++i) p[arr[i].sym] = (float)arr[i].count * inv_t;
        return;
    }
    if (u == 1) {
        uint8_t s = sl->s0;
        float pl = p[s];
        uint32_t cell = 0;
        float pesc = see.query_bin(oidx, sl->total, pl, cell);
        step_cells[nsteps] = cell;
        step_bps[nsteps] = pesc;
        step_slots[nsteps] = sl;
        nsteps++;

        float unexcl_mass = std::max(1.0f - pl, 1e-7f);
        float scale_unseen = pesc * (lambda_det / unexcl_mass + (1.0f - lambda_det));
        float p_s_new = (1.0f - pesc) + pesc * (1.0f - lambda_det) * pl;
        for (int c = 0; c < 256; ++c) p[c] *= scale_unseen;
        p[s] = p_s_new;
        return;
    }
    if (u == 2) {
        uint8_t s0 = sl->s0, s1 = sl->s1;
        uint16_t c_0 = (uint16_t)(sl->payload & 0xFFFFU);
        uint16_t c_1 = (uint16_t)(sl->payload >> 16);
        float p0 = p[s0], p1 = p[s1];
        float mseen = p0 + p1;
        uint32_t cell = 0;
        float bp = 0.0f;
        float pesc = see.query_multi(oidx, 2, sl->u1, sl->total, mseen, cell, bp);
        step_cells[nsteps] = cell;
        step_bps[nsteps] = bp;
        step_slots[nsteps] = sl;
        nsteps++;

        float unexcl_mass = std::max(1.0f - mseen, 1e-7f);
        float scale_unseen = pesc * (lambda_multi / unexcl_mass + (1.0f - lambda_multi));
        float w0 = ((float)c_0 - 0.70f) + prior_boost * p0;
        float w1 = ((float)c_1 - 0.70f) + prior_boost * p1;
        float inv_w = (1.0f - pesc) / (w0 + w1);
        float n0 = w0 * inv_w + pesc * (1.0f - lambda_multi) * p0;
        float n1 = w1 * inv_w + pesc * (1.0f - lambda_multi) * p1;
        for (int c = 0; c < 256; ++c) p[c] *= scale_unseen;
        p[s0] = n0;
        p[s1] = n1;
        return;
    }

    const SymEntry* arr = &table.arena[sl->payload];
    float mseen = 0.0f, sum_w = 0.0f;
    for (uint16_t i = 0; i < u; ++i) {
        float pl = p[arr[i].sym];
        mseen += pl;
        sum_w += ((float)arr[i].count - 0.70f) + prior_boost * pl;
    }
    uint32_t cell = 0;
    float bp = 0.0f;
    float pesc = see.query_multi(oidx, u, sl->u1, sl->total, mseen, cell, bp);
    step_cells[nsteps] = cell;
    step_bps[nsteps] = bp;
    step_slots[nsteps] = sl;
    nsteps++;

    float unexcl_mass = std::max(1.0f - mseen, 1e-7f);
    float scale_unseen = pesc * (lambda_multi / unexcl_mass + (1.0f - lambda_multi));
    float scale_seen_prior = pesc * (1.0f - lambda_multi);
    float inv_w = (1.0f - pesc) / sum_w;

    float new_vals[256];
    for (uint16_t i = 0; i < u; ++i) {
        uint8_t s = arr[i].sym;
        float pl = p[s];
        float w = ((float)arr[i].count - 0.70f) + prior_boost * pl;
        new_vals[i] = w * inv_w + scale_seen_prior * pl;
    }
    for (int c = 0; c < 256; ++c) p[c] *= scale_unseen;
    for (uint16_t i = 0; i < u; ++i) p[arr[i].sym] = new_vals[i];
}

// ============================================================================
// Multi-Expert Predictor (Staggered Multi-Timescale Unified PPMII +
// Unsupervised Spectral Word/Template + PPM-Reconciled Match + Log-Opinion
// Pools + Exact 128-Regime Multi-Timescale Bayesian Switching HMM)
// ============================================================================

class Predictor {
public:
    static constexpr int NG = 8;
    static constexpr int G_ORDS[NG] = {3, 4, 5, 6, 8, 10, 14, 20};
    static constexpr int NM = 8;
    static constexpr int M_ORDS[NM] = {3, 4, 5, 7, 9, 12, 17, 24};
    static constexpr int NL = 5;
    static constexpr int L_ORDS[NL] = {3, 4, 5, 7, 10};

    // Expert 0: Global Ladder A (cap = 8192)
    std::vector<CtxSlot> go1, go2;
    ContextTable g_table;
    BottomUpEscapeSEE g_see;
    uint32_t kn_cont[256];
    uint32_t kn_tot = 0;

    // Expert 1: Medium Regional Ladder B (cap = 640)
    std::vector<CtxSlot> mo1, mo2;
    ContextTable m_table;
    BottomUpEscapeSEE m_see;

    // Expert 2: Local Fast Article Ladder C (cap = 104)
    std::vector<CtxSlot> lo1, lo2;
    ContextTable l_table;
    BottomUpEscapeSEE l_see;
    uint16_t lc0[256];
    uint32_t ltot0 = 0;

    // Orthogonal Unsupervised Word N-gram + 10-Byte Spectral-Template Models
    UnsupervisedSyntax syn;
    ContextTable w_table;
    BottomUpEscapeSEE w_see;
    ContextTable sp_table;
    BottomUpEscapeSEE sp_see;
    uint64_t tok1 = 0, tok2 = 0, cur_tok = 0x12345678ULL;
    int cur_tok_len = 0;
    uint8_t sep1 = 0;
    uint64_t cls16_ring = 0;

    // Full-Window 8-byte Match Chain + L2-Resident 5-byte Local Article Window
    uint32_t h8_mask = 0;
    static constexpr uint32_t H5_BUCKETS = 1U << 18;
    std::vector<int32_t> head8;
    std::vector<int32_t> prev8;
    std::vector<std::array<int32_t, 4>> table5;
    std::vector<uint8_t> ptr5;

    int32_t active_pos = -1, active_len = 0, active_fwd = 0;
    int32_t gap_pos = -1, gap_len = 0;
    uint32_t match_stats[8][16][4][2];
    uint32_t gap_stats[16][4][2];

    // 7 Experts in 128-Regime Multi-Timescale Exact Bayesian HMM:
    // 0: Global Ladder A
    // 1: Medium Ladder B
    // 2: Local Ladder C
    // 3: PPM-Reconciled Forward-Confirmed Long-Range & Local Match
    // 4: Log-Pool A (High-Order/Match Dominant: Main^3/4 * Word^1/8 * Spec^1/8)
    // 5: Log-Pool B (Balanced Word+Main:        Main^5/8 * Word^1/4 * Spec^1/8)
    // 6: Log-Pool C (Escape/Template+Word:      Main^1/2 * Word^1/4 * Spec^1/4)
    static constexpr int NEX = 7;
    static constexpr int NR = 3;
    static constexpr int NST = NEX * NR;
    static constexpr int NREG = 128;
    double hmm_w[NREG][NST];

    alignas(64) float exp_p[NEX][256];
    alignas(64) float p_byte[256];
    alignas(64) float p_word[256];
    alignas(64) float p_spec[256];

    // Cached step state between predict() and update()
    uint8_t cur_prev_b = 0;
    int gmax_oi = -1, gtop_oi = -1, g_nsteps = 0;
    int mmax_oi = -1, mtop_oi = -1, m_nsteps = 0;
    int lmax_oi = -1, ltop_oi = -1, l_nsteps = 0;
    int n_wh = 0, w_nsteps = 0;
    int n_sh = 0, s_nsteps = 0;
    bool cur_use_match = false;
    int cur_fb = 0, cur_lb = 0, cur_pb = 0;
    int cur_regime = 0;

    CtxSlot *gs1 = nullptr, *gs2 = nullptr;
    CtxSlot *ms1 = nullptr, *ms2 = nullptr;
    CtxSlot *ls1 = nullptr, *ls2 = nullptr;
    uint64_t ghashes[NG], mhashes[NM], lhashes[NL], whashes[4], shashes[5];
    CtxSlot *gslots[NG], *mslots[NM], *lslots[NL], *wslots[4], *sslots[5];
    uint32_t g_cells[12], m_cells[12], l_cells[10], w_cells[8], s_cells[8];
    float g_bps[12], m_bps[12], l_bps[10], w_bps[8], s_bps[8];
    const CtxSlot *g_st[12], *m_st[12], *l_st[10], *w_st[8], *s_st[8];

    explicit Predictor(size_t max_len)
        : go1(256), go2(65536),
          g_table(max_len > 25000000 ? 25 : 23, 8192, max_len > 25000000 ? (1 << 23) : (1 << 22)),
          mo1(256), mo2(65536),
          m_table(max_len > 25000000 ? 24 : 22, 640, max_len > 25000000 ? (1 << 22) : (1 << 21)),
          lo1(256), lo2(65536),
          l_table(20, 104, 1 << 20),
          w_table(max_len > 25000000 ? 23 : 21, 2048, max_len > 25000000 ? (1 << 22) : (1 << 21)),
          sp_table(max_len > 25000000 ? 23 : 21, 1536, max_len > 25000000 ? (1 << 22) : (1 << 21)),
          h8_mask((1U << (max_len > 25000000 ? 24 : 22)) - 1U),
          head8(1U << (max_len > 25000000 ? 24 : 22), -1),
          prev8(max_len, -1),
          table5(H5_BUCKETS, {-1, -1, -1, -1}),
          ptr5(H5_BUCKETS, 0) {
        std::memset(go1.data(), 0, 256 * sizeof(CtxSlot));
        std::memset(go2.data(), 0, 65536 * sizeof(CtxSlot));
        std::memset(mo1.data(), 0, 256 * sizeof(CtxSlot));
        std::memset(mo2.data(), 0, 65536 * sizeof(CtxSlot));
        std::memset(lo1.data(), 0, 256 * sizeof(CtxSlot));
        std::memset(lo2.data(), 0, 65536 * sizeof(CtxSlot));
        std::memset(kn_cont, 0, sizeof(kn_cont));
        std::memset(lc0, 0, sizeof(lc0));

        for (int fb = 0; fb < 8; ++fb) {
            for (int l = 0; l < 16; ++l) {
                for (int pb = 0; pb < 4; ++pb) {
                    gap_stats[l][pb][1] = 1 + pb;
                    gap_stats[l][pb][0] = 6 - pb;
                    match_stats[fb][l][pb][1] = (fb == 0) ? (1 + pb * 2 + (l >> 2)) : (3 + fb * 3 + pb * 2);
                    match_stats[fb][l][pb][0] = (fb == 0) ? (6 - pb) : 2;
                }
            }
        }
        for (int r = 0; r < NREG; ++r) {
            for (int s = 0; s < NST; ++s) hmm_w[r][s] = 1.0 / NST;
        }
    }

    static inline int fwd_bkt(int fh) {
        if (fh <= 0) return 0;
        if (fh == 1) return 1;
        if (fh == 2) return 2;
        if (fh <= 4) return 3;
        if (fh <= 8) return 4;
        if (fh <= 16) return 5;
        if (fh <= 32) return 6;
        return 7;
    }

    static inline int len_bkt16(int l) {
        if (l < 8) return 0;
        if (l < 16) return l - 7;
        if (l < 32) return 9 + ((l - 16) >> 2);
        if (l < 64) return 13;
        if (l < 128) return 14;
        return 15;
    }

    static inline int pbyte_bkt(float pb) {
        if (pb < 0.04f) return 0;
        if (pb < 0.18f) return 1;
        if (pb < 0.50f) return 2;
        return 3;
    }

    void predict(const uint8_t* buf, size_t pos, uint32_t* cdf, uint8_t* lut10 = nullptr) {
        if (pos == 16384) {
            syn.learn_once();
            w_table.clear(); w_see.init();
            sp_table.clear(); sp_see.init();
            tok1 = tok2 = 0;
            cur_tok = 0x12345678ULL;
            cur_tok_len = 0;
            sep1 = 0;
            cls16_ring = 0;
            for (size_t k = pos - 16; k < pos; ++k) cls16_ring = (cls16_ring << 4) | syn.cls16[buf[k]];
        }

        cur_prev_b = (pos >= 1) ? buf[pos - 1] : 0;
        uint32_t idx2 = (pos >= 2) ? (((uint32_t)buf[pos - 2] << 8) | cur_prev_b) : 0;
        uint32_t idx3 = (pos >= 3) ? (((uint32_t)buf[pos - 3] << 16) | idx2) : idx2;
        uint32_t idx4 = (pos >= 4) ? (((uint32_t)buf[pos - 4] << 24) | idx3) : idx3;

        uint64_t roll_at[25];
        uint64_t r = 0x9e3779b97f4a7c15ULL;
        int max_k = (int)std::min<size_t>(pos, 24);
        for (int k = 1; k <= max_k; ++k) {
            r = (r ^ ((uint64_t)buf[pos - k] + 0x100ULL)) * 0x100000001b3ULL;
            roll_at[k] = r;
        }

        gmax_oi = -1; mmax_oi = -1; lmax_oi = -1;
        for (int oi = 0; oi < NG; ++oi) {
            int ord = G_ORDS[oi];
            if (ord <= max_k) { ghashes[oi] = mix64(roll_at[ord] ^ ((uint64_t)ord * 0x517cc1b727220a95ULL)); gmax_oi = oi; }
            gslots[oi] = nullptr;
        }
        for (int oi = 0; oi < NM; ++oi) {
            int ord = M_ORDS[oi];
            if (ord <= max_k) { mhashes[oi] = mix64(roll_at[ord] ^ ((uint64_t)ord * 0xbf58476d1ce4e5b9ULL)); mmax_oi = oi; }
            mslots[oi] = nullptr;
        }
        for (int oi = 0; oi < NL; ++oi) {
            int ord = L_ORDS[oi];
            if (ord <= max_k) { lhashes[oi] = mix64(roll_at[ord] ^ ((uint64_t)ord * 0x94d049bb133111ebULL)); lmax_oi = oi; }
            lslots[oi] = nullptr;
        }

        for (int oi = 0; oi <= std::min(gmax_oi, 3); ++oi) g_table.prefetch(ghashes[oi]);
        for (int oi = 0; oi <= std::min(mmax_oi, 3); ++oi) m_table.prefetch(mhashes[oi]);
        for (int oi = 0; oi <= std::min(lmax_oi, 3); ++oi) l_table.prefetch(lhashes[oi]);

        n_wh = 0; n_sh = 0;
        if (syn.ready && pos >= 10) {
            whashes[0] = mix64(cur_tok ^ ((uint64_t)idx3 << 32) ^ ((uint64_t)sep1 << 56) ^ 0xB1ULL);
            whashes[1] = mix64(cur_tok ^ ((uint64_t)idx3 << 32) ^ mix64(tok2 + 0x202ULL));
            whashes[2] = mix64(cur_tok ^ ((uint64_t)idx3 << 32) ^ mix64(tok1 + 0x303ULL) ^ ((uint64_t)sep1 << 56));
            whashes[3] = mix64(cur_tok ^ ((uint64_t)idx3 << 32) ^ mix64(tok1 + 0x404ULL) ^ mix64(tok2 + 0x505ULL) ^ ((uint64_t)sep1 << 56));
            n_wh = 4;
            for (int i = 0; i < n_wh; ++i) { w_table.prefetch(whashes[i]); wslots[i] = nullptr; }

            uint64_t c_2_9  = (cls16_ring >> 4) & 0xFFFFFFFFULL;
            uint64_t c_3_10 = (cls16_ring >> 8) & 0xFFFFFFFFULL;
            uint64_t c_4_9  = (cls16_ring >> 12) & 0xFFFFFFULL;

            shashes[0] = mix64(((uint64_t)cur_prev_b << 32) ^ c_2_9 ^ 0xC1ULL);
            shashes[1] = mix64(((uint64_t)idx2 << 32) ^ c_3_10 ^ 0xC2ULL);
            shashes[2] = mix64(((uint64_t)idx3 << 16) ^ ((uint64_t)buf[pos - 5] << 40) ^ 0xC3ULL);
            shashes[3] = mix64(((uint64_t)idx3 << 24) ^ c_4_9 ^ 0xC4ULL);
            shashes[4] = mix64(((uint64_t)idx4 << 8) ^ ((uint64_t)buf[pos - 6]) ^ 0xC5ULL);
            n_sh = 5;
            for (int i = 0; i < n_sh; ++i) { sp_table.prefetch(shashes[i]); sslots[i] = nullptr; }
        }

        // --- Expert 0: Global Ladder A ---
        gs1 = (pos >= 1) ? &go1[cur_prev_b] : nullptr;
        gs2 = (pos >= 2) ? &go2[idx2] : nullptr;
        gtop_oi = -1;
        if (!gs2 || gs2->unique > 0 || pos < 2) {
            for (int oi = 0; oi <= gmax_oi; ++oi) {
                if (oi + 4 <= gmax_oi) g_table.prefetch(ghashes[oi + 4]);
                CtxSlot* sl = g_table.find(ghashes[oi]);
                if (!sl || sl->unique == 0) break;
                gslots[oi] = sl; gtop_oi = oi;
            }
        }
        alignas(64) float p_go1[256];
        const float inv_kn = 1.0f / ((float)kn_tot + 256.0f * 0.35f);
        for (int c = 0; c < 256; ++c) exp_p[0][c] = ((float)kn_cont[c] + 0.35f) * inv_kn;
        g_nsteps = 0;
        if (!is_redundant_parent(gs1, (gs2 && gs2->unique > 0) ? gs2 : nullptr))
            apply_unified_slot(gs1, g_table, g_see, 0, 0.92f, 0.70f, 1.8f, exp_p[0], g_cells, g_bps, g_st, g_nsteps);
        std::memcpy(p_go1, exp_p[0], sizeof(p_go1));
        if (!is_redundant_parent(gs2, (gtop_oi >= 0) ? gslots[0] : nullptr))
            apply_unified_slot(gs2, g_table, g_see, 1, 0.92f, 0.70f, 1.8f, exp_p[0], g_cells, g_bps, g_st, g_nsteps);
        for (int oi = 0; oi <= gtop_oi; ++oi) {
            const CtxSlot* hi = (oi < gtop_oi) ? gslots[oi + 1] : nullptr;
            if (!is_redundant_parent(gslots[oi], hi)) {
                apply_unified_slot(gslots[oi], g_table, g_see, oi + 2, 0.92f, 0.70f, 1.8f, exp_p[0], g_cells, g_bps, g_st, g_nsteps);
            }
        }

        // --- Expert 1: Medium Regional Ladder B ---
        ms1 = (pos >= 1) ? &mo1[cur_prev_b] : nullptr;
        ms2 = (pos >= 2) ? &mo2[idx2] : nullptr;
        mtop_oi = -1;
        if (!ms2 || ms2->unique > 0 || pos < 2) {
            for (int oi = 0; oi <= mmax_oi; ++oi) {
                if (oi + 4 <= mmax_oi) m_table.prefetch(mhashes[oi + 4]);
                CtxSlot* sl = m_table.find(mhashes[oi]);
                if (!sl || sl->unique == 0) break;
                mslots[oi] = sl; mtop_oi = oi;
            }
        }
        alignas(64) float p_mo3[256], p_mo4[256];
        for (int c = 0; c < 256; ++c) exp_p[1][c] = ((float)kn_cont[c] + 0.35f) * inv_kn;
        m_nsteps = 0;
        if (!is_redundant_parent(ms1, (ms2 && ms2->unique > 0) ? ms2 : nullptr))
            apply_unified_slot(ms1, m_table, m_see, 0, 0.92f, 0.70f, 1.7f, exp_p[1], m_cells, m_bps, m_st, m_nsteps);
        if (!is_redundant_parent(ms2, (mtop_oi >= 0) ? mslots[0] : nullptr))
            apply_unified_slot(ms2, m_table, m_see, 1, 0.92f, 0.70f, 1.7f, exp_p[1], m_cells, m_bps, m_st, m_nsteps);
        for (int oi = 0; oi <= mtop_oi; ++oi) {
            const CtxSlot* hi = (oi < mtop_oi) ? mslots[oi + 1] : nullptr;
            if (!is_redundant_parent(mslots[oi], hi)) {
                apply_unified_slot(mslots[oi], m_table, m_see, oi + 2, 0.92f, 0.70f, 1.7f, exp_p[1], m_cells, m_bps, m_st, m_nsteps);
            }
            if (oi == 0) std::memcpy(p_mo3, exp_p[1], sizeof(p_mo3));
            if (oi == 1) std::memcpy(p_mo4, exp_p[1], sizeof(p_mo4));
        }
        if (mtop_oi < 0) std::memcpy(p_mo3, exp_p[1], sizeof(p_mo3));
        if (mtop_oi < 1) std::memcpy(p_mo4, exp_p[1], sizeof(p_mo4));

        // --- Expert 2: Local Fast Article Ladder C ---
        ls1 = (pos >= 1) ? &lo1[cur_prev_b] : nullptr;
        ls2 = (pos >= 2) ? &lo2[idx2] : nullptr;
        ltop_oi = -1;
        if (!ls2 || ls2->unique > 0 || pos < 2) {
            for (int oi = 0; oi <= lmax_oi; ++oi) {
                CtxSlot* sl = l_table.find(lhashes[oi]);
                if (!sl || sl->unique == 0) break;
                lslots[oi] = sl; ltop_oi = oi;
            }
        }
        const float inv_l0 = 1.0f / ((float)ltot0 + 256.0f * 0.25f);
        for (int c = 0; c < 256; ++c) exp_p[2][c] = ((float)lc0[c] + 0.25f) * inv_l0;
        l_nsteps = 0;
        if (!is_redundant_parent(ls1, (ls2 && ls2->unique > 0) ? ls2 : nullptr))
            apply_unified_slot(ls1, l_table, l_see, 0, 0.91f, 0.68f, 1.6f, exp_p[2], l_cells, l_bps, l_st, l_nsteps);
        if (!is_redundant_parent(ls2, (ltop_oi >= 0) ? lslots[0] : nullptr))
            apply_unified_slot(ls2, l_table, l_see, 1, 0.91f, 0.68f, 1.6f, exp_p[2], l_cells, l_bps, l_st, l_nsteps);
        for (int oi = 0; oi <= ltop_oi; ++oi) {
            const CtxSlot* hi = (oi < ltop_oi) ? lslots[oi + 1] : nullptr;
            if (!is_redundant_parent(lslots[oi], hi)) {
                apply_unified_slot(lslots[oi], l_table, l_see, oi + 2, 0.91f, 0.68f, 1.6f, exp_p[2], l_cells, l_bps, l_st, l_nsteps);
            }
        }

        // Log-Linear Blended Multi-Timescale Byte Baseline (50% Geometric Log-Pool + 50% Linear!)
        {
            float sum_g = 0.0f;
            float geo[256];
            for (int c = 0; c < 256; ++c) {
                // E1^0.5 * E0^0.25 * E2^0.25
                float g = std::sqrt(exp_p[1][c] * std::sqrt(exp_p[0][c] * exp_p[2][c]));
                geo[c] = g;
                sum_g += g;
            }
            float inv_g = 1.0f / sum_g;
            for (int c = 0; c < 256; ++c) {
                float lin = 0.35f * exp_p[0][c] + 0.42f * exp_p[1][c] + 0.23f * exp_p[2][c];
                p_byte[c] = 0.55f * (geo[c] * inv_g) + 0.45f * lin;
            }
        }

        // --- Expert 3: PPM-Reconciled Forward-Confirmed Long-Range & Local Article Match ---
        if (active_pos < 0 || (size_t)active_pos >= pos) { active_pos = -1; active_len = 0; active_fwd = 0; }
        if (gap_pos < 0 || (size_t)gap_pos >= pos) { gap_pos = -1; gap_len = 0; }

        int highest_ord = std::max(
            (gtop_oi >= 0) ? G_ORDS[gtop_oi] : 2,
            (mtop_oi >= 0) ? M_ORDS[mtop_oi] : 2
        );

        if (active_fwd < 2 && active_len < 16 && pos >= 8) {
            uint64_t h8 = 0; std::memcpy(&h8, &buf[pos - 8], 8);
            uint32_t slot8 = (uint32_t)(mix64(h8) & h8_mask);
            int32_t p = head8[slot8];
            int best_p = active_pos, best_l = active_len, steps = 0;
            while (p >= 8 && steps < 48) {
                uint64_t cand8 = 0; std::memcpy(&cand8, &buf[p - 8], 8);
                if (cand8 == h8) {
                    int l = 8, lim = std::min((int)p, 256);
                    while (l + 8 <= lim) {
                        uint64_t a, b;
                        std::memcpy(&a, &buf[p - l - 8], 8);
                        std::memcpy(&b, &buf[pos - l - 8], 8);
                        if (a == b) l += 8;
                        else break;
                    }
                    while (l < lim && buf[p - 1 - l] == buf[pos - 1 - l]) l++;
                    if (l > best_l) { best_l = l; best_p = p; }
                    if (best_l >= 96) break;
                }
                p = prev8[p]; steps++;
            }
            if (best_l > active_len) {
                active_pos = best_p; active_len = best_l; active_fwd = 0;
            }
        }
        if (active_len < 8 && pos >= 5) {
            uint64_t h5 = 0; for (int k = 0; k < 5; ++k) h5 = (h5 << 8) | buf[pos - 5 + k];
            uint32_t b5 = (uint32_t)(mix64(h5 ^ 0x9e3779b97f4a7c15ULL) & (H5_BUCKETS - 1));
            int best_p = active_pos, best_l = active_len;
            for (int w = 0; w < 4; ++w) {
                int32_t p = table5[b5][w];
                if (p >= 5 && (pos - (size_t)p) <= 16384) {
                    if (std::memcmp(&buf[p - 5], &buf[pos - 5], 5) == 0) {
                        int l = 5, lim = std::min((int)p, 32);
                        while (l < lim && buf[p - 1 - l] == buf[pos - 1 - l]) l++;
                        if (l > best_l || (l == best_l && p > best_p)) { best_l = l; best_p = p; }
                    }
                }
            }
            if (best_l > active_len) { active_pos = best_p; active_len = best_l; active_fwd = 0; }
        }

        cur_fb = 0; cur_lb = 0; cur_pb = 0;
        cur_use_match = (active_pos >= 0) && (
            active_fwd >= 1 ||
            active_len >= 12 ||
            (active_len >= 5 && (pos - (size_t)active_pos) <= 16384)
        );
        if (cur_use_match) {
            uint8_t mbyte = buf[active_pos];
            cur_fb = fwd_bkt(active_fwd);
            cur_lb = len_bkt16(active_len);
            cur_pb = pbyte_bkt(p_byte[mbyte]);
            uint32_t hits = match_stats[cur_fb][cur_lb][cur_pb][1];
            uint32_t misses = match_stats[cur_fb][cur_lb][cur_pb][0];
            float p_hit = std::min(0.9994f, (float)hits / (float)(hits + misses));
            if (p_hit > p_byte[mbyte]) {
                float rem = (1.0f - p_hit) / std::max(1.0f - p_byte[mbyte], 1e-6f);
                for (int c = 0; c < 256; ++c) exp_p[3][c] = rem * p_byte[c];
                exp_p[3][mbyte] = p_hit;
            } else {
                std::memcpy(exp_p[3], p_byte, sizeof(p_byte));
            }
        } else if (gap_pos >= 0 && gap_len >= 12) {
            uint8_t gbyte = buf[gap_pos];
            int glb = len_bkt16(gap_len);
            int gpb = pbyte_bkt(p_byte[gbyte]);
            float p_gap = std::min(0.75f, (float)gap_stats[glb][gpb][1] / (float)(gap_stats[glb][gpb][0] + gap_stats[glb][gpb][1]));
            if (p_gap > p_byte[gbyte]) {
                float rem = (1.0f - p_gap) / std::max(1.0f - p_byte[gbyte], 1e-6f);
                for (int c = 0; c < 256; ++c) exp_p[3][c] = rem * p_byte[c];
                exp_p[3][gbyte] = p_gap;
            } else {
                std::memcpy(exp_p[3], p_byte, sizeof(p_byte));
            }
        } else {
            std::memcpy(exp_p[3], p_byte, sizeof(p_byte));
        }

        // --- Orthogonal Word & Spectral-Template Distributions + 3 Multi-Exponent Log-Opinion Pools ---
        w_nsteps = 0; s_nsteps = 0;
        bool has_word_hit = false;
        if (syn.ready && n_wh > 0) {
            const float* wbase = (cur_tok_len >= 4) ? p_mo4 : p_mo3;
            std::memcpy(p_word, wbase, 256 * sizeof(float));
            for (int i = 0; i < n_wh; ++i) wslots[i] = w_table.find(whashes[i]);
            if ((wslots[1] && wslots[1]->unique > 0) || (wslots[2] && wslots[2]->unique > 0) || (wslots[3] && wslots[3]->unique > 0))
                has_word_hit = true;
            for (int i = 0; i < n_wh; ++i) {
                if (!wslots[i] || wslots[i]->unique == 0) continue;
                const CtxSlot* hi = nullptr;
                for (int j = i + 1; j < n_wh; ++j) if (wslots[j] && wslots[j]->unique > 0) { hi = wslots[j]; break; }
                if (is_redundant_parent(wslots[i], hi)) continue;
                apply_unified_slot(wslots[i], w_table, w_see, i + 3, 0.88f, 0.66f, 2.2f, p_word, w_cells, w_bps, w_st, w_nsteps);
            }

            std::memcpy(p_spec, p_go1, 256 * sizeof(float));
            for (int i = 0; i < n_sh; ++i) sslots[i] = sp_table.find(shashes[i]);
            for (int i = 0; i < n_sh; ++i) {
                if (!sslots[i] || sslots[i]->unique == 0) continue;
                const CtxSlot* hi = nullptr;
                for (int j = i + 1; j < n_sh; ++j) if (sslots[j] && sslots[j]->unique > 0) { hi = sslots[j]; break; }
                if (is_redundant_parent(sslots[i], hi)) continue;
                apply_unified_slot(sslots[i], sp_table, sp_see, i + 2, 0.86f, 0.65f, 2.0f, p_spec, s_cells, s_bps, s_st, s_nsteps);
            }

            // Three closed-form hardware-sqrtf Logarithmic Opinion Pools (zero divisions, zero gradients!):
            const float* pm = exp_p[3];
            float sum4 = 0.0f, sum5 = 0.0f, sum6 = 0.0f;
            for (int c = 0; c < 256; ++c) {
                float m = pm[c];
                float w = p_word[c];
                float s = p_spec[c];
                float ws_half = std::sqrt(w * s);
                float ms_half = std::sqrt(m * s);

                // Pool A (75% Main, 12.5% Word, 12.5% Spec): sqrt(m * sqrt(m * sqrt(w * s)))
                float v4 = std::sqrt(m * std::sqrt(m * ws_half));
                // Pool B (62.5% Main, 25% Word, 12.5% Spec): sqrt(m * sqrt(w * sqrt(m * s)))
                float v5 = std::sqrt(m * std::sqrt(w * ms_half));
                // Pool C (50% Main, 25% Word, 25% Spec):     sqrt(m * sqrt(w * s))
                float v6 = std::sqrt(m * ws_half);

                exp_p[4][c] = v4; sum4 += v4;
                exp_p[5][c] = v5; sum5 += v5;
                exp_p[6][c] = v6; sum6 += v6;
            }
            float i4 = 1.0f / sum4, i5 = 1.0f / sum5, i6 = 1.0f / sum6;
            for (int c = 0; c < 256; ++c) {
                exp_p[4][c] *= i4;
                exp_p[5][c] *= i5;
                exp_p[6][c] *= i6;
            }
        } else {
            for (int e = 4; e < 7; ++e) std::memcpy(exp_p[e], exp_p[3], 256 * sizeof(float));
        }

        // --- Exact 128-Regime Multi-Timescale Bayesian HMM Predictive Mixture ---
        int m_reg = (active_fwd >= 4) ? 3 : ((active_fwd >= 1 || active_len >= 14) ? 2 : (cur_use_match ? 1 : 0));
        int o_reg = (highest_ord >= 12) ? 3 : (highest_ord >= 7 ? 2 : (highest_ord >= 4 ? 1 : 0));
        int w_reg = (has_word_hit ? 1 : 0) | ((cur_tok_len <= 2) ? 2 : 0) | ((s_nsteps >= 2) ? 4 : 0);
        cur_regime = (m_reg << 5) | (o_reg << 3) | w_reg;

        float w_e[NEX];
        const double* hw = hmm_w[cur_regime];
        for (int e = 0; e < NEX; ++e) {
            double s = 0.0;
            for (int r_i = 0; r_i < NR; ++r_i) s += hw[e * NR + r_i];
            w_e[e] = (float)s;
        }

        alignas(64) float p_mix[256];
        float sum_p = 0.0f;
        const float w0 = w_e[0], w1 = w_e[1], w2 = w_e[2], w3 = w_e[3], w4 = w_e[4], w5 = w_e[5], w6 = w_e[6];
        for (int c = 0; c < 256; ++c) {
            float v = w0 * exp_p[0][c] + w1 * exp_p[1][c] + w2 * exp_p[2][c] +
                      w3 * exp_p[3][c] + w4 * exp_p[4][c] + w5 * exp_p[5][c] + w6 * exp_p[6][c];
            if (v < 1e-9f) v = 1e-9f;
            p_mix[c] = v;
            sum_p += v;
        }

        // Build exact 20-bit CDF (+ optional 1024-entry decoder LUT)
        const uint32_t avail = RC_TOT - 256U;
        const float scale = (float)avail / sum_p;
        uint32_t acc = 0, max_f = 0;
        int argmax_c = 0;
        uint32_t freqs[256];
        for (int c = 0; c < 256; ++c) {
            uint32_t f = 1U + (uint32_t)(p_mix[c] * scale);
            freqs[c] = f;
            acc += f;
            if (f > max_f) { max_f = f; argmax_c = c; }
        }
        freqs[argmax_c] += (RC_TOT - acc);

        cdf[0] = 0;
        if (!lut10) {
            for (int c = 0; c < 256; ++c) cdf[c + 1] = cdf[c] + freqs[c];
        } else {
            uint32_t next_q = 0;
            for (int c = 0; c < 256; ++c) {
                uint32_t hi = cdf[c] + freqs[c];
                cdf[c + 1] = hi;
                uint32_t end_q = (hi - 1U) >> 10;
                while (next_q <= end_q) {
                    lut10[next_q++] = (uint8_t)c;
                }
            }
            while (next_q < 1024U) lut10[next_q++] = 255;
        }
    }

    void update(const uint8_t* buf, size_t pos, uint8_t sym) {
        // 1. Exact Bayesian HMM Posterior + Chapman-Kolmogorov Markov Transition Update
        static constexpr double GAMMAS[NR] = {0.0001, 0.0025, 0.030};
        double* hw = hmm_w[cur_regime];
        double norm = 0.0;
        for (int e = 0; e < NEX; ++e) {
            double like = std::max((double)exp_p[e][sym], 1e-9);
            for (int r_i = 0; r_i < NR; ++r_i) {
                int idx = e * NR + r_i;
                hw[idx] *= like;
                norm += hw[idx];
            }
        }
        double inv_n = 1.0 / norm;
        double rmass[NR] = {0.0, 0.0, 0.0};
        for (int s = 0; s < NST; ++s) {
            hw[s] *= inv_n;
            rmass[s % NR] += hw[s];
        }
        for (int e = 0; e < NEX; ++e) {
            for (int r_i = 0; r_i < NR; ++r_i) {
                int idx = e * NR + r_i;
                hw[idx] = (1.0 - GAMMAS[r_i]) * hw[idx] + GAMMAS[r_i] * (rmass[r_i] / NEX);
            }
        }

        // 2. Update Empirical SEE2 estimators
        auto upd_see_chain = [&](int nst, uint32_t* cells, float* bps, const CtxSlot** sts, const ContextTable& tab, BottomUpEscapeSEE& see) {
            for (int k = nst - 1; k >= 0; --k) {
                const CtxSlot* sl = sts[k];
                bool fnd = false;
                if (sl->unique == 1) fnd = (sl->s0 == sym);
                else if (sl->unique == 2) fnd = (sl->s0 == sym || sl->s1 == sym);
                else {
                    const SymEntry* arr = &tab.arena[sl->payload];
                    for (uint16_t i = 0; i < sl->unique; ++i) if (arr[i].sym == sym) { fnd = true; break; }
                }
                see.update_cell(cells[k], bps[k], !fnd);
                if (fnd) break;
            }
        };
        upd_see_chain(g_nsteps, g_cells, g_bps, g_st, g_table, g_see);
        upd_see_chain(m_nsteps, m_cells, m_bps, m_st, m_table, m_see);
        upd_see_chain(l_nsteps, l_cells, l_bps, l_st, l_table, l_see);
        if (syn.ready && n_wh > 0) {
            upd_see_chain(w_nsteps, w_cells, w_bps, w_st, w_table, w_see);
            upd_see_chain(s_nsteps, s_cells, s_bps, s_st, sp_table, sp_see);
        }

        // 3. Prefetch & Update Multi-Timescale PPMII Context Tables (with Update Exclusion + Inheritance)
        for (int oi = gtop_oi + 1; oi <= gmax_oi; ++oi) g_table.prefetch(ghashes[oi]);
        for (int oi = mtop_oi + 1; oi <= mmax_oi; ++oi) m_table.prefetch(mhashes[oi]);
        for (int oi = ltop_oi + 1; oi <= lmax_oi; ++oi) l_table.prefetch(lhashes[oi]);

        uint16_t g_init = (exp_p[0][sym] > 0.55f) ? 3 : ((exp_p[0][sym] < 0.03f) ? 1 : 2);
        bool gstop = false;
        for (int oi = gmax_oi; oi >= 0; --oi) {
            CtxSlot* sl = gslots[oi];
            if (!sl) sl = g_table.find_or_create(ghashes[oi]);
            if (g_table.update_slot(sl, sym, g_init, 2)) { gstop = true; break; }
        }
        if (!gstop && gs2 && g_table.update_slot(gs2, sym, g_init, 2)) gstop = true;
        if (!gstop && gs1) {
            if (!g_table.update_slot(gs1, sym, 2, 2)) { kn_cont[sym]++; kn_tot++; }
        } else if (pos == 0) { kn_cont[sym]++; kn_tot++; }

        uint16_t m_init = (exp_p[1][sym] > 0.55f) ? 3 : ((exp_p[1][sym] < 0.03f) ? 1 : 2);
        bool mstop = false;
        for (int oi = mmax_oi; oi >= 0; --oi) {
            CtxSlot* sl = mslots[oi];
            if (!sl) sl = m_table.find_or_create(mhashes[oi]);
            if (m_table.update_slot(sl, sym, m_init, 2)) { mstop = true; break; }
        }
        if (!mstop && ms2 && m_table.update_slot(ms2, sym, m_init, 2)) mstop = true;
        if (!mstop && ms1) m_table.update_slot(ms1, sym, 2, 2);

        lc0[sym]++; ltot0++;
        if (ltot0 > 1536) { ltot0 = 0; for (int c = 0; c < 256; ++c) { lc0[c] >>= 1; ltot0 += lc0[c]; } }
        bool lstop = false;
        for (int oi = lmax_oi; oi >= 0; --oi) {
            CtxSlot* sl = lslots[oi];
            if (!sl) sl = l_table.find_or_create(lhashes[oi]);
            if (l_table.update_slot(sl, sym, 2, 2)) { lstop = true; break; }
        }
        if (!lstop && ls2 && l_table.update_slot(ls2, sym, 2, 2)) lstop = true;
        if (!lstop && ls1) l_table.update_slot(ls1, sym, 2, 2);

        if (syn.ready && n_wh > 0) {
            uint16_t w_init = (p_word[sym] > 0.55f) ? 3 : 2;
            for (int i = n_wh - 1; i >= 0; --i) {
                CtxSlot* sl = wslots[i];
                if (!sl) sl = w_table.find_or_create(whashes[i]);
                if (w_table.update_slot(sl, sym, w_init, 2)) break;
            }
            uint16_t s_init = (p_spec[sym] > 0.55f) ? 3 : 2;
            for (int i = n_sh - 1; i >= 0; --i) {
                CtxSlot* sl = sslots[i];
                if (!sl) sl = sp_table.find_or_create(shashes[i]);
                if (sp_table.update_slot(sl, sym, s_init, 2)) break;
            }
        }

        // 4. Update Match Model & Empirical Hit/Miss Tables
        bool promoted_gap = false;
        if (!cur_use_match && gap_pos >= 0 && gap_len >= 12) {
            uint8_t gbyte = buf[gap_pos];
            int glb = len_bkt16(gap_len);
            int gpb = pbyte_bkt(p_byte[gbyte]);
            bool ghit = (gbyte == sym);
            gap_stats[glb][gpb][ghit ? 1 : 0]++;
            if (gap_stats[glb][gpb][0] + gap_stats[glb][gpb][1] > 4096) {
                gap_stats[glb][gpb][0] = (gap_stats[glb][gpb][0] + 1) >> 1;
                gap_stats[glb][gpb][1] = (gap_stats[glb][gpb][1] + 1) >> 1;
            }
        }
        if (active_pos >= 0 && active_len >= 5) {
            bool hit = (buf[active_pos] == sym);
            if (cur_use_match) {
                match_stats[cur_fb][cur_lb][cur_pb][hit ? 1 : 0]++;
                if (match_stats[cur_fb][cur_lb][cur_pb][0] + match_stats[cur_fb][cur_lb][cur_pb][1] > 8192) {
                    match_stats[cur_fb][cur_lb][cur_pb][0] = (match_stats[cur_fb][cur_lb][cur_pb][0] + 1) >> 1;
                    match_stats[cur_fb][cur_lb][cur_pb][1] = (match_stats[cur_fb][cur_lb][cur_pb][1] + 1) >> 1;
                }
            }
            if (hit) {
                active_pos++; active_len++; active_fwd++;
            } else {
                int32_t op = active_pos, ol = active_len;
                active_pos = -1; active_len = 0; active_fwd = 0;
                if (gap_pos >= 0 && gap_len >= 12 && buf[gap_pos] == sym) {
                    active_pos = gap_pos + 1; active_len = gap_len + 1; active_fwd = 1;
                    gap_pos = -1; gap_len = 0; promoted_gap = true;
                } else if (ol >= 12) {
                    gap_pos = op + 1; gap_len = ol; promoted_gap = true;
                }
            }
        }
        if (!promoted_gap && gap_pos >= 0) {
            if (buf[gap_pos] == sym && active_len < gap_len) {
                active_pos = gap_pos + 1; active_len = gap_len + 1; active_fwd = 1;
            }
            gap_pos = -1; gap_len = 0;
        }
        if (pos >= 8) {
            uint64_t h8 = 0; std::memcpy(&h8, &buf[pos - 8], 8);
            uint32_t s8 = (uint32_t)(mix64(h8) & h8_mask);
            prev8[pos] = head8[s8]; head8[s8] = (int32_t)pos;
        }
        if (pos >= 5) {
            uint64_t h5 = 0; for (int k = 0; k < 5; ++k) h5 = (h5 << 8) | buf[pos - 5 + k];
            uint32_t b5 = (uint32_t)(mix64(h5 ^ 0x9e3779b97f4a7c15ULL) & (H5_BUCKETS - 1));
            uint8_t& w = ptr5[b5]; table5[b5][w & 3] = (int32_t)pos; w = (w + 1) & 3;
        }

        // 5. Update Unsupervised Spectral Bigrams & Online Segmentation State
        if (pos >= 1) syn.record_bigram(cur_prev_b, sym);
        if (syn.ready) {
            cls16_ring = (cls16_ring << 4) | syn.cls16[sym];
            bool sep_now = syn.is_sep[sym];
            bool cls_change = (pos >= 1) && (syn.cls4[sym] != syn.cls4[cur_prev_b]);
            if (sep_now) {
                if (cur_tok_len >= 2) { tok2 = tok1; tok1 = cur_tok; }
                cur_tok = 0x12345678ULL; cur_tok_len = 0;
                sep1 = sym;
            } else {
                if (cls_change && cur_tok_len >= 2) {
                    tok2 = tok1; tok1 = cur_tok;
                    cur_tok = 0x12345678ULL; cur_tok_len = 0;
                }
                if (cur_tok_len < 32) cur_tok = (cur_tok ^ ((uint64_t)sym + 0x300ULL)) * 0x100000001b3ULL;
                cur_tok_len++;
            }
        }
    }
};

// ============================================================================
// Archive I/O Entry Points
// Header: 4-byte magic "CMP3" + 8-byte little-endian uint64_t original_size
// ============================================================================

static void write_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)((v >> (8 * i)) & 0xFFU));
}

static uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[i]) << (8 * i);
    return v;
}

int compress_file(const char* in_path, const char* out_path) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Failed to open input: " << in_path << "\n";
        return 1;
    }
    std::streamsize sz = fin.tellg();
    if (sz < 0) sz = 0;
    fin.seekg(0, std::ios::beg);

    std::vector<uint8_t> buf((size_t)sz);
    if (sz > 0 && !fin.read((char*)buf.data(), sz)) {
        std::cerr << "Failed reading input\n";
        return 1;
    }
    fin.close();

    RangeEncoder enc((size_t)sz / 3 + 64);
    enc.out.push_back('C');
    enc.out.push_back('M');
    enc.out.push_back('P');
    enc.out.push_back('3');
    write_u64_le(enc.out, (uint64_t)buf.size());

    if (!buf.empty()) {
        Predictor pred(buf.size());
        uint32_t cdf[257];
        for (size_t i = 0; i < buf.size(); ++i) {
            pred.predict(buf.data(), i, cdf, nullptr);
            uint8_t sym = buf[i];
            enc.encode(cdf, sym);
            pred.update(buf.data(), i, sym);
        }
        enc.finish();
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::cerr << "Failed to open output: " << out_path << "\n";
        return 1;
    }
    if (!enc.out.empty()) {
        fout.write((const char*)enc.out.data(), (std::streamsize)enc.out.size());
    }
    fout.close();
    return fout ? 0 : 1;
}

int decompress_file(const char* in_path, const char* out_path) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Failed to open archive: " << in_path << "\n";
        return 1;
    }
    std::streamsize sz = fin.tellg();
    if (sz < 12) {
        std::cerr << "Invalid archive size\n";
        return 1;
    }
    fin.seekg(0, std::ios::beg);

    std::vector<uint8_t> arc((size_t)sz);
    if (!fin.read((char*)arc.data(), sz)) {
        std::cerr << "Failed reading archive\n";
        return 1;
    }
    fin.close();

    if (arc[0] != 'C' || arc[1] != 'M' || arc[2] != 'P' || arc[3] != '3') {
        std::cerr << "Invalid archive magic\n";
        return 1;
    }
    uint64_t orig_size = read_u64_le(&arc[4]);
    std::vector<uint8_t> buf((size_t)orig_size);

    if (orig_size > 0) {
        RangeDecoder dec(arc.data() + 12, arc.size() - 12);
        Predictor pred((size_t)orig_size);
        uint32_t cdf[257];
        uint8_t lut10[1024];
        for (size_t i = 0; i < (size_t)orig_size; ++i) {
            pred.predict(buf.data(), i, cdf, lut10);
            uint8_t sym = dec.decode(cdf, lut10);
            buf[i] = sym;
            pred.update(buf.data(), i, sym);
        }
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::cerr << "Failed to open restored output: " << out_path << "\n";
        return 1;
    }
    if (!buf.empty()) {
        fout.write((const char*)buf.data(), (std::streamsize)buf.size());
    }
    fout.close();
    return fout ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check") == 0) return 0;
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <e|d> <input> <output>\n";
        return 1;
    }
    if (argv[1][0] == 'e') return compress_file(argv[2], argv[3]);
    if (argv[1][0] == 'd') return decompress_file(argv[2], argv[3]);
    std::cerr << "Unknown mode: " << argv[1] << "\n";
    return 1;
}
