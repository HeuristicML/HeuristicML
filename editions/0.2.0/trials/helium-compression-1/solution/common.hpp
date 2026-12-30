#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <stdexcept>

// ============================================================================
// Fast file I/O
// ============================================================================
inline std::vector<uint8_t> read_file(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "Cannot open input: %s\n", path); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    long long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)sz);
    if (sz > 0 && std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fprintf(stderr, "Read error: %s\n", path); std::exit(1);
    }
    std::fclose(f);
    return buf;
}

inline void write_file(const char* path, const uint8_t* data, size_t sz) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "Cannot open output: %s\n", path); std::exit(1); }
    if (sz > 0 && std::fwrite(data, 1, sz, f) != sz) {
        std::fprintf(stderr, "Write error: %s\n", path); std::exit(1);
    }
    std::fclose(f);
}

// ============================================================================
// 64-bit-safe LZMA-style Range Coder (16-bit binary probs & multi-symbol)
// ============================================================================
static constexpr uint32_t RC_TOP = (1u << 24);
static constexpr uint32_t PROB_BITS = 16;
static constexpr uint32_t PROB_ONE = (1u << PROB_BITS);

struct RangeEnc {
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFu;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> out;

    inline void shift_low() {
        if ((uint32_t)low < 0xFF000000u || (uint32_t)(low >> 32) != 0) {
            uint8_t temp = cache;
            do {
                out.push_back((uint8_t)(temp + (uint8_t)(low >> 32)));
                temp = 0xFF;
            } while (--cache_size != 0);
            cache = (uint8_t)((uint32_t)low >> 24);
        }
        cache_size++;
        low = (uint32_t)(low << 8);
    }

    // prob1 in [1, 65535] = probability of bit==1 scaled by 65536
    inline void enc_bit(int bit, uint32_t prob1) {
        if (prob1 < 1) prob1 = 1;
        if (prob1 >= PROB_ONE) prob1 = PROB_ONE - 1;
        uint32_t bound = (uint32_t)(((uint64_t)range * prob1) >> PROB_BITS);
        if (bit) {
            range = bound;
        } else {
            low += bound;
            range -= bound;
        }
        while (range < RC_TOP) {
            range <<= 8;
            shift_low();
        }
    }

    // Raw uniform bit
    inline void enc_raw_bit(int bit) {
        range >>= 1;
        if (bit) low += range;
        while (range < RC_TOP) {
            range <<= 8;
            shift_low();
        }
    }

    inline void enc_raw_bits(uint32_t val, int nbits) {
        for (int i = nbits - 1; i >= 0; --i) enc_raw_bit((val >> i) & 1);
    }

    inline void enc_u32(uint32_t v) {
        enc_raw_bits(v, 32);
    }

    // Elias-gamma-like compact unsigned integer (0-based)
    inline void enc_varint(uint64_t v) {
        // Encode length in unary, then value bits
        int len = 0;
        uint64_t x = v + 1;
        while ((x >> (len + 1)) != 0) len++;
        for (int i = 0; i < len; ++i) enc_raw_bit(1);
        enc_raw_bit(0);
        for (int i = len - 1; i >= 0; --i) enc_raw_bit((int)((x >> i) & 1));
    }

    inline void enc_freq(uint32_t cum, uint32_t freq, uint32_t total) {
        range /= total;
        low += (uint64_t)cum * range;
        range *= freq;
        while (range < RC_TOP) {
            range <<= 8;
            shift_low();
        }
    }

    void finish() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

struct RangeDec {
    const uint8_t* ptr = nullptr;
    const uint8_t* end = nullptr;
    uint32_t code = 0;
    uint32_t range = 0xFFFFFFFFu;

    void init(const uint8_t* data, size_t sz) {
        ptr = data;
        end = data + sz;
        code = 0;
        range = 0xFFFFFFFFu;
        for (int i = 0; i < 5; ++i) {
            code = (code << 8) | (ptr < end ? *ptr++ : 0);
        }
    }

    inline void norm() {
        while (range < RC_TOP) {
            range <<= 8;
            code = (code << 8) | (ptr < end ? *ptr++ : 0);
        }
    }

    inline int dec_bit(uint32_t prob1) {
        if (prob1 < 1) prob1 = 1;
        if (prob1 >= PROB_ONE) prob1 = PROB_ONE - 1;
        uint32_t bound = (uint32_t)(((uint64_t)range * prob1) >> PROB_BITS);
        int bit;
        if (code < bound) {
            range = bound;
            bit = 1;
        } else {
            code -= bound;
            range -= bound;
            bit = 0;
        }
        norm();
        return bit;
    }

    inline int dec_raw_bit() {
        range >>= 1;
        int bit;
        if (code >= range) {
            code -= range;
            bit = 1;
        } else {
            bit = 0;
        }
        norm();
        return bit;
    }

    inline uint32_t dec_raw_bits(int nbits) {
        uint32_t v = 0;
        for (int i = 0; i < nbits; ++i) v = (v << 1) | dec_raw_bit();
        return v;
    }

    inline uint32_t dec_u32() {
        return dec_raw_bits(32);
    }

    inline uint64_t dec_varint() {
        int len = 0;
        while (dec_raw_bit()) len++;
        uint64_t x = 1;
        for (int i = 0; i < len; ++i) x = (x << 1) | dec_raw_bit();
        return x - 1;
    }

    inline uint32_t get_freq(uint32_t total) {
        range /= total;
        return code / range;
    }

    inline void dec_update(uint32_t cum, uint32_t freq) {
        code -= cum * range;
        range *= freq;
        norm();
    }
};

// ============================================================================
// Pure Empirical Binary Count Model (Beta-Bernoulli / KT, NO gradient descent)
// ============================================================================
struct BinCnt {
    uint16_t n0 = 0, n1 = 0;

    inline uint32_t prob1(uint32_t p0_prior = 1, uint32_t p1_prior = 1) const {
        uint32_t num = ((uint32_t)n1 * 2u + p1_prior);
        uint32_t den = ((uint32_t)(n0 + n1) * 2u + p0_prior + p1_prior);
        uint32_t p = (uint32_t)(((uint64_t)num << PROB_BITS) / den);
        if (p < 1) p = 1;
        if (p >= PROB_ONE) p = PROB_ONE - 1;
        return p;
    }

    inline void update(int bit, uint16_t max_tot = 1024) {
        if (bit) n1++; else n0++;
        if (n0 + n1 > max_tot) {
            n0 = (uint16_t)((n0 + 1) >> 1);
            n1 = (uint16_t)((n1 + 1) >> 1);
        }
    }
};

// Pure count-based 16-bit binary counter with exact halving (Beta(0.5, 0.5))
struct FastBinCnt {
    uint16_t n0 = 0, n1 = 0;
    inline uint32_t prob1() const {
        uint32_t num = ((uint32_t)n1 << 1) + 1u;
        uint32_t den = (((uint32_t)n0 + (uint32_t)n1) << 1) + 2u;
        return (uint32_t)(((uint64_t)num << PROB_BITS) / den);
    }
    inline uint32_t prob1_asym(uint32_t a0, uint32_t a1) const {
        uint32_t num = (uint32_t)n1 * 4u + a1;
        uint32_t den = ((uint32_t)n0 + (uint32_t)n1) * 4u + a0 + a1;
        uint32_t p = (uint32_t)(((uint64_t)num << PROB_BITS) / den);
        return p < 1 ? 1 : (p >= PROB_ONE ? PROB_ONE - 1 : p);
    }
    inline void update(int bit, uint16_t max_tot = 512) {
        if (bit) n1++; else n0++;
        if (n0 + n1 > max_tot) {
            n0 = (uint16_t)((n0 + (n0 > 0)) >> 1);
            n1 = (uint16_t)((n1 + (n1 > 0)) >> 1);
        }
    }
    inline uint32_t total() const { return (uint32_t)n0 + (uint32_t)n1; }
};

// Exact Bayesian Model Averaging / HMM Fixed-Share Switching over K binary experts
// Zero gradients: strictly Bayes' theorem for discrete latent expert HMM.
template <int K>
struct HmmBma {
    double w[K];
    double alpha; // switching probability per bit

    HmmBma(double alpha_ = 0.005) : alpha(alpha_) {
        for (int i = 0; i < K; ++i) w[i] = 1.0 / K;
    }

    inline uint32_t mix(const uint32_t p[K]) const {
        double s = 0.0;
        for (int i = 0; i < K; ++i) s += w[i] * (double)p[i];
        int32_t res = (int32_t)(s + 0.5);
        if (res < 1) res = 1;
        if (res >= (int32_t)PROB_ONE) res = PROB_ONE - 1;
        return (uint32_t)res;
    }

    inline void update(int bit, const uint32_t p[K]) {
        double post[K];
        double sum = 0.0;
        for (int i = 0; i < K; ++i) {
            double pi = (double)(bit ? p[i] : (PROB_ONE - p[i]));
            post[i] = w[i] * pi;
            sum += post[i];
        }
        if (sum <= 0.0) {
            for (int i = 0; i < K; ++i) w[i] = 1.0 / K;
            return;
        }
        double inv = 1.0 / sum;
        double share = alpha / (double)K;
        double keep = 1.0 - alpha;
        for (int i = 0; i < K; ++i) {
            w[i] = keep * (post[i] * inv) + share;
        }
    }
};

// Simple integer-only adaptive Fenwick/tree for small dynamic alphabets (no GD)
struct RawHeaderWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v) { buf.push_back(v); }
    void u32(uint32_t v) {
        buf.push_back((uint8_t)(v & 0xFF));
        buf.push_back((uint8_t)((v >> 8) & 0xFF));
        buf.push_back((uint8_t)((v >> 16) & 0xFF));
        buf.push_back((uint8_t)((v >> 24) & 0xFF));
    }
    void u64(uint64_t v) { u32((uint32_t)(v & 0xFFFFFFFFULL)); u32((uint32_t)(v >> 32)); }
    void bytes(const uint8_t* p, size_t n) { buf.insert(buf.end(), p, p + n); }
};

struct RawHeaderReader {
    const uint8_t* data;
    size_t sz, pos = 0;
    RawHeaderReader(const uint8_t* d, size_t s) : data(d), sz(s) {}
    uint8_t u8() { return pos < sz ? data[pos++] : 0; }
    uint32_t u32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= ((uint32_t)u8() << (8 * i));
        return v;
    }
    uint64_t u64() { uint64_t lo = u32(); uint64_t hi = u32(); return lo | (hi << 32); }
};

// Pure count-based Beta-Bernoulli recalibration (SSE/APM using empirical counts)
struct CountRecal {
    static constexpr int NBINS = 65;
    std::vector<BinCnt> tab;
    int n_ctx = 0;
    uint16_t max_tot = 1024;
    double prior_w = 16.0;

    void init(int n_contexts, uint16_t max_total = 1024, double pw = 16.0) {
        n_ctx = n_contexts;
        max_tot = max_total;
        prior_w = pw;
        tab.assign((size_t)n_contexts * NBINS, BinCnt{});
    }

    // Nonlinear logit-like bin mapping for better precision near 0 and 1
    static inline int prob_to_bin(uint32_t p, int& frac_256) {
        // Piecewise stretch table approximated monotonically by sqrt/log
        // Map p in [1..65535] to [0..64] linearly in logit space
        static int lut_init = 0;
        static uint16_t pos_lut[65536];
        if (!lut_init) {
            for (int i = 0; i < 65536; ++i) {
                double x = (double)(i < 1 ? 1 : (i > 65535 ? 65535 : i)) / 65536.0;
                double lg = std::log(x / (1.0 - x)); // approx [-11.09, +11.09]
                double t = (lg + 10.0) / 20.0;
                if (t < 0.0) t = 0.0;
                if (t > 1.0) t = 1.0;
                pos_lut[i] = (uint16_t)(t * 64.0 * 256.0 + 0.5);
                if (pos_lut[i] > 64 * 256) pos_lut[i] = 64 * 256;
            }
            lut_init = 1;
        }
        uint16_t v = pos_lut[p > 65535 ? 65535 : p];
        int bin = v >> 8;
        frac_256 = v & 255;
        if (bin >= NBINS - 1) { bin = NBINS - 2; frac_256 = 256; }
        return bin;
    }

    inline uint32_t query(int ctx, uint32_t p, int& out_bin, int& out_frac) const {
        out_bin = prob_to_bin(p, out_frac);
        const BinCnt* row = &tab[(size_t)ctx * NBINS];
        const BinCnt& b0 = row[out_bin];
        const BinCnt& b1 = row[out_bin + 1];
        double pf = (double)p / 65536.0;
        double pr1 = prior_w * pf;
        double pr0 = prior_w * (1.0 - pf);
        double q0 = ((double)b0.n1 + pr1) / ((double)(b0.n0 + b0.n1) + prior_w);
        double q1 = ((double)b1.n1 + pr1) / ((double)(b1.n0 + b1.n1) + prior_w);
        double q = q0 + (q1 - q0) * ((double)out_frac / 256.0);
        int32_t res = (int32_t)(q * 65536.0 + 0.5);
        if (res < 1) res = 1;
        if (res >= (int32_t)PROB_ONE) res = PROB_ONE - 1;
        return (uint32_t)res;
    }

    inline void update(int ctx, int bin, int frac, int bit) {
        BinCnt* row = &tab[(size_t)ctx * NBINS];
        if (frac < 128) row[bin].update(bit, max_tot);
        else row[bin + 1].update(bit, max_tot);
    }
};
