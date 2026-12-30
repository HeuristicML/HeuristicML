#include <bits/stdc++.h>
using namespace std;

static constexpr int SSCALE = 128;
static constexpr int SMAX = 4096;
static constexpr int RATE_MAX = 8191;
static constexpr int WEIGHT_SHIFT = 8;
static constexpr uint64_t GOLD = 0x9e3779b97f4a7c15ULL;
static constexpr uint64_t C2 = 0xbf58476d1ce4e5b9ULL;
static constexpr uint64_t C3 = 0x94d049bb133111ebULL;

static uint16_t rate_tbl[RATE_MAX + 2];
static int16_t stretch_tbl[65536];
static uint16_t squash_tbl[2 * SMAX];
static uint8_t trans_tbl[256][2];

// Tunable defaults (overridable only through the environment for development).
static int g_wscale = 450;      // percent applied to context-model weights
static int g_mw = 150;          // match model weight
static int g_extraw = 18;       // weight of additional text contexts
static int g_tbits = 0;         // extra hash-table bits
static int g_extra_delta = 1;   // fewer bits for the additional contexts
static int g_maxbits = 23;
static int g_apm6bits = 22;
static int g_apm10bits = 21;
static double g_beta4 = 2.0, g_beta5 = 2.0, g_fine_beta = 16.0;
static int g_matchways = 2;
static int g_trans_thr = 5;
static int g_ratecap = 384;
static int g_capsm = 384;
static int g_capapm = 128;
static uint64_t g_zero_mask = 0;

static inline uint64_t mix64(uint64_t x) {
    x += GOLD;
    x = (x ^ (x >> 30)) * C2;
    x = (x ^ (x >> 27)) * C3;
    return x ^ (x >> 31);
}
static inline int clamp_p(int p) {
    if (p < 1) return 1;
    if (p > 65535) return 65535;
    return p;
}

static void init_tables() {
    // Empirical update rate; rate[0]=0 means the initial prior is retained for
    // the first observation (the count still advances).
    rate_tbl[0] = 0;
    for (int n = 1; n <= RATE_MAX + 1; ++n) {
        int r = 65536 / (n + 1);
        if (r < 1) r = 1;
        if (r > 65535) r = 65535;
        rate_tbl[n] = (uint16_t)r;
    }
    for (int p = 0; p < 65536; ++p) {
        double pp = (p < 1 ? 1 : (p > 65535 ? 65535 : p)) / 65536.0;
        double q = pp / (1.0 - pp);
        long v = lround(log(q) * SSCALE);
        if (v < -SMAX) v = -SMAX;
        if (v > SMAX - 1) v = SMAX - 1;
        stretch_tbl[p] = (int16_t)v;
    }
    for (int i = 0; i < 2 * SMAX; ++i) {
        double s = (double)(i - SMAX) / SSCALE;
        double p = 1.0 / (1.0 + exp(-s));
        long v = lround(p * 65536.0);
        if (v < 1) v = 1;
        if (v > 65535) v = 65535;
        squash_tbl[i] = (uint16_t)v;
    }
    for (int s = 0; s < 256; ++s) {
        int n0 = s & 15, n1 = s >> 4;
        for (int b = 0; b < 2; ++b) {
            int a0 = n0, a1 = n1;
            if (a0 + a1 >= g_trans_thr) {
                if (b && a1 >= a0) a0 = (a0 + 1) >> 1;
                else if (!b && a0 >= a1) a1 = (a1 + 1) >> 1;
                else { a0 = (a0 + 1) >> 1; a1 = (a1 + 1) >> 1; }
            }
            if (b) { if (a1 < 15) ++a1; else a0 = (a0 + 1) >> 1; }
            else { if (a0 < 15) ++a0; else a1 = (a1 + 1) >> 1; }
            if (a0 + a1 > 16) {
                a0 = min(15, (a0 + 1) >> 1);
                a1 = min(15, (a1 + 1) >> 1);
            }
            if (a0 > 15) a0 = 15;
            if (a1 > 15) a1 = 15;
            trans_tbl[s][b] = (uint8_t)(a0 | (a1 << 4));
        }
    }
}

static inline void cell_update(uint32_t &cell, int bit, int cap) {
    int p = (int)(cell >> 16);
    int n = (int)(cell & 0xffff);
    int target = bit ? 65535 : 0;
    if (n > cap) n = cap;
    int r = rate_tbl[n];
    int64_t d = (int64_t)(target - p) * r;
    p += (int)(d >> 16);
    p = clamp_p(p);
    if (n < cap) ++n;
    cell = ((uint32_t)p << 16) | (uint32_t)n;
}
static inline void cell_init(uint32_t &cell, int p) {
    p = clamp_p(p);
    cell = ((uint32_t)p << 16);
}

struct CellMap { vector<uint32_t> sm; };

struct CMap {
    uint8_t *table = nullptr;
    uint64_t mask = 0;
    CellMap cm;
    int weight = 0;

    void init(int bits, int wt) {
        wt = (wt * g_wscale + 50) / 100;
        size_t nb = (size_t)1 << bits;
        table = (uint8_t*)calloc(nb, 64);
        if (!table) { fprintf(stderr, "allocation failed\n"); exit(3); }
        mask = nb - 1;
        weight = wt;
        cm.sm.resize(8 * 256);
        for (int bp = 0; bp < 8; ++bp) {
            for (int s = 0; s < 256; ++s) {
                int n0 = s & 15, n1 = s >> 4;
                int p = (int)(((int64_t)(2 * n1 + 1) * 65536) / (2 * (n0 + n1) + 2));
                cell_init(cm.sm[bp * 256 + s], p);
            }
        }
    }

    inline uint8_t* lookup(uint64_t zz) {
        uint32_t bi = (uint32_t)zz & (uint32_t)mask;
        uint8_t* bucket = table + ((uint64_t)bi << 6);
        uint8_t chk = (uint8_t)(zz >> 32);
        if (chk == 0) chk = 1;
        uint8_t* e0 = bucket;
        if (e0[0] == chk) return e0;
        uint8_t* e1 = bucket + 16;
        if (e1[0] == chk) return e1;
        uint8_t* e2 = bucket + 32;
        if (e2[0] == chk) return e2;
        uint8_t* e3 = bucket + 48;
        if (e3[0] == chk) return e3;
        uint8_t* chosen = nullptr;
        if (e0[0] == 0) chosen = e0;
        else if (e1[0] == 0) chosen = e1;
        else if (e2[0] == 0) chosen = e2;
        else if (e3[0] == 0) chosen = e3;
        if (!chosen) {
            int b0 = (e0[1] & 15) + (e0[1] >> 4);
            int b1 = (e1[1] & 15) + (e1[1] >> 4);
            int b2 = (e2[1] & 15) + (e2[1] >> 4);
            int b3 = (e3[1] & 15) + (e3[1] >> 4);
            int bi2 = 0, bv = b0;
            if (b1 < bv) { bv = b1; bi2 = 1; }
            if (b2 < bv) { bv = b2; bi2 = 2; }
            if (b3 < bv) { bv = b3; bi2 = 3; }
            chosen = bucket + (bi2 << 4);
        }
        chosen[0] = chk;
        memset(chosen + 1, 0, 15);
        return chosen;
    }
};

struct APM {
    vector<uint32_t> t;
    int nctx = 0;
    int mask = 0;

    void init(int bits) {
        nctx = 1 << bits;
        mask = nctx - 1;
        t.resize((size_t)nctx * 33);
        for (int c = 0; c < nctx; ++c) {
            for (int j = 0; j <= 32; ++j) {
                int st = -SMAX + j * 256;
                int idx = st + SMAX;
                if (idx < 0) idx = 0;
                if (idx >= 2 * SMAX) idx = 2 * SMAX - 1;
                int p = squash_tbl[idx];
                t[(size_t)c * 33 + j] = ((uint32_t)p << 16);
            }
        }
    }
    inline int predict(int ctx, int S, int &idx0, int &rem, double &neff) {
        int u = S + SMAX;
        if (u < 0) u = 0;
        if (u > 2 * SMAX - 1) u = 2 * SMAX - 1;
        int j = u >> 8;
        rem = u & 255;
        idx0 = ctx * 33 + j;
        uint32_t c0 = t[idx0], c1 = t[idx0 + 1];
        int p0 = (int)(c0 >> 16), p1 = (int)(c1 >> 16);
        int n0 = (int)(c0 & 0xffff), n1 = (int)(c1 & 0xffff);
        neff = (double)n0 + ((double)(n1 - n0) * rem) / 256.0;
        if (neff < 0) neff = 0;
        int p = p0 + (((p1 - p0) * rem) >> 8);
        return clamp_p(p);
    }
    inline void update(int idx0, int bit) {
        cell_update(t[idx0], bit, g_capapm);
        cell_update(t[idx0 + 1], bit, g_capapm);
    }
};

enum {
    O0 = 0, O1 = 1, O2 = 2, O3 = 3, O4 = 4, O5 = 5, O6 = 6,
    O8 = 7, O12 = 8, O16 = 9, O24 = 10,
    S1 = 11, S2 = 12, S3 = 13, S4 = 14,
    WA = 15, WB = 16, WC = 17, TAG = 18,
    CLASS = 19, ALPHA = 20, IND = 21, IND1 = 22, IND2 = 23, CLS2 = 24,
    NMODELS = 25
};

struct Predictor {
    int n;
    vector<uint8_t> buf;
    vector<CMap> cm;
    vector<uint8_t*> entry;
    uint64_t z[NMODELS];
    uint64_t w1 = 0, w2 = 0, w3 = 0;

    uint64_t cur_word = 0, prev_word = 0, prev2_word = 0;
    int word_len = 0;
    uint64_t ch8 = 0;
    uint64_t alpha4 = 0;
    vector<uint16_t> ind_tab;
    vector<uint8_t> ind1;
    vector<uint16_t> ind2;

    uint64_t tag_hash = 0, last_tag_hash = 0;
    int tag_len = 0, in_tag = 0;

    vector<uint64_t> tab4, tab8;
    uint32_t tabmask = 0;
    uint32_t match_ptr = 0;
    int match_len = 0;
    CellMap match_sm;
    int match_weight = 150;

    APM apm1, apm2, apm3, apm4, apm5, apm6, apm10;

    Predictor(size_t nbytes) {
        n = (int)nbytes;
        buf.assign((size_t)n + 512, 0);
        entry.resize(NMODELS, nullptr);
        cm.resize(NMODELS);

        int sb = 16;
        uint64_t target = ((uint64_t)nbytes / 16) << g_tbits;
        int maxb = g_maxbits + g_tbits;
        while ((uint64_t)(1ULL << sb) < target && sb < maxb) ++sb;

        static const int weights[NMODELS] = {
            4, 14, 20, 24, 26, 24, 22, 20, 16, 12, 6,
            6, 6, 6, 6, 20, 10, 12, 8,
            1, 1, 1, 1, 1, 1
        };
        for (int i = 0; i < NMODELS; ++i) {
            int bits = sb;
            if (i == O0) bits = min(bits, 8);
            else if (i == O1) bits = min(bits, 12);
            else if (i == O2) bits = min(bits, 18);
            else if (i == O3) bits = min(bits, 21);
            else if (i >= CLASS) bits = max(10, sb - g_extra_delta);
            int wt = (i >= CLASS) ? g_extraw : weights[i];
            if ((g_zero_mask >> i) & 1ULL) wt = 0;
            cm[i].init(bits, wt);
        }

        ind_tab.assign(65536, 0);
        ind1.assign(256, 0);
        ind2.assign(1u << 20, 0);

        int mb = 18;
        uint64_t mt = (uint64_t)nbytes / 4;
        while ((uint64_t)(1ULL << mb) < mt && mb < 25) ++mb;
        tabmask = (uint32_t)((1ULL << mb) - 1);
        tab4.assign((size_t)1 << mb, 0);
        tab8.assign((size_t)1 << mb, 0);

        match_sm.sm.resize(12 * 8 * 2);
        for (int bkt = 0; bkt < 12; ++bkt) {
            static const int rl[12] = {4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 128, 255};
            double len = rl[bkt];
            double pc = 0.5 + 0.49 * (1.0 - 1.0 / sqrt(len + 1.0));
            int pi = (int)lround(pc * 65536.0);
            if (pi < 1) pi = 1;
            if (pi > 65535) pi = 65535;
            for (int bp = 0; bp < 8; ++bp) {
                for (int eb = 0; eb < 2; ++eb) {
                    int idx = (bkt * 8 + bp) * 2 + eb;
                    int p = eb ? pi : (65536 - pi);
                    cell_init(match_sm.sm[idx], p);
                }
            }
        }
        match_weight = g_mw;

        apm1.init(8);
        apm2.init(15);
        apm3.init(13);
        apm4.init(16);
        apm5.init(17);
        apm6.init(g_apm6bits);
        apm10.init(g_apm10bits);
    }

    static inline int is_alnum(uint8_t c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    }
    static inline uint8_t lower_ascii(uint8_t c) {
        return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
    }

    void compute_contexts() {
        uint64_t k[NMODELS];
        k[O0] = 0x10203040ULL;
        k[O1] = w1 & 0xffULL;
        k[O2] = w1 & 0xffffULL;
        k[O3] = w1 & 0xffffffULL;
        k[O4] = w1 & 0xffffffffULL;
        k[O5] = w1 & 0xffffffffffULL;
        k[O6] = w1 & 0xffffffffffffULL;
        k[O8] = w1;
        k[O12] = w1 + GOLD * (w2 & 0xffffffffULL) + 0x12345ULL;
        k[O16] = w1 + GOLD * w2 + 0x6789aULL;
        k[O24] = w1 + GOLD * w2 + C2 * (w3 & 0xffffffffULL);

        k[S1] = (w1 >> 8) & 0xffffULL;
        k[S2] = (w1 & 0xffULL) | (((w1 >> 16) & 0xffULL) << 8);
        k[S3] = (w1 & 0xffffULL) | (((w1 >> 24) & 0xffULL) << 16);
        k[S4] = (w1 & 0xffULL) | (((w1 >> 24) & 0xffULL) << 8) |
                (((w1 >> 56) & 0xffULL) << 16);

        k[WA] = cur_word + GOLD * (prev_word + 1) + ((uint64_t)(word_len & 31) << 48);
        k[WB] = cur_word + ((uint64_t)(word_len & 63) * C2);
        k[WC] = prev_word + GOLD * prev2_word + C2 * (w1 & 0xffULL);

        if (in_tag)
            k[TAG] = tag_hash + GOLD * (uint64_t)(tag_len < 63 ? tag_len : 63) + 1;
        else
            k[TAG] = last_tag_hash ? (last_tag_hash + C2 * 3) : 0x55aa55aaULL;

        k[CLASS] = (ch8 << 8) | (w1 & 0xffULL);
        k[ALPHA] = alpha4 + GOLD * (uint64_t)(is_alnum((uint8_t)(w1 & 0xffULL)) ? 1 : 2);
        uint16_t last2 = (uint16_t)(w1 & 0xffffULL);
        k[IND] = ((uint64_t)last2 << 16) | (uint64_t)ind_tab[last2] ^ (GOLD * 7);
        uint64_t last1 = w1 & 0xffULL;
        k[IND1] = (last1 << 16) | (uint64_t)ind1[last1] ^ (C2 * 11);
        uint32_t i2 = (uint32_t)(mix64(w1 & 0xffffffULL) & ((1u << 20) - 1));
        k[IND2] = (w1 & 0xffffffULL) | ((uint64_t)ind2[i2] << 24) ^ (C3 * 13);
        k[CLS2] = ((ch8 << 16) | (w1 & 0xffffULL)) ^ (GOLD * 19);

        for (int i = 0; i < NMODELS; ++i)
            z[i] = mix64(k[i] ^ (GOLD * (uint64_t)(i + 1)));
    }

    void update_state_after_byte(uint8_t c) {
        uint16_t old_last2 = (uint16_t)(w1 & 0xffffULL);
        uint64_t old_last1 = w1 & 0xffULL;
        uint32_t old_i2 = (uint32_t)(mix64(w1 & 0xffffffULL) & ((1u << 20) - 1));

        w3 = (w3 << 8) | (w2 >> 56);
        w2 = (w2 << 8) | (w1 >> 56);
        w1 = (w1 << 8) | (uint64_t)c;

        if (is_alnum(c)) {
            cur_word = cur_word * 0x100000001b3ULL + (uint64_t)lower_ascii(c) + 1;
            ++word_len;
        } else if (word_len > 0) {
            prev2_word = prev_word;
            prev_word = cur_word;
            cur_word = 0;
            word_len = 0;
        }

        ind_tab[old_last2] = (uint16_t)((ind_tab[old_last2] << 8) | (uint16_t)c);
        ind1[old_last1] = c;
        ind2[old_i2] = (uint16_t)((ind2[old_i2] << 8) | (uint16_t)c);

        int cls;
        if (c == ' ') cls = 0;
        else if (c >= 'a' && c <= 'z') cls = 1;
        else if (c >= 'A' && c <= 'Z') cls = 2;
        else if (c >= '0' && c <= '9') cls = 3;
        else if (c == '<' || c == '>' || c == '/' || c == '=' || c == '"' || c == '&') cls = 4;
        else if (c == '\n' || c == '\r' || c == '\t') cls = 5;
        else cls = 6;
        ch8 = (ch8 << 3) | (uint64_t)cls;
        if (is_alnum(c)) alpha4 = (alpha4 << 8) | (uint64_t)lower_ascii(c);

        if (c == '<') {
            tag_hash = 0;
            tag_len = 1;
            in_tag = 1;
        } else if (in_tag) {
            ++tag_len;
            if (c == '>') {
                last_tag_hash = tag_hash;
                in_tag = 0;
                tag_len = 0;
            } else {
                tag_hash = tag_hash * 0x100000001b3ULL + (uint64_t)c + 1;
            }
        }
    }

    inline int len_bucket(int len) const {
        if (len <= 4) return 0;
        if (len <= 5) return 1;
        if (len <= 7) return 2;
        if (len <= 11) return 3;
        if (len <= 15) return 4;
        if (len <= 23) return 5;
        if (len <= 31) return 6;
        if (len <= 47) return 7;
        if (len <= 63) return 8;
        if (len <= 95) return 9;
        if (len <= 159) return 10;
        return 11;
    }

    inline void update_match_after_byte(int pos, bool byte_matched) {
        if (byte_matched && match_len > 0) {
            ++match_ptr;
            if (match_len < 2047) ++match_len;
        } else {
            match_len = 0;
        }
        uint64_t mh4 = mix64((w1 & 0xffffffffULL) ^ 0x3141592653589793ULL);
        uint64_t mh8 = mix64(w1 ^ 0x2718281828459045ULL);
        uint32_t i4 = (uint32_t)mh4 & tabmask;
        uint32_t i8 = (uint32_t)mh8 & tabmask;
        uint64_t v4 = tab4[i4], v8 = tab8[i8];

        if (match_len == 0) {
            int nextpos = pos + 1;
            int best_len = 0;
            uint32_t best_ptr = 0;
            auto try_candidate = [&](uint32_t cand, int baselen) {
                if ((int)cand >= baselen && (int)cand < nextpos) {
                    bool eq;
                    if (baselen == 8) {
                        uint64_t a, b;
                        memcpy(&a, &buf[cand - 8], 8);
                        memcpy(&b, &buf[nextpos - 8], 8);
                        eq = (a == b);
                    } else {
                        uint32_t a, b;
                        memcpy(&a, &buf[cand - 4], 4);
                        memcpy(&b, &buf[nextpos - 4], 4);
                        eq = (a == b);
                    }
                    if (eq) {
                        int extra = 0;
                        while (extra < 255 && (int)cand - baselen - extra >= 0 &&
                               nextpos - baselen - extra >= 0 &&
                               buf[cand - baselen - extra] == buf[nextpos - baselen - extra])
                            ++extra;
                        int ln = baselen + extra;
                        if (ln > best_len) { best_len = ln; best_ptr = cand; }
                    }
                }
            };
            try_candidate((uint32_t)v8, 8);
            if (g_matchways >= 2) try_candidate((uint32_t)(v8 >> 32), 8);
            try_candidate((uint32_t)v4, 4);
            if (g_matchways >= 2) try_candidate((uint32_t)(v4 >> 32), 4);
            if (best_len > 0) {
                match_ptr = best_ptr;
                match_len = min(2047, best_len);
            }
        }
        uint32_t np = (uint32_t)(pos + 1);
        if (g_matchways >= 2) {
            tab4[i4] = ((v4 & 0xffffffffULL) << 32) | (uint64_t)np;
            tab8[i8] = ((v8 & 0xffffffffULL) << 32) | (uint64_t)np;
        } else {
            tab4[i4] = (uint64_t)np;
            tab8[i8] = (uint64_t)np;
        }
    }
};

struct ArithEnc {
    uint32_t low = 0, high = 0xffffffffu, pending = 0;
    uint8_t cur = 0; int nbits = 0;
    vector<uint8_t> out;
    inline void raw_bit(int b) {
        cur = (uint8_t)((cur << 1) | (b & 1));
        if (++nbits == 8) { out.push_back(cur); cur = 0; nbits = 0; }
    }
    inline void emit(int b) { raw_bit(b); while (pending) { raw_bit(b ^ 1); --pending; } }
    inline void encode(int b, int p1) {
        uint32_t p0 = (uint32_t)(65536 - p1);
        uint64_t range = (uint64_t)high - low + 1;
        uint32_t mid = low + (uint32_t)(((range * p0) >> 16) - 1);
        if (b == 0) high = mid; else low = mid + 1;
        for (;;) {
            if (high < 0x80000000u) emit(0);
            else if (low >= 0x80000000u) { emit(1); low -= 0x80000000u; high -= 0x80000000u; }
            else if (low >= 0x40000000u && high < 0xc0000000u) {
                ++pending; low -= 0x40000000u; high -= 0x40000000u;
            } else break;
            low <<= 1; high = (high << 1) | 1u;
        }
    }
    inline void finish() {
        ++pending;
        if (low < 0x40000000u) emit(0); else emit(1);
        if (nbits > 0) { cur = (uint8_t)(cur << (8 - nbits)); out.push_back(cur); cur = 0; nbits = 0; }
    }
};

struct ArithDec {
    const uint8_t* data = nullptr; size_t size = 0, byte_idx = 0; int bit_idx = 0;
    uint32_t low = 0, high = 0xffffffffu, value = 0;
    inline int raw_bit() {
        if (byte_idx >= size) return 0;
        int b = (data[byte_idx] >> (7 - bit_idx)) & 1;
        if (++bit_idx == 8) { bit_idx = 0; ++byte_idx; }
        return b;
    }
    void init(const uint8_t* d, size_t sz) {
        data = d; size = sz; byte_idx = 0; bit_idx = 0; low = 0; high = 0xffffffffu; value = 0;
        for (int i = 0; i < 32; ++i) value = (value << 1) | (uint32_t)raw_bit();
    }
    inline int decode(int p1) {
        uint32_t p0 = (uint32_t)(65536 - p1);
        uint64_t range = (uint64_t)high - low + 1;
        uint32_t mid = low + (uint32_t)(((range * p0) >> 16) - 1);
        int b;
        if (value <= mid) { b = 0; high = mid; }
        else { b = 1; low = mid + 1; }
        for (;;) {
            if (high < 0x80000000u) {}
            else if (low >= 0x80000000u) {
                value -= 0x80000000u; low -= 0x80000000u; high -= 0x80000000u;
            } else if (low >= 0x40000000u && high < 0xc0000000u) {
                value -= 0x40000000u; low -= 0x40000000u; high -= 0x40000000u;
            } else break;
            low <<= 1; high = (high << 1) | 1u;
            value = (value << 1) | (uint32_t)raw_bit();
        }
        return b;
    }
};

template <bool ENCODE>
static void run_stream(Predictor &pr, ArithEnc &enc, ArithDec &dec, uint8_t *data, size_t n) {
    for (size_t pos = 0; pos < n; ++pos) {
        pr.compute_contexts();
        int c0 = 1, nib = 1, byte = 0;
        bool mactive_byte = (pr.match_len > 0);
        bool match_ok = mactive_byte;
        int match_byte = mactive_byte ? pr.buf[pr.match_ptr] : 0;
        int match_eb = 0, match_idx = 0;

        for (int bp = 0; bp < 8; ++bp) {
            if (bp == 0 || bp == 4) {
                uint64_t hn = (bp == 4) ? (uint64_t)(c0 - 16) + 1 : 0;
                for (int i = 0; i < NMODELS; ++i) {
                    uint64_t zz = pr.z[i];
                    if (bp == 4) zz ^= hn * GOLD;
                    pr.entry[i] = pr.cm[i].lookup(zz);
                }
                nib = 1;
            }
            int S = 0;
            int lvals[NMODELS];
            for (int i = 0; i < NMODELS; ++i) {
                uint8_t s = pr.entry[i][nib];
                uint32_t cell = pr.cm[i].cm.sm[bp * 256 + s];
                int p = (int)(cell >> 16);
                int lv = (int)stretch_tbl[p];
                lvals[i] = lv;
                S += pr.cm[i].weight * lv;
            }
            int mactive = 0, match_lm = 0;
            if (match_ok) {
                mactive = 1;
                match_eb = (match_byte >> (7 - bp)) & 1;
                int bkt = pr.len_bucket(pr.match_len);
                match_idx = (bkt * 8 + bp) * 2 + match_eb;
                int mp = (int)(pr.match_sm.sm[match_idx] >> 16);
                match_lm = (int)stretch_tbl[mp];
                S += pr.match_weight * match_lm;
            }
            S >>= WEIGHT_SHIFT;
            if (S < -SMAX) S = -SMAX;
            if (S > SMAX - 1) S = SMAX - 1;

            int idx1 = 0, rem1 = 0, idx2 = 0, rem2 = 0, idx3 = 0, rem3 = 0;
            int idx4 = 0, rem4 = 0, idx5 = 0, rem5 = 0, idx6 = 0, rem6 = 0, idx10 = 0, rem10 = 0;
            double neff4 = 0, neff5 = 0, neff6 = 0, neff10 = 0;
            int ctx1 = c0 & 255;
            int base2 = (int)((pr.w1 & 0xffffULL) * 2654435761ULL);
            int ctx2 = ((c0 * 0x9e3779b1u) ^ (uint32_t)base2) & pr.apm2.mask;
            int base_ms = 0;
            if (mactive) {
                int bkt = pr.len_bucket(pr.match_len);
                base_ms = 1 + (bkt * 2 + match_eb);
            } else base_ms = 0;
            int ctx3 = (c0 & 255) * 25 + base_ms;
            int prevb = (int)(pr.w1 & 0xffULL);
            int ctx4 = ((c0 & 255) << 8) | prevb;
            int ctx5 = ((c0 & 255) << 9) | (prevb << 1) | (mactive ? 1 : 0);
            uint64_t k6 = ((uint64_t)c0 * GOLD) ^
                          ((pr.w1 & 0xffffffULL) * C2);
            int ctx6 = (int)((mix64(k6) >> 16) & (uint64_t)pr.apm6.mask);
            uint64_t k10 = ((uint64_t)c0 * GOLD) ^
                           ((uint64_t)prevb * C2) ^
                           ((uint64_t)base_ms * C3);
            int ctx10 = (int)((mix64(k10) >> 16) & (uint64_t)pr.apm10.mask);

            int p1 = pr.apm1.predict(ctx1, S, idx1, rem1, neff4);
            int p2 = pr.apm2.predict(ctx2, stretch_tbl[p1], idx2, rem2, neff4);
            int p3 = pr.apm3.predict(ctx3, S, idx3, rem3, neff4);
            int p4 = pr.apm4.predict(ctx4, S, idx4, rem4, neff4);
            int p5 = pr.apm5.predict(ctx5, S, idx5, rem5, neff5);
            int p6 = pr.apm6.predict(ctx6, S, idx6, rem6, neff6);
            int p10 = pr.apm10.predict(ctx10, S, idx10, rem10, neff10);

            int pbase = clamp_p((p2 + 2 * p3) / 3);
            int p4s = clamp_p((int)lround(pbase + (p4 - pbase) * (neff4 / (neff4 + g_beta4))));
            int p5s = clamp_p((int)lround(pbase + (p5 - pbase) * (neff5 / (neff5 + g_beta5))));
            int pcoarse = clamp_p((p2 + 2 * p3 + 4 * p4s + p5s) / 8);
            int p6s = clamp_p((int)lround(pcoarse + (p6 - pcoarse) * (neff6 / (neff6 + g_fine_beta))));
            int p10s = clamp_p((int)lround(pcoarse + (p10 - pcoarse) * (neff10 / (neff10 + g_fine_beta))));
            long long num = (long long)p2 + 2LL * p3 + 4LL * p4s + p5s +
                            256LL * p6s + 128LL * p10s;
            int pf = clamp_p((int)(num / 392));

            int bit;
            if constexpr (ENCODE) {
                bit = (data[pos] >> (7 - bp)) & 1;
                enc.encode(bit, pf);
            } else {
                bit = dec.decode(pf);
            }

            for (int i = 0; i < NMODELS; ++i) {
                uint8_t s = pr.entry[i][nib];
                uint32_t &cell = pr.cm[i].cm.sm[bp * 256 + s];
                cell_update(cell, bit, g_capsm);
                pr.entry[i][nib] = trans_tbl[s][bit];
            }
            if (mactive) {
                cell_update(pr.match_sm.sm[match_idx], bit, g_capsm);
                if (bit != match_eb) match_ok = false;
            }
            pr.apm1.update(idx1, bit);
            pr.apm2.update(idx2, bit);
            pr.apm3.update(idx3, bit);
            pr.apm4.update(idx4, bit);
            pr.apm5.update(idx5, bit);
            pr.apm6.update(idx6, bit);
            pr.apm10.update(idx10, bit);

            nib = nib * 2 + bit;
            c0 = (c0 << 1) | bit;
            byte = (byte << 1) | bit;
        }

        pr.buf[pos + 256] = (uint8_t)byte;
        pr.update_state_after_byte((uint8_t)byte);
        pr.update_match_after_byte((int)(pos + 256), mactive_byte && match_ok);
        if constexpr (!ENCODE) data[pos] = (uint8_t)byte;
    }
}

static void write_u64_le(FILE* f, uint64_t x) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(x >> (8 * i));
    fwrite(b, 1, 8, f);
}
static uint64_t read_u64_le(FILE* f) {
    uint8_t b[8];
    if (fread(b, 1, 8, f) != 8) return 0;
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= (uint64_t)b[i] << (8 * i);
    return x;
}

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s c|d input output\n", argv[0]); return 2; }
    if (const char* e = getenv("CM_WSCALE")) g_wscale = atoi(e);
    if (const char* e = getenv("CM_MW")) g_mw = atoi(e);
    if (const char* e = getenv("CM_EXTRAW")) g_extraw = atoi(e);
    if (const char* e = getenv("CM_TBITS")) g_tbits = atoi(e);
    if (const char* e = getenv("CM_EXTRA_DELTA")) g_extra_delta = atoi(e);
    if (const char* e = getenv("CM_APM6BITS")) g_apm6bits = atoi(e);
    if (const char* e = getenv("CM_APM10BITS")) g_apm10bits = atoi(e);
    if (const char* e = getenv("CM_BETA4")) g_beta4 = atof(e);
    if (const char* e = getenv("CM_BETA5")) g_beta5 = atof(e);
    if (const char* e = getenv("CM_FINE_BETA")) g_fine_beta = atof(e);
    if (const char* e = getenv("CM_MATCHWAYS")) g_matchways = atoi(e);
    if (const char* e = getenv("CM_ZERO_MASK")) g_zero_mask = strtoull(e, nullptr, 0);
    if (const char* e = getenv("CM_TRANS_THR")) g_trans_thr = atoi(e);
    if (const char* e = getenv("CM_RATECAP")) { g_ratecap = min(RATE_MAX, atoi(e)); g_capsm = g_capapm = g_ratecap; }
    if (const char* e = getenv("CM_CAPSM")) g_capsm = min(RATE_MAX, atoi(e));
    if (const char* e = getenv("CM_CAPAPM")) g_capapm = min(RATE_MAX, atoi(e));
    init_tables();

    bool enc_mode = (argv[1][0] == 'c');
    FILE* fi = fopen(argv[2], "rb");
    if (!fi) { perror("input"); return 2; }
    fseek(fi, 0, SEEK_END);
    long long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    if (fsz < 0) return 2;

    if (enc_mode) {
        size_t n = (size_t)fsz;
        vector<uint8_t> in(n);
        if (n && fread(in.data(), 1, n, fi) != n) return 2;
        fclose(fi);
        Predictor pr(n);
        ArithEnc enc; ArithDec dummy;
        run_stream<true>(pr, enc, dummy, in.data(), n);
        enc.finish();
        FILE* fo = fopen(argv[3], "wb");
        if (!fo) { perror("output"); return 2; }
        write_u64_le(fo, (uint64_t)n);
        if (!enc.out.empty()) fwrite(enc.out.data(), 1, enc.out.size(), fo);
        fclose(fo);
        fprintf(stderr, "encoded %zu -> %zu bytes (%.5f bpb)\n",
                n, enc.out.size() + 8, n ? (8.0 * (enc.out.size() + 8) / n) : 0.0);
    } else {
        uint64_t n64 = read_u64_le(fi);
        size_t n = (size_t)n64;
        long long rem = fsz - 8;
        vector<uint8_t> arch(rem > 0 ? (size_t)rem : 0);
        if (rem > 0 && fread(arch.data(), 1, (size_t)rem, fi) != (size_t)rem) return 2;
        fclose(fi);
        Predictor pr(n);
        ArithEnc dummy; ArithDec dec;
        dec.init(arch.data(), arch.size());
        vector<uint8_t> out(n);
        run_stream<false>(pr, dummy, dec, out.data(), n);
        FILE* fo = fopen(argv[3], "wb");
        if (!fo) { perror("output"); return 2; }
        if (n) fwrite(out.data(), 1, n, fo);
        fclose(fo);
        fprintf(stderr, "decoded %zu bytes\n", n);
    }
    return 0;
}
