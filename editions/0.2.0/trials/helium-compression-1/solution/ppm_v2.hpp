#pragma once
#include "common.hpp"
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>

namespace ppm_v2 {

// Compact, fast Byte-Level PPM-D (Orders 0..8, Method-D escape + full exclusion + update exclusion!)
// 100% pure empirical counts (NO NN, NO GD).
struct alignas(32) CtxSlot {
    uint32_t tag;     // 4 bytes (tag >= 1)
    uint16_t tot;     // 2 bytes
    uint8_t  n;       // 1 byte (0..12)
    uint8_t  pad;     // 1 byte
    uint8_t  sym[12]; // 12 bytes
    uint8_t  cnt[12]; // 12 bytes => 32 bytes exact!
};

struct PpmByteExpert {
    static constexpr int MAX_ORD = 8;
    uint32_t o0_cnt[256];
    uint32_t o0_tot = 0, o0_uniq = 0;
    uint8_t  o0_list[256];
    int      o0_list_n = 0;

    std::vector<uint16_t> o1_cnt;
    uint32_t o1_tot[256];
    uint16_t o1_uniq[256];

    std::vector<CtxSlot> tab[MAX_ORD + 1];
    uint32_t mask[MAX_ORD + 1];

    float dist[256];
    float pref[257];
    CtxSlot* active_slots[MAX_ORD + 1];
    uint32_t active_tag[MAX_ORD + 1];

    void init(int mem_level = 0) {
        std::memset(o0_cnt, 0, sizeof(o0_cnt));
        o0_tot = 0; o0_uniq = 0; o0_list_n = 0;
        o1_cnt.assign(256 * 256, 0);
        std::memset(o1_tot, 0, sizeof(o1_tot));
        std::memset(o1_uniq, 0, sizeof(o1_uniq));
        int d = mem_level;
        // Orders 2..8: 2^16..2^19 slots (32 B each)
        int bits[9] = {0, 0, 16 + d, 18 + d, 19 + d, 19 + d, 19 + d, 18 + d, 18 + d};
        for (int o = 2; o <= MAX_ORD; ++o) {
            size_t sz = (size_t)1 << bits[o];
            tab[o].assign(sz, CtxSlot{});
            mask[o] = (uint32_t)(sz - 1);
        }
        std::memset(active_slots, 0, sizeof(active_slots));
        std::memset(active_tag, 0, sizeof(active_tag));
    }

    static inline uint64_t h64(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    inline void prepare_byte(const uint8_t* data, size_t pos, int& out_best_ord) {
        uint64_t h = 0xcbf29ce484222325ULL;
        uint8_t b1 = pos >= 1 ? data[pos - 1] : 0;
        if (pos >= 1) h = (h ^ b1) * 0x100000001b3ULL;
        for (int o = 2; o <= MAX_ORD; ++o) {
            if (pos >= (size_t)o) {
                h = (h ^ data[pos - o]) * 0x100000001b3ULL;
                uint64_t hk = h64(h);
                uint32_t idx = (uint32_t)hk & mask[o];
                uint32_t tag = (uint32_t)(hk >> 32) | 1u;
                CtxSlot* s = &tab[o][idx];
                if (s->tag == tag) { active_slots[o] = s; active_tag[o] = tag; }
                else {
                    CtxSlot* s2 = &tab[o][idx ^ 1u];
                    if (s2->tag == tag) { active_slots[o] = s2; active_tag[o] = tag; }
                    else {
                        if (s->tag == 0) active_slots[o] = s;
                        else if (s2->tag == 0) active_slots[o] = s2;
                        else active_slots[o] = (s->tot <= s2->tot) ? s : s2;
                        active_tag[o] = tag;
                    }
                }
            } else {
                active_slots[o] = nullptr; active_tag[o] = 0;
            }
        }

        uint8_t excl[256];
        std::memset(excl, 0, 256);
        std::memset(dist, 0, sizeof(dist));
        float rem_mass = 1.0f;
        out_best_ord = 0;

        for (int o = MAX_ORD; o >= 2; --o) {
            CtxSlot* s = active_slots[o];
            if (!s || s->tag != active_tag[o] || s->n == 0) continue;
            uint32_t sum = 0, unq = 0;
            for (int k = 0; k < s->n; ++k) if (!excl[s->sym[k]]) { sum += s->cnt[k]; unq++; }
            if (unq == 0) continue;
            if (out_best_ord == 0) out_best_ord = o;
            float denom = (float)(2u * sum);
            float scale = rem_mass / denom;
            for (int k = 0; k < s->n; ++k) {
                uint8_t c = s->sym[k];
                if (!excl[c]) {
                    dist[c] += (float)(2u * s->cnt[k] - 1u) * scale;
                    excl[c] = 1;
                }
            }
            float esc_num = (float)(s->n >= 12 ? (unq + 1u) : unq);
            rem_mass *= esc_num / (denom + (s->n >= 12 ? 1.0f : 0.0f));
            if (rem_mass < 1e-4f) break;
        }

        if (pos >= 1 && o1_tot[b1] > 0 && rem_mass > 1e-4f) {
            const uint16_t* row = &o1_cnt[(size_t)b1 << 8];
            uint32_t sum = 0, unq = 0;
            // Iterate only active o0_list (smaller than 256!)
            for (int i = 0; i < o0_list_n; ++i) {
                uint8_t c = o0_list[i];
                uint16_t v = row[c];
                if (v && !excl[c]) { sum += v; unq++; }
            }
            if (unq > 0) {
                if (out_best_ord == 0) out_best_ord = 1;
                float denom = (float)(2u * sum);
                float scale = rem_mass / denom;
                for (int i = 0; i < o0_list_n; ++i) {
                    uint8_t c = o0_list[i];
                    uint16_t v = row[c];
                    if (v && !excl[c]) {
                        dist[c] += (float)(2u * v - 1u) * scale;
                        excl[c] = 1;
                    }
                }
                rem_mass *= ((float)unq / denom);
            }
        }

        if (o0_tot > 0 && rem_mass > 1e-4f) {
            uint32_t sum = 0, unq = 0;
            for (int i = 0; i < o0_list_n; ++i) {
                uint8_t c = o0_list[i];
                if (!excl[c]) { sum += o0_cnt[c]; unq++; }
            }
            if (unq > 0) {
                float denom = (float)(2u * sum);
                float scale = rem_mass / denom;
                for (int i = 0; i < o0_list_n; ++i) {
                    uint8_t c = o0_list[i];
                    if (!excl[c]) {
                        dist[c] += (float)(2u * o0_cnt[c] - 1u) * scale;
                        excl[c] = 1;
                    }
                }
                rem_mass *= ((float)unq / denom);
            }
        }

        if (rem_mass > 1e-5f) {
            int left = 0;
            for (int c = 0; c < 256; ++c) if (!excl[c]) left++;
            if (left > 0) {
                float u = rem_mass / (float)left;
                for (int c = 0; c < 256; ++c) if (!excl[c]) dist[c] += u;
            }
        }

        pref[0] = 0.0f;
        for (int c = 0; c < 256; ++c) pref[c + 1] = pref[c] + dist[c];
        float inv_tot = (pref[256] > 0.0f) ? (1.0f / pref[256]) : 1.0f;
        for (int c = 1; c <= 256; ++c) pref[c] *= inv_tot;
    }

    inline uint32_t get_bit_prob(int c0, int bpos) const {
        int sh = 8 - bpos;
        int lo = (c0 & ((1 << bpos) - 1)) << sh;
        int mid = lo | (1 << (sh - 1));
        int hi = lo + (1 << sh);
        float m0 = pref[mid] - pref[lo];
        float m1 = pref[hi] - pref[mid];
        float tot = m0 + m1;
        if (tot <= 1e-12f) return 32768u;
        int32_t p = (int32_t)((m1 / tot) * 65536.0f + 0.5f);
        return (uint32_t)(p < 1 ? 1 : (p >= 65535 ? 65535 : p));
    }

    inline void update_byte(const uint8_t* data, size_t pos, uint8_t sym) {
        bool already_found = false;
        for (int o = MAX_ORD; o >= 2; --o) {
            CtxSlot* s = active_slots[o];
            if (!s) continue;
            if (s->tag != active_tag[o]) {
                if (already_found) continue;
                s->tag = active_tag[o]; s->n = 1; s->tot = 1; s->sym[0] = sym; s->cnt[0] = 1;
                continue;
            }
            int found = -1;
            for (int k = 0; k < s->n; ++k) if (s->sym[k] == sym) { found = k; break; }
            if (found >= 0) {
                if (!already_found) {
                    s->cnt[found]++; s->tot++;
                    if (s->cnt[found] > 240 || s->tot > 16000) {
                        uint16_t nt = 0;
                        for (int k = 0; k < s->n; ++k) { s->cnt[k] = (uint8_t)((s->cnt[k] + 1) >> 1); nt += s->cnt[k]; }
                        s->tot = nt;
                    }
                    if (found > 0 && s->cnt[found] > s->cnt[found - 1]) {
                        std::swap(s->cnt[found], s->cnt[found - 1]);
                        std::swap(s->sym[found], s->sym[found - 1]);
                    }
                }
                already_found = true;
            } else if (!already_found) {
                if (s->n < 12) { s->sym[s->n] = sym; s->cnt[s->n] = 1; s->n++; s->tot++; }
                else {
                    int mn = 11;
                    for (int k = 10; k >= 0; --k) if (s->cnt[k] < s->cnt[mn]) mn = k;
                    if (s->cnt[mn] <= 1) { s->sym[mn] = sym; s->cnt[mn] = 1; }
                }
            }
        }
        if (pos >= 1) {
            uint8_t b1 = data[pos - 1];
            uint16_t* row = &o1_cnt[(size_t)b1 << 8];
            if (!already_found) {
                if (row[sym] == 0) o1_uniq[b1]++;
                row[sym]++; o1_tot[b1]++;
                if (o1_tot[b1] > 16000) {
                    uint32_t nt = 0;
                    for (int i = 0; i < o0_list_n; ++i) {
                        uint8_t c = o0_list[i];
                        if (row[c]) { row[c] = (uint16_t)((row[c] + 1) >> 1); nt += row[c]; }
                    }
                    o1_tot[b1] = nt;
                }
            } else if (row[sym] == 0) {
                row[sym] = 1; o1_uniq[b1]++; o1_tot[b1]++;
            }
        }
        if (o0_cnt[sym] == 0) { o0_uniq++; o0_list[o0_list_n++] = sym; }
        o0_cnt[sym]++; o0_tot++;
        if (o0_tot > 32000) {
            uint32_t nt = 0;
            for (int i = 0; i < o0_list_n; ++i) {
                uint8_t c = o0_list[i];
                o0_cnt[c] = (o0_cnt[c] + 1) >> 1; nt += o0_cnt[c];
            }
            o0_tot = nt;
        }
    }
};

} // namespace ppm_v2
