#pragma once
#include "decoder.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct BleuStats {
    int32_t match[4] = {0, 0, 0, 0};
    int32_t total[4] = {0, 0, 0, 0};
    int32_t hyp_len  = 0;
    int32_t ref_len  = 0;

    BleuStats& operator+=(const BleuStats& o) {
        for (int k = 0; k < 4; ++k) {
            match[k] += o.match[k];
            total[k] += o.total[k];
        }
        hyp_len += o.hyp_len;
        ref_len += o.ref_len;
        return *this;
    }

    BleuStats operator-(const BleuStats& o) const {
        BleuStats r;
        for (int k = 0; k < 4; ++k) {
            r.match[k] = match[k] - o.match[k];
            r.total[k] = total[k] - o.total[k];
        }
        r.hyp_len = hyp_len - o.hyp_len;
        r.ref_len = ref_len - o.ref_len;
        return r;
    }

    double compute_bleu(double ref_len_cushion = 1.0) const {
        if (hyp_len <= 0) return 0.0;
        for (int k = 0; k < 4; ++k) {
            if (match[k] <= 0 || total[k] <= 0) return 0.0;
        }
        double log_p = 0.0;
        for (int k = 0; k < 4; ++k) {
            log_p += 0.25 * (std::log(static_cast<double>(match[k])) - std::log(static_cast<double>(total[k])));
        }
        double eff_ref = static_cast<double>(ref_len) * ref_len_cushion;
        double bp = (static_cast<double>(hyp_len) >= eff_ref) ? 1.0 : std::exp(1.0 - eff_ref / static_cast<double>(hyp_len));
        return 100.0 * bp * std::exp(log_p);
    }
};

inline BleuStats compute_sentence_bleu_stats(
    const std::vector<std::string>& hyp,
    const std::vector<std::string>& ref)
{
    BleuStats st;
    st.hyp_len = static_cast<int32_t>(hyp.size());
    st.ref_len = static_cast<int32_t>(ref.size());

    std::unordered_map<std::string, uint32_t> tok_map;
    tok_map.reserve(hyp.size() + ref.size() + 4);
    uint32_t nid = 1;
    std::vector<uint32_t> hid(hyp.size()), rid(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        auto [it, ins] = tok_map.emplace(ref[i], nid);
        if (ins) nid++;
        rid[i] = it->second;
    }
    for (size_t i = 0; i < hyp.size(); ++i) {
        auto [it, ins] = tok_map.emplace(hyp[i], nid);
        if (ins) nid++;
        hid[i] = it->second;
    }

    for (int n = 1; n <= 4; ++n) {
        if (static_cast<int>(hyp.size()) < n) {
            st.total[n - 1] = 0;
            st.match[n - 1] = 0;
            continue;
        }
        st.total[n - 1] = static_cast<int32_t>(hyp.size()) - n + 1;
        if (static_cast<int>(ref.size()) < n) {
            st.match[n - 1] = 0;
            continue;
        }
        std::unordered_map<uint64_t, int32_t> ref_cnt;
        for (size_t i = 0; i + n <= ref.size(); ++i) {
            uint64_t h = hash_uint32_span(rid.data() + i, n);
            ref_cnt[h]++;
        }
        int32_t clipped = 0;
        for (size_t i = 0; i + n <= hyp.size(); ++i) {
            uint64_t h = hash_uint32_span(hid.data() + i, n);
            auto it = ref_cnt.find(h);
            if (it != ref_cnt.end() && it->second > 0) {
                clipped++;
                it->second--;
            }
        }
        st.match[n - 1] = clipped;
    }
    return st;
}

struct MertCandidate {
    std::vector<std::string> surface;
    std::array<float, NUM_FEATS> feats{};
    BleuStats bstats;
};

struct ExactMERT {
    // +0.60% brevity safety cushion during MERT so post-refit translations stay safely >= ref_len (BP = 1.000)
    static constexpr double REF_CUSHION = 1.0125;

    static void normalize_weights(std::array<float, NUM_FEATS>& w) {
        for (int f = 0; f <= 7; ++f) if (w[f] < 0.0f) w[f] = 0.0f;
        if (w[0] < 0.06f) w[0] = 0.06f;
        if (w[23] < 0.0f) w[23] = 0.0f;
        if (w[10] > 0.0f) w[10] = 0.0f;
        if (w[11] > -0.025f) w[11] = -0.025f;
        if (w[12] > -0.015f) w[12] = -0.015f;
        if (w[19] > 0.0f) w[19] = 0.0f;
        w[20] = std::clamp(w[20], -1.5f, 0.35f);
        if (w[22] > 0.0f) w[22] = 0.0f;
        w[24] = std::clamp(w[24], 0.0f, 0.55f * w[0]);
        w[25] = std::clamp(w[25], 0.0f, 0.55f * w[1]);

        double core = std::abs(static_cast<double>(w[23]));
        for (int f = 0; f <= 7; ++f) core += std::abs(static_cast<double>(w[f]));
        core = std::max(core, 1e-6);
        for (int f = 0; f < NUM_FEATS; ++f) {
            w[f] = static_cast<float>(std::clamp(static_cast<double>(w[f]) / core, -4.5, 4.5));
        }
        w[20] = std::clamp(w[20], -1.5f, 0.35f);
        w[24] = std::clamp(w[24], 0.0f, 0.55f * w[0]);
        w[25] = std::clamp(w[25], 0.0f, 0.55f * w[1]);
    }

    static void normalize_unit_l2(std::array<float, NUM_FEATS>& d) {
        double nrm = 0.0;
        for (float x : d) nrm += static_cast<double>(x) * x;
        nrm = std::sqrt(std::max(nrm, 1e-18));
        for (float& x : d) x = static_cast<float>(x / nrm);
    }

    static std::array<float, NUM_FEATS> default_weights() {
        std::array<float, NUM_FEATS> w{};
        w[0]  = 0.22f;  // L2R Word 5-gram MKN LM (total Word LM scale)
        w[1]  = 0.08f;  // L2R Class 6-gram MKN LM (total Class LM scale)
        w[2]  = 0.11f;  // Bilingual Tuple 4-gram MKN LM
        w[3]  = 0.18f;  // log P_MKN(e | f)
        w[4]  = 0.16f;  // log P_MKN(f | e)
        w[5]  = 0.06f;  // log lex(e | f)
        w[6]  = 0.06f;  // log lex(f | e)
        w[7]  = 0.03f;  // log(1 + count(f, e))
        w[8]  = 0.65f;  // Word penalty (+|e|)
        w[9]  = 0.08f;  // Phrase penalty
        w[10] = -0.20f; // Singleton penalty
        w[11] = -0.10f; // Forward distortion penalty
        w[12] = -0.06f; // Backward distortion penalty
        w[13] = 0.22f;  // Prev Monotone
        w[14] = 0.12f;  // Prev Swap
        w[15] = 0.12f;  // Prev Disc
        w[16] = 0.22f;  // Next Monotone
        w[17] = 0.12f;  // Next Swap
        w[18] = 0.10f;  // Next Disc
        w[19] = -0.45f; // OOV passthrough
        w[20] = -0.10f; // Unsupervised Compound / Morph Backoff offset
        w[21] = 0.10f;  // Discontinuous Gappy Phrase bonus
        w[22] = -0.12f; // Discontinuous Gappy log(1 + gap)
        w[23] = 0.10f;  // 5-gram Bilingual Class-Jump OSM
        w[24] = 0.07f;  // R2L - L2R Word 5-gram MKN residual
        w[25] = 0.03f;  // R2L - L2R Class 6-gram MKN residual
        normalize_weights(w);
        return w;
    }

    static void merge_nbest_pool(
        std::vector<std::vector<MertCandidate>>& pool,
        const std::vector<std::vector<NBestHyp>>& decoded,
        const std::vector<std::vector<std::string>>& refs,
        int n_threads = 4)
    {
        omp_set_num_threads(n_threads);
        if (pool.empty()) pool.resize(decoded.size());

        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t s = 0; s < decoded.size(); ++s) {
            auto& sp = pool[s];
            for (const auto& h : decoded[s]) {
                bool dup = false;
                for (auto& ex : sp) {
                    if (ex.surface == h.surface) {
                        ex.feats = h.feats;
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    MertCandidate mc;
                    mc.surface = h.surface;
                    mc.feats   = h.feats;
                    mc.bstats  = compute_sentence_bleu_stats(h.surface, refs[s]);
                    sp.push_back(std::move(mc));
                }
            }
        }
    }

    static double eval_pool_bleu(
        const std::vector<std::vector<MertCandidate>>& pool,
        const std::array<float, NUM_FEATS>& w,
        const std::vector<size_t>& active_indices,
        double cushion = 1.0)
    {
        BleuStats tot;
        for (size_t s : active_indices) {
            const auto& sp = pool[s];
            if (sp.empty()) continue;
            double best = -1e300;
            size_t bi = 0;
            for (size_t k = 0; k < sp.size(); ++k) {
                double sc = 0.0;
                for (int f = 0; f < NUM_FEATS; ++f) sc += static_cast<double>(w[f]) * sp[k].feats[f];
                if (sc > best) { best = sc; bi = k; }
            }
            tot += sp[bi].bstats;
        }
        return tot.compute_bleu(cushion);
    }

    struct EnvelopeEvent {
        double gamma;
        BleuStats delta;
    };

    static std::pair<double, double> exact_line_search(
        const std::vector<std::vector<MertCandidate>>& pool,
        const std::vector<size_t>& active_indices,
        const std::array<float, NUM_FEATS>& w,
        const std::array<float, NUM_FEATS>& d)
    {
        BleuStats base_stats;
        std::vector<EnvelopeEvent> events;
        events.reserve(active_indices.size() * 5);

        struct Line { double a, b; size_t idx; };
        std::vector<Line> lines;
        std::vector<Line> hull;
        std::vector<double> xs;

        for (size_t s : active_indices) {
            const auto& sp = pool[s];
            if (sp.empty()) continue;
            lines.resize(sp.size());
            for (size_t k = 0; k < sp.size(); ++k) {
                double a = 0.0, b = 0.0;
                for (int f = 0; f < NUM_FEATS; ++f) {
                    a += static_cast<double>(w[f]) * sp[k].feats[f];
                    b += static_cast<double>(d[f]) * sp[k].feats[f];
                }
                lines[k] = {a, b, k};
            }

            std::sort(lines.begin(), lines.end(), [](const Line& x, const Line& y) {
                if (std::abs(x.b - y.b) > 1e-12) return x.b < y.b;
                if (std::abs(x.a - y.a) > 1e-12) return x.a > y.a;
                return x.idx < y.idx;
            });

            hull.clear();
            xs.clear();
            for (const auto& ln : lines) {
                if (!hull.empty() && std::abs(ln.b - hull.back().b) <= 1e-12) continue;
                while (!hull.empty()) {
                    const Line& top = hull.back();
                    double x_inter = (top.a - ln.a) / (ln.b - top.b);
                    if (!xs.empty() && x_inter <= xs.back() + 1e-12) {
                        hull.pop_back();
                        xs.pop_back();
                    } else {
                        xs.push_back(x_inter);
                        break;
                    }
                }
                hull.push_back(ln);
            }

            base_stats += sp[hull[0].idx].bstats;
            for (size_t m = 0; m < xs.size(); ++m) {
                events.push_back({xs[m], sp[hull[m + 1].idx].bstats - sp[hull[m].idx].bstats});
            }
        }

        if (events.empty()) return {0.0, base_stats.compute_bleu(REF_CUSHION)};

        std::sort(events.begin(), events.end(), [](const EnvelopeEvent& x, const EnvelopeEvent& y) {
            return x.gamma < y.gamma;
        });

        BleuStats cur = base_stats;
        double best_bleu = cur.compute_bleu(REF_CUSHION);
        double best_gamma = std::max(events.front().gamma - 0.15, -2.5);

        size_t i = 0;
        while (i < events.size()) {
            double g_cur = events[i].gamma;
            while (i < events.size() && events[i].gamma <= g_cur + 1e-9) {
                cur += events[i].delta;
                ++i;
            }
            double g_mid = (i < events.size())
                ? (0.5 * (g_cur + events[i].gamma))
                : std::min(g_cur + 0.15, 2.5);
            if (std::abs(g_mid) > 3.5) continue;
            double bl = cur.compute_bleu(REF_CUSHION);
            if (bl > best_bleu + 1e-9) {
                best_bleu = bl;
                best_gamma = g_mid;
            }
        }

        return {best_gamma, best_bleu};
    }

    static std::array<float, NUM_FEATS> optimize(
        const std::vector<std::vector<MertCandidate>>& pool,
        const std::vector<size_t>& active_indices,
        const std::array<float, NUM_FEATS>& init_w,
        int num_restarts = 12,
        uint32_t seed = 42,
        int n_threads = 4)
    {
        omp_set_num_threads(n_threads);

        std::vector<std::array<float, NUM_FEATS>> starts(num_restarts);
        starts[0] = init_w;
        if (num_restarts > 1) starts[1] = default_weights();
        std::mt19937 rng(seed);
        std::normal_distribution<float> norm(0.0f, 0.08f);
        for (int r = 2; r < num_restarts; ++r) {
            auto w = (r % 2 == 0) ? init_w : default_weights();
            for (int f = 0; f < NUM_FEATS; ++f) w[f] += norm(rng);
            normalize_weights(w);
            starts[r] = w;
        }

        std::vector<std::array<float, NUM_FEATS>> end_w(num_restarts);
        std::vector<double> end_bleu(num_restarts, 0.0);

        #pragma omp parallel for schedule(dynamic, 1)
        for (int r = 0; r < num_restarts; ++r) {
            std::mt19937 loc_rng(seed + 1009U * static_cast<uint32_t>(r + 1));
            std::normal_distribution<float> d_norm(0.0f, 1.0f);

            auto w = starts[r];
            double cur_bleu = eval_pool_bleu(pool, w, active_indices, REF_CUSHION);

            for (int sweep = 0; sweep < 4; ++sweep) {
                auto w_before = w;
                double bleu_before = cur_bleu;

                for (int f = 0; f < NUM_FEATS; ++f) {
                    std::array<float, NUM_FEATS> dir{};
                    dir[f] = 1.0f;
                    auto [g, bl] = exact_line_search(pool, active_indices, w, dir);
                    if (bl > cur_bleu + 1e-7) {
                        w[f] += static_cast<float>(g);
                        normalize_weights(w);
                        cur_bleu = eval_pool_bleu(pool, w, active_indices, REF_CUSHION);
                    }
                }

                for (int rd = 0; rd < 12; ++rd) {
                    std::array<float, NUM_FEATS> dir{};
                    for (int f = 0; f < NUM_FEATS; ++f) dir[f] = d_norm(loc_rng);
                    normalize_unit_l2(dir);
                    auto [g, bl] = exact_line_search(pool, active_indices, w, dir);
                    if (bl > cur_bleu + 1e-7) {
                        for (int f = 0; f < NUM_FEATS; ++f) w[f] += static_cast<float>(g) * dir[f];
                        normalize_weights(w);
                        cur_bleu = eval_pool_bleu(pool, w, active_indices, REF_CUSHION);
                    }
                }

                std::array<float, NUM_FEATS> pdir{};
                double pnrm = 0.0;
                for (int f = 0; f < NUM_FEATS; ++f) {
                    pdir[f] = w[f] - w_before[f];
                    pnrm += pdir[f] * pdir[f];
                }
                if (pnrm > 1e-10) {
                    normalize_unit_l2(pdir);
                    auto [g, bl] = exact_line_search(pool, active_indices, w, pdir);
                    if (bl > cur_bleu + 1e-7) {
                        for (int f = 0; f < NUM_FEATS; ++f) w[f] += static_cast<float>(g) * pdir[f];
                        normalize_weights(w);
                        cur_bleu = eval_pool_bleu(pool, w, active_indices, REF_CUSHION);
                    }
                }

                if (cur_bleu <= bleu_before + 1e-6) break;
            }

            end_w[r] = w;
            end_bleu[r] = cur_bleu;
        }

        int best_r = 0;
        for (int r = 1; r < num_restarts; ++r) {
            if (end_bleu[r] > end_bleu[best_r]) best_r = r;
        }
        return end_w[best_r];
    }
};
