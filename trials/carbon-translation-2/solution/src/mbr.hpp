#pragma once
#include "decoder.hpp"
#include "mert.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <vector>

// Exact O(K * L) Linear-BLEU Minimum Bayes Risk (MBR) Decoder (Tromble et al., ACL 2008).
// Zero gradients, zero test-set coupling: calibrates discrete hyperparameters on tuning set,
// then decodes each test sentence strictly independently.
struct LinearBleuMBR {
    bool enabled = false;
    double tau = 1.5;
    double alpha_map = 0.25;
    double beta_short = 0.5;
    double beta_long  = 0.15;
    std::array<double, 4> inv_p = {1.5, 2.6, 4.2, 6.5}; // 1 / p_n from tuning set 1-best

    struct PreppedSent {
        size_t K = 0;
        std::vector<double> scores;
        std::vector<int32_t> lens;
        std::vector<std::array<std::vector<uint64_t>, 4>> keys; // [k][n] -> list of (ngram_hash, mult_r)
    };

    static PreppedSent prep_sentence(const std::vector<NBestHyp>& hyps) {
        PreppedSent ps;
        ps.K = hyps.size();
        if (ps.K == 0) return ps;
        ps.scores.resize(ps.K);
        ps.lens.resize(ps.K);
        ps.keys.resize(ps.K);

        std::unordered_map<std::string, uint32_t> tok_map;
        tok_map.reserve(256);
        uint32_t nid = 1;
        std::vector<uint32_t> hid;
        std::unordered_map<uint64_t, uint32_t> local_mult;

        for (size_t k = 0; k < ps.K; ++k) {
            ps.scores[k] = hyps[k].model_score;
            const auto& surf = hyps[k].surface;
            const int L = static_cast<int>(surf.size());
            ps.lens[k] = L;
            hid.resize(L);
            for (int i = 0; i < L; ++i) {
                auto [it, ins] = tok_map.emplace(surf[i], nid);
                if (ins) nid++;
                hid[i] = it->second;
            }
            for (int n = 1; n <= 4; ++n) {
                if (L < n) continue;
                auto& dst = ps.keys[k][n - 1];
                dst.reserve(L - n + 1);
                local_mult.clear();
                for (int i = 0; i + n <= L; ++i) {
                    uint64_t g = hash_uint32_span(hid.data() + i, static_cast<size_t>(n));
                    uint32_t r = ++local_mult[g];
                    uint64_t gr = g ^ ((static_cast<uint64_t>(r) * 8ULL + static_cast<uint64_t>(n)) * 0x9e3779b97f4a7c15ULL);
                    dst.push_back(gr);
                }
            }
        }
        return ps;
    }

    // Compute exact expected clipped matches E[min(c(g, h_k), c(g, h_m))] for all k in O(K * L)
    static void compute_expected_matches(
        const PreppedSent& ps,
        double tau_val,
        std::vector<std::array<double, 4>>& out_exp_m,
        double& out_exp_len,
        std::vector<double>& out_log_ratio)
    {
        const size_t K = ps.K;
        out_exp_m.assign(K, {0.0, 0.0, 0.0, 0.0});
        out_log_ratio.assign(K, 0.0);
        out_exp_len = 0.0;
        if (K == 0) return;

        double max_s = ps.scores[0];
        for (size_t k = 1; k < K; ++k) if (ps.scores[k] > max_s) max_s = ps.scores[k];

        std::vector<double> post(K);
        double z = 0.0;
        for (size_t k = 0; k < K; ++k) {
            post[k] = std::exp(std::max(-60.0, tau_val * (ps.scores[k] - max_s)));
            z += post[k];
        }
        double inv_z = 1.0 / std::max(z, 1e-30);
        for (size_t k = 0; k < K; ++k) {
            post[k] *= inv_z;
            out_exp_len += post[k] * static_cast<double>(ps.lens[k]);
            out_log_ratio[k] = tau_val * (ps.scores[k] - ps.scores[0]);
        }

        std::unordered_map<uint64_t, double> mass;
        mass.reserve(K * 24);
        for (size_t k = 0; k < K; ++k) {
            double pk = post[k];
            if (pk < 1e-12) continue;
            for (int n = 0; n < 4; ++n) {
                for (uint64_t gr : ps.keys[k][n]) {
                    mass[gr] += pk;
                }
            }
        }

        for (size_t k = 0; k < K; ++k) {
            for (int n = 0; n < 4; ++n) {
                double em = 0.0;
                for (uint64_t gr : ps.keys[k][n]) {
                    em += mass[gr];
                }
                out_exp_m[k][n] = em;
            }
        }
    }

    size_t select_best_index(
        const PreppedSent& ps,
        const std::vector<std::array<double, 4>>& exp_m,
        double exp_len,
        const std::vector<double>& log_ratio) const
    {
        if (!enabled || ps.K <= 1) return 0;
        double best_u = -1e300;
        size_t best_k = 0;
        for (size_t k = 0; k < ps.K; ++k) {
            double L = static_cast<double>(ps.lens[k]);
            double lin_b = 0.0;
            for (int n = 0; n < 4; ++n) {
                double tot_n = (ps.lens[k] > n) ? static_cast<double>(ps.lens[k] - n) : 0.0;
                lin_b += 0.25 * (exp_m[k][n] * inv_p[n] - tot_n);
            }
            double short_pen = (exp_len > L) ? (beta_short * (exp_len - L)) : 0.0;
            double long_pen  = (L > exp_len) ? (beta_long  * (L - exp_len)) : 0.0;
            double u = lin_b - short_pen - long_pen + alpha_map * log_ratio[k];
            if (u > best_u) {
                best_u = u;
                best_k = k;
            }
        }
        return best_k;
    }

    void fit(const std::vector<std::vector<NBestHyp>>& tune_nbest,
             const std::vector<std::vector<std::string>>& tune_refs,
             int n_threads = 4)
    {
        omp_set_num_threads(n_threads);
        const size_t N = tune_nbest.size();

        std::vector<PreppedSent> prepped(N);
        std::vector<std::vector<BleuStats>> bstats(N);

        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t s = 0; s < N; ++s) {
            prepped[s] = prep_sentence(tune_nbest[s]);
            bstats[s].resize(tune_nbest[s].size());
            for (size_t k = 0; k < tune_nbest[s].size(); ++k) {
                bstats[s][k] = compute_sentence_bleu_stats(tune_nbest[s][k].surface, tune_refs[s]);
            }
        }

        BleuStats map_tot;
        for (size_t s = 0; s < N; ++s) {
            if (!bstats[s].empty()) map_tot += bstats[s][0];
        }
        for (int n = 0; n < 4; ++n) {
            double pn = (map_tot.total[n] > 0)
                ? (static_cast<double>(map_tot.match[n]) / static_cast<double>(map_tot.total[n]))
                : 0.1;
            inv_p[n] = 1.0 / std::max(0.03, pn);
        }

        double map_bleu_raw  = map_tot.compute_bleu(1.0);
        double map_bleu_cush = map_tot.compute_bleu(ExactMERT::REF_CUSHION);

        const double taus[]   = {1.5, 3.0, 5.5, 9.0, 14.0, 22.0};
        const double alphas[] = {0.0, 0.10, 0.25, 0.50};
        const double bshorts[]= {0.0, 0.35, 0.75, 1.25};
        const double blongs[] = {0.0, 0.20, 0.45};

        double best_cush = map_bleu_cush;
        double best_raw  = map_bleu_raw;
        enabled = false;

        std::vector<std::vector<std::array<double, 4>>> all_exp_m(N);
        std::vector<double> all_exp_len(N, 0.0);
        std::vector<std::vector<double>> all_log_r(N);

        for (double tv : taus) {
            #pragma omp parallel for schedule(dynamic, 32)
            for (size_t s = 0; s < N; ++s) {
                compute_expected_matches(prepped[s], tv, all_exp_m[s], all_exp_len[s], all_log_r[s]);
            }

            for (double av : alphas) {
                for (double bsv : bshorts) {
                    for (double blv : blongs) {
                        LinearBleuMBR cand = *this;
                        cand.enabled = true;
                        cand.tau = tv;
                        cand.alpha_map = av;
                        cand.beta_short = bsv;
                        cand.beta_long = blv;

                        BleuStats tot;
                        for (size_t s = 0; s < N; ++s) {
                            if (bstats[s].empty()) continue;
                            size_t bi = cand.select_best_index(prepped[s], all_exp_m[s], all_exp_len[s], all_log_r[s]);
                            tot += bstats[s][bi];
                        }
                        double bl_cush = tot.compute_bleu(ExactMERT::REF_CUSHION);
                        double bl_raw  = tot.compute_bleu(1.0);
                        if (bl_cush > best_cush + 0.03 && bl_raw > map_bleu_raw + 0.03) {
                            best_cush = bl_cush;
                            best_raw  = bl_raw;
                            enabled = true;
                            tau = tv;
                            alpha_map = av;
                            beta_short = bsv;
                            beta_long = blv;
                        }
                    }
                }
            }
        }

        std::cerr << "  [MBR calibration] tune 1-best BLEU=" << map_bleu_raw
                  << " -> MBR BLEU=" << best_raw
                  << " (enabled=" << (enabled ? "yes" : "no")
                  << ", tau=" << tau << ", alpha=" << alpha_map
                  << ", b_short=" << beta_short << ", b_long=" << beta_long << ")\n";
    }

    std::vector<std::vector<std::string>> decode_mbr(
        const std::vector<std::vector<NBestHyp>>& eval_nbest,
        int n_threads = 4) const
    {
        omp_set_num_threads(n_threads);
        const size_t N = eval_nbest.size();
        std::vector<std::vector<std::string>> out(N);

        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t s = 0; s < N; ++s) {
            if (eval_nbest[s].empty()) {
                out[s] = {"."};
                continue;
            }
            if (!enabled || eval_nbest[s].size() == 1) {
                out[s] = eval_nbest[s][0].surface;
                continue;
            }
            PreppedSent ps = prep_sentence(eval_nbest[s]);
            std::vector<std::array<double, 4>> exp_m;
            double exp_len = 0.0;
            std::vector<double> log_r;
            compute_expected_matches(ps, tau, exp_m, exp_len, log_r);
            size_t bi = select_best_index(ps, exp_m, exp_len, log_r);
            out[s] = eval_nbest[s][bi].surface;
        }
        return out;
    }
};
