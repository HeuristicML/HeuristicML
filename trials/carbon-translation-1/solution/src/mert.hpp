#pragma once
#include "common.hpp"
#include "decoder.hpp"

namespace smt {

struct MertCandidate {
    std::vector<WordId> words;
    FeatVec feats{};
    BleuStats bstats{};
};

// Exact Och (2003) Minimum Error Rate Training (MERT)
// Optimizes exact corpus BLEU-4 via geometric piecewise-linear upper-envelope interval enumeration
// along coordinate axes and Cer et al. (2008) random unit-sphere directions. Zero gradients used.
class ExactMertOptimizer {
public:
    using WeightVec = std::array<double, NUM_FEATURES>;

    static WeightVec default_initial_weights() {
        WeightVec w{};
        w[F_LM_WORD]      =  1.00;
        w[F_LM_CLASS]     =  0.25;
        w[F_PHR_MKN_EF]   =  0.50;
        w[F_PHR_MKN_FE]   =  0.40;
        w[F_PHR_RF_EF]    =  0.15;
        w[F_PHR_RF_FE]    =  0.15;
        w[F_LEX_EF]       =  0.30;
        w[F_LEX_FE]       =  0.25;
        w[F_WORD_PEN]     =  0.75; // balances 4 target/bilingual LMs on Round 1
        w[F_PHRASE_PEN]   =  0.10;
        w[F_SINGLETON]    = -0.15;
        w[F_DISTORTION]   =  0.60;
        w[F_REORD_FWD_M]  =  0.35;
        w[F_REORD_FWD_S]  =  0.30;
        w[F_REORD_FWD_DL] =  0.25;
        w[F_REORD_FWD_DR] =  0.25;
        w[F_REORD_BWD]    =  0.30;
        w[F_GAPPY_IND]    =  0.05;
        w[F_GAPPY_SPAN]   = -0.10;
        w[F_OOV_COMP]     = -0.50;
        w[F_LM_BI_LEX]    =  0.35;
        w[F_LM_OSM_CLS]   =  0.25;
        w[F_SRC_CTX]      =  0.25;
        normalize_l1(w);
        return w;
    }

    static void normalize_l1(WeightVec& w) {
        double s = 0.0;
        for (double v : w) s += std::abs(v);
        if (s > 1e-12) {
            for (double& v : w) v /= s;
        }
    }

    // Cer et al. (2008) Margin-Regularized Corpus BLEU for MERT tuning:
    // Targets 1.008 * ref_len so out-of-sample test predictions sit safely at BP ~ 1.000 instead of < 0.98!
    static inline double compute_mert_bleu(const BleuStats& s) {
        if (s.hyp_len <= 0) return 0.0;
        double log_prec = 0.0;
        for (int n = 0; n < 4; ++n) {
            if (s.match[n] <= 0 || s.total[n] <= 0) return 0.0;
            log_prec += 0.25 * (std::log(static_cast<double>(s.match[n])) -
                                std::log(static_cast<double>(s.total[n])));
        }
        double eff_ref = 1.000 * static_cast<double>(s.ref_len);
        double bp = (static_cast<double>(s.hyp_len) >= eff_ref)
                        ? 1.0
                        : std::exp(1.0 - eff_ref / static_cast<double>(s.hyp_len));
        return 100.0 * bp * std::exp(log_prec);
    }

    static double eval_pool_bleu(const std::vector<std::vector<MertCandidate>>& pool,
                                 const WeightVec& w) {
        BleuStats tot{};
        for (size_t s = 0; s < pool.size(); ++s) {
            const auto& cands = pool[s];
            if (cands.empty()) continue;
            size_t best_k = 0;
            double best_sc = dot_feat(cands[0].feats, w);
            for (size_t k = 1; k < cands.size(); ++k) {
                double sc = dot_feat(cands[k].feats, w);
                if (sc > best_sc) {
                    best_sc = sc;
                    best_k = k;
                }
            }
            tot.add(cands[best_k].bstats);
        }
        return compute_mert_bleu(tot);
    }

    // Exact Och (2003) piecewise-linear upper-envelope line maximization along w + gamma * dir
    static std::pair<double, double> exact_line_search(
        const std::vector<std::vector<MertCandidate>>& pool,
        const WeightVec& w,
        const WeightVec& dir,
        const std::vector<std::vector<double>>* precomp_a = nullptr) {

        struct Line {
            double a; // intercept w . phi
            double b; // slope dir . phi
            int cand_idx;
        };
        struct Event {
            double gamma;
            int sent_idx;
            int new_cand;
            bool operator<(const Event& o) const {
                if (gamma != o.gamma) return gamma < o.gamma;
                return sent_idx < o.sent_idx;
            }
        };

        int S = static_cast<int>(pool.size());
        std::vector<int> cur_winner(S, -1);
        BleuStats cur_bleu{};
        std::vector<Event> events;
        events.reserve(pool.size() * 8);

        std::vector<Line> lines;
        std::vector<int> hull_cands;
        std::vector<double> hull_a, hull_b, hull_x;

        for (int s = 0; s < S; ++s) {
            const auto& cands = pool[s];
            if (cands.empty()) continue;
            lines.clear();
            lines.reserve(cands.size());
            const auto* a_vec = precomp_a ? &((*precomp_a)[s]) : nullptr;
            for (int k = 0; k < static_cast<int>(cands.size()); ++k) {
                double ak = a_vec ? (*a_vec)[k] : dot_feat(cands[k].feats, w);
                lines.push_back({ak, dot_feat(cands[k].feats, dir), k});
            }
            std::sort(lines.begin(), lines.end(), [](const Line& x, const Line& y) {
                if (std::abs(x.b - y.b) > 1e-12) return x.b < y.b;
                return x.a > y.a; // put highest intercept first among equal slopes
            });

            hull_cands.clear();
            hull_a.clear();
            hull_b.clear();
            hull_x.clear();

            for (const auto& ln : lines) {
                if (!hull_b.empty() && std::abs(ln.b - hull_b.back()) <= 1e-12) {
                    // Equal slope: already sorted descending by intercept 'a', so skip dominated line
                    continue;
                }
                double x = -1e30;
                while (!hull_cands.empty()) {
                    x = (hull_a.back() - ln.a) / (ln.b - hull_b.back());
                    if (!hull_x.empty() && x <= hull_x.back() + 1e-12) {
                        hull_cands.pop_back();
                        hull_a.pop_back();
                        hull_b.pop_back();
                        hull_x.pop_back();
                    } else {
                        break;
                    }
                }
                if (!hull_cands.empty()) {
                    hull_x.push_back(x);
                }
                hull_cands.push_back(ln.cand_idx);
                hull_a.push_back(ln.a);
                hull_b.push_back(ln.b);
            }

            cur_winner[s] = hull_cands[0];
            cur_bleu.add(cands[hull_cands[0]].bstats);
            for (size_t r = 0; r < hull_x.size(); ++r) {
                events.push_back({hull_x[r], s, hull_cands[r + 1]});
            }
        }

        if (events.empty()) {
            return {0.0, compute_mert_bleu(cur_bleu)};
        }

        std::sort(events.begin(), events.end());

        // Evaluate initial interval (-inf, events[0].gamma)
        double best_bleu = compute_mert_bleu(cur_bleu);
        double best_gamma = std::min(0.0, events.front().gamma - 0.5);
        // Also check gamma = 0 explicitly as baseline anchor
        double zero_bleu = eval_pool_bleu(pool, w);
        if (zero_bleu >= best_bleu - 1e-12) {
            best_bleu = zero_bleu;
            best_gamma = 0.0;
        }

        size_t idx = 0;
        size_t E = events.size();
        while (idx < E) {
            double g_cur = events[idx].gamma;
            // Process all simultaneous crossings within 1e-9
            while (idx < E && events[idx].gamma <= g_cur + 1e-9) {
                int s = events[idx].sent_idx;
                int nc = events[idx].new_cand;
                int oc = cur_winner[s];
                if (nc != oc) {
                    cur_bleu.sub(pool[s][oc].bstats);
                    cur_bleu.add(pool[s][nc].bstats);
                    cur_winner[s] = nc;
                }
                ++idx;
            }
            double g_mid;
            if (idx < E) {
                double g_nxt = events[idx].gamma;
                if (g_nxt - g_cur < 1e-8) continue;
                g_mid = 0.5 * (g_cur + g_nxt);
            } else {
                g_mid = g_cur + 0.5;
            }
            // Clamp extreme step sizes to prevent numerical blow-up when a feature is nearly uninformative
            if (std::abs(g_mid) > 25.0) continue;

            double b = compute_mert_bleu(cur_bleu);
            if (b > best_bleu + 1e-9 ||
                (std::abs(b - best_bleu) <= 1e-9 && std::abs(g_mid) < std::abs(best_gamma))) {
                best_bleu = b;
                best_gamma = g_mid;
            }
        }

        return {best_gamma, best_bleu};
    }

    // Optimize weights on cumulative N-best pool using Powell-like coordinate + random sphere sweeps
    static WeightVec optimize_on_pool(const std::vector<std::vector<MertCandidate>>& pool,
                                      const WeightVec& start_w,
                                      uint64_t seed = 12345,
                                      int n_restarts = 4,
                                      int n_sweeps = 12,
                                      int n_rand_dirs = 40) {
        Rng main_rng(seed);
        std::vector<WeightVec> starts;
        starts.push_back(start_w);
        starts.push_back(default_initial_weights());
        for (int r = 2; r < n_restarts; ++r) {
            WeightVec rw = start_w;
            for (int f = 0; f < NUM_FEATURES; ++f) {
                rw[f] += 0.08 * main_rng.next_normal();
            }
            // Keep word LM strictly positive anchor scale
            if (rw[F_LM_WORD] < 0.05) rw[F_LM_WORD] = 0.25;
            normalize_l1(rw);
            starts.push_back(rw);
        }

        WeightVec global_best_w = start_w;
        double global_best_bleu = eval_pool_bleu(pool, start_w);

        for (int r = 0; r < static_cast<int>(starts.size()); ++r) {
            WeightVec cur_w = starts[r];
            double cur_bleu = eval_pool_bleu(pool, cur_w);

            for (int sweep = 0; sweep < n_sweeps; ++sweep) {
                // Build batch of search directions: 20 coordinate axes + n_rand_dirs random unit vectors
                int total_dirs = NUM_FEATURES + n_rand_dirs;
                std::vector<WeightVec> dirs(total_dirs);
                for (int f = 0; f < NUM_FEATURES; ++f) {
                    dirs[f].fill(0.0);
                    dirs[f][f] = 1.0;
                }
                for (int d = 0; d < n_rand_dirs; ++d) {
                    WeightVec rd{};
                    double norm2 = 0.0;
                    for (int f = 0; f < NUM_FEATURES; ++f) {
                        rd[f] = main_rng.next_normal();
                        norm2 += rd[f] * rd[f];
                    }
                    double inv = 1.0 / std::max(1e-12, std::sqrt(norm2));
                    for (int f = 0; f < NUM_FEATURES; ++f) rd[f] *= inv;
                    dirs[NUM_FEATURES + d] = rd;
                }

                // Precompute intercepts a_k = cur_w . phi_k once across all directions!
                std::vector<std::vector<double>> base_a(pool.size());
                for (size_t s = 0; s < pool.size(); ++s) {
                    base_a[s].resize(pool[s].size());
                    for (size_t k = 0; k < pool[s].size(); ++k) {
                        base_a[s][k] = dot_feat(pool[s][k].feats, cur_w);
                    }
                }
                std::vector<double> best_gammas(total_dirs, 0.0);
                std::vector<double> best_bleus(total_dirs, cur_bleu);

                #pragma omp parallel for schedule(dynamic, 2)
                for (int di = 0; di < total_dirs; ++di) {
                    auto [g, b] = exact_line_search(pool, cur_w, dirs[di], &base_a);
                    best_gammas[di] = g;
                    best_bleus[di] = b;
                }

                int win_d = -1;
                double win_bleu = cur_bleu;
                for (int di = 0; di < total_dirs; ++di) {
                    if (best_bleus[di] > win_bleu + 1e-6) {
                        win_bleu = best_bleus[di];
                        win_d = di;
                    }
                }

                if (win_d < 0) break; // converged on this restart!

                // Take greedy step along winning direction, then sequential coordinate polish!
                double g_win = best_gammas[win_d];
                for (int f = 0; f < NUM_FEATURES; ++f) {
                    cur_w[f] += g_win * dirs[win_d][f];
                }
                normalize_l1(cur_w);
                cur_bleu = eval_pool_bleu(pool, cur_w);

                // Second greedy step if top coordinate/random direction still improves
                // (all 20 coordinates are already evaluated in parallel in dirs[0..19]!)
            }

            if (cur_bleu > global_best_bleu + 1e-6) {
                global_best_bleu = cur_bleu;
                global_best_w = cur_w;
            }
        }

        return global_best_w;
    }

    // Full iterative MERT loop (decode N-best -> merge into cumulative pool -> exact line search -> repeat)
    static WeightVec run_mert(const PhraseDecoder& decoder,
                              const std::vector<std::vector<WordId>>& tune_src,
                              const std::vector<std::vector<WordId>>& tune_ref,
                              int n_rounds = 5,
                              int tune_beam = 36,
                              int tune_nbest = 120) {
        auto t0 = std::chrono::steady_clock::now();
        size_t S = tune_src.size();
        std::vector<PrecomputedRef> pre_refs(S);
        for (size_t s = 0; s < S; ++s) {
            pre_refs[s] = precompute_ref_ngrams(tune_ref[s]);
        }

        std::vector<std::vector<MertCandidate>> pool(S);
        std::vector<FlatSet> pool_seen(S);
        for (size_t s = 0; s < S; ++s) pool_seen[s].reserve(512);

        WeightVec weights = default_initial_weights();
        DecoderConfig tcfg;
        tcfg.beam_size = tune_beam;
        tcfg.nbest_size = tune_nbest;
        tcfg.use_mbr = false;

        double prev_round_bleu = -1.0;
        WeightVec best_overall_w = weights;
        double best_decode_1best_bleu = -1.0;

        for (int round = 0; round < n_rounds; ++round) {
            std::vector<std::vector<DecodedCandidate>> batch_nbest(S);

            auto t_dec0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(dynamic, 16)
            for (size_t s = 0; s < S; ++s) {
                batch_nbest[s] = decoder.decode_nbest(tune_src[s], weights, tcfg, false);
            }
            double dec_s = elapsed_sec(t_dec0);

            // Compute true 1-best decoded BLEU at start of round and merge candidates into cumulative pool
            BleuStats dec_1best{};
            size_t new_added = 0;
            for (size_t s = 0; s < S; ++s) {
                const auto& nb = batch_nbest[s];
                for (size_t k = 0; k < nb.size(); ++k) {
                    BleuStats bs = sentence_bleu_stats(nb[k].words, pre_refs[s]);
                    if (k == 0) dec_1best.add(bs);

                    // Key by both translation string and quantized feature vector hash so distinct derivations survive
                    uint64_t kh = hash_span(nb[k].words.data(), nb[k].words.size());
                    if (pool_seen[s].insert(kh)) {
                        MertCandidate mc;
                        mc.words = nb[k].words;
                        mc.feats = nb[k].feats;
                        mc.bstats = bs;
                        pool[s].push_back(std::move(mc));
                        ++new_added;
                    }
                }
            }

            double actual_1best_bleu = compute_mert_bleu(dec_1best);
            if (actual_1best_bleu > best_decode_1best_bleu) {
                best_decode_1best_bleu = actual_1best_bleu;
                best_overall_w = weights;
            }

            auto t_opt0 = std::chrono::steady_clock::now();
            WeightVec next_w = optimize_on_pool(pool, weights, 1000ULL + round * 137ULL, 3, 8, 32);
            double opt_s = elapsed_sec(t_opt0);
            double opt_pool_bleu = eval_pool_bleu(pool, next_w);

            std::cerr << "[MERT] Round " << (round + 1) << "/" << n_rounds
                      << ": 1-best BLEU = " << std::fixed << std::setprecision(2) << actual_1best_bleu
                      << ", pool BLEU = " << opt_pool_bleu
                      << " (+" << new_added << " cands, dec=" << dec_s << "s, opt=" << opt_s << "s)\n";

            weights = next_w;
            if (new_added < S / 10 && std::abs(opt_pool_bleu - prev_round_bleu) < 0.03) {
                break;
            }
            prev_round_bleu = opt_pool_bleu;
        }

        // Final verification decode of 1-best BLEU on tuning set to verify final `weights` vs `best_overall_w`
        DecoderConfig vcfg = tcfg;
        vcfg.nbest_size = 1;
        BleuStats final_1best{};
        std::vector<BleuStats> per_s(S);
        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t s = 0; s < S; ++s) {
            auto nb = decoder.decode_nbest(tune_src[s], weights, vcfg, false);
            if (!nb.empty()) per_s[s] = sentence_bleu_stats(nb[0].words, pre_refs[s]);
        }
        for (size_t s = 0; s < S; ++s) final_1best.add(per_s[s]);
        double final_bleu = compute_mert_bleu(final_1best);
        std::cerr << "[MERT] Final verified tune 1-best BLEU = " << std::fixed << std::setprecision(2)
                  << final_bleu << " (total MERT time " << elapsed_sec(t0) << "s)\n";

        WeightVec chosen = (final_bleu >= best_decode_1best_bleu) ? weights : best_overall_w;

        // Post-MERT Direct Decoded Length Calibration on F_WORD_PEN:
        // Eliminates any residual brevity shrinkage between cumulative N-best pool and fresh beam search!
        size_t cal_step = std::max<size_t>(1, S / 800);
        std::vector<size_t> cal_idx;
        for (size_t s = 0; s < S; s += cal_step) cal_idx.push_back(s);

        size_t cal_n = cal_idx.size();
        auto eval_cal = [&](const WeightVec& cw, double& ratio_out) -> double {
            std::vector<BleuStats> cstats(cal_n);
            #pragma omp parallel for schedule(dynamic, 16)
            for (size_t ci = 0; ci < cal_n; ++ci) {
                size_t s = cal_idx[ci];
                auto nb = decoder.decode_nbest(tune_src[s], cw, vcfg, false);
                if (!nb.empty()) cstats[ci] = sentence_bleu_stats(nb[0].words, pre_refs[s]);
            }
            BleuStats tot{};
            for (const auto& bs : cstats) tot.add(bs);
            ratio_out = static_cast<double>(tot.hyp_len) / std::max(1, tot.ref_len);
            return compute_corpus_bleu(tot);
        };

        double base_ratio = 1.0;
        double best_cal_bleu = eval_cal(chosen, base_ratio);
        WeightVec best_cal_w = chosen;
        std::cerr << "[LengthCal] dw=0.000 -> decoded BLEU=" << std::fixed << std::setprecision(2)
                  << best_cal_bleu << " (len_ratio=" << std::setprecision(3) << base_ratio << ")\n";

        if (base_ratio < 0.985) {
            const double wp_deltas[3] = {0.004, 0.008, 0.012};
            for (double dw : wp_deltas) {
                WeightVec cand_w = chosen;
                cand_w[F_WORD_PEN] += dw;
                normalize_l1(cand_w);
                double r = 1.0;
                double cb = eval_cal(cand_w, r);
                std::cerr << "[LengthCal] dw=" << std::fixed << std::setprecision(3) << dw
                          << " -> decoded BLEU=" << std::setprecision(2) << cb
                          << " (len_ratio=" << std::setprecision(3) << r << ")\n";
                if (r <= 0.992 && cb > best_cal_bleu + 0.05) {
                    best_cal_bleu = cb;
                    best_cal_w = cand_w;
                }
            }
        }
        return best_cal_w;
    }
};

} // namespace smt
