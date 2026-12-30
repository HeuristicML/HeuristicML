#pragma once
#include "common.hpp"
#include "word_classes.hpp"

namespace smt {

// Compact bitext alignment for one sentence pair: list of (src_pos, tgt_pos) pairs
using SentAlignment = std::vector<std::pair<uint16_t, uint16_t>>;

// CSR Sparse Lexical Table P(y | x)
struct SparseLexTable {
    size_t num_x = 0;
    std::vector<uint32_t> offsets; // size num_x + 1
    std::vector<WordId> y_ids;
    std::vector<float> probs;
    std::vector<uint64_t> counts_fp; // fixed-point counts for bit-exact OpenMP atomic accumulation

    static constexpr double FP_SCALE = 1048576.0; // 2^20

    void build_structure(size_t V_x, size_t V_y,
                         const std::vector<std::vector<WordId>>& xs,
                         const std::vector<std::vector<WordId>>& ys) {
        num_x = V_x;
        // Collect unique y per x using per-sentence pairs + EPS_ID (0)
        std::vector<std::vector<WordId>> adj(V_x);
        // EPS_ID can emit any observed y
        std::vector<uint8_t> seen_y(V_y, 0);

        for (size_t s = 0; s < xs.size(); ++s) {
            const auto& sx = xs[s];
            const auto& sy = ys[s];
            for (WordId y : sy) {
                if (y < V_y) seen_y[y] = 1;
            }
            for (WordId x : sx) {
                for (WordId y : sy) {
                    adj[x].push_back(y);
                }
            }
        }
        for (WordId y = 0; y < V_y; ++y) {
            if (seen_y[y]) adj[EPS_ID].push_back(y);
        }

        offsets.assign(V_x + 1, 0);
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t x = 0; x < V_x; ++x) {
            auto& v = adj[x];
            if (!v.empty()) {
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
            }
        }

        uint32_t total = 0;
        for (size_t x = 0; x < V_x; ++x) {
            offsets[x] = total;
            total += static_cast<uint32_t>(adj[x].size());
        }
        offsets[V_x] = total;

        y_ids.resize(total);
        probs.resize(total);
        counts_fp.assign(total, 0);

        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t x = 0; x < V_x; ++x) {
            uint32_t base = offsets[x];
            const auto& v = adj[x];
            float unif = v.empty() ? 0.0f : (1.0f / static_cast<float>(v.size()));
            for (size_t i = 0; i < v.size(); ++i) {
                y_ids[base + i] = v[i];
                probs[base + i] = unif;
            }
            std::vector<WordId>().swap(adj[x]);
        }
    }

    inline int64_t find_index(WordId x, WordId y) const {
        if (x >= num_x) return -1;
        uint32_t b = offsets[x], e = offsets[x + 1];
        auto it = std::lower_bound(y_ids.begin() + b, y_ids.begin() + e, y);
        if (it != y_ids.begin() + e && *it == y) {
            return static_cast<int64_t>(it - y_ids.begin());
        }
        return -1;
    }

    inline float get_prob(WordId x, WordId y, float fallback = 1e-9f) const {
        int64_t idx = find_index(x, y);
        return idx >= 0 ? std::max(probs[idx], fallback) : fallback;
    }

    inline void add_count(int64_t idx, double c) {
        if (idx >= 0 && c > 0.0) {
            uint64_t fp = static_cast<uint64_t>(c * FP_SCALE + 0.5);
            if (fp > 0) {
                #pragma omp atomic
                counts_fp[idx] += fp;
            }
        }
    }

    void normalize(double smooth_alpha = 1e-4) {
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t x = 0; x < num_x; ++x) {
            uint32_t b = offsets[x], e = offsets[x + 1];
            if (b == e) continue;
            double sum = 0.0;
            for (uint32_t k = b; k < e; ++k) {
                sum += static_cast<double>(counts_fp[k]) / FP_SCALE;
            }
            uint32_t deg = e - b;
            double denom = sum + smooth_alpha * static_cast<double>(deg);
            if (denom <= 0.0) {
                float u = 1.0f / static_cast<float>(deg);
                for (uint32_t k = b; k < e; ++k) {
                    probs[k] = u;
                    counts_fp[k] = 0;
                }
            } else {
                for (uint32_t k = b; k < e; ++k) {
                    double val = (static_cast<double>(counts_fp[k]) / FP_SCALE + smooth_alpha) / denom;
                    probs[k] = static_cast<float>(std::max(1e-9, val));
                    counts_fp[k] = 0;
                }
            }
        }
    }
};

class WordAligner {
public:
    static constexpr int MAX_JUMP = 15;
    static constexpr int NUM_JUMP_BINS = 2 * MAX_JUMP + 1; // [-15 .. +15]

    SparseLexTable lex_ef; // P(e | f)
    SparseLexTable lex_fe; // P(f | e)

    static inline int jump_bin(int delta) {
        if (delta < -MAX_JUMP) return 0;
        if (delta > MAX_JUMP) return 2 * MAX_JUMP;
        return delta + MAX_JUMP;
    }

    std::vector<SentAlignment> train_and_align(
        const std::vector<std::vector<WordId>>& src_sents,
        const std::vector<std::vector<WordId>>& tgt_sents,
        size_t V_src, size_t V_tgt,
        const WordClusterer& src_cls,
        const WordClusterer& tgt_cls,
        int model1_iters = 5,
        int hmm_iters = 5) {

        auto t0 = std::chrono::steady_clock::now();
        size_t N = src_sents.size();
        lex_ef.build_structure(V_src, V_tgt, src_sents, tgt_sents);
        lex_fe.build_structure(V_tgt, V_src, tgt_sents, src_sents);
        std::cerr << "[Aligner] Built sparse lexical tables ("
                  << lex_ef.y_ids.size() << " pairs) in " << elapsed_sec(t0) << "s\n";

        // Precompute lexical CSR indices once across all 10 EM iterations (saves >1.2B binary searches!)
        std::vector<uint64_t> sent_pair_off(N + 1, 0);
        std::vector<uint64_t> sent_src_off(N + 1, 0);
        std::vector<uint64_t> sent_tgt_off(N + 1, 0);
        for (size_t s = 0; s < N; ++s) {
            uint64_t I = src_sents[s].size();
            uint64_t J = tgt_sents[s].size();
            sent_pair_off[s + 1] = sent_pair_off[s] + I * J;
            sent_src_off[s + 1] = sent_src_off[s] + I;
            sent_tgt_off[s + 1] = sent_tgt_off[s] + J;
        }
        std::vector<uint32_t> arena_ef(sent_pair_off[N]);
        std::vector<uint32_t> arena_fe(sent_pair_off[N]); // stored as [j * I + i] for cache-linear HMM!
        std::vector<int32_t> arena_null_ef(sent_tgt_off[N]);
        std::vector<int32_t> arena_null_fe(sent_src_off[N]);

        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t s = 0; s < N; ++s) {
            const auto& F = src_sents[s];
            const auto& E = tgt_sents[s];
            int I = static_cast<int>(F.size());
            int J = static_cast<int>(E.size());
            if (I == 0 || J == 0) continue;
            uint64_t poff = sent_pair_off[s];
            uint64_t soff = sent_src_off[s];
            uint64_t toff = sent_tgt_off[s];
            for (int j = 0; j < J; ++j) arena_null_ef[toff + j] = static_cast<int32_t>(lex_ef.find_index(EPS_ID, E[j]));
            for (int i = 0; i < I; ++i) arena_null_fe[soff + i] = static_cast<int32_t>(lex_fe.find_index(EPS_ID, F[i]));
            for (int i = 0; i < I; ++i) {
                for (int j = 0; j < J; ++j) {
                    arena_ef[poff + i * J + j] = static_cast<uint32_t>(lex_ef.find_index(F[i], E[j]));
                    arena_fe[poff + j * I + i] = static_cast<uint32_t>(lex_fe.find_index(E[j], F[i]));
                }
            }
        }
        std::cerr << "[Aligner] Pre-indexed bitext pairs (" << sent_pair_off[N] << " cells) in " << elapsed_sec(t0) << "s\n";

        const double p0_null = 0.08;

        // ---------------- Stage 1: Bidirectional + Agreement IBM Model 1 ----------------
        for (int iter = 0; iter < model1_iters; ++iter) {
            bool use_agree = (iter >= 3); // Final 2 Model-1 iterations use soft agreement
            #pragma omp parallel
            {
                std::vector<int64_t> idx_ef, idx_fe;
                std::vector<int64_t> null_ef, null_fe;
                std::vector<double> p_de, p_ed;

                #pragma omp for schedule(dynamic, 128)
                for (size_t s = 0; s < N; ++s) {
                    const auto& F = src_sents[s];
                    const auto& E = tgt_sents[s];
                    int I = static_cast<int>(F.size());
                    int J = static_cast<int>(E.size());
                    if (I == 0 || J == 0) continue;

                    const uint32_t* idx_ef = &arena_ef[sent_pair_off[s]];
                    const uint32_t* idx_fe_ji = &arena_fe[sent_pair_off[s]];
                    const int32_t* null_ef = &arena_null_ef[sent_tgt_off[s]];
                    const int32_t* null_fe = &arena_null_fe[sent_src_off[s]];

                    p_de.assign((I + 1) * J, 0.0);
                    p_ed.assign((J + 1) * I, 0.0);

                    // de -> en posteriors for each target e_j
                    double w_real_de = (1.0 - p0_null) / static_cast<double>(I);
                    for (int j = 0; j < J; ++j) {
                        double p_null = p0_null * (null_ef[j] >= 0 ? lex_ef.probs[null_ef[j]] : 1e-9);
                        double sum = p_null;
                        for (int i = 0; i < I; ++i) {
                            double v = w_real_de * lex_ef.probs[idx_ef[i * J + j]];
                            p_de[i * J + j] = v;
                            sum += v;
                        }
                        p_de[I * J + j] = p_null;
                        double inv = 1.0 / std::max(1e-30, sum);
                        for (int i = 0; i <= I; ++i) p_de[i * J + j] *= inv;
                    }

                    // en -> de posteriors for each source f_i
                    double w_real_ed = (1.0 - p0_null) / static_cast<double>(J);
                    for (int i = 0; i < I; ++i) {
                        double p_null = p0_null * (null_fe[i] >= 0 ? lex_fe.probs[null_fe[i]] : 1e-9);
                        double sum = p_null;
                        for (int j = 0; j < J; ++j) {
                            double v = w_real_ed * lex_fe.probs[idx_fe_ji[j * I + i]];
                            p_ed[j * I + i] = v;
                            sum += v;
                        }
                        p_ed[J * I + i] = p_null;
                        double inv = 1.0 / std::max(1e-30, sum);
                        for (int j = 0; j <= J; ++j) p_ed[j * I + i] *= inv;
                    }

                    if (use_agree) {
                        // Soft posterior agreement (Liang et al. 2006)
                        for (int j = 0; j < J; ++j) {
                            double sum = p_de[I * J + j] * 0.5;
                            p_de[I * J + j] *= 0.5;
                            for (int i = 0; i < I; ++i) {
                                p_de[i * J + j] *= (0.30 + 0.70 * p_ed[j * I + i]);
                                sum += p_de[i * J + j];
                            }
                            double inv = 1.0 / std::max(1e-30, sum);
                            for (int i = 0; i <= I; ++i) p_de[i * J + j] *= inv;
                        }
                        for (int i = 0; i < I; ++i) {
                            double sum = p_ed[J * I + i] * 0.5;
                            p_ed[J * I + i] *= 0.5;
                            for (int j = 0; j < J; ++j) {
                                p_ed[j * I + i] *= (0.30 + 0.70 * p_de[i * J + j]);
                                sum += p_ed[j * I + i];
                            }
                            double inv = 1.0 / std::max(1e-30, sum);
                            for (int j = 0; j <= J; ++j) p_ed[j * I + i] *= inv;
                        }
                    }

                    // Accumulate fixed-point counts
                    for (int j = 0; j < J; ++j) {
                        lex_ef.add_count(null_ef[j], p_de[I * J + j]);
                        for (int i = 0; i < I; ++i) {
                            lex_ef.add_count(idx_ef[i * J + j], p_de[i * J + j]);
                        }
                    }
                    for (int i = 0; i < I; ++i) {
                        lex_fe.add_count(null_fe[i], p_ed[J * I + i]);
                        for (int j = 0; j < J; ++j) {
                            lex_fe.add_count(idx_fe_ji[j * I + i], p_ed[j * I + i]);
                        }
                    }
                }
            }
            lex_ef.normalize(1e-5);
            lex_fe.normalize(1e-5);
        }
        std::cerr << "[Aligner] Finished Model 1 (" << model1_iters << " iters) in " << elapsed_sec(t0) << "s\n";

        // ---------------- Stage 2: 2I-State Word-Class-Conditioned Agreement HMM ----------------
        int C_src = src_cls.num_classes;
        int C_tgt = tgt_cls.num_classes;

        // Jump distributions conditioned on previous word class: P(bin | prev_cls)
        // Initialize softly favoring +1 step (monotonic prior) so iter 0 starts cleanly
        std::vector<double> jump_de(C_src * NUM_JUMP_BINS, 0.0);
        std::vector<double> jump_ed(C_tgt * NUM_JUMP_BINS, 0.0);
        std::vector<double> init_de(MAX_JUMP + 1, 1.0 / (MAX_JUMP + 1));
        std::vector<double> init_ed(MAX_JUMP + 1, 1.0 / (MAX_JUMP + 1));

        auto init_jump_prior = [](std::vector<double>& jmp, int C) {
            for (int c = 0; c < C; ++c) {
                double s = 0.0;
                for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                    int d = b - MAX_JUMP;
                    double w = std::exp(-0.35 * std::abs(d - 1)) + 0.02;
                    jmp[c * NUM_JUMP_BINS + b] = w;
                    s += w;
                }
                for (int b = 0; b < NUM_JUMP_BINS; ++b) jmp[c * NUM_JUMP_BINS + b] /= s;
            }
        };
        init_jump_prior(jump_de, C_src);
        init_jump_prior(jump_ed, C_tgt);

        for (int b = 0; b <= MAX_JUMP; ++b) {
            init_de[b] = std::exp(-0.35 * b) + 0.02;
            init_ed[b] = std::exp(-0.35 * b) + 0.02;
        }

        // Helper lambda for scaled 2I-state HMM forward-backward on one sentence direction
        // States X[0..I-1] generate observations Y[0..J-1]
        auto run_hmm_fb = [](const std::vector<WordId>& X,
                             const std::vector<WordId>& Y,
                             const SparseLexTable& lex,
                             const uint32_t* pair_idx,
                             const int32_t* null_idx,
                             const WordClusterer& x_cls,
                             const std::vector<double>& jmp_tbl,
                             const std::vector<double>& init_tbl,
                             double p0,
                             std::vector<double>& post_real, // out: [j * I + i]
                             std::vector<double>& post_null, // out: [j]
                             std::vector<double>& jmp_cnt_acc, // thread-local accumulator [C * B]
                             std::vector<double>& init_cnt_acc,
                             // reusable scratch buffers:
                             std::vector<double>& trans_mat,
                             std::vector<double>& alpha,
                             std::vector<double>& scale_inv,
                             std::vector<double>& sum_prev,
                             std::vector<double>& beta_cur,
                             std::vector<double>& beta_nxt,
                             std::vector<double>& w_curr) {
            int I = static_cast<int>(X.size());
            int J = static_cast<int>(Y.size());
            post_real.assign(J * I, 0.0);
            post_null.assign(J, 0.0);

            // Build row-normalized I x I real-state transition matrix trans_mat[i_prev * I + i_curr]
            trans_mat.resize(I * I);
            for (int ip = 0; ip < I; ++ip) {
                int c = x_cls.cls(X[ip]);
                const double* row_p = &jmp_tbl[c * NUM_JUMP_BINS];
                double rsum = 0.0;
                for (int ic = 0; ic < I; ++ic) {
                    double v = row_p[jump_bin(ic - ip)];
                    trans_mat[ip * I + ic] = v;
                    rsum += v;
                }
                double inv = 1.0 / std::max(1e-30, rsum);
                for (int ic = 0; ic < I; ++ic) trans_mat[ip * I + ic] *= inv;
            }

            alpha.assign(J * (2 * I), 0.0);
            scale_inv.assign(J, 1.0);
            sum_prev.resize(I);

            // j = 0 initialization
            double init_sum = 0.0;
            for (int i = 0; i < I; ++i) init_sum += init_tbl[std::min(i, MAX_JUMP)];
            double init_norm = (1.0 - p0) / std::max(1e-30, init_sum);
            double null_init_each = p0 / static_cast<double>(I);

            double em_null0 = (null_idx[0] >= 0) ? lex.probs[null_idx[0]] : 1e-9;
            double c0 = 0.0;
            for (int i = 0; i < I; ++i) {
                double em_i = lex.probs[pair_idx[i * J + 0]];
                double a_real = init_norm * init_tbl[std::min(i, MAX_JUMP)] * em_i;
                double a_null = null_init_each * em_null0;
                alpha[0 * (2 * I) + i] = a_real;
                alpha[0 * (2 * I) + I + i] = a_null;
                c0 += a_real + a_null;
            }
            scale_inv[0] = 1.0 / std::max(1e-100, c0);
            for (int s = 0; s < 2 * I; ++s) alpha[s] *= scale_inv[0];

            // Forward pass j = 1 .. J-1
            for (int j = 1; j < J; ++j) {
                const double* a_prev = &alpha[(j - 1) * (2 * I)];
                double* a_cur = &alpha[j * (2 * I)];
                for (int ip = 0; ip < I; ++ip) {
                    sum_prev[ip] = a_prev[ip] + a_prev[I + ip];
                }
                double em_null = (null_idx[j] >= 0) ? lex.probs[null_idx[j]] : 1e-9;
                double cj = 0.0;
                // Null states: diagonal memory transition ip -> I + ip
                for (int ip = 0; ip < I; ++ip) {
                    double v = p0 * sum_prev[ip] * em_null;
                    a_cur[I + ip] = v;
                    cj += v;
                }
                // Real states: ic
                for (int ic = 0; ic < I; ++ic) {
                    a_cur[ic] = 0.0;
                }
                for (int ip = 0; ip < I; ++ip) {
                    double sp = (1.0 - p0) * sum_prev[ip];
                    const double* tr = &trans_mat[ip * I];
                    for (int ic = 0; ic < I; ++ic) {
                        a_cur[ic] += sp * tr[ic];
                    }
                }
                for (int ic = 0; ic < I; ++ic) {
                    a_cur[ic] *= lex.probs[pair_idx[ic * J + j]];
                    cj += a_cur[ic];
                }
                scale_inv[j] = 1.0 / std::max(1e-100, cj);
                for (int s = 0; s < 2 * I; ++s) a_cur[s] *= scale_inv[j];
            }

            // Backward pass j = J-1 down to 0
            // Recall: beta[j][i] == beta[j][I + i] for all i! So beta only needs length I!
            beta_cur.assign(I, 1.0);
            beta_nxt.assign(I, 1.0);
            w_curr.resize(I);

            // Posteriors at j = J - 1
            {
                const double* a_last = &alpha[(J - 1) * (2 * I)];
                double psum = 0.0;
                double pnull = 0.0;
                for (int i = 0; i < I; ++i) {
                    post_real[(J - 1) * I + i] = a_last[i];
                    psum += a_last[i];
                    pnull += a_last[I + i];
                }
                post_null[J - 1] = pnull;
                psum += pnull;
                double inv = 1.0 / std::max(1e-30, psum);
                for (int i = 0; i < I; ++i) post_real[(J - 1) * I + i] *= inv;
                post_null[J - 1] *= inv;
            }

            for (int j = J - 2; j >= 0; --j) {
                std::swap(beta_cur, beta_nxt); // beta_nxt holds beta at j+1
                double em_null_nxt = (null_idx[j + 1] >= 0) ? lex.probs[null_idx[j + 1]] : 1e-9;
                for (int ic = 0; ic < I; ++ic) {
                    w_curr[ic] = (1.0 - p0) * lex.probs[pair_idx[ic * J + (j + 1)]] * beta_nxt[ic];
                }

                // Expected transition counts at step j -> j+1
                const double* a_j = &alpha[j * (2 * I)];
                for (int ip = 0; ip < I; ++ip) {
                    sum_prev[ip] = a_j[ip] + a_j[I + ip];
                }

                double xi_total = 0.0;
                for (int ip = 0; ip < I; ++ip) {
                    double null_term = p0 * em_null_nxt * beta_nxt[ip];
                    const double* tr = &trans_mat[ip * I];
                    double real_term = 0.0;
                    for (int ic = 0; ic < I; ++ic) {
                        real_term += tr[ic] * w_curr[ic];
                    }
                    beta_cur[ip] = (null_term + real_term) * scale_inv[j + 1];
                    xi_total += sum_prev[ip] * (null_term + real_term);
                }

                double xi_inv = 1.0 / std::max(1e-100, xi_total);
                for (int ip = 0; ip < I; ++ip) {
                    int c = x_cls.cls(X[ip]);
                    double* acc_row = &jmp_cnt_acc[c * NUM_JUMP_BINS];
                    double sp = sum_prev[ip] * xi_inv;
                    const double* tr = &trans_mat[ip * I];
                    for (int ic = 0; ic < I; ++ic) {
                        acc_row[jump_bin(ic - ip)] += sp * tr[ic] * w_curr[ic];
                    }
                }

                // State posteriors at step j
                double psum = 0.0;
                double pnull = 0.0;
                for (int i = 0; i < I; ++i) {
                    double vr = a_j[i] * beta_cur[i];
                    double vn = a_j[I + i] * beta_cur[i];
                    post_real[j * I + i] = vr;
                    psum += vr;
                    pnull += vn;
                }
                post_null[j] = pnull;
                psum += pnull;
                double inv = 1.0 / std::max(1e-30, psum);
                for (int i = 0; i < I; ++i) post_real[j * I + i] *= inv;
                post_null[j] *= inv;
            }

            // Initial position counts from j = 0
            for (int i = 0; i < I; ++i) {
                init_cnt_acc[std::min(i, MAX_JUMP)] += post_real[0 * I + i];
            }
        };

        std::vector<SentAlignment> final_alignments(N);

        for (int iter = 0; iter < hmm_iters; ++iter) {
            bool is_last = (iter == hmm_iters - 1);
            std::vector<uint64_t> global_jmp_de(C_src * NUM_JUMP_BINS, 0);
            std::vector<uint64_t> global_jmp_ed(C_tgt * NUM_JUMP_BINS, 0);
            std::vector<uint64_t> global_init_de(MAX_JUMP + 1, 0);
            std::vector<uint64_t> global_init_ed(MAX_JUMP + 1, 0);

            #pragma omp parallel
            {
                std::vector<double> loc_jmp_de(C_src * NUM_JUMP_BINS, 0.0);
                std::vector<double> loc_jmp_ed(C_tgt * NUM_JUMP_BINS, 0.0);
                std::vector<double> loc_init_de(MAX_JUMP + 1, 0.0);
                std::vector<double> loc_init_ed(MAX_JUMP + 1, 0.0);

                std::vector<int64_t> idx_ef, idx_fe, null_ef, null_fe;
                std::vector<double> post_de, post_de_null, post_ed, post_ed_null;
                std::vector<double> trans_mat, alpha, scale_inv, sum_prev, beta_cur, beta_nxt, w_curr;

                #pragma omp for schedule(dynamic, 64)
                for (size_t s = 0; s < N; ++s) {
                    const auto& F = src_sents[s];
                    const auto& E = tgt_sents[s];
                    int I = static_cast<int>(F.size());
                    int J = static_cast<int>(E.size());
                    if (I == 0 || J == 0) continue;

                    const uint32_t* idx_ef = &arena_ef[sent_pair_off[s]];
                    const uint32_t* idx_fe = &arena_fe[sent_pair_off[s]];
                    const int32_t* null_ef = &arena_null_ef[sent_tgt_off[s]];
                    const int32_t* null_fe = &arena_null_fe[sent_src_off[s]];

                    // Forward-backward de -> en (X=F, Y=E) -> post_de[j * I + i]
                    run_hmm_fb(F, E, lex_ef, idx_ef, null_ef, src_cls, jump_de, init_de, p0_null,
                               post_de, post_de_null, loc_jmp_de, loc_init_de,
                               trans_mat, alpha, scale_inv, sum_prev, beta_cur, beta_nxt, w_curr);

                    // Forward-backward en -> de (X=E, Y=F) -> post_ed[i * J + j]
                    run_hmm_fb(E, F, lex_fe, idx_fe, null_fe, tgt_cls, jump_ed, init_ed, p0_null,
                               post_ed, post_ed_null, loc_jmp_ed, loc_init_ed,
                               trans_mat, alpha, scale_inv, sum_prev, beta_cur, beta_nxt, w_curr);

                    if (is_last) {
                        // Extract symmetrized alignment using posterior-refined grow-diag-final-and
                        final_alignments[s] = symmetrize_gdfa(I, J, post_de, post_de_null, post_ed, post_ed_null);
                    }

                    // Soft Agreement M-step lexical accumulation (Liang et al. 2006)
                    for (int j = 0; j < J; ++j) {
                        double pn = post_de_null[j] * 0.45;
                        double sum = pn;
                        for (int i = 0; i < I; ++i) {
                            double g_de = post_de[j * I + i];
                            double g_ed = post_ed[i * J + j];
                            double agreed = g_de * (0.25 + 0.75 * g_ed);
                            post_de[j * I + i] = agreed;
                            sum += agreed;
                        }
                        double inv = 1.0 / std::max(1e-30, sum);
                        lex_ef.add_count(null_ef[j], pn * inv);
                        for (int i = 0; i < I; ++i) {
                            lex_ef.add_count(idx_ef[i * J + j], post_de[j * I + i] * inv);
                        }
                    }

                    for (int i = 0; i < I; ++i) {
                        double pn = post_ed_null[i] * 0.45;
                        double sum = pn;
                        for (int j = 0; j < J; ++j) {
                            // Note post_de was overwritten above, recover directional ratio cleanly?
                            // Wait: keep original directional or use symmetric geometric boost!
                            // Wait: post_de[j*I+i] already holds g_de*(0.25+0.75*g_ed), so use original g_de!
                            // Let's avoid using overwritten post_de by computing symmetric boost cleanly.
                            double g_ed = post_ed[i * J + j];
                            // Approximate original g_de = post_de / (0.25 + 0.75 * g_ed)
                            double g_de_orig = post_de[j * I + i] / (0.25 + 0.75 * g_ed);
                            double agreed = g_ed * (0.25 + 0.75 * g_de_orig);
                            post_ed[i * J + j] = agreed;
                            sum += agreed;
                        }
                        double inv = 1.0 / std::max(1e-30, sum);
                        lex_fe.add_count(null_fe[i], pn * inv);
                        for (int j = 0; j < J; ++j) {
                            lex_fe.add_count(idx_fe[j * I + i], post_ed[i * J + j] * inv);
                        }
                    }
                }

                // Deterministically merge fixed-point jump counts
                for (size_t k = 0; k < loc_jmp_de.size(); ++k) {
                    uint64_t v = static_cast<uint64_t>(loc_jmp_de[k] * SparseLexTable::FP_SCALE + 0.5);
                    #pragma omp atomic
                    global_jmp_de[k] += v;
                }
                for (size_t k = 0; k < loc_jmp_ed.size(); ++k) {
                    uint64_t v = static_cast<uint64_t>(loc_jmp_ed[k] * SparseLexTable::FP_SCALE + 0.5);
                    #pragma omp atomic
                    global_jmp_ed[k] += v;
                }
                for (size_t k = 0; k < loc_init_de.size(); ++k) {
                    uint64_t v = static_cast<uint64_t>(loc_init_de[k] * SparseLexTable::FP_SCALE + 0.5);
                    #pragma omp atomic
                    global_init_de[k] += v;
                }
                for (size_t k = 0; k < loc_init_ed.size(); ++k) {
                    uint64_t v = static_cast<uint64_t>(loc_init_ed[k] * SparseLexTable::FP_SCALE + 0.5);
                    #pragma omp atomic
                    global_init_ed[k] += v;
                }
            }

            // Normalize lexical & class-conditioned jump tables (interpolated with global jump marginal)
            lex_ef.normalize(1e-5);
            lex_fe.normalize(1e-5);
            normalize_jumps(global_jmp_de, C_src, jump_de);
            normalize_jumps(global_jmp_ed, C_tgt, jump_ed);
            normalize_vec(global_init_de, init_de);
            normalize_vec(global_init_ed, init_ed);
        }

        std::cerr << "[Aligner] Finished Agreement-HMM (" << hmm_iters << " iters) & symmetrization in "
                  << elapsed_sec(t0) << "s\n";
        return final_alignments;
    }

private:
    static void normalize_jumps(const std::vector<uint64_t>& counts_fp, int C, std::vector<double>& jmp_out) {
        std::vector<double> global_b(NUM_JUMP_BINS, 1.0);
        double g_sum = static_cast<double>(NUM_JUMP_BINS);
        for (int c = 0; c < C; ++c) {
            for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                double v = static_cast<double>(counts_fp[c * NUM_JUMP_BINS + b]) / SparseLexTable::FP_SCALE;
                global_b[b] += v;
                g_sum += v;
            }
        }
        for (int b = 0; b < NUM_JUMP_BINS; ++b) global_b[b] /= g_sum;

        for (int c = 0; c < C; ++c) {
            double c_sum = 0.0;
            for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                c_sum += static_cast<double>(counts_fp[c * NUM_JUMP_BINS + b]) / SparseLexTable::FP_SCALE;
            }
            // Prior smoothing of 20 pseudo-counts toward global jump distribution
            double tau = 20.0;
            for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                double v = static_cast<double>(counts_fp[c * NUM_JUMP_BINS + b]) / SparseLexTable::FP_SCALE;
                jmp_out[c * NUM_JUMP_BINS + b] = (v + tau * global_b[b]) / (c_sum + tau);
            }
        }
    }

    static void normalize_vec(const std::vector<uint64_t>& counts_fp, std::vector<double>& out) {
        double s = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<double>(counts_fp[i]) / SparseLexTable::FP_SCALE + 1.0;
            s += out[i];
        }
        for (size_t i = 0; i < out.size(); ++i) out[i] /= s;
    }

    // Posterior-refined directional alignments + Koehn grow-diag-final-and symmetrization
    static SentAlignment symmetrize_gdfa(int I, int J,
                                         const std::vector<double>& post_de, // [j * I + i]
                                         const std::vector<double>& post_de_null,
                                         const std::vector<double>& post_ed, // [i * J + j]
                                         const std::vector<double>& post_ed_null) {
        // Directional max-posterior alignments with mild agreement bonus
        std::vector<int> a_de(J, -1); // target j -> source i
        std::vector<int> a_ed(I, -1); // source i -> target j

        for (int j = 0; j < J; ++j) {
            double best = post_de_null[j] * 0.9;
            int best_i = -1;
            for (int i = 0; i < I; ++i) {
                double sc = post_de[j * I + i] * (0.5 + 0.5 * post_ed[i * J + j]);
                if (sc > best && post_de[j * I + i] >= 0.12) {
                    best = sc;
                    best_i = i;
                }
            }
            a_de[j] = best_i;
        }

        for (int i = 0; i < I; ++i) {
            double best = post_ed_null[i] * 0.9;
            int best_j = -1;
            for (int j = 0; j < J; ++j) {
                double sc = post_ed[i * J + j] * (0.5 + 0.5 * post_de[j * I + i]);
                if (sc > best && post_ed[i * J + j] >= 0.12) {
                    best = sc;
                    best_j = j;
                }
            }
            a_ed[i] = best_j;
        }

        // Grid representation: 0 = none, 1 = union, 2 = chosen (start with intersection + high-posterior agreement)
        std::vector<uint8_t> grid(I * J, 0);
        std::vector<uint8_t> cov_i(I, 0), cov_j(J, 0);

        for (int j = 0; j < J; ++j) {
            if (a_de[j] >= 0) grid[a_de[j] * J + j] = 1;
        }
        for (int i = 0; i < I; ++i) {
            if (a_ed[i] >= 0) {
                int j = a_ed[i];
                if (a_de[j] == i) {
                    grid[i * J + j] = 2;
                    cov_i[i] = 1;
                    cov_j[j] = 1;
                } else {
                    grid[i * J + j] = 1;
                }
            }
        }
        // Also seed strong joint posterior agreement links >= 0.35
        for (int i = 0; i < I; ++i) {
            for (int j = 0; j < J; ++j) {
                if (post_de[j * I + i] * post_ed[i * J + j] >= 0.35) {
                    grid[i * J + j] = 2;
                    cov_i[i] = 1;
                    cov_j[j] = 1;
                }
            }
        }

        // GROW-DIAG
        static const int di[8] = {-1, 0, 1, 0, -1, -1, 1, 1};
        static const int dj[8] = {0, -1, 0, 1, -1, 1, -1, 1};
        bool added = true;
        while (added) {
            added = false;
            for (int i = 0; i < I; ++i) {
                for (int j = 0; j < J; ++j) {
                    if (grid[i * J + j] == 2) {
                        for (int d = 0; d < 8; ++d) {
                            int ni = i + di[d], nj = j + dj[d];
                            if (ni >= 0 && ni < I && nj >= 0 && nj < J) {
                                if (grid[ni * J + nj] == 1 && (!cov_i[ni] || !cov_j[nj])) {
                                    grid[ni * J + nj] = 2;
                                    cov_i[ni] = 1;
                                    cov_j[nj] = 1;
                                    added = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // FINAL-AND (only add union points where BOTH ni and nj are still unaligned)
        for (int j = 0; j < J; ++j) {
            int i = a_de[j];
            if (i >= 0 && !cov_i[i] && !cov_j[j]) {
                grid[i * J + j] = 2;
                cov_i[i] = 1;
                cov_j[j] = 1;
            }
        }
        for (int i = 0; i < I; ++i) {
            int j = a_ed[i];
            if (j >= 0 && !cov_i[i] && !cov_j[j]) {
                grid[i * J + j] = 2;
                cov_i[i] = 1;
                cov_j[j] = 1;
            }
        }

        SentAlignment res;
        for (int i = 0; i < I; ++i) {
            for (int j = 0; j < J; ++j) {
                if (grid[i * J + j] == 2) {
                    res.push_back({static_cast<uint16_t>(i), static_cast<uint16_t>(j)});
                }
            }
        }
        return res;
    }
};

} // namespace smt
