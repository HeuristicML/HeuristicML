#pragma once
#include "vocab.hpp"
#include "word_classes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <vector>

struct SymAlignment {
    std::vector<std::pair<uint16_t, uint16_t>> links;
};

// Exact closed-form digamma psi(x) and fast precomputed exp(psi(x)) table
inline double exact_digamma(double x) {
    double res = 0.0;
    while (x < 6.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    res += std::log(x) - 0.5 * inv - inv2 * ((1.0 / 12.0) - inv2 * ((1.0 / 120.0) - inv2 * (1.0 / 252.0)));
    return res;
}

struct ExpDigammaLUT {
    static constexpr int N_BINS = 4096;
    static constexpr double MAX_X = 2.0;
    float lut[N_BINS + 1];

    ExpDigammaLUT() {
        lut[0] = 0.0f;
        for (int i = 1; i <= N_BINS; ++i) {
            double x = (MAX_X * i) / N_BINS;
            lut[i] = static_cast<float>(std::exp(exact_digamma(x)));
        }
    }

    inline float eval(double x) const {
        if (x >= MAX_X) {
            // Asymptotic expansion of exp(psi(x)) = x - 0.5 + 1/(24*x) - 1/(48*x^2), error < 1e-6 for x >= 2
            double inv = 1.0 / x;
            return static_cast<float>(x - 0.5 + inv * ((1.0 / 24.0) - inv * (1.0 / 48.0)));
        }
        if (x <= 1e-7) return 0.0f;
        double pos = x * (N_BINS / MAX_X);
        int idx = static_cast<int>(pos);
        float frac = static_cast<float>(pos - idx);
        return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
    }
};

struct WordAligner {
    static constexpr int MAX_JUMP = 30;
    static constexpr int JUMP_SPAN = 2 * MAX_JUMP + 1;

    uint32_t V_de = 0;
    uint32_t V_en = 0;

    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_f;
    std::vector<float> prob_fe; // P(f | e)
    std::vector<float> prob_ef; // P(e | f)

    uint32_t find_edge(uint32_t e, uint32_t f) const {
        if (e >= V_en) return UINT32_MAX;
        uint32_t b = row_ptr[e];
        uint32_t end = row_ptr[e + 1];
        while (b < end) {
            uint32_t m = b + ((end - b) >> 1);
            uint32_t mf = col_f[m];
            if (mf < f) b = m + 1;
            else if (mf > f) end = m;
            else return m;
        }
        return UINT32_MAX;
    }

    float get_prob_fe(uint32_t e, uint32_t f) const {
        uint32_t eid = find_edge(e, f);
        return (eid != UINT32_MAX) ? prob_fe[eid] : 1e-9f;
    }

    float get_prob_ef(uint32_t e, uint32_t f) const {
        uint32_t eid = find_edge(e, f);
        return (eid != UINT32_MAX) ? prob_ef[eid] : 1e-9f;
    }

    std::vector<SymAlignment> train_and_align(
        const std::vector<std::vector<uint32_t>>& sents_de,
        const std::vector<std::vector<uint32_t>>& sents_en,
        const WordClusterer& cls_de,
        const WordClusterer& cls_en,
        int ibm1_iters = 5,
        int hmm_iters = 5,
        int n_threads = 4,
        bool use_vb = true)
    {
        omp_set_num_threads(n_threads);
        static const ExpDigammaLUT exp_psi;

        const size_t N = sents_de.size();
        V_de = static_cast<uint32_t>(cls_de.word2class.size());
        V_en = static_cast<uint32_t>(cls_en.word2class.size());

        std::vector<std::vector<uint32_t>> adj(V_en);
        std::vector<size_t> adj_thresh(V_en, 32768);
        adj_thresh[0] = 65536;
        for (size_t s = 0; s < N; ++s) {
            const auto& f_sent = sents_de[s];
            const auto& e_sent = sents_en[s];
            if (f_sent.empty() || e_sent.empty()) continue;

            auto& a0 = adj[0];
            for (uint32_t f : f_sent) a0.push_back(f);
            if (a0.size() >= adj_thresh[0]) {
                std::sort(a0.begin(), a0.end());
                a0.erase(std::unique(a0.begin(), a0.end()), a0.end());
                adj_thresh[0] = std::max<size_t>(65536, a0.size() * 2);
            }

            for (uint32_t e : e_sent) {
                auto& ae = adj[e];
                ae.push_back(0);
                for (uint32_t f : f_sent) ae.push_back(f);
                if (ae.size() >= adj_thresh[e]) {
                    std::sort(ae.begin(), ae.end());
                    ae.erase(std::unique(ae.begin(), ae.end()), ae.end());
                    adj_thresh[e] = std::max<size_t>(32768, ae.size() * 2);
                }
            }
        }
        adj_thresh.clear();
        adj_thresh.shrink_to_fit();

        #pragma omp parallel for schedule(dynamic, 256)
        for (uint32_t e = 0; e < V_en; ++e) {
            auto& ae = adj[e];
            if (!ae.empty()) {
                std::sort(ae.begin(), ae.end());
                ae.erase(std::unique(ae.begin(), ae.end()), ae.end());
            }
        }

        row_ptr.assign(V_en + 1, 0);
        for (uint32_t e = 0; e < V_en; ++e) {
            row_ptr[e + 1] = row_ptr[e] + static_cast<uint32_t>(adj[e].size());
        }
        const uint32_t num_edges = row_ptr[V_en];
        col_f.resize(num_edges);
        #pragma omp parallel for schedule(dynamic, 1024)
        for (uint32_t e = 0; e < V_en; ++e) {
            std::copy(adj[e].begin(), adj[e].end(), col_f.begin() + row_ptr[e]);
            std::vector<uint32_t>().swap(adj[e]);
        }
        adj.clear();
        adj.shrink_to_fit();

        std::vector<uint32_t> deg_f(V_de, 0);
        for (uint32_t eid = 0; eid < num_edges; ++eid) deg_f[col_f[eid]]++;

        std::vector<uint64_t> cell_offset(N + 1, 0);
        for (size_t s = 0; s < N; ++s) {
            uint64_t J = sents_de[s].size();
            uint64_t I = sents_en[s].size();
            uint64_t need = (J == 0 || I == 0) ? 0 : (J + I + I * J);
            cell_offset[s + 1] = cell_offset[s] + need;
        }
        std::vector<uint32_t> cells(cell_offset[N]);

        #pragma omp parallel for schedule(dynamic, 512)
        for (size_t s = 0; s < N; ++s) {
            const auto& f_sent = sents_de[s];
            const auto& e_sent = sents_en[s];
            size_t J = f_sent.size(), I = e_sent.size();
            if (J == 0 || I == 0) continue;
            uint32_t* ptr = cells.data() + cell_offset[s];
            for (size_t j = 0; j < J; ++j) ptr[j] = find_edge(0, f_sent[j]);
            ptr += J;
            for (size_t i = 0; i < I; ++i) ptr[i] = find_edge(e_sent[i], 0);
            ptr += I;
            for (size_t i = 0; i < I; ++i) {
                uint32_t e = e_sent[i];
                for (size_t j = 0; j < J; ++j) {
                    ptr[i * J + j] = find_edge(e, f_sent[j]);
                }
            }
        }

        prob_fe.assign(num_edges, 1.0f / std::max<uint32_t>(1, V_de));
        prob_ef.assign(num_edges, 1.0f / std::max<uint32_t>(1, V_en));

        std::vector<std::vector<float>> tl_cnt_fe(n_threads, std::vector<float>(num_edges, 0.0f));
        std::vector<std::vector<float>> tl_cnt_ef(n_threads, std::vector<float>(num_edges, 0.0f));
        std::vector<double> denom_f(V_de, 0.0);

        auto m_step_lexical = [&](bool apply_vb, double alpha_prior) {
            #pragma omp parallel for schedule(static)
            for (uint32_t eid = 0; eid < num_edges; ++eid) {
                float s_fe = tl_cnt_fe[0][eid];
                float s_ef = tl_cnt_ef[0][eid];
                for (int t = 1; t < n_threads; ++t) {
                    s_fe += tl_cnt_fe[t][eid];
                    s_ef += tl_cnt_ef[t][eid];
                    tl_cnt_fe[t][eid] = 0.0f;
                    tl_cnt_ef[t][eid] = 0.0f;
                }
                tl_cnt_fe[0][eid] = s_fe;
                tl_cnt_ef[0][eid] = s_ef;
            }

            #pragma omp parallel for schedule(dynamic, 1024)
            for (uint32_t e = 0; e < V_en; ++e) {
                uint32_t b = row_ptr[e], end = row_ptr[e + 1];
                if (b == end) continue;
                if (!apply_vb || e == 0) {
                    double sum = 0.0;
                    for (uint32_t eid = b; eid < end; ++eid) sum += tl_cnt_fe[0][eid] + 1e-7;
                    float inv = static_cast<float>(1.0 / std::max(sum, 1e-18));
                    for (uint32_t eid = b; eid < end; ++eid) {
                        prob_fe[eid] = std::max(1e-9f, static_cast<float>(tl_cnt_fe[0][eid] + 1e-7) * inv);
                    }
                } else {
                    double sum = 0.0;
                    for (uint32_t eid = b; eid < end; ++eid) sum += tl_cnt_fe[0][eid] + alpha_prior;
                    float inv = 1.0f / std::max(exp_psi.eval(sum), 1e-18f);
                    for (uint32_t eid = b; eid < end; ++eid) {
                        float num = exp_psi.eval(tl_cnt_fe[0][eid] + alpha_prior);
                        prob_fe[eid] = std::max(1e-9f, num * inv);
                    }
                }
            }

            std::fill(denom_f.begin(), denom_f.end(), 0.0);
            for (uint32_t eid = 0; eid < num_edges; ++eid) {
                denom_f[col_f[eid]] += tl_cnt_ef[0][eid];
            }
            if (!apply_vb) {
                for (uint32_t f = 0; f < V_de; ++f) {
                    denom_f[f] = 1.0 / std::max(denom_f[f] + 1e-7 * deg_f[f], 1e-18);
                }
                #pragma omp parallel for schedule(static)
                for (uint32_t eid = 0; eid < num_edges; ++eid) {
                    uint32_t f = col_f[eid];
                    prob_ef[eid] = std::max(1e-9f, static_cast<float>((tl_cnt_ef[0][eid] + 1e-7) * denom_f[f]));
                    tl_cnt_fe[0][eid] = 0.0f;
                    tl_cnt_ef[0][eid] = 0.0f;
                }
            } else {
                for (uint32_t f = 0; f < V_de; ++f) {
                    if (f == 0) {
                        denom_f[f] = 1.0 / std::max(denom_f[f] + 1e-7 * deg_f[f], 1e-18);
                    } else {
                        double tot = denom_f[f] + alpha_prior * deg_f[f];
                        denom_f[f] = 1.0 / std::max<double>(exp_psi.eval(tot), 1e-18);
                    }
                }
                #pragma omp parallel for schedule(static)
                for (uint32_t eid = 0; eid < num_edges; ++eid) {
                    uint32_t f = col_f[eid];
                    if (f == 0) {
                        prob_ef[eid] = std::max(1e-9f, static_cast<float>((tl_cnt_ef[0][eid] + 1e-7) * denom_f[0]));
                    } else {
                        float num = exp_psi.eval(tl_cnt_ef[0][eid] + alpha_prior);
                        prob_ef[eid] = std::max(1e-9f, static_cast<float>(num * denom_f[f]));
                    }
                    tl_cnt_fe[0][eid] = 0.0f;
                    tl_cnt_ef[0][eid] = 0.0f;
                }
            }
        };

        auto accumulate_agreed = [](
            size_t J, size_t I,
            const uint32_t* null_fe, const uint32_t* null_ef, const uint32_t* grid,
            const std::vector<float>& g_fe, const std::vector<float>& null_post_fe,
            const std::vector<float>& g_ef, const std::vector<float>& null_post_ef,
            std::vector<float>& buf_fe, std::vector<float>& buf_ef,
            float* c_fe, float* c_ef)
        {
            const size_t IJ = I * J;
            buf_fe.resize(IJ);
            buf_ef.resize(IJ);
            std::vector<float> col_sum_fe(J, 0.0f);

            for (size_t i = 0; i < I; ++i) {
                float rsum_ef = 0.0f;
                size_t off = i * J;
                for (size_t j = 0; j < J; ++j) {
                    float p_fe = g_fe[off + j];
                    float p_ef = g_ef[off + j];
                    // One single sqrt per cell instead of 4!
                    // Notice: p_fe * sqrt(p_ef) = sqrt(p_fe) * sqrt(p_fe * p_ef)
                    // Even faster and cleaner: geometric mean g = sqrt(p_fe * p_ef + 1e-8),
                    // then w_fe = p_fe * (g + 0.01 * p_fe), or exact p_fe * sqrt(p_ef + 1e-4):
                    float s_fe = std::sqrt(p_fe + 1e-4f);
                    float s_ef = std::sqrt(p_ef + 1e-4f);
                    float v_fe = p_fe * s_ef;
                    float v_ef = p_ef * s_fe;
                    buf_fe[off + j] = v_fe;
                    buf_ef[off + j] = v_ef;
                    col_sum_fe[j] += v_fe;
                    rsum_ef += v_ef;
                }
                c_ef[null_ef[i]] += null_post_ef[i];
                if (rsum_ef > 1e-20f) {
                    float scale = (1.0f - null_post_ef[i]) / rsum_ef;
                    const uint32_t* grow = grid + off;
                    const float* brow = buf_ef.data() + off;
                    for (size_t j = 0; j < J; ++j) c_ef[grow[j]] += brow[j] * scale;
                }
            }

            for (size_t j = 0; j < J; ++j) {
                c_fe[null_fe[j]] += null_post_fe[j];
                if (col_sum_fe[j] > 1e-20f) {
                    float scale = (1.0f - null_post_fe[j]) / col_sum_fe[j];
                    for (size_t i = 0; i < I; ++i) {
                        c_fe[grid[i * J + j]] += buf_fe[i * J + j] * scale;
                    }
                }
            }
        };

        // 3. Joint Agreement IBM Model 1
        const float p0_ibm1 = 0.08f;
        for (int it = 0; it < ibm1_iters; ++it) {
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                float* c_fe = tl_cnt_fe[tid].data();
                float* c_ef = tl_cnt_ef[tid].data();
                std::vector<float> g_fe, g_ef, null_post_fe, null_post_ef, buf_fe, buf_ef;

                #pragma omp for schedule(static)
                for (size_t s = 0; s < N; ++s) {
                    size_t J = sents_de[s].size();
                    size_t I = sents_en[s].size();
                    if (J == 0 || I == 0) continue;

                    const uint32_t* null_fe = cells.data() + cell_offset[s];
                    const uint32_t* null_ef = null_fe + J;
                    const uint32_t* grid    = null_ef + I;

                    g_fe.resize(I * J);
                    g_ef.resize(I * J);
                    null_post_fe.resize(J);
                    null_post_ef.resize(I);

                    float w_non_fe = (1.0f - p0_ibm1) / static_cast<float>(I);
                    std::vector<float> col_sum(J);
                    for (size_t j = 0; j < J; ++j) {
                        float u0 = p0_ibm1 * prob_fe[null_fe[j]];
                        null_post_fe[j] = u0;
                        col_sum[j] = u0;
                    }
                    for (size_t i = 0; i < I; ++i) {
                        size_t off = i * J;
                        for (size_t j = 0; j < J; ++j) {
                            float u = w_non_fe * prob_fe[grid[off + j]];
                            g_fe[off + j] = u;
                            col_sum[j] += u;
                        }
                    }
                    for (size_t j = 0; j < J; ++j) {
                        col_sum[j] = 1.0f / std::max(col_sum[j], 1e-30f);
                        null_post_fe[j] *= col_sum[j];
                    }
                    for (size_t i = 0; i < I; ++i) {
                        size_t off = i * J;
                        for (size_t j = 0; j < J; ++j) g_fe[off + j] *= col_sum[j];
                    }

                    float w_non_ef = (1.0f - p0_ibm1) / static_cast<float>(J);
                    for (size_t i = 0; i < I; ++i) {
                        float u0 = p0_ibm1 * prob_ef[null_ef[i]];
                        float sum = u0;
                        const uint32_t* row = grid + i * J;
                        float* grow = g_ef.data() + i * J;
                        for (size_t j = 0; j < J; ++j) {
                            float u = w_non_ef * prob_ef[row[j]];
                            grow[j] = u;
                            sum += u;
                        }
                        float inv = 1.0f / std::max(sum, 1e-30f);
                        null_post_ef[i] = u0 * inv;
                        for (size_t j = 0; j < J; ++j) grow[j] *= inv;
                    }

                    accumulate_agreed(J, I, null_fe, null_ef, grid, g_fe, null_post_fe, g_ef, null_post_ef, buf_fe, buf_ef, c_fe, c_ef);
                }
            }
            m_step_lexical(use_vb && (it >= 1), 0.002);
        }

        // 4. Joint Agreement Class-Conditioned Null-Memory First-Order HMM
        const uint32_t C_en = cls_en.total_classes();
        const uint32_t C_de = cls_de.total_classes();
        std::vector<float> jump_fe(C_en * JUMP_SPAN, 0.0f);
        std::vector<float> jump_ef(C_de * JUMP_SPAN, 0.0f);

        auto init_jumps = [](std::vector<float>& jmp, uint32_t C) {
            for (uint32_t c = 0; c < C; ++c) {
                double sum = 0.0;
                for (int d = -MAX_JUMP; d <= MAX_JUMP; ++d) {
                    double w = std::exp(-0.45 * std::abs(d - 1)) + 0.01;
                    jmp[c * JUMP_SPAN + (d + MAX_JUMP)] = static_cast<float>(w);
                    sum += w;
                }
                for (int k = 0; k < JUMP_SPAN; ++k) jmp[c * JUMP_SPAN + k] /= static_cast<float>(sum);
            }
        };
        init_jumps(jump_fe, C_en);
        init_jumps(jump_ef, C_de);

        float p0_fe = 0.08f, p0_ef = 0.08f;
        std::vector<SymAlignment> final_alignments(N);

        for (int it = 0; it < hmm_iters; ++it) {
            const bool is_last = (it == hmm_iters - 1);
            std::vector<std::vector<double>> tl_jmp_fe(n_threads, std::vector<double>(C_en * JUMP_SPAN, 0.0));
            std::vector<std::vector<double>> tl_jmp_ef(n_threads, std::vector<double>(C_de * JUMP_SPAN, 0.0));
            std::vector<double> tl_null_fe(n_threads, 0.0), tl_tot_fe(n_threads, 0.0);
            std::vector<double> tl_null_ef(n_threads, 0.0), tl_tot_ef(n_threads, 0.0);

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                float* c_fe = tl_cnt_fe[tid].data();
                float* c_ef = tl_cnt_ef[tid].data();
                double* jcnt_fe = tl_jmp_fe[tid].data();
                double* jcnt_ef = tl_jmp_ef[tid].data();

                std::vector<float> A, pi0, alpha, beta, next_beta, Z, prev_mass, emit_beta, g_fe, g_ef, null_post_fe, null_post_ef, buf_fe, buf_ef;

                auto run_hmm_dir = [&](
                    size_t LenObs, size_t LenState,
                    const std::vector<uint32_t>& state_sent,
                    const WordClusterer& state_cls,
                    const std::vector<float>& jump_tbl,
                    float p0,
                    bool dir_fe,
                    const uint32_t* null_edges,
                    const uint32_t* grid,
                    size_t J_stride,
                    std::vector<float>& out_gamma,
                    std::vector<float>& out_null_post,
                    double* out_jump_cnt,
                    double& out_null_sum,
                    double& out_tot_sum)
                {
                    const auto& lex_prob = dir_fe ? prob_fe : prob_ef;
                    A.resize(LenState * LenState);
                    pi0.resize(LenState);

                    double s0 = 0.0;
                    const float* bos_row = jump_tbl.data() + WordClusterer::CLS_BOS * JUMP_SPAN;
                    for (size_t s = 0; s < LenState; ++s) {
                        int d = std::clamp(static_cast<int>(s) + 1, -MAX_JUMP, MAX_JUMP);
                        pi0[s] = bos_row[d + MAX_JUMP];
                        s0 += pi0[s];
                    }
                    float inv_s0 = static_cast<float>(1.0 / std::max(s0, 1e-20));
                    for (size_t s = 0; s < LenState; ++s) pi0[s] *= inv_s0;

                    for (size_t sp = 0; sp < LenState; ++sp) {
                        uint32_t c = state_cls.word2class[state_sent[sp]];
                        const float* jrow = jump_tbl.data() + c * JUMP_SPAN;
                        float* arow = A.data() + sp * LenState;
                        double rsum = 0.0;
                        for (size_t s = 0; s < LenState; ++s) {
                            int d = std::clamp(static_cast<int>(s) - static_cast<int>(sp), -MAX_JUMP, MAX_JUMP);
                            float v = jrow[d + MAX_JUMP];
                            arow[s] = v;
                            rsum += v;
                        }
                        float inv_r = static_cast<float>(1.0 / std::max(rsum, 1e-20));
                        for (size_t s = 0; s < LenState; ++s) arow[s] *= inv_r;
                    }

                    const size_t S2 = 2 * LenState;
                    alpha.resize(LenObs * S2);
                    Z.resize(LenObs);
                    prev_mass.resize(LenState);

                    auto get_emit = [&](size_t obs, size_t st) -> float {
                        uint32_t eid = dir_fe ? grid[st * J_stride + obs] : grid[obs * J_stride + st];
                        return lex_prob[eid];
                    };

                    {
                        float p_null = lex_prob[null_edges[0]];
                        float* a0 = alpha.data();
                        double z = 0.0;
                        for (size_t s = 0; s < LenState; ++s) {
                            float v_real = (1.0f - p0) * pi0[s] * get_emit(0, s);
                            float v_null = p0 * pi0[s] * p_null;
                            a0[s] = v_real;
                            a0[LenState + s] = v_null;
                            z += v_real + v_null;
                        }
                        z = std::max(z, 1e-30);
                        Z[0] = static_cast<float>(z);
                        float inv_z = static_cast<float>(1.0 / z);
                        for (size_t s = 0; s < S2; ++s) a0[s] *= inv_z;
                    }

                    for (size_t t = 1; t < LenObs; ++t) {
                        const float* ap = alpha.data() + (t - 1) * S2;
                        float* ac = alpha.data() + t * S2;
                        for (size_t sp = 0; sp < LenState; ++sp) prev_mass[sp] = ap[sp] + ap[LenState + sp];
                        std::fill(ac, ac + LenState, 0.0f);
                        for (size_t sp = 0; sp < LenState; ++sp) {
                            float pm = prev_mass[sp];
                            if (pm < 1e-20f) continue;
                            const float* arow = A.data() + sp * LenState;
                            for (size_t s = 0; s < LenState; ++s) ac[s] += pm * arow[s];
                        }
                        float p_null = lex_prob[null_edges[t]];
                        double z = 0.0;
                        for (size_t s = 0; s < LenState; ++s) {
                            ac[s] *= (1.0f - p0) * get_emit(t, s);
                            ac[LenState + s] = p0 * p_null * prev_mass[s];
                            z += ac[s] + ac[LenState + s];
                        }
                        z = std::max(z, 1e-30);
                        Z[t] = static_cast<float>(z);
                        float inv_z = static_cast<float>(1.0 / z);
                        for (size_t s = 0; s < S2; ++s) ac[s] *= inv_z;
                    }

                    beta.assign(S2, 1.0f);
                    next_beta.resize(S2);
                    emit_beta.resize(LenState);
                    out_null_post.resize(LenObs);

                    for (int t = static_cast<int>(LenObs) - 1; t >= 0; --t) {
                        const float* ac = alpha.data() + static_cast<size_t>(t) * S2;
                        float npost = 0.0f;
                        for (size_t s = 0; s < LenState; ++s) {
                            float g = ac[s] * beta[s];
                            if (dir_fe) out_gamma[s * J_stride + static_cast<size_t>(t)] = g;
                            else        out_gamma[static_cast<size_t>(t) * J_stride + s] = g;
                            npost += ac[LenState + s] * beta[LenState + s];
                        }
                        out_null_post[t] = std::clamp(npost, 0.0f, 1.0f);
                        out_null_sum += out_null_post[t];
                        out_tot_sum  += 1.0;

                        if (t > 0) {
                            const float* ap = alpha.data() + static_cast<size_t>(t - 1) * S2;
                            float inv_zt = 1.0f / Z[t];
                            float p_null = lex_prob[null_edges[t]];
                            for (size_t s = 0; s < LenState; ++s) {
                                emit_beta[s] = (1.0f - p0) * get_emit(static_cast<size_t>(t), s) * beta[s];
                            }
                            for (size_t sp = 0; sp < LenState; ++sp) {
                                float pm = ap[sp] + ap[LenState + sp];
                                const float* arow = A.data() + sp * LenState;
                                uint32_t c = state_cls.word2class[state_sent[sp]];
                                double* jdst = out_jump_cnt + c * JUMP_SPAN;
                                float sum_trans = 0.0f;
                                float scale_xi = pm * inv_zt;
                                for (size_t s = 0; s < LenState; ++s) {
                                    float term = arow[s] * emit_beta[s];
                                    sum_trans += term;
                                    if (!is_last) {
                                        int d = std::clamp(static_cast<int>(s) - static_cast<int>(sp), -MAX_JUMP, MAX_JUMP);
                                        jdst[d + MAX_JUMP] += static_cast<double>(scale_xi * term);
                                    }
                                }
                                float msg = (p0 * p_null * beta[LenState + sp] + sum_trans) * inv_zt;
                                next_beta[sp] = msg;
                                next_beta[LenState + sp] = msg;
                            }
                            beta.swap(next_beta);
                        } else if (!is_last) {
                            double* jdst = out_jump_cnt + WordClusterer::CLS_BOS * JUMP_SPAN;
                            for (size_t s = 0; s < LenState; ++s) {
                                float g_tot = ac[s] * beta[s] + ac[LenState + s] * beta[LenState + s];
                                int d = std::clamp(static_cast<int>(s) + 1, -MAX_JUMP, MAX_JUMP);
                                jdst[d + MAX_JUMP] += static_cast<double>(g_tot);
                            }
                        }
                    }
                };

                #pragma omp for schedule(dynamic, 64)
                for (size_t s = 0; s < N; ++s) {
                    const auto& f_sent = sents_de[s];
                    const auto& e_sent = sents_en[s];
                    size_t J = f_sent.size();
                    size_t I = e_sent.size();
                    if (J == 0 || I == 0) continue;

                    const uint32_t* null_fe = cells.data() + cell_offset[s];
                    const uint32_t* null_ef = null_fe + J;
                    const uint32_t* grid    = null_ef + I;

                    g_fe.assign(I * J, 0.0f);
                    g_ef.assign(I * J, 0.0f);

                    run_hmm_dir(J, I, e_sent, cls_en, jump_fe, p0_fe, true,
                                null_fe, grid, J, g_fe, null_post_fe, jcnt_fe,
                                tl_null_fe[tid], tl_tot_fe[tid]);

                    run_hmm_dir(I, J, f_sent, cls_de, jump_ef, p0_ef, false,
                                null_ef, grid, J, g_ef, null_post_ef, jcnt_ef,
                                tl_null_ef[tid], tl_tot_ef[tid]);

                    if (!is_last) {
                        accumulate_agreed(J, I, null_fe, null_ef, grid, g_fe, null_post_fe, g_ef, null_post_ef, buf_fe, buf_ef, c_fe, c_ef);
                    } else {
                        final_alignments[s] = symmetrize_posteriors(J, I, g_fe, null_post_fe, g_ef, null_post_ef);
                    }
                }
            }

            if (!is_last) {
                m_step_lexical(use_vb, 0.002);

                auto update_jumps = [&](std::vector<float>& jmp, const std::vector<std::vector<double>>& tl_j, uint32_t C) {
                    for (uint32_t c = 0; c < C; ++c) {
                        double sum = 0.0;
                        for (int k = 0; k < JUMP_SPAN; ++k) {
                            double tot = 0.05;
                            for (int t = 0; t < n_threads; ++t) tot += tl_j[t][c * JUMP_SPAN + k];
                            jmp[c * JUMP_SPAN + k] = static_cast<float>(tot);
                            sum += tot;
                        }
                        float inv = static_cast<float>(1.0 / std::max(sum, 1e-18));
                        for (int k = 0; k < JUMP_SPAN; ++k) jmp[c * JUMP_SPAN + k] *= inv;
                    }
                };
                update_jumps(jump_fe, tl_jmp_fe, C_en);
                update_jumps(jump_ef, tl_jmp_ef, C_de);

                double n_fe = 0.0, t_fe = 0.0, n_ef = 0.0, t_ef = 0.0;
                for (int t = 0; t < n_threads; ++t) {
                    n_fe += tl_null_fe[t]; t_fe += tl_tot_fe[t];
                    n_ef += tl_null_ef[t]; t_ef += tl_tot_ef[t];
                }
                p0_fe = static_cast<float>(std::clamp(n_fe / std::max(t_fe, 1.0), 0.02, 0.25));
                p0_ef = static_cast<float>(std::clamp(n_ef / std::max(t_ef, 1.0), 0.02, 0.25));
            }
        }

        return final_alignments;
    }

    static SymAlignment symmetrize_posteriors(
        size_t J, size_t I,
        const std::vector<float>& g_fe, const std::vector<float>& null_fe,
        const std::vector<float>& g_ef, const std::vector<float>& null_ef)
    {
        std::vector<int> a_fe(J, -1), a_ef(I, -1);
        for (size_t j = 0; j < J; ++j) {
            float best = null_fe[j];
            int bi = -1;
            for (size_t i = 0; i < I; ++i) {
                if (g_fe[i * J + j] > best) {
                    best = g_fe[i * J + j];
                    bi = static_cast<int>(i);
                }
            }
            if (bi >= 0 && best >= 0.10f) a_fe[j] = bi;
        }
        for (size_t i = 0; i < I; ++i) {
            float best = null_ef[i];
            int bj = -1;
            for (size_t j = 0; j < J; ++j) {
                if (g_ef[i * J + j] > best) {
                    best = g_ef[i * J + j];
                    bj = static_cast<int>(j);
                }
            }
            if (bj >= 0 && best >= 0.10f) a_ef[i] = bj;
        }

        std::vector<uint8_t> sym(I * J, 0), uni(I * J, 0);
        std::vector<uint8_t> cov_j(J, 0), cov_i(I, 0);
        std::vector<std::pair<int, int>> queue;

        for (size_t j = 0; j < J; ++j) {
            if (a_fe[j] >= 0) uni[static_cast<size_t>(a_fe[j]) * J + j] = 1;
        }
        for (size_t i = 0; i < I; ++i) {
            if (a_ef[i] >= 0) uni[i * J + static_cast<size_t>(a_ef[i])] = 1;
        }
        for (size_t i = 0; i < I; ++i) {
            for (size_t j = 0; j < J; ++j) {
                float ag = std::sqrt(g_fe[i * J + j] * g_ef[i * J + j]);
                if (ag >= 0.22f) uni[i * J + j] = 1;
                bool is_inter = (a_fe[j] == static_cast<int>(i) && a_ef[i] == static_cast<int>(j));
                if (is_inter || ag >= 0.45f) {
                    sym[i * J + j] = 1;
                    cov_j[j] = 1;
                    cov_i[i] = 1;
                    queue.emplace_back(static_cast<int>(j), static_cast<int>(i));
                }
            }
        }

        static const int dj[8] = {-1, 0, 1, 0, -1, -1, 1, 1};
        static const int di[8] = {0, -1, 0, 1, -1, 1, -1, 1};
        bool added = true;
        while (added) {
            added = false;
            for (size_t q = 0; q < queue.size(); ++q) {
                int cj = queue[q].first;
                int ci = queue[q].second;
                for (int d = 0; d < 8; ++d) {
                    int nj = cj + dj[d];
                    int ni = ci + di[d];
                    if (nj < 0 || nj >= static_cast<int>(J) || ni < 0 || ni >= static_cast<int>(I)) continue;
                    size_t idx = static_cast<size_t>(ni) * J + static_cast<size_t>(nj);
                    if (!sym[idx] && uni[idx] && (!cov_j[nj] || !cov_i[ni])) {
                        sym[idx] = 1;
                        cov_j[nj] = 1;
                        cov_i[ni] = 1;
                        queue.emplace_back(nj, ni);
                        added = true;
                    }
                }
            }
        }

        struct Cand { int j, i; float ag; };
        std::vector<Cand> rem;
        for (size_t i = 0; i < I; ++i) {
            for (size_t j = 0; j < J; ++j) {
                if (!sym[i * J + j] && uni[i * J + j] && !cov_j[j] && !cov_i[i]) {
                    rem.push_back({static_cast<int>(j), static_cast<int>(i), std::sqrt(g_fe[i * J + j] * g_ef[i * J + j])});
                }
            }
        }
        std::sort(rem.begin(), rem.end(), [](const Cand& a, const Cand& b) { return a.ag > b.ag; });
        for (const auto& c : rem) {
            if (!cov_j[c.j] && !cov_i[c.i]) {
                sym[static_cast<size_t>(c.i) * J + static_cast<size_t>(c.j)] = 1;
                cov_j[c.j] = 1;
                cov_i[c.i] = 1;
            }
        }

        SymAlignment res;
        for (size_t j = 0; j < J; ++j) {
            for (size_t i = 0; i < I; ++i) {
                if (sym[i * J + j]) {
                    res.links.emplace_back(static_cast<uint16_t>(j), static_cast<uint16_t>(i));
                }
            }
        }
        return res;
    }
};
