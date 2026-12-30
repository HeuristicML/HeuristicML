#include "common.hpp"
#include <omp.h>
#include <chrono>
#include <iomanip>

using namespace smt;

static constexpr int MAX_JUMP = 16; // explicit buckets [-16 .. +16], plus 4 wide tail buckets
// jump bucket mapping: 0..32 -> [-16..+16], 33 -> [-32..-17], 34 -> <-32, 35 -> [17..32], 36 -> >32
static constexpr int NUM_JUMP_BINS = 37;
// first-position jump bucket: 0..15 -> pos 0..15, 16 -> pos >=16 (use separate init table or jump from -1)

inline int jump_to_bin(int d) {
    if (d >= -MAX_JUMP && d <= MAX_JUMP) return d + MAX_JUMP;
    if (d < -MAX_JUMP) return (d >= -32) ? 33 : 34;
    return (d <= 32) ? 35 : 36;
}

// Sparse CSR translation table: row i (conditioning word, 0=NULL) has sorted neighbor ids `nbr[off..off+len)`
// and values `val[off..off+len)` (probabilities).
struct CSRTrans {
    uint32_t V_cond = 0; // includes NULL at index 0
    uint32_t V_emit = 0;
    std::vector<uint64_t> row_off; // size V_cond + 1
    std::vector<uint32_t> col_id;  // sorted per row
    std::vector<double> prob;

    void build(uint32_t vc, uint32_t ve,
               const std::vector<std::vector<uint32_t>>& cond_sents,
               const std::vector<std::vector<uint32_t>>& emit_sents) {
        V_cond = vc;
        V_emit = ve;
        std::vector<std::vector<uint32_t>> tmp(vc);
        size_t N = cond_sents.size();
        for (size_t s = 0; s < N; ++s) {
            const auto& cs = cond_sents[s];
            const auto& es = emit_sents[s];
            if (cs.empty() || es.empty()) continue;
            for (uint32_t e : es) tmp[0].push_back(e);
            for (uint32_t c : cs) {
                auto& r = tmp[c];
                for (uint32_t e : es) r.push_back(e);
            }
        }
        row_off.assign(vc + 1, 0);
        uint64_t total = 0;
        for (uint32_t c = 0; c < vc; ++c) {
            auto& r = tmp[c];
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
            row_off[c] = total;
            total += r.size();
        }
        row_off[vc] = total;
        col_id.resize(total);
        prob.resize(total);
        for (uint32_t c = 0; c < vc; ++c) {
            auto& r = tmp[c];
            uint64_t off = row_off[c];
            double init_p = r.empty() ? 0.0 : (1.0 / static_cast<double>(r.size()));
            for (size_t k = 0; k < r.size(); ++k) {
                col_id[off + k] = r[k];
                prob[off + k] = init_p;
            }
            // release memory promptly
            std::vector<uint32_t>().swap(r);
        }
        std::cerr << "CSR built: V_cond=" << vc << " V_emit=" << ve << " nnz=" << total << "\n";
    }

    inline uint64_t find_idx(uint32_t c, uint32_t e) const {
        uint64_t lo = row_off[c], hi = row_off[c + 1];
        auto it = std::lower_bound(col_id.begin() + lo, col_id.begin() + hi, e);
        assert(it != col_id.begin() + hi && *it == e);
        return static_cast<uint64_t>(it - col_id.begin());
    }

    inline void m_step(const std::vector<double>& counts, bool use_vb, double alpha_t) {
        double floor_p = 1e-12;
        #pragma omp parallel for schedule(dynamic, 256)
        for (uint32_t c = 0; c < V_cond; ++c) {
            uint64_t lo = row_off[c], hi = row_off[c + 1];
            if (lo == hi) continue;
            double sum = 0.0;
            for (uint64_t k = lo; k < hi; ++k) sum += counts[k];
            if (use_vb) {
                double smooth_V = static_cast<double>(hi - lo);
                double denom = std::exp(digamma_fast(sum + smooth_V * alpha_t));
                for (uint64_t k = lo; k < hi; ++k) {
                    double v = std::exp(digamma_fast(counts[k] + alpha_t)) / denom;
                    prob[k] = std::max(floor_p, v);
                }
            } else {
                double denom = sum + static_cast<double>(hi - lo) * alpha_t;
                for (uint64_t k = lo; k < hi; ++k) {
                    double v = (counts[k] + alpha_t) / std::max(1e-30, denom);
                    prob[k] = std::max(floor_p, v);
                }
            }
        }
    }

    void save_lex(const std::string& path, double min_prob = 1e-6) const {
        // Save indexed by conditioning word c (0=NULL, 1..V_cond-1=words) -> (emit_word, prob)
        std::vector<std::vector<std::pair<uint32_t, float>>> tbl(V_cond);
        for (uint32_t c = 0; c < V_cond; ++c) {
            uint64_t lo = row_off[c], hi = row_off[c + 1];
            for (uint64_t k = lo; k < hi; ++k) {
                if (prob[k] >= min_prob) {
                    tbl[c].emplace_back(col_id[k], static_cast<float>(prob[k]));
                }
            }
        }
        save_lex_table(path, tbl);
    }
};

// Precomputed flat CSR indices for every sentence pair so E-step has zero binary searches!
struct SentIdx {
    std::vector<uint64_t> fwd_idx; // size J * (I + 1): entry j*(I+1)+i for i<I real, i=I NULL
    std::vector<uint64_t> bwd_idx; // size I * (J + 1): entry i*(J+1)+j for j<J real, j=J NULL
};

struct HMMParams {
    int num_classes = 1;
    std::vector<double> jump_prob; // [cls * NUM_JUMP_BINS + bin]
    std::vector<double> init_prob; // [NUM_JUMP_BINS] (use bin of i+1)
    double p0 = 0.2;
    bool learn_p0 = false;

    void init(int ncls, double p0_init) {
        num_classes = ncls;
        p0 = p0_init;
        jump_prob.assign(ncls * NUM_JUMP_BINS, 0.0);
        init_prob.assign(NUM_JUMP_BINS, 0.0);
        for (int c = 0; c < ncls; ++c) {
            double s = 0.0;
            for (int d = -MAX_JUMP; d <= MAX_JUMP; ++d) {
                double w = std::exp(-0.35 * std::abs(d - 1));
                jump_prob[c * NUM_JUMP_BINS + jump_to_bin(d)] = w;
                s += w;
            }
            for (int b = 33; b < NUM_JUMP_BINS; ++b) {
                jump_prob[c * NUM_JUMP_BINS + b] = 0.01;
                s += 0.01;
            }
            for (int b = 0; b < NUM_JUMP_BINS; ++b) jump_prob[c * NUM_JUMP_BINS + b] /= s;
        }
        double si = 0.0;
        for (int b = 0; b < NUM_JUMP_BINS; ++b) {
            int d = (b <= 2 * MAX_JUMP) ? (b - MAX_JUMP) : 20;
            init_prob[b] = (d >= 1) ? std::exp(-0.25 * (d - 1)) : 1e-4;
            si += init_prob[b];
        }
        for (int b = 0; b < NUM_JUMP_BINS; ++b) init_prob[b] /= si;
    }

    void m_step(const std::vector<double>& jcounts, const std::vector<double>& icounts,
                double null_cnt, double nonnull_cnt, bool use_vb, double alpha_a) {
        for (int c = 0; c < num_classes; ++c) {
            double sum = 0.0;
            for (int b = 0; b < NUM_JUMP_BINS; ++b) sum += jcounts[c * NUM_JUMP_BINS + b];
            if (use_vb) {
                double denom = std::exp(digamma_fast(sum + NUM_JUMP_BINS * alpha_a));
                for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                    jump_prob[c * NUM_JUMP_BINS + b] =
                        std::max(1e-8, std::exp(digamma_fast(jcounts[c * NUM_JUMP_BINS + b] + alpha_a)) / denom);
                }
            } else {
                double denom = sum + NUM_JUMP_BINS * alpha_a;
                for (int b = 0; b < NUM_JUMP_BINS; ++b) {
                    jump_prob[c * NUM_JUMP_BINS + b] =
                        std::max(1e-8, (jcounts[c * NUM_JUMP_BINS + b] + alpha_a) / denom);
                }
            }
        }
        double isum = 0.0;
        for (int b = 0; b < NUM_JUMP_BINS; ++b) isum += icounts[b];
        double idenom = isum + NUM_JUMP_BINS * alpha_a;
        for (int b = 0; b < NUM_JUMP_BINS; ++b) {
            init_prob[b] = std::max(1e-8, (icounts[b] + alpha_a) / idenom);
        }
        if (learn_p0 && null_cnt + nonnull_cnt > 1.0) {
            p0 = std::clamp((null_cnt + 1.0) / (null_cnt + nonnull_cnt + 2.0), 0.05, 0.45);
        }
    }
};

// Forward-Backward HMM for one direction (predicting emit[0..J-1] from cond[0..I-1])
// Outputs posterior q[j * (I+1) + i] (i=I is NULL), accumulates jump counts & init counts & null/nonnull.
// Returns log-likelihood of this sentence pair.
static double hmm_forward_backward(
    int J, int I,
    const uint64_t* t_idx,
    const double* t_prob,
    const uint32_t* cond_cls, // size I (values 0..num_classes-1), or nullptr
    const HMMParams& hmm,
    std::vector<double>& q_out,     // resized J * (I+1)
    double* jcounts,                // [num_classes * NUM_JUMP_BINS]
    double* icounts,                // [NUM_JUMP_BINS]
    double& null_cnt,
    double& nonnull_cnt,
    // scratch buffers (thread-local)
    std::vector<double>& trans_mat, // I * I : trans_mat[prev * I + curr] = P_norm(curr | prev)
    std::vector<int>& bin_mat,      // I * I
    std::vector<double>& init_w,    // I
    std::vector<int>& init_bin,     // I
    std::vector<double>& alpha_r,   // J * I
    std::vector<double>& alpha_n,   // J * (I + 1) : last slot = leading NULL
    std::vector<double>& beta_r,    // J * I
    std::vector<double>& beta_n,    // J * (I + 1)
    std::vector<double>& scale,     // J
    std::vector<double>& asum,      // I
    std::vector<double>& em_next    // I
) {
    q_out.resize(static_cast<size_t>(J) * (I + 1));
    if (J == 0 || I == 0) return 0.0;

    const double p0 = hmm.p0;
    const double p1 = 1.0 - p0;
    const int ncls = hmm.num_classes;

    trans_mat.resize(static_cast<size_t>(I) * I);
    bin_mat.resize(static_cast<size_t>(I) * I);
    init_w.resize(I);
    init_bin.resize(I);

    // Normalized initial distribution over 0..I-1
    double zi = 0.0;
    for (int i = 0; i < I; ++i) {
        int b = jump_to_bin(i + 1);
        init_bin[i] = b;
        double w = hmm.init_prob[b];
        init_w[i] = w;
        zi += w;
    }
    double inv_zi = 1.0 / std::max(1e-30, zi);
    for (int i = 0; i < I; ++i) init_w[i] *= inv_zi;

    // Normalized transition matrix trans_mat[prev * I + curr]
    for (int p = 0; p < I; ++p) {
        int c = cond_cls ? static_cast<int>(cond_cls[p]) : 0;
        const double* jp = &hmm.jump_prob[c * NUM_JUMP_BINS];
        double* row = &trans_mat[p * I];
        int* brow = &bin_mat[p * I];
        double z = 0.0;
        for (int i = 0; i < I; ++i) {
            int b = jump_to_bin(i - p);
            brow[i] = b;
            double w = jp[b];
            row[i] = w;
            z += w;
        }
        double inv_z = 1.0 / std::max(1e-30, z);
        for (int i = 0; i < I; ++i) row[i] *= inv_z;
    }

    const int I1 = I + 1;
    alpha_r.assign(static_cast<size_t>(J) * I, 0.0);
    alpha_n.assign(static_cast<size_t>(J) * I1, 0.0);
    beta_r.assign(static_cast<size_t>(J) * I, 0.0);
    beta_n.assign(static_cast<size_t>(J) * I1, 0.0);
    scale.assign(J, 1.0);

    double ll = 0.0;

    // Forward pass j=0
    {
        const uint64_t* idrow = &t_idx[0];
        double em_null = t_prob[idrow[I]];
        double s = 0.0;
        for (int i = 0; i < I; ++i) {
            double v = p1 * init_w[i] * t_prob[idrow[i]];
            alpha_r[i] = v;
            s += v;
        }
        double vn = p0 * em_null;
        alpha_n[I] = vn; // leading NULL state (index I)
        s += vn;
        double inv_s = 1.0 / std::max(1e-300, s);
        scale[0] = inv_s;
        ll += std::log(std::max(1e-300, s));
        for (int i = 0; i < I; ++i) alpha_r[i] *= inv_s;
        alpha_n[I] *= inv_s;
    }

    // Forward pass j=1..J-1
    asum.resize(I);
    for (int j = 1; j < J; ++j) {
        const uint64_t* idrow = &t_idx[static_cast<size_t>(j) * I1];
        double em_null = t_prob[idrow[I]];
        const double* par = &alpha_r[static_cast<size_t>(j - 1) * I];
        const double* pan = &alpha_n[static_cast<size_t>(j - 1) * I1];
        double* car = &alpha_r[static_cast<size_t>(j) * I];
        double* can = &alpha_n[static_cast<size_t>(j) * I1];

        for (int p = 0; p < I; ++p) asum[p] = par[p] + pan[p];
        double lead_null = pan[I];

        double s = 0.0;
        for (int i = 0; i < I; ++i) {
            double sum_in = lead_null * init_w[i];
            for (int p = 0; p < I; ++p) {
                sum_in += asum[p] * trans_mat[p * I + i];
            }
            double v = p1 * sum_in * t_prob[idrow[i]];
            car[i] = v;
            s += v;
        }
        for (int p = 0; p < I; ++p) {
            double v = p0 * asum[p] * em_null;
            can[p] = v;
            s += v;
        }
        {
            double v = p0 * lead_null * em_null;
            can[I] = v;
            s += v;
        }
        double inv_s = 1.0 / std::max(1e-300, s);
        scale[j] = inv_s;
        ll += std::log(std::max(1e-300, s));
        for (int i = 0; i < I; ++i) car[i] *= inv_s;
        for (int p = 0; p <= I; ++p) can[p] *= inv_s;
    }

    // Backward pass j=J-1
    {
        double sc = scale[J - 1];
        double* cbr = &beta_r[static_cast<size_t>(J - 1) * I];
        double* cbn = &beta_n[static_cast<size_t>(J - 1) * I1];
        for (int i = 0; i < I; ++i) cbr[i] = sc;
        for (int p = 0; p <= I; ++p) cbn[p] = sc;
    }

    em_next.resize(I);
    for (int j = J - 2; j >= 0; --j) {
        const uint64_t* idrow = &t_idx[static_cast<size_t>(j + 1) * I1];
        double em_null = t_prob[idrow[I]];
        const double* nbr = &beta_r[static_cast<size_t>(j + 1) * I];
        const double* nbn = &beta_n[static_cast<size_t>(j + 1) * I1];
        double* cbr = &beta_r[static_cast<size_t>(j) * I];
        double* cbn = &beta_n[static_cast<size_t>(j) * I1];
        double sc = scale[j];

        for (int i = 0; i < I; ++i) em_next[i] = p1 * t_prob[idrow[i]] * nbr[i];
        double null_next = p0 * em_null;

        for (int p = 0; p < I; ++p) {
            const double* row = &trans_mat[p * I];
            double sum_out = null_next * nbn[p];
            for (int i = 0; i < I; ++i) sum_out += row[i] * em_next[i];
            double v = sum_out * sc;
            cbr[p] = v;
            cbn[p] = v;
        }
        {
            double sum_out = null_next * nbn[I];
            for (int i = 0; i < I; ++i) sum_out += init_w[i] * em_next[i];
            cbn[I] = sum_out * sc;
        }
    }

    // State posteriors (normalized per j since alpha*beta/scale cancels scale!)
    for (int j = 0; j < J; ++j) {
        const double* car = &alpha_r[static_cast<size_t>(j) * I];
        const double* can = &alpha_n[static_cast<size_t>(j) * I1];
        const double* cbr = &beta_r[static_cast<size_t>(j) * I];
        const double* cbn = &beta_n[static_cast<size_t>(j) * I1];
        double* qr = &q_out[static_cast<size_t>(j) * I1];
        double s = 0.0;
        for (int i = 0; i < I; ++i) {
            double v = car[i] * cbr[i];
            qr[i] = v;
            s += v;
        }
        double vn = 0.0;
        for (int p = 0; p <= I; ++p) vn += can[p] * cbn[p];
        qr[I] = vn;
        s += vn;
        double inv_s = 1.0 / std::max(1e-300, s);
        for (int i = 0; i <= I; ++i) qr[i] *= inv_s;
        null_cnt += qr[I];
        nonnull_cnt += (1.0 - qr[I]);
    }

    // Transition expected counts (for M-step of jump/init)
    if (jcounts != nullptr) {
        // j=0 init counts
        const double* q0 = &q_out[0];
        for (int i = 0; i < I; ++i) icounts[init_bin[i]] += q0[i];

        for (int j = 0; j < J - 1; ++j) {
            const uint64_t* idrow = &t_idx[static_cast<size_t>(j + 1) * I1];
            const double* par = &alpha_r[static_cast<size_t>(j) * I];
            const double* pan = &alpha_n[static_cast<size_t>(j) * I1];
            const double* nbr = &beta_r[static_cast<size_t>(j + 1) * I];
            const double* nbn = &beta_n[static_cast<size_t>(j + 1) * I1];
            double em_null = t_prob[idrow[I]];
            for (int p = 0; p < I; ++p) asum[p] = par[p] + pan[p];
            double lead_null = pan[I];

            for (int i = 0; i < I; ++i) em_next[i] = p1 * t_prob[idrow[i]] * nbr[i];
            double z = lead_null * p0 * em_null * nbn[I];
            for (int p = 0; p < I; ++p) z += asum[p] * p0 * em_null * nbn[p];
            for (int i = 0; i < I; ++i) z += lead_null * init_w[i] * em_next[i];
            for (int p = 0; p < I; ++p) {
                const double* row = &trans_mat[p * I];
                double ap = asum[p];
                for (int i = 0; i < I; ++i) z += ap * row[i] * em_next[i];
            }
            if (z <= 1e-300) continue;
            double inv_z = 1.0 / z;

            for (int i = 0; i < I; ++i) {
                icounts[init_bin[i]] += lead_null * init_w[i] * em_next[i] * inv_z;
            }
            for (int p = 0; p < I; ++p) {
                int c = cond_cls ? static_cast<int>(cond_cls[p]) : 0;
                double* jc = &jcounts[c * NUM_JUMP_BINS];
                const double* row = &trans_mat[p * I];
                const int* brow = &bin_mat[p * I];
                double ap = asum[p] * inv_z;
                for (int i = 0; i < I; ++i) {
                    jc[brow[i]] += ap * row[i] * em_next[i];
                }
            }
        }
    }
    (void)ncls;
    return ll;
}

// Viterbi HMM decoding -> best alignment a[j] in {-1 (NULL), 0..I-1}
static void hmm_viterbi(
    int J, int I,
    const uint64_t* t_idx,
    const double* t_prob,
    const uint32_t* cond_cls,
    const HMMParams& hmm,
    std::vector<int>& out_align
) {
    out_align.assign(J, -1);
    if (J == 0 || I == 0) return;
    const double lp0 = std::log(std::max(1e-12, hmm.p0));
    const double lp1 = std::log(std::max(1e-12, 1.0 - hmm.p0));
    const int I1 = I + 1;

    std::vector<double> linit(I);
    double zi = 0.0;
    for (int i = 0; i < I; ++i) {
        double w = hmm.init_prob[jump_to_bin(i + 1)];
        linit[i] = w;
        zi += w;
    }
    for (int i = 0; i < I; ++i) linit[i] = std::log(std::max(1e-30, linit[i] / zi));

    std::vector<double> ltrans(static_cast<size_t>(I) * I);
    for (int p = 0; p < I; ++p) {
        int c = cond_cls ? static_cast<int>(cond_cls[p]) : 0;
        const double* jp = &hmm.jump_prob[c * NUM_JUMP_BINS];
        double z = 0.0;
        for (int i = 0; i < I; ++i) {
            double w = jp[jump_to_bin(i - p)];
            ltrans[p * I + i] = w;
            z += w;
        }
        double inv_z = 1.0 / std::max(1e-30, z);
        for (int i = 0; i < I; ++i) {
            ltrans[p * I + i] = std::log(std::max(1e-30, ltrans[p * I + i] * inv_z));
        }
    }

    const int S = 2 * I + 1;
    std::vector<double> dp(S, -1e300), ndp(S, -1e300);
    std::vector<int> bp(static_cast<size_t>(J) * S, -1);

    // j=0
    {
        const uint64_t* idrow = &t_idx[0];
        for (int i = 0; i < I; ++i) dp[i] = lp1 + linit[i] + std::log(std::max(1e-30, t_prob[idrow[i]]));
        dp[2 * I] = lp0 + std::log(std::max(1e-30, t_prob[idrow[I]]));
    }

    for (int j = 1; j < J; ++j) {
        const uint64_t* idrow = &t_idx[static_cast<size_t>(j) * I1];
        double lem_null = std::log(std::max(1e-30, t_prob[idrow[I]]));
        int* bpr = &bp[static_cast<size_t>(j) * S];

        // Best prev state for each last real pos p
        std::vector<double> best_p_val(I);
        std::vector<int> best_p_st(I);
        for (int p = 0; p < I; ++p) {
            if (dp[p] >= dp[I + p]) {
                best_p_val[p] = dp[p];
                best_p_st[p] = p;
            } else {
                best_p_val[p] = dp[I + p];
                best_p_st[p] = I + p;
            }
        }
        for (int i = 0; i < I; ++i) {
            double best = dp[2 * I] + linit[i];
            int bs = 2 * I;
            for (int p = 0; p < I; ++p) {
                double cand = best_p_val[p] + ltrans[p * I + i];
                if (cand > best) { best = cand; bs = best_p_st[p]; }
            }
            ndp[i] = best + lp1 + std::log(std::max(1e-30, t_prob[idrow[i]]));
            bpr[i] = bs;
        }
        for (int p = 0; p < I; ++p) {
            ndp[I + p] = best_p_val[p] + lp0 + lem_null;
            bpr[I + p] = best_p_st[p];
        }
        ndp[2 * I] = dp[2 * I] + lp0 + lem_null;
        bpr[2 * I] = 2 * I;
        dp.swap(ndp);
    }

    int cur = 0;
    for (int s = 1; s < S; ++s) if (dp[s] > dp[cur]) cur = s;
    for (int j = J - 1; j >= 0; --j) {
        out_align[j] = (cur < I) ? cur : -1;
        if (j > 0) cur = bp[static_cast<size_t>(j) * S + cur];
    }
}

// Symmetrization (grow-diag-final-and / gdf / gd / inter / union)
static void symmetrize(int J, int I,
                       const std::vector<int>& fwd, // j -> i (-1 null)
                       const std::vector<int>& bwd, // i -> j (-1 null)
                       const std::string& method,
                       std::vector<AlignPair>& out) {
    out.clear();
    if (J == 0 || I == 0) return;
    // matrices stored flat [j * I + i]
    std::vector<uint8_t> A(static_cast<size_t>(J) * I, 0);
    std::vector<uint8_t> U(static_cast<size_t>(J) * I, 0);
    std::vector<uint8_t> sa(J, 0), ta(I, 0);

    for (int j = 0; j < J; ++j) {
        int i = fwd[j];
        if (i >= 0 && i < I) U[j * I + i] |= 1;
    }
    for (int i = 0; i < I; ++i) {
        int j = bwd[i];
        if (j >= 0 && j < J) U[j * I + i] |= 2;
    }
    if (method == "union") {
        for (int j = 0; j < J; ++j)
            for (int i = 0; i < I; ++i)
                if (U[j * I + i]) out.push_back({static_cast<uint16_t>(j), static_cast<uint16_t>(i)});
        return;
    }
    for (int j = 0; j < J; ++j) {
        for (int i = 0; i < I; ++i) {
            if (U[j * I + i] == 3) {
                A[j * I + i] = 1;
                sa[j] = 1;
                ta[i] = 1;
            }
        }
    }
    if (method == "inter") {
        for (int j = 0; j < J; ++j)
            for (int i = 0; i < I; ++i)
                if (A[j * I + i]) out.push_back({static_cast<uint16_t>(j), static_cast<uint16_t>(i)});
        return;
    }
    // grow-diag
    static const int dx[8] = {-1, 0, 1, 0, -1, -1, 1, 1};
    static const int dy[8] = {0, -1, 0, 1, -1, 1, -1, 1};
    bool added = true;
    while (added) {
        added = false;
        for (int j = 0; j < J; ++j) {
            for (int i = 0; i < I; ++i) {
                if (!A[j * I + i]) continue;
                for (int d = 0; d < 8; ++d) {
                    int nj = j + dx[d], ni = i + dy[d];
                    if (nj < 0 || nj >= J || ni < 0 || ni >= I) continue;
                    if (!A[nj * I + ni] && U[nj * I + ni] && (!sa[nj] || !ta[ni])) {
                        A[nj * I + ni] = 1;
                        sa[nj] = 1;
                        ta[ni] = 1;
                        added = true;
                    }
                }
            }
        }
    }
    if (method == "gdf" || method == "gdfa") {
        bool is_and = (method == "gdfa");
        for (int j = 0; j < J; ++j) {
            for (int i = 0; i < I; ++i) {
                if (!A[j * I + i] && U[j * I + i]) {
                    bool cond = is_and ? (!sa[j] && !ta[i]) : (!sa[j] || !ta[i]);
                    if (cond) {
                        A[j * I + i] = 1;
                        sa[j] = 1;
                        ta[i] = 1;
                    }
                }
            }
        }
    }
    for (int j = 0; j < J; ++j)
        for (int i = 0; i < I; ++i)
            if (A[j * I + i]) out.push_back({static_cast<uint16_t>(j), static_cast<uint16_t>(i)});
}

static std::vector<uint32_t> load_classes(const std::string& path, const Vocab& v, int& num_cls) {
    std::vector<uint32_t> cls(v.size(), 0);
    num_cls = 1;
    if (path.empty()) return cls;
    std::ifstream ifs(path);
    if (!ifs) { std::cerr << "Error opening class file: " << path << "\n"; std::exit(1); }
    std::string tok;
    int c;
    while (ifs >> tok >> c) {
        uint32_t id = v.get(tok);
        if (id < cls.size()) cls[id] = static_cast<uint32_t>(c);
        if (c + 1 > num_cls) num_cls = c + 1;
    }
    return cls;
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, out_path;
    std::string out_fwd, out_bwd, out_t_fe, out_t_ef, out_post;
    std::string src_cls_path, tgt_cls_path;
    std::string sym_method = "gdfa";
    int m1_iters = 5, hmm_iters = 5, vb = 1, agree = 1, threads = 4, learn_p0 = 0;
    double alpha_t = 0.01, alpha_a = 0.5, p0 = 0.2, post_thresh = 0.4;
    double agree_null_scale = 0.5;
    int save_post_min = 0; // optional posterior matrix dump disabled unless --out-post
    int max_len = 190;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--out-fwd") out_fwd = next();
        else if (a == "--out-bwd") out_bwd = next();
        else if (a == "--out-t-fe") out_t_fe = next();
        else if (a == "--out-t-ef") out_t_ef = next();
        else if (a == "--out-post") out_post = next();
        else if (a == "--src-cls") src_cls_path = next();
        else if (a == "--tgt-cls") tgt_cls_path = next();
        else if (a == "--sym") sym_method = next();
        else if (a == "--m1-iters") m1_iters = std::stoi(next());
        else if (a == "--hmm-iters") hmm_iters = std::stoi(next());
        else if (a == "--vb") vb = std::stoi(next());
        else if (a == "--agree") agree = std::stoi(next());
        else if (a == "--learn-p0") learn_p0 = std::stoi(next());
        else if (a == "--alpha-t") alpha_t = std::stod(next());
        else if (a == "--alpha-a") alpha_a = std::stod(next());
        else if (a == "--p0") p0 = std::stod(next());
        else if (a == "--post-thresh") post_thresh = std::stod(next());
        else if (a == "--agree-null-scale") agree_null_scale = std::stod(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--max-len") max_len = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    if (src_path.empty() || tgt_path.empty() || out_path.empty()) {
        std::cerr << "Usage: align --src S --tgt T --out A [...]\n";
        return 1;
    }
    (void)save_post_min;
    omp_set_num_threads(threads);

    auto t0 = std::chrono::steady_clock::now();
    // Reserve ID 0 as NULL inside alignment vocabs!
    Vocab sv, tv;
    auto src_sents = read_corpus(src_path, sv, true);
    auto tgt_sents = read_corpus(tgt_path, tv, true);
    assert(src_sents.size() == tgt_sents.size());
    size_t N = src_sents.size();
    std::cerr << "Loaded " << N << " pairs. src_vocab=" << sv.size() << " tgt_vocab=" << tv.size() << "\n";

    int num_sc = 1, num_tc = 1;
    auto src_cls_v = load_classes(src_cls_path, sv, num_sc);
    auto tgt_cls_v = load_classes(tgt_cls_path, tv, num_tc);

    // Filter ultra-long sentences for alignment speed only if > max_len (emit empty align)
    std::vector<uint8_t> active(N, 1);
    for (size_t s = 0; s < N; ++s) {
        if (src_sents[s].empty() || tgt_sents[s].empty() ||
            static_cast<int>(src_sents[s].size()) > max_len ||
            static_cast<int>(tgt_sents[s].size()) > max_len) {
            active[s] = 0;
        }
    }

    CSRTrans t_fe; // P(f | e), cond=tgt (0=NULL), emit=src
    CSRTrans t_ef; // P(e | f), cond=src (0=NULL), emit=tgt
    t_fe.build(static_cast<uint32_t>(tv.size()), static_cast<uint32_t>(sv.size()), tgt_sents, src_sents);
    t_ef.build(static_cast<uint32_t>(sv.size()), static_cast<uint32_t>(tv.size()), src_sents, tgt_sents);

    // Precompute CSR lookup indices for all sentences
    std::vector<SentIdx> sidx(N);
    #pragma omp parallel for schedule(static)
    for (size_t s = 0; s < N; ++s) {
        if (!active[s]) continue;
        const auto& f = src_sents[s];
        const auto& e = tgt_sents[s];
        int J = static_cast<int>(f.size()), I = static_cast<int>(e.size());
        sidx[s].fwd_idx.resize(static_cast<size_t>(J) * (I + 1));
        for (int j = 0; j < J; ++j) {
            for (int i = 0; i < I; ++i) sidx[s].fwd_idx[static_cast<size_t>(j) * (I + 1) + i] = t_fe.find_idx(e[i], f[j]);
            sidx[s].fwd_idx[static_cast<size_t>(j) * (I + 1) + I] = t_fe.find_idx(0, f[j]);
        }
        sidx[s].bwd_idx.resize(static_cast<size_t>(I) * (J + 1));
        for (int i = 0; i < I; ++i) {
            for (int j = 0; j < J; ++j) sidx[s].bwd_idx[static_cast<size_t>(i) * (J + 1) + j] = t_ef.find_idx(f[j], e[i]);
            sidx[s].bwd_idx[static_cast<size_t>(i) * (J + 1) + J] = t_ef.find_idx(0, e[i]);
        }
    }

    std::vector<double> c_fe(t_fe.prob.size(), 0.0);
    std::vector<double> c_ef(t_ef.prob.size(), 0.0);

    // Helper for per-thread accumulation: use atomics? Too slow on hot keys? No, CSR indices of distinct words have tiny contention except NULL; thread-local buffers for 4 threads * ~20MB = 80MB -> blazing fast and deterministic!
    int nt = threads;
    std::vector<std::vector<double>> c_fe_tl(nt, std::vector<double>(t_fe.prob.size(), 0.0));
    std::vector<std::vector<double>> c_ef_tl(nt, std::vector<double>(t_ef.prob.size(), 0.0));

    // ===== Stage 1: IBM Model 1 =====
    for (int it = 0; it < m1_iters; ++it) {
        for (int t = 0; t < nt; ++t) {
            std::fill(c_fe_tl[t].begin(), c_fe_tl[t].end(), 0.0);
            std::fill(c_ef_tl[t].begin(), c_ef_tl[t].end(), 0.0);
        }
        double ll_f = 0.0, ll_b = 0.0;

        #pragma omp parallel reduction(+:ll_f,ll_b)
        {
            int tid = omp_get_thread_num();
            double* lf = c_fe_tl[tid].data();
            double* le = c_ef_tl[tid].data();
            std::vector<double> qf, qb;

            #pragma omp for schedule(dynamic, 256)
            for (size_t s = 0; s < N; ++s) {
                if (!active[s]) continue;
                int J = static_cast<int>(src_sents[s].size());
                int I = static_cast<int>(tgt_sents[s].size());
                int I1 = I + 1, J1 = J + 1;
                const uint64_t* fi = sidx[s].fwd_idx.data();
                const uint64_t* bi = sidx[s].bwd_idx.data();

                qf.resize(static_cast<size_t>(J) * I1);
                for (int j = 0; j < J; ++j) {
                    const uint64_t* row = &fi[static_cast<size_t>(j) * I1];
                    double sum = 0.0;
                    for (int i = 0; i <= I; ++i) {
                        double p = t_fe.prob[row[i]];
                        qf[static_cast<size_t>(j) * I1 + i] = p;
                        sum += p;
                    }
                    double inv = 1.0 / std::max(1e-300, sum);
                    ll_f += std::log(std::max(1e-300, sum / I1));
                    for (int i = 0; i <= I; ++i) qf[static_cast<size_t>(j) * I1 + i] *= inv;
                }

                qb.resize(static_cast<size_t>(I) * J1);
                for (int i = 0; i < I; ++i) {
                    const uint64_t* row = &bi[static_cast<size_t>(i) * J1];
                    double sum = 0.0;
                    for (int j = 0; j <= J; ++j) {
                        double p = t_ef.prob[row[j]];
                        qb[static_cast<size_t>(i) * J1 + j] = p;
                        sum += p;
                    }
                    double inv = 1.0 / std::max(1e-300, sum);
                    ll_b += std::log(std::max(1e-300, sum / J1));
                    for (int j = 0; j <= J; ++j) qb[static_cast<size_t>(i) * J1 + j] *= inv;
                }

                if (agree == 1 && it >= 1) {
                    for (int j = 0; j < J; ++j) {
                        const uint64_t* frow = &fi[static_cast<size_t>(j) * I1];
                        const double* qfr = &qf[static_cast<size_t>(j) * I1];
                        double max_b = 0.0;
                        for (int i = 0; i < I; ++i) {
                            double w = qfr[i] * qb[static_cast<size_t>(i) * J1 + j];
                            lf[frow[i]] += w;
                            if (qb[static_cast<size_t>(i) * J1 + j] > max_b) max_b = qb[static_cast<size_t>(i) * J1 + j];
                        }
                        lf[frow[I]] += qfr[I] * agree_null_scale;
                    }
                    for (int i = 0; i < I; ++i) {
                        const uint64_t* brow = &bi[static_cast<size_t>(i) * J1];
                        const double* qbr = &qb[static_cast<size_t>(i) * J1];
                        for (int j = 0; j < J; ++j) {
                            double w = qbr[j] * qf[static_cast<size_t>(j) * I1 + i];
                            le[brow[j]] += w;
                        }
                        le[brow[J]] += qbr[J] * agree_null_scale;
                    }
                } else {
                    for (int j = 0; j < J; ++j) {
                        const uint64_t* frow = &fi[static_cast<size_t>(j) * I1];
                        const double* qfr = &qf[static_cast<size_t>(j) * I1];
                        for (int i = 0; i <= I; ++i) lf[frow[i]] += qfr[i];
                    }
                    for (int i = 0; i < I; ++i) {
                        const uint64_t* brow = &bi[static_cast<size_t>(i) * J1];
                        const double* qbr = &qb[static_cast<size_t>(i) * J1];
                        for (int j = 0; j <= J; ++j) le[brow[j]] += qbr[j];
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < c_fe.size(); ++k) {
            double s = 0.0;
            for (int t = 0; t < nt; ++t) s += c_fe_tl[t][k];
            c_fe[k] = s;
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < c_ef.size(); ++k) {
            double s = 0.0;
            for (int t = 0; t < nt; ++t) s += c_ef_tl[t][k];
            c_ef[k] = s;
        }
        t_fe.m_step(c_fe, vb != 0, alpha_t);
        t_ef.m_step(c_ef, vb != 0, alpha_t);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << std::fixed << std::setprecision(1) << "[" << dt << "s] M1 iter " << (it + 1)
                  << " ll_f=" << ll_f << " ll_b=" << ll_b << "\n";
    }

    // ===== Stage 2: HMM with optional class-conditioned jumps & agreement EM =====
    HMMParams hmm_f, hmm_b;
    hmm_f.learn_p0 = (learn_p0 != 0);
    hmm_b.learn_p0 = (learn_p0 != 0);
    hmm_f.init(num_tc, p0);
    hmm_b.init(num_sc, p0);

    std::vector<double> jf_tl(nt * num_tc * NUM_JUMP_BINS, 0.0), if_tl(nt * NUM_JUMP_BINS, 0.0);
    std::vector<double> jb_tl(nt * num_sc * NUM_JUMP_BINS, 0.0), ib_tl(nt * NUM_JUMP_BINS, 0.0);

    for (int it = 0; it < hmm_iters; ++it) {
        for (int t = 0; t < nt; ++t) {
            std::fill(c_fe_tl[t].begin(), c_fe_tl[t].end(), 0.0);
            std::fill(c_ef_tl[t].begin(), c_ef_tl[t].end(), 0.0);
        }
        std::fill(jf_tl.begin(), jf_tl.end(), 0.0);
        std::fill(if_tl.begin(), if_tl.end(), 0.0);
        std::fill(jb_tl.begin(), jb_tl.end(), 0.0);
        std::fill(ib_tl.begin(), ib_tl.end(), 0.0);
        double ll_f = 0.0, ll_b = 0.0;
        double fn_cnt = 0.0, fnn_cnt = 0.0, bn_cnt = 0.0, bnn_cnt = 0.0;

        #pragma omp parallel reduction(+:ll_f,ll_b,fn_cnt,fnn_cnt,bn_cnt,bnn_cnt)
        {
            int tid = omp_get_thread_num();
            double* lf = c_fe_tl[tid].data();
            double* le = c_ef_tl[tid].data();
            double* jf = &jf_tl[tid * num_tc * NUM_JUMP_BINS];
            double* inf = &if_tl[tid * NUM_JUMP_BINS];
            double* jb = &jb_tl[tid * num_sc * NUM_JUMP_BINS];
            double* inb = &ib_tl[tid * NUM_JUMP_BINS];

            std::vector<double> qf, qb, trans_mat, init_w, ar, an, br, bn, scale, asum, em_next;
            std::vector<int> bin_mat, init_bin;
            std::vector<uint32_t> scls, tcls;

            #pragma omp for schedule(dynamic, 128)
            for (size_t s = 0; s < N; ++s) {
                if (!active[s]) continue;
                const auto& f = src_sents[s];
                const auto& e = tgt_sents[s];
                int J = static_cast<int>(f.size()), I = static_cast<int>(e.size());
                int I1 = I + 1, J1 = J + 1;
                const uint32_t* tcls_ptr = nullptr;
                const uint32_t* scls_ptr = nullptr;
                if (num_tc > 1) {
                    tcls.resize(I);
                    for (int i = 0; i < I; ++i) tcls[i] = tgt_cls_v[e[i]];
                    tcls_ptr = tcls.data();
                }
                if (num_sc > 1) {
                    scls.resize(J);
                    for (int j = 0; j < J; ++j) scls[j] = src_cls_v[f[j]];
                    scls_ptr = scls.data();
                }

                ll_f += hmm_forward_backward(J, I, sidx[s].fwd_idx.data(), t_fe.prob.data(), tcls_ptr, hmm_f,
                                             qf, jf, inf, fn_cnt, fnn_cnt,
                                             trans_mat, bin_mat, init_w, init_bin, ar, an, br, bn, scale, asum, em_next);
                ll_b += hmm_forward_backward(I, J, sidx[s].bwd_idx.data(), t_ef.prob.data(), scls_ptr, hmm_b,
                                             qb, jb, inb, bn_cnt, bnn_cnt,
                                             trans_mat, bin_mat, init_w, init_bin, ar, an, br, bn, scale, asum, em_next);

                const uint64_t* fi = sidx[s].fwd_idx.data();
                const uint64_t* bi = sidx[s].bwd_idx.data();
                if (agree == 1) {
                    for (int j = 0; j < J; ++j) {
                        const uint64_t* frow = &fi[static_cast<size_t>(j) * I1];
                        const double* qfr = &qf[static_cast<size_t>(j) * I1];
                        double agree_sum = 0.0;
                        for (int i = 0; i < I; ++i) {
                            double w = qfr[i] * qb[static_cast<size_t>(i) * J1 + j];
                            lf[frow[i]] += w;
                            agree_sum += w;
                        }
                        lf[frow[I]] += qfr[I] * agree_null_scale;
                    }
                    for (int i = 0; i < I; ++i) {
                        const uint64_t* brow = &bi[static_cast<size_t>(i) * J1];
                        const double* qbr = &qb[static_cast<size_t>(i) * J1];
                        for (int j = 0; j < J; ++j) {
                            double w = qbr[j] * qf[static_cast<size_t>(j) * I1 + i];
                            le[brow[j]] += w;
                        }
                        le[brow[J]] += qbr[J] * agree_null_scale;
                    }
                } else {
                    for (int j = 0; j < J; ++j) {
                        const uint64_t* frow = &fi[static_cast<size_t>(j) * I1];
                        const double* qfr = &qf[static_cast<size_t>(j) * I1];
                        for (int i = 0; i <= I; ++i) lf[frow[i]] += qfr[i];
                    }
                    for (int i = 0; i < I; ++i) {
                        const uint64_t* brow = &bi[static_cast<size_t>(i) * J1];
                        const double* qbr = &qb[static_cast<size_t>(i) * J1];
                        for (int j = 0; j <= J; ++j) le[brow[j]] += qbr[j];
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < c_fe.size(); ++k) {
            double s = 0.0;
            for (int t = 0; t < nt; ++t) s += c_fe_tl[t][k];
            c_fe[k] = s;
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < c_ef.size(); ++k) {
            double s = 0.0;
            for (int t = 0; t < nt; ++t) s += c_ef_tl[t][k];
            c_ef[k] = s;
        }
        t_fe.m_step(c_fe, vb != 0, alpha_t);
        t_ef.m_step(c_ef, vb != 0, alpha_t);

        std::vector<double> jf_s(num_tc * NUM_JUMP_BINS, 0.0), if_s(NUM_JUMP_BINS, 0.0);
        std::vector<double> jb_s(num_sc * NUM_JUMP_BINS, 0.0), ib_s(NUM_JUMP_BINS, 0.0);
        for (int t = 0; t < nt; ++t) {
            for (size_t k = 0; k < jf_s.size(); ++k) jf_s[k] += jf_tl[t * jf_s.size() + k];
            for (size_t k = 0; k < if_s.size(); ++k) if_s[k] += if_tl[t * if_s.size() + k];
            for (size_t k = 0; k < jb_s.size(); ++k) jb_s[k] += jb_tl[t * jb_s.size() + k];
            for (size_t k = 0; k < ib_s.size(); ++k) ib_s[k] += ib_tl[t * ib_s.size() + k];
        }
        hmm_f.m_step(jf_s, if_s, fn_cnt, fnn_cnt, vb != 0, alpha_a);
        hmm_b.m_step(jb_s, ib_s, bn_cnt, bnn_cnt, vb != 0, alpha_a);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << std::fixed << std::setprecision(1) << "[" << dt << "s] HMM iter " << (it + 1)
                  << " ll_f=" << ll_f << " ll_b=" << ll_b
                  << " p0_f=" << hmm_f.p0 << " p0_b=" << hmm_b.p0 << "\n";
    }

    // ===== Stage 3: Viterbi / Posterior Symmetrization =====
    std::vector<std::string> out_lines(N);
    std::vector<std::string> fwd_lines(out_fwd.empty() ? 0 : N);
    std::vector<std::string> bwd_lines(out_bwd.empty() ? 0 : N);
    uint64_t total_links = 0, total_inter = 0, total_union = 0;
    uint64_t total_src_tok = 0, total_tgt_tok = 0;

    #pragma omp parallel for schedule(dynamic, 128) reduction(+:total_links,total_inter,total_union,total_src_tok,total_tgt_tok)
    for (size_t s = 0; s < N; ++s) {
        if (!active[s]) continue;
        const auto& f = src_sents[s];
        const auto& e = tgt_sents[s];
        int J = static_cast<int>(f.size()), I = static_cast<int>(e.size());
        total_src_tok += J;
        total_tgt_tok += I;
        std::vector<uint32_t> scls, tcls;
        const uint32_t* tcls_ptr = nullptr;
        const uint32_t* scls_ptr = nullptr;
        if (num_tc > 1) {
            tcls.resize(I);
            for (int i = 0; i < I; ++i) tcls[i] = tgt_cls_v[e[i]];
            tcls_ptr = tcls.data();
        }
        if (num_sc > 1) {
            scls.resize(J);
            for (int j = 0; j < J; ++j) scls[j] = src_cls_v[f[j]];
            scls_ptr = scls.data();
        }

        std::vector<AlignPair> sym;
        if (sym_method == "post") {
            std::vector<double> qf, qb, trans_mat, init_w, ar, an, br, bn, scale, asum, em_next;
            std::vector<int> bin_mat, init_bin;
            double dc = 0, dcc = 0;
            hmm_forward_backward(J, I, sidx[s].fwd_idx.data(), t_fe.prob.data(), tcls_ptr, hmm_f,
                                 qf, nullptr, nullptr, dc, dcc, trans_mat, bin_mat, init_w, init_bin, ar, an, br, bn, scale, asum, em_next);
            hmm_forward_backward(I, J, sidx[s].bwd_idx.data(), t_ef.prob.data(), scls_ptr, hmm_b,
                                 qb, nullptr, nullptr, dc, dcc, trans_mat, bin_mat, init_w, init_bin, ar, an, br, bn, scale, asum, em_next);
            for (int j = 0; j < J; ++j) {
                for (int i = 0; i < I; ++i) {
                    double pf = qf[static_cast<size_t>(j) * (I + 1) + i];
                    double pb = qb[static_cast<size_t>(i) * (J + 1) + j];
                    if (0.5 * (pf + pb) >= post_thresh) {
                        sym.push_back({static_cast<uint16_t>(j), static_cast<uint16_t>(i)});
                    }
                }
            }
        } else {
            std::vector<int> vf, vb_a;
            hmm_viterbi(J, I, sidx[s].fwd_idx.data(), t_fe.prob.data(), tcls_ptr, hmm_f, vf);
            hmm_viterbi(I, J, sidx[s].bwd_idx.data(), t_ef.prob.data(), scls_ptr, hmm_b, vb_a);
            for (int j = 0; j < J; ++j) {
                if (vf[j] >= 0) {
                    ++total_union;
                    if (vb_a[vf[j]] == j) ++total_inter;
                }
            }
            for (int i = 0; i < I; ++i) {
                if (vb_a[i] >= 0 && vf[vb_a[i]] != i) ++total_union;
            }
            symmetrize(J, I, vf, vb_a, sym_method, sym);
            if (!out_fwd.empty()) {
                std::string line;
                for (int j = 0; j < J; ++j) {
                    if (vf[j] >= 0) {
                        if (!line.empty()) line.push_back(' ');
                        line += std::to_string(j) + "-" + std::to_string(vf[j]);
                    }
                }
                fwd_lines[s] = std::move(line);
            }
            if (!out_bwd.empty()) {
                std::string line;
                for (int i = 0; i < I; ++i) {
                    if (vb_a[i] >= 0) {
                        if (!line.empty()) line.push_back(' ');
                        line += std::to_string(vb_a[i]) + "-" + std::to_string(i);
                    }
                }
                bwd_lines[s] = std::move(line);
            }
        }
        total_links += sym.size();
        std::string line;
        line.reserve(sym.size() * 6);
        for (size_t k = 0; k < sym.size(); ++k) {
            if (k) line.push_back(' ');
            line += std::to_string(sym[k].s) + "-" + std::to_string(sym[k].t);
        }
        out_lines[s] = std::move(line);
    }

    auto write_lines = [](const std::string& p, const std::vector<std::string>& lines) {
        std::ofstream ofs(p);
        if (!ofs) { std::cerr << "Error writing " << p << "\n"; std::exit(1); }
        for (const auto& l : lines) ofs << l << "\n";
    };
    write_lines(out_path, out_lines);
    if (!out_fwd.empty()) write_lines(out_fwd, fwd_lines);
    if (!out_bwd.empty()) write_lines(out_bwd, bwd_lines);
    if (!out_t_fe.empty()) {
        std::string vp = out_t_fe + ".vocab";
        std::ofstream ofs(vp, std::ios::binary);
        tv.save(ofs);
        sv.save(ofs);
        t_fe.save_lex(out_t_fe);
    }
    if (!out_t_ef.empty()) {
        std::string vp = out_t_ef + ".vocab";
        std::ofstream ofs(vp, std::ios::binary);
        sv.save(ofs);
        tv.save(ofs);
        t_ef.save_lex(out_t_ef);
    }
    (void)out_post;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << std::fixed << std::setprecision(2)
              << "Done in " << dt << "s. sym=" << sym_method
              << " links/src_tok=" << (double)total_links / std::max<uint64_t>(1, total_src_tok)
              << " inter/union=" << (double)total_inter / std::max<uint64_t>(1, total_union) << "\n";
    return 0;
}
