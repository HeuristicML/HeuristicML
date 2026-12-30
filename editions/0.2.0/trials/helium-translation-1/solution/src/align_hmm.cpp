#include "common.hpp"
#include <chrono>
#include <iomanip>

using namespace smt;

static constexpr int MAX_JUMP = 20;
static constexpr int JUMP_DIM = 2 * MAX_JUMP + 1;
static constexpr int NUM_LEN_BUCKETS = 4;

inline int len_bucket(int S) {
    if (S <= 10) return 0;
    if (S <= 20) return 1;
    if (S <= 35) return 2;
    return 3;
}

inline int jump_idx(int k, int j) {
    int d = k - j;
    if (d < -MAX_JUMP) d = -MAX_JUMP;
    if (d > MAX_JUMP) d = MAX_JUMP;
    return d + MAX_JUMP;
}

struct SentPair {
    std::vector<uint32_t> src;
    std::vector<uint32_t> tgt;
};

// CSR table for sparse t(tgt | src), with src=0 reserved for NULL
struct TransTable {
    uint32_t n_src = 0;  // includes NULL at 0
    uint32_t n_tgt = 0;
    std::vector<uint64_t> row_off;  // size n_src + 1
    std::vector<uint32_t> tgt_id;   // size nnz
    std::vector<float> prob;        // size nnz
    std::vector<double> counts;     // size nnz

    void build(const std::vector<SentPair>& sents, bool reverse, uint32_t n_s, uint32_t n_t) {
        n_src = n_s;  // src words are 1..n_s-1, NULL is 0
        n_tgt = n_t;
        // Collect unique (s, t) pairs using hash map per chunk? Better: sort vector of uint64_t?
        // Actually per-src vector of tgt_ids then sort+unique is super fast and low memory!
        std::vector<std::vector<uint32_t>> adj(n_src);
        for (const auto& sp : sents) {
            const auto& S = reverse ? sp.tgt : sp.src;
            const auto& T = reverse ? sp.src : sp.tgt;
            for (uint32_t t : T) adj[0].push_back(t);
            for (uint32_t s : S) {
                auto& v = adj[s];
                v.insert(v.end(), T.begin(), T.end());
            }
        }
        row_off.assign(n_src + 1, 0);
        for (uint32_t s = 0; s < n_src; ++s) {
            auto& v = adj[s];
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            row_off[s + 1] = row_off[s] + v.size();
        }
        uint64_t nnz = row_off[n_src];
        tgt_id.resize(nnz);
        prob.resize(nnz);
        counts.assign(nnz, 0.0);
        for (uint32_t s = 0; s < n_src; ++s) {
            uint64_t off = row_off[s];
            const auto& v = adj[s];
            for (size_t i = 0; i < v.size(); ++i) {
                tgt_id[off + i] = v[i];
            }
            float init_p = v.empty() ? 0.0f : static_cast<float>(1.0 / v.size());
            if (s == 0) init_p = static_cast<float>(1.0 / std::max<uint32_t>(1, n_tgt));
            for (size_t i = 0; i < v.size(); ++i) {
                prob[off + i] = init_p;
            }
        }
    }

    inline uint64_t find_idx(uint32_t s, uint32_t t) const {
        uint64_t l = row_off[s], r = row_off[s + 1];
        auto it = std::lower_bound(tgt_id.begin() + l, tgt_id.begin() + r, t);
        return static_cast<uint64_t>(it - tgt_id.begin());
    }

    inline float get_prob(uint32_t s, uint32_t t) const {
        uint64_t l = row_off[s], r = row_off[s + 1];
        auto it = std::lower_bound(tgt_id.begin() + l, tgt_id.begin() + r, t);
        if (it == tgt_id.begin() + r || *it != t) return 1e-12f;
        return prob[static_cast<uint64_t>(it - tgt_id.begin())];
    }

    void m_step(double floor_p, double vb_alpha, int num_threads) {
        // Note: if vb_alpha > 0, use simple Stirling digamma approximation: exp(digamma(c + a))
        auto approx_exp_digamma = [](double x) -> double {
            if (x <= 1e-12) return 0.0;
            double r = 0.0;
            while (x < 6.0) {
                r -= 1.0 / x;
                x += 1.0;
            }
            double inv = 1.0 / x;
            double inv2 = inv * inv;
            r += std::log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
            return std::exp(r);
        };
        parallel_for(n_src, num_threads, [&](size_t s0, size_t s1, int) {
            for (size_t s = s0; s < s1; ++s) {
                uint64_t l = row_off[s], r = row_off[s + 1];
                if (l == r) continue;
                double sum = 0.0;
                if (vb_alpha > 0.0) {
                    for (uint64_t idx = l; idx < r; ++idx) {
                        double c = counts[idx] + vb_alpha;
                        double w = (c > 1e-12) ? approx_exp_digamma(c) : 0.0;
                        prob[idx] = static_cast<float>(w);
                        sum += w;
                    }
                } else {
                    for (uint64_t idx = l; idx < r; ++idx) {
                        double w = counts[idx];
                        prob[idx] = static_cast<float>(w);
                        sum += w;
                    }
                }
                if (sum > 0.0) {
                    double inv = 1.0 / sum;
                    for (uint64_t idx = l; idx < r; ++idx) {
                        float p = static_cast<float>(prob[idx] * inv);
                        prob[idx] = (p < floor_p) ? static_cast<float>(floor_p) : p;
                    }
                } else {
                    float u = static_cast<float>(1.0 / (r - l));
                    for (uint64_t idx = l; idx < r; ++idx) prob[idx] = u;
                }
            }
        });
    }

    void zero_counts() {
        std::fill(counts.begin(), counts.end(), 0.0);
    }

    void save_text(const std::string& path, const Vocab& src_v, const Vocab& tgt_v,
                   double min_prob = 1e-4) const {
        std::ofstream out(path);
        for (uint32_t s = 0; s < n_src; ++s) {
            const std::string& sw = (s == 0) ? "NULL" : src_v.id2str[s - 1];
            uint64_t l = row_off[s], r = row_off[s + 1];
            for (uint64_t idx = l; idx < r; ++idx) {
                if (prob[idx] >= min_prob) {
                    out << tgt_v.id2str[tgt_id[idx] - 1] << ' ' << sw << ' ' << prob[idx] << '\n';
                }
            }
        }
    }
};

struct SentIdxCache {
    // Store CSR indices into TransTable for each sentence pair
    // For sentence k of length (S, T): off[k] .. off[k] + T*(S+1)
    // layout: t * (S + 1) + j, where j=0 is NULL, j=1..S are src words 0..S-1
    std::vector<uint64_t> sent_off;
    std::vector<uint32_t> indices;

    void build(const std::vector<SentPair>& sents, bool reverse, const TransTable& tt,
               int max_align_len, int num_threads) {
        size_t N = sents.size();
        sent_off.assign(N + 1, 0);
        for (size_t k = 0; k < N; ++k) {
            size_t S = reverse ? sents[k].tgt.size() : sents[k].src.size();
            size_t T = reverse ? sents[k].src.size() : sents[k].tgt.size();
            if (static_cast<int>(S) <= max_align_len && static_cast<int>(T) <= max_align_len) {
                sent_off[k + 1] = sent_off[k] + T * (S + 1);
            } else {
                sent_off[k + 1] = sent_off[k];
            }
        }
        indices.resize(sent_off[N]);
        parallel_for(N, num_threads, [&](size_t k0, size_t k1, int) {
            for (size_t k = k0; k < k1; ++k) {
                if (sent_off[k + 1] == sent_off[k]) continue;
                const auto& S = reverse ? sents[k].tgt : sents[k].src;
                const auto& T = reverse ? sents[k].src : sents[k].tgt;
                size_t slen = S.size();
                uint32_t* dst = indices.data() + sent_off[k];
                for (size_t t = 0; t < T.size(); ++t) {
                    uint32_t ew = T[t];
                    dst[t * (slen + 1)] = static_cast<uint32_t>(tt.find_idx(0, ew));
                    for (size_t j = 0; j < slen; ++j) {
                        dst[t * (slen + 1) + j + 1] = static_cast<uint32_t>(tt.find_idx(S[j], ew));
                    }
                }
            }
        });
    }
};

struct HMMParams {
    double jump[NUM_LEN_BUCKETS][JUMP_DIM];
    double p0 = 0.20;

    HMMParams() {
        for (int b = 0; b < NUM_LEN_BUCKETS; ++b) {
            double s = 0.0;
            for (int d = -MAX_JUMP; d <= MAX_JUMP; ++d) {
                double w = 1.0 / (1.0 + 0.5 * std::abs(d - 1));
                jump[b][d + MAX_JUMP] = w;
                s += w;
            }
            for (int i = 0; i < JUMP_DIM; ++i) jump[b][i] /= s;
        }
    }
};

struct ThreadAccum {
    // Sparse count accumulation via per-thread (idx, val) buffers to avoid lock contention!
    std::vector<std::pair<uint32_t, float>> lex_updates;
    double jump_cnt[NUM_LEN_BUCKETS][JUMP_DIM] = {};
    double jump_avail[NUM_LEN_BUCKETS][JUMP_DIM] = {};
    double null_cnt = 0.0;
    double trans_tot = 0.0;
    double ll = 0.0;
};

// Run HMM forward-backward on one sentence; optionally fills posteriors q[t*(S+1)+j] (j=0..S-1 real, j=S NULL)
double hmm_fb_sentence(int S, int T, const uint32_t* idx_ptr, const TransTable& tt,
                       const HMMParams& hp, bool do_viterbi,
                       std::vector<int>& viterbi_out,
                       std::vector<float>* q_out,
                       std::vector<float>& emit_buf,
                       std::vector<double>& trans_buf,
                       std::vector<double>& z_buf,
                       std::vector<double>& alpha_buf,
                       std::vector<double>& beta_buf,
                       std::vector<double>& scale_buf,
                       std::vector<double>& exit_buf,
                       std::vector<int>& bp_buf,
                       ThreadAccum* acc) {
    int b = len_bucket(S);
    double p0 = hp.p0;
    double omp0 = 1.0 - p0;
    const double* jp = hp.jump[b];

    // Precompute emission probs [T * (S + 1)], col 0=NULL, 1..S=real
    emit_buf.resize(static_cast<size_t>(T) * (S + 1));
    for (int t = 0; t < T; ++t) {
        const uint32_t* row = idx_ptr + t * (S + 1);
        float* er = emit_buf.data() + t * (S + 1);
        for (int j = 0; j <= S; ++j) er[j] = tt.prob[row[j]];
    }

    // Precompute normalized transition matrix a(j -> k) for j in 0..S (j=S is virtual start -1)
    // and k in 0..S-1
    trans_buf.resize(static_cast<size_t>(S + 1) * S);
    z_buf.resize(S + 1);
    for (int j = 0; j < S; ++j) {
        double z = 0.0;
        for (int k = 0; k < S; ++k) {
            double w = jp[jump_idx(k, j)];
            trans_buf[j * S + k] = w;
            z += w;
        }
        z_buf[j] = z;
        double inv = omp0 / z;
        for (int k = 0; k < S; ++k) trans_buf[j * S + k] *= inv;
    }
    {
        double z = 0.0;
        for (int k = 0; k < S; ++k) {
            double w = jp[jump_idx(k, -1)];
            trans_buf[S * S + k] = w;
            z += w;
        }
        z_buf[S] = z;
        double inv = omp0 / z;
        for (int k = 0; k < S; ++k) trans_buf[S * S + k] *= inv;
    }

    int NS = 2 * S + 1;
    if (do_viterbi) {
        // Log-space Viterbi
        double log_p0 = std::log(std::max(p0, 1e-12));
        alpha_buf.resize(NS);
        std::vector<double> next_a(NS);
        bp_buf.resize(static_cast<size_t>(T) * NS);

        // t=0
        for (int k = 0; k < S; ++k) {
            double tr = trans_buf[S * S + k];
            alpha_buf[k] = std::log(std::max(tr, 1e-30)) + std::log(std::max<double>(emit_buf[k + 1], 1e-30));
            alpha_buf[S + k] = -1e30;
            bp_buf[k] = -1;
            bp_buf[S + k] = -1;
        }
        alpha_buf[2 * S] = log_p0 + std::log(std::max<double>(emit_buf[0], 1e-30));
        bp_buf[2 * S] = -1;

        for (int t = 1; t < T; ++t) {
            const float* er = emit_buf.data() + t * (S + 1);
            double log_enull = std::log(std::max<double>(er[0], 1e-30));
            int* bpr = bp_buf.data() + t * NS;

            // Best of real j vs NULL_j (identical outgoing transitions!)
            double best_pair_v[256];
            int best_pair_s[256];
            std::vector<double> bpv_heap;
            std::vector<int> bps_heap;
            double* bpv = best_pair_v;
            int* bps = best_pair_s;
            if (S > 256) {
                bpv_heap.resize(S);
                bps_heap.resize(S);
                bpv = bpv_heap.data();
                bps = bps_heap.data();
            }
            for (int j = 0; j < S; ++j) {
                if (alpha_buf[j] >= alpha_buf[S + j]) {
                    bpv[j] = alpha_buf[j];
                    bps[j] = j;
                } else {
                    bpv[j] = alpha_buf[S + j];
                    bps[j] = S + j;
                }
            }
            double a_init = alpha_buf[2 * S];

            for (int k = 0; k < S; ++k) {
                double best_v = a_init + std::log(std::max(trans_buf[S * S + k], 1e-30));
                int best_s = 2 * S;
                for (int j = 0; j < S; ++j) {
                    double v = bpv[j] + std::log(std::max(trans_buf[j * S + k], 1e-30));
                    if (v > best_v) { best_v = v; best_s = bps[j]; }
                }
                next_a[k] = best_v + std::log(std::max<double>(er[k + 1], 1e-30));
                bpr[k] = best_s;
                next_a[S + k] = bpv[k] + log_p0 + log_enull;
                bpr[S + k] = bps[k];
            }
            next_a[2 * S] = a_init + log_p0 + log_enull;
            bpr[2 * S] = 2 * S;
            alpha_buf.swap(next_a);
        }
        int best_s = 0;
        double best_v = alpha_buf[0];
        for (int s = 1; s < NS; ++s) {
            if (alpha_buf[s] > best_v) { best_v = alpha_buf[s]; best_s = s; }
        }
        viterbi_out.resize(T);
        for (int t = T - 1; t >= 0; --t) {
            viterbi_out[t] = (best_s < S) ? best_s : -1;
            best_s = bp_buf[t * NS + best_s];
        }
        return best_v;
    }

    // Forward-Backward in scaled probability space
    alpha_buf.resize(static_cast<size_t>(T) * NS);
    scale_buf.resize(T);
    // t=0
    {
        double* a0 = alpha_buf.data();
        double sum = 0.0;
        for (int k = 0; k < S; ++k) {
            double v = trans_buf[S * S + k] * emit_buf[k + 1];
            a0[k] = v;
            a0[S + k] = 0.0;
            sum += v;
        }
        double vn = p0 * emit_buf[0];
        a0[2 * S] = vn;
        sum += vn;
        double sc = (sum > 0.0) ? (1.0 / sum) : 1.0;
        scale_buf[0] = sc;
        for (int s = 0; s < NS; ++s) a0[s] *= sc;
    }
    std::vector<double> asum(S);
    for (int t = 1; t < T; ++t) {
        const double* prev = alpha_buf.data() + (t - 1) * NS;
        double* cur = alpha_buf.data() + t * NS;
        const float* er = emit_buf.data() + t * (S + 1);
        for (int j = 0; j < S; ++j) asum[j] = prev[j] + prev[S + j];
        double a_init = prev[2 * S];
        double enull = er[0];
        double sum = 0.0;
        for (int k = 0; k < S; ++k) {
            double tr_in = a_init * trans_buf[S * S + k];
            for (int j = 0; j < S; ++j) tr_in += asum[j] * trans_buf[j * S + k];
            double v = tr_in * er[k + 1];
            cur[k] = v;
            sum += v;
        }
        double pn = p0 * enull;
        for (int j = 0; j < S; ++j) {
            double v = pn * asum[j];
            cur[S + j] = v;
            sum += v;
        }
        double vn = pn * a_init;
        cur[2 * S] = vn;
        sum += vn;
        double sc = (sum > 0.0) ? (1.0 / sum) : 1.0;
        scale_buf[t] = sc;
        for (int s = 0; s < NS; ++s) cur[s] *= sc;
    }

    double sent_ll = 0.0;
    for (int t = 0; t < T; ++t) sent_ll -= std::log(std::max(scale_buf[t], 1e-300));

    // Backward pass: only S+1 unique beta values per t (beta[S+j] == beta[j])!
    beta_buf.resize(static_cast<size_t>(T) * (S + 1));
    {
        double* bT = beta_buf.data() + (T - 1) * (S + 1);
        for (int j = 0; j <= S; ++j) bT[j] = 1.0;
    }
    std::vector<double> emit_b(S);
    for (int t = T - 2; t >= 0; --t) {
        const double* bnext = beta_buf.data() + (t + 1) * (S + 1);
        double* bcur = beta_buf.data() + t * (S + 1);
        const float* er = emit_buf.data() + (t + 1) * (S + 1);
        double sc = scale_buf[t + 1];
        double pn = p0 * er[0];
        for (int k = 0; k < S; ++k) emit_b[k] = er[k + 1] * bnext[k];
        for (int j = 0; j < S; ++j) {
            double sum = pn * bnext[j];
            const double* tr = trans_buf.data() + j * S;
            for (int k = 0; k < S; ++k) sum += tr[k] * emit_b[k];
            bcur[j] = sum * sc;
        }
        {
            double sum = pn * bnext[S];
            const double* tr = trans_buf.data() + S * S;
            for (int k = 0; k < S; ++k) sum += tr[k] * emit_b[k];
            bcur[S] = sum * sc;
        }
    }

    if (q_out) q_out->resize(static_cast<size_t>(T) * (S + 1));
    exit_buf.assign(S + 1, 0.0);

    // Accumulate posteriors & transition counts
    for (int t = 0; t < T; ++t) {
        const double* at = alpha_buf.data() + t * NS;
        const double* bt = beta_buf.data() + t * (S + 1);
        double null_g = at[2 * S] * bt[S];
        for (int j = 0; j < S; ++j) null_g += at[S + j] * bt[j];

        if (q_out) {
            float* qr = q_out->data() + t * (S + 1);
            for (int k = 0; k < S; ++k) qr[k] = static_cast<float>(at[k] * bt[k]);
            qr[S] = static_cast<float>(null_g);
        }
        if (acc) {
            const uint32_t* row = idx_ptr + t * (S + 1);
            if (null_g > 1e-12) acc->lex_updates.emplace_back(row[0], static_cast<float>(null_g));
            for (int k = 0; k < S; ++k) {
                double g = at[k] * bt[k];
                if (g > 1e-12) acc->lex_updates.emplace_back(row[k + 1], static_cast<float>(g));
            }
            if (t == 0) {
                // initial jump from -1
                double row_exit = 0.0;
                for (int k = 0; k < S; ++k) {
                    double g = at[k] * bt[k];
                    acc->jump_cnt[b][jump_idx(k, -1)] += g;
                    row_exit += g;
                }
                exit_buf[S] += row_exit;
                acc->null_cnt += null_g;
                acc->trans_tot += 1.0;
            } else {
                const double* prev = alpha_buf.data() + (t - 1) * NS;
                const float* er = emit_buf.data() + t * (S + 1);
                double sc = scale_buf[t];
                for (int j = 0; j < S; ++j) asum[j] = prev[j] + prev[S + j];
                double a_init = prev[2 * S];
                for (int k = 0; k < S; ++k) emit_b[k] = er[k + 1] * bt[k] * sc;

                for (int j = 0; j < S; ++j) {
                    double aj = asum[j];
                    if (aj < 1e-15) continue;
                    const double* tr = trans_buf.data() + j * S;
                    double row_exit = 0.0;
                    for (int k = 0; k < S; ++k) {
                        double xi = aj * tr[k] * emit_b[k];
                        acc->jump_cnt[b][jump_idx(k, j)] += xi;
                        row_exit += xi;
                    }
                    exit_buf[j] += row_exit;
                }
                if (a_init >= 1e-15) {
                    const double* tr = trans_buf.data() + S * S;
                    double row_exit = 0.0;
                    for (int k = 0; k < S; ++k) {
                        double xi = a_init * tr[k] * emit_b[k];
                        acc->jump_cnt[b][jump_idx(k, -1)] += xi;
                        row_exit += xi;
                    }
                    exit_buf[S] += row_exit;
                }
                acc->null_cnt += null_g;
                acc->trans_tot += 1.0;
            }
        }
    }

    if (acc) {
        // Exact MM/EM availability denominator for jump table updates
        for (int j = 0; j < S; ++j) {
            if (exit_buf[j] <= 0.0) continue;
            double coeff = exit_buf[j] / z_buf[j];
            for (int k = 0; k < S; ++k) {
                acc->jump_avail[b][jump_idx(k, j)] += coeff;
            }
        }
        if (exit_buf[S] > 0.0) {
            double coeff = exit_buf[S] / z_buf[S];
            for (int k = 0; k < S; ++k) {
                acc->jump_avail[b][jump_idx(k, -1)] += coeff;
            }
        }
        acc->ll += sent_ll;
    }
    return sent_ll;
}

void update_hmm_params(HMMParams& hp, const std::vector<ThreadAccum>& accs,
                       double smooth_jump, bool update_p0) {
    double tot_j[NUM_LEN_BUCKETS][JUMP_DIM] = {};
    double tot_a[NUM_LEN_BUCKETS][JUMP_DIM] = {};
    double g_j[JUMP_DIM] = {};
    double g_a[JUMP_DIM] = {};
    double nc = 0.0, tt = 0.0;
    for (const auto& a : accs) {
        nc += a.null_cnt;
        tt += a.trans_tot;
        for (int b = 0; b < NUM_LEN_BUCKETS; ++b) {
            for (int i = 0; i < JUMP_DIM; ++i) {
                tot_j[b][i] += a.jump_cnt[b][i];
                tot_a[b][i] += a.jump_avail[b][i];
                g_j[i] += a.jump_cnt[b][i];
                g_a[i] += a.jump_avail[b][i];
            }
        }
    }
    // Global jump table update (MM exact denominator)
    double g_w[JUMP_DIM];
    double g_sum = 0.0;
    for (int i = 0; i < JUMP_DIM; ++i) {
        g_w[i] = (g_j[i] + smooth_jump) / (g_a[i] + smooth_jump * 10.0 + 1e-9);
        g_sum += g_w[i];
    }
    for (int i = 0; i < JUMP_DIM; ++i) g_w[i] /= g_sum;

    for (int b = 0; b < NUM_LEN_BUCKETS; ++b) {
        double s = 0.0;
        for (int i = 0; i < JUMP_DIM; ++i) {
            // Hierarchical smoothing toward global jump distribution
            double bw = (tot_j[b][i] + 50.0 * g_w[i]) / (tot_a[b][i] + 50.0 + 1e-9);
            // Smooth small floor
            hp.jump[b][i] = std::max(bw, 1e-6);
            s += hp.jump[b][i];
        }
        for (int i = 0; i < JUMP_DIM; ++i) hp.jump[b][i] /= s;
    }
    if (update_p0 && tt > 0.0) {
        double est = nc / tt;
        // Clamp p0 to sane range
        hp.p0 = std::min(0.45, std::max(0.05, est));
    }
}

void flush_lex_updates(TransTable& tt, std::vector<ThreadAccum>& accs) {
    tt.zero_counts();
    for (auto& a : accs) {
        for (const auto& kv : a.lex_updates) {
            tt.counts[kv.first] += kv.second;
        }
        a.lex_updates.clear();
    }
}

// Grow-diag-final-and symmetrization
// fwd: map tgt i -> src j (-1 if NULL), size T
// bwd: map src j -> tgt i (-1 if NULL), size S
void symmetrize_gdfa(int S, int T, const std::vector<int>& fwd, const std::vector<int>& bwd,
                     const std::string& mode, std::vector<std::pair<int, int>>& out) {
    std::vector<uint8_t> aligned(S * T, 0);
    std::vector<uint8_t> in_union(S * T, 0);
    std::vector<uint8_t> s_cov(S, 0), t_cov(T, 0);

    for (int i = 0; i < T; ++i) {
        int j = fwd[i];
        if (j >= 0 && j < S) in_union[j * T + i] = 1;
    }
    for (int j = 0; j < S; ++j) {
        int i = bwd[j];
        if (i >= 0 && i < T) in_union[j * T + i] = 1;
    }
    // Intersection
    for (int i = 0; i < T; ++i) {
        int j = fwd[i];
        if (j >= 0 && j < S && bwd[j] == i) {
            aligned[j * T + i] = 1;
            s_cov[j] = 1;
            t_cov[i] = 1;
        }
    }

    if (mode == "intersect") {
        // done
    } else if (mode == "union") {
        aligned = in_union;
    } else {
        // grow-diag
        static const int dj[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        static const int di[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        bool changed = true;
        while (changed) {
            changed = false;
            for (int j = 0; j < S; ++j) {
                for (int i = 0; i < T; ++i) {
                    if (!aligned[j * T + i]) continue;
                    for (int d = 0; d < 8; ++d) {
                        int nj = j + dj[d], ni = i + di[d];
                        if (nj >= 0 && nj < S && ni >= 0 && ni < T) {
                            if (in_union[nj * T + ni] && !aligned[nj * T + ni]) {
                                if (!s_cov[nj] || !t_cov[ni]) {
                                    aligned[nj * T + ni] = 1;
                                    s_cov[nj] = 1;
                                    t_cov[ni] = 1;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (mode == "gdfa" || mode == "gdf") {
            bool is_and = (mode == "gdfa");
            auto final_pass = [&](const std::vector<int>& aln, bool is_fwd) {
                if (is_fwd) {
                    for (int i = 0; i < T; ++i) {
                        int j = aln[i];
                        if (j >= 0 && j < S && !aligned[j * T + i]) {
                            bool ok = is_and ? (!s_cov[j] && !t_cov[i]) : (!s_cov[j] || !t_cov[i]);
                            if (ok) {
                                aligned[j * T + i] = 1;
                                s_cov[j] = 1;
                                t_cov[i] = 1;
                            }
                        }
                    }
                } else {
                    for (int j = 0; j < S; ++j) {
                        int i = aln[j];
                        if (i >= 0 && i < T && !aligned[j * T + i]) {
                            bool ok = is_and ? (!s_cov[j] && !t_cov[i]) : (!s_cov[j] || !t_cov[i]);
                            if (ok) {
                                aligned[j * T + i] = 1;
                                s_cov[j] = 1;
                                t_cov[i] = 1;
                            }
                        }
                    }
                }
            };
            final_pass(fwd, true);
            final_pass(bwd, false);
        }
    }

    out.clear();
    for (int j = 0; j < S; ++j) {
        for (int i = 0; i < T; ++i) {
            if (aligned[j * T + i]) out.emplace_back(j, i);
        }
    }
}

void write_lex_from_alignments(const std::vector<SentPair>& sents,
                               const std::vector<std::vector<std::pair<int, int>>>& alns,
                               const Vocab& src_v, const Vocab& tgt_v,
                               const std::string& f2e_path, const std::string& e2f_path) {
    // f2e: count(e, f) / count(f); e2f: count(f, e) / count(e)
    // Vocab IDs in SentPair are 1-based (id + 1), 0 is NULL
    std::vector<std::unordered_map<uint32_t, uint32_t>> cf2e(src_v.size() + 1);
    std::vector<std::unordered_map<uint32_t, uint32_t>> ce2f(tgt_v.size() + 1);
    std::vector<uint64_t> tot_f(src_v.size() + 1, 0), tot_e(tgt_v.size() + 1, 0);

    for (size_t k = 0; k < sents.size(); ++k) {
        const auto& S = sents[k].src;
        const auto& T = sents[k].tgt;
        std::vector<uint8_t> scov(S.size(), 0), tcov(T.size(), 0);
        for (const auto& p : alns[k]) {
            uint32_t fw = S[p.first], ew = T[p.second];
            cf2e[fw][ew]++;
            tot_f[fw]++;
            ce2f[ew][fw]++;
            tot_e[ew]++;
            scov[p.first] = 1;
            tcov[p.second] = 1;
        }
        for (size_t j = 0; j < S.size(); ++j) {
            if (!scov[j]) {
                uint32_t fw = S[j];
                cf2e[fw][0]++;
                tot_f[fw]++;
                ce2f[0][fw]++;
                tot_e[0]++;
            }
        }
        for (size_t i = 0; i < T.size(); ++i) {
            if (!tcov[i]) {
                uint32_t ew = T[i];
                cf2e[0][ew]++;
                tot_f[0]++;
                ce2f[ew][0]++;
                tot_e[0]++;
            }
        }
    }

    auto dump = [](const std::string& path,
                   const std::vector<std::unordered_map<uint32_t, uint32_t>>& cnts,
                   const std::vector<uint64_t>& tots,
                   const Vocab& cond_v, const Vocab& pred_v) {
        std::ofstream out(path);
        out << std::setprecision(7);
        for (size_t c = 0; c < cnts.size(); ++c) {
            if (tots[c] == 0) continue;
            const std::string& cw = (c == 0) ? "NULL" : cond_v.id2str[c - 1];
            double inv = 1.0 / static_cast<double>(tots[c]);
            for (const auto& kv : cnts[c]) {
                const std::string& pw = (kv.first == 0) ? "NULL" : pred_v.id2str[kv.first - 1];
                out << pw << ' ' << cw << ' ' << (kv.second * inv) << '\n';
            }
        }
    };
    dump(f2e_path, cf2e, tot_f, src_v, tgt_v);
    dump(e2f_path, ce2f, tot_e, tgt_v, src_v);
}

int main(int argc, char** argv) {
    std::string src_path, tgt_path, out_prefix;
    int ibm1_iters = 5;
    int hmm_iters = 5;
    int max_align_len = 120;
    int num_threads = get_num_threads(4);
    double vb_alpha = 0.0;
    double agree_lam = 0.0;
    double p0_init = 0.20;
    double smooth_jump = 1.0;
    double post_thresh = 0.35;
    bool save_tables = false;
    bool save_post = false;
    bool fix_p0 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--src") src_path = next();
        else if (a == "--tgt") tgt_path = next();
        else if (a == "--out") out_prefix = next();
        else if (a == "--ibm1_iters") ibm1_iters = std::atoi(next());
        else if (a == "--hmm_iters") hmm_iters = std::atoi(next());
        else if (a == "--max_len") max_align_len = std::atoi(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else if (a == "--vb_alpha") vb_alpha = std::atof(next());
        else if (a == "--agree_lam") agree_lam = std::atof(next());
        else if (a == "--p0") p0_init = std::atof(next());
        else if (a == "--fix_p0") fix_p0 = (std::atoi(next()) != 0);
        else if (a == "--smooth_jump") smooth_jump = std::atof(next());
        else if (a == "--post_thresh") post_thresh = std::atof(next());
        else if (a == "--save_tables") save_tables = (std::atoi(next()) != 0);
        else if (a == "--save_post") save_post = (std::atoi(next()) != 0);
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }
    if (src_path.empty() || tgt_path.empty() || out_prefix.empty()) {
        std::cerr << "Usage: align_hmm --src F --tgt E --out PREFIX [opts]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    Vocab src_v, tgt_v;
    std::vector<SentPair> sents;
    {
        std::ifstream fs(src_path), ft(tgt_path);
        std::string ls, lt;
        std::vector<std::string> ts, tt;
        while (std::getline(fs, ls) && std::getline(ft, lt)) {
            split_ws(ls, ts);
            split_ws(lt, tt);
            SentPair sp;
            sp.src.reserve(ts.size());
            sp.tgt.reserve(tt.size());
            for (const auto& w : ts) sp.src.push_back(src_v.add(w) + 1);  // 1-based, 0=NULL
            for (const auto& w : tt) sp.tgt.push_back(tgt_v.add(w) + 1);
            sents.push_back(std::move(sp));
        }
    }
    std::cerr << "[align_hmm] Loaded " << sents.size() << " pairs, src_v=" << src_v.size()
              << " tgt_v=" << tgt_v.size() << " threads=" << num_threads
              << " agree_lam=" << agree_lam << " vb_alpha=" << vb_alpha << "\n";

    uint32_t ns = static_cast<uint32_t>(src_v.size() + 1);
    uint32_t nt = static_cast<uint32_t>(tgt_v.size() + 1);

    TransTable tt_fwd, tt_bwd;
    tt_fwd.build(sents, false, ns, nt);
    tt_bwd.build(sents, true, nt, ns);
    std::cerr << "[align_hmm] CSR nnz fwd=" << tt_fwd.tgt_id.size()
              << " bwd=" << tt_bwd.tgt_id.size() << "\n";

    SentIdxCache cache_fwd, cache_bwd;
    cache_fwd.build(sents, false, tt_fwd, max_align_len, num_threads);
    cache_bwd.build(sents, true, tt_bwd, max_align_len, num_threads);
    std::cerr << "[align_hmm] Cache fwd_MB=" << (cache_fwd.indices.size() * 4.0 / (1<<20))
              << " bwd_MB=" << (cache_bwd.indices.size() * 4.0 / (1<<20)) << "\n";

    auto run_ibm1 = [&](TransTable& tt, const SentIdxCache& cache, bool reverse, const char* tag) {
        std::vector<ThreadAccum> accs(num_threads);
        for (int it = 1; it <= ibm1_iters; ++it) {
            for (auto& a : accs) { a.lex_updates.clear(); a.ll = 0.0; }
            parallel_for_dynamic(sents.size(), num_threads, [&](size_t k, int tid) {
                if (cache.sent_off[k + 1] == cache.sent_off[k]) return;
                int S = static_cast<int>(reverse ? sents[k].tgt.size() : sents[k].src.size());
                int T = static_cast<int>(reverse ? sents[k].src.size() : sents[k].tgt.size());
                const uint32_t* idx_ptr = cache.indices.data() + cache.sent_off[k];
                auto& acc = accs[tid];
                double norm_null = 0.15;
                double w_src = (1.0 - norm_null) / std::max(1, S);
                double ll_k = 0.0;
                for (int t = 0; t < T; ++t) {
                    const uint32_t* row = idx_ptr + t * (S + 1);
                    double s = norm_null * tt.prob[row[0]];
                    for (int j = 1; j <= S; ++j) s += w_src * tt.prob[row[j]];
                    if (s <= 0.0) continue;
                    ll_k += std::log(s);
                    double inv = 1.0 / s;
                    acc.lex_updates.emplace_back(row[0], static_cast<float>(norm_null * tt.prob[row[0]] * inv));
                    for (int j = 1; j <= S; ++j) {
                        double c = w_src * tt.prob[row[j]] * inv;
                        if (c > 1e-12) acc.lex_updates.emplace_back(row[j], static_cast<float>(c));
                    }
                }
                acc.ll += ll_k;
            }, 256);
            flush_lex_updates(tt, accs);
            tt.m_step(1e-7, vb_alpha, num_threads);
            double tot_ll = 0.0;
            for (const auto& a : accs) tot_ll += a.ll;
            std::cerr << "[IBM1 " << tag << "] iter=" << it << " ll=" << tot_ll << "\n";
        }
    };

    run_ibm1(tt_fwd, cache_fwd, false, "fwd");
    run_ibm1(tt_bwd, cache_bwd, true, "bwd");

    HMMParams hp_fwd, hp_bwd;
    hp_fwd.p0 = p0_init;
    hp_bwd.p0 = p0_init;

    auto run_hmm_indep = [&](TransTable& tt, const SentIdxCache& cache, HMMParams& hp,
                             bool reverse, const char* tag) {
        std::vector<ThreadAccum> accs(num_threads);
        for (int it = 1; it <= hmm_iters; ++it) {
            for (auto& a : accs) a = ThreadAccum{};
            parallel_for_dynamic(sents.size(), num_threads, [&](size_t k, int tid) {
                if (cache.sent_off[k + 1] == cache.sent_off[k]) return;
                int S = static_cast<int>(reverse ? sents[k].tgt.size() : sents[k].src.size());
                int T = static_cast<int>(reverse ? sents[k].src.size() : sents[k].tgt.size());
                if (S == 0 || T == 0) return;
                thread_local std::vector<int> vout, bp;
                thread_local std::vector<float> emit_b;
                thread_local std::vector<double> trans_b, z_b, alpha_b, beta_b, scale_b, exit_b;
                hmm_fb_sentence(S, T, cache.indices.data() + cache.sent_off[k], tt, hp, false,
                                vout, nullptr, emit_b, trans_b, z_b, alpha_b, beta_b, scale_b,
                                exit_b, bp, &accs[tid]);
            }, 128);
            flush_lex_updates(tt, accs);
            tt.m_step(1e-7, vb_alpha, num_threads);
            update_hmm_params(hp, accs, smooth_jump, !fix_p0);
            double tot_ll = 0.0;
            for (const auto& a : accs) tot_ll += a.ll;
            std::cerr << "[HMM " << tag << "] iter=" << it << " ll=" << tot_ll
                      << " p0=" << hp.p0 << "\n";
        }
    };

    if (agree_lam <= 0.0) {
        run_hmm_indep(tt_fwd, cache_fwd, hp_fwd, false, "fwd");
        run_hmm_indep(tt_bwd, cache_bwd, hp_bwd, true, "bwd");
    } else {
        // Bidirectional Agreement-Regularized HMM EM (Liang et al. 2006)
        std::vector<ThreadAccum> acc_f(num_threads), acc_b(num_threads);
        for (int it = 1; it <= hmm_iters; ++it) {
            for (int t = 0; t < num_threads; ++t) {
                acc_f[t] = ThreadAccum{};
                acc_b[t] = ThreadAccum{};
            }
            parallel_for_dynamic(sents.size(), num_threads, [&](size_t k, int tid) {
                if (cache_fwd.sent_off[k + 1] == cache_fwd.sent_off[k]) return;
                if (cache_bwd.sent_off[k + 1] == cache_bwd.sent_off[k]) return;
                int S = static_cast<int>(sents[k].src.size());
                int T = static_cast<int>(sents[k].tgt.size());
                if (S == 0 || T == 0) return;
                thread_local std::vector<int> vout, bp;
                thread_local std::vector<float> emit_b, qf, qb;
                thread_local std::vector<double> trans_b, z_b, alpha_b, beta_b, scale_b, exit_b;

                // Run fwd/bwd getting qf[T*(S+1)] and qb[S*(T+1)], accumulate transitions in acc_f/acc_b
                auto& af = acc_f[tid];
                auto& ab = acc_b[tid];
                size_t af_prev = af.lex_updates.size();
                size_t ab_prev = ab.lex_updates.size();
                const uint32_t* idxf = cache_fwd.indices.data() + cache_fwd.sent_off[k];
                const uint32_t* idxb = cache_bwd.indices.data() + cache_bwd.sent_off[k];

                hmm_fb_sentence(S, T, idxf, tt_fwd, hp_fwd, false, vout, &qf,
                                emit_b, trans_b, z_b, alpha_b, beta_b, scale_b, exit_b, bp, &af);
                hmm_fb_sentence(T, S, idxb, tt_bwd, hp_bwd, false, vout, &qb,
                                emit_b, trans_b, z_b, alpha_b, beta_b, scale_b, exit_b, bp, &ab);

                // Replace raw lex updates with agreement-weighted lex updates!
                af.lex_updates.resize(af_prev);
                ab.lex_updates.resize(ab_prev);
                double oml = 1.0 - agree_lam;
                for (int i = 0; i < T; ++i) {
                    const uint32_t* rf = idxf + i * (S + 1);
                    double qfn = qf[i * (S + 1) + S];
                    if (qfn > 1e-12) af.lex_updates.emplace_back(rf[0], static_cast<float>(qfn));
                    for (int j = 0; j < S; ++j) {
                        double p1 = qf[i * (S + 1) + j];
                        double p2 = qb[j * (T + 1) + i];
                        double wf = oml * p1 + agree_lam * (p1 * p2);
                        if (wf > 1e-12) af.lex_updates.emplace_back(rf[j + 1], static_cast<float>(wf));
                    }
                }
                for (int j = 0; j < S; ++j) {
                    const uint32_t* rb = idxb + j * (T + 1);
                    double qbn = qb[j * (T + 1) + T];
                    if (qbn > 1e-12) ab.lex_updates.emplace_back(rb[0], static_cast<float>(qbn));
                    for (int i = 0; i < T; ++i) {
                        double p1 = qf[i * (S + 1) + j];
                        double p2 = qb[j * (T + 1) + i];
                        double wb = oml * p2 + agree_lam * (p1 * p2);
                        if (wb > 1e-12) ab.lex_updates.emplace_back(rb[i + 1], static_cast<float>(wb));
                    }
                }
            }, 128);
            flush_lex_updates(tt_fwd, acc_f);
            flush_lex_updates(tt_bwd, acc_b);
            tt_fwd.m_step(1e-7, vb_alpha, num_threads);
            tt_bwd.m_step(1e-7, vb_alpha, num_threads);
            update_hmm_params(hp_fwd, acc_f, smooth_jump, !fix_p0);
            update_hmm_params(hp_bwd, acc_b, smooth_jump, !fix_p0);
            double llf = 0.0, llb = 0.0;
            for (int t = 0; t < num_threads; ++t) { llf += acc_f[t].ll; llb += acc_b[t].ll; }
            std::cerr << "[HMM-Agree] iter=" << it << " ll_f=" << llf << " ll_b=" << llb
                      << " p0_f=" << hp_fwd.p0 << " p0_b=" << hp_bwd.p0 << "\n";
        }
    }

    // Final decoding: Viterbi + optional posterior-threshold symmetrization
    std::vector<std::vector<int>> vfwd(sents.size()), vbwd(sents.size());
    std::vector<std::vector<std::pair<int, int>>> gdfa(sents.size()), post_aln(sents.size());
    parallel_for_dynamic(sents.size(), num_threads, [&](size_t k, int) {
        int S = static_cast<int>(sents[k].src.size());
        int T = static_cast<int>(sents[k].tgt.size());
        if (S == 0 || T == 0) return;
        thread_local std::vector<int> bp;
        thread_local std::vector<float> emit_b, qf, qb;
        thread_local std::vector<double> trans_b, z_b, alpha_b, beta_b, scale_b, exit_b;

        if (cache_fwd.sent_off[k + 1] > cache_fwd.sent_off[k]) {
            hmm_fb_sentence(S, T, cache_fwd.indices.data() + cache_fwd.sent_off[k], tt_fwd, hp_fwd,
                            true, vfwd[k], nullptr, emit_b, trans_b, z_b, alpha_b, beta_b,
                            scale_b, exit_b, bp, nullptr);
            hmm_fb_sentence(T, S, cache_bwd.indices.data() + cache_bwd.sent_off[k], tt_bwd, hp_bwd,
                            true, vbwd[k], nullptr, emit_b, trans_b, z_b, alpha_b, beta_b,
                            scale_b, exit_b, bp, nullptr);
            symmetrize_gdfa(S, T, vfwd[k], vbwd[k], "gdfa", gdfa[k]);
            if (save_post) {
                hmm_fb_sentence(S, T, cache_fwd.indices.data() + cache_fwd.sent_off[k], tt_fwd, hp_fwd,
                                false, bp, &qf, emit_b, trans_b, z_b, alpha_b, beta_b,
                                scale_b, exit_b, bp, nullptr);
                hmm_fb_sentence(T, S, cache_bwd.indices.data() + cache_bwd.sent_off[k], tt_bwd, hp_bwd,
                                false, bp, &qb, emit_b, trans_b, z_b, alpha_b, beta_b,
                                scale_b, exit_b, bp, nullptr);
                for (int j = 0; j < S; ++j) {
                    for (int i = 0; i < T; ++i) {
                        double p = 0.5 * (qf[i * (S + 1) + j] + qb[j * (T + 1) + i]);
                        if (p >= post_thresh) post_aln[k].emplace_back(j, i);
                    }
                }
            }
        } else {
            // Very long sentence fallback: diagonal monotone
            vfwd[k].resize(T);
            vbwd[k].resize(S);
            for (int i = 0; i < T; ++i) vfwd[k][i] = std::min(S - 1, (i * S) / std::max(1, T));
            for (int j = 0; j < S; ++j) vbwd[k][j] = std::min(T - 1, (j * T) / std::max(1, S));
            symmetrize_gdfa(S, T, vfwd[k], vbwd[k], "gdfa", gdfa[k]);
        }
    }, 128);

    auto write_aln = [&](const std::string& path, const std::vector<std::vector<std::pair<int, int>>>& aln) {
        std::ofstream out(path);
        for (size_t k = 0; k < aln.size(); ++k) {
            for (size_t i = 0; i < aln[k].size(); ++i) {
                if (i) out << ' ';
                out << aln[k][i].first << '-' << aln[k][i].second;
            }
            out << '\n';
        }
    };
    write_aln(out_prefix + ".gdfa", gdfa);
    if (save_post) write_aln(out_prefix + ".post", post_aln);
    // Also save intersect for reference/ablation
    {
        std::ofstream oi(out_prefix + ".inter"), ou(out_prefix + ".union");
        std::vector<std::pair<int, int>> tmp;
        for (size_t k = 0; k < sents.size(); ++k) {
            int S = static_cast<int>(sents[k].src.size());
            int T = static_cast<int>(sents[k].tgt.size());
            symmetrize_gdfa(S, T, vfwd[k], vbwd[k], "intersect", tmp);
            for (size_t i = 0; i < tmp.size(); ++i) { if (i) oi << ' '; oi << tmp[i].first << '-' << tmp[i].second; }
            oi << '\n';
            symmetrize_gdfa(S, T, vfwd[k], vbwd[k], "union", tmp);
            for (size_t i = 0; i < tmp.size(); ++i) { if (i) ou << ' '; ou << tmp[i].first << '-' << tmp[i].second; }
            ou << '\n';
        }
    }

    // Write lexical tables from gdfa (and post if requested)
    write_lex_from_alignments(sents, gdfa, src_v, tgt_v, out_prefix + ".lex.f2e", out_prefix + ".lex.e2f");
    if (save_tables) {
        tt_fwd.save_text(out_prefix + ".hmm_t.f2e", src_v, tgt_v, 1e-4);
        tt_bwd.save_text(out_prefix + ".hmm_t.e2f", tgt_v, src_v, 1e-4);
    }

    double tot_links = 0.0, tot_toks = 0.0;
    for (size_t k = 0; k < sents.size(); ++k) {
        tot_links += gdfa[k].size();
        tot_toks += sents[k].src.size();
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cerr << "[align_hmm] Done in " << sec << "s. avg_links_per_src=" << (tot_links / tot_toks) << "\n";
    return 0;
}
