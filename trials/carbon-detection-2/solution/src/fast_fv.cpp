#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static constexpr int RAW_PATCH_DIM = 88;
static constexpr int STRIDE = 6;

int extract_dense_patches_impl(
    const uint8_t* rgb, int H, int W,
    int* Hg_out, int* Wg_out,
    float* out_patches)
{
    const int Hg = std::max(2, (H + STRIDE - 1) / STRIDE);
    const int Wg = std::max(2, (W + STRIDE - 1) / STRIDE);
    *Hg_out = Hg;
    *Wg_out = Wg;

    const int Ng = Hg * Wg;
    std::vector<float> cell_grad(Ng * 8, 0.0f);
    std::vector<float> cell_csum(Ng * 3, 0.0f);
    std::vector<float> cell_csq(Ng * 3, 0.0f);
    std::vector<float> cell_cnt(Ng, 0.0f);

    static const float cs_x[8] = {1.0f, 0.7071f, 0.0f, -0.7071f, -1.0f, -0.7071f, 0.0f, 0.7071f};
    static const float cs_y[8] = {0.0f, 0.7071f, 1.0f,  0.7071f,  0.0f, -0.7071f,-1.0f,-0.7071f};

    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        int gy = std::min(Hg - 1, y / STRIDE);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            int gx = std::min(Wg - 1, x / STRIDE);
            int cidx = gy * Wg + gx;

            const uint8_t* p = rgb + (y * W + x) * 3;
            float r = p[0] * (1.0f / 255.0f);
            float g = p[1] * (1.0f / 255.0f);
            float b = p[2] * (1.0f / 255.0f);

            float lum = std::sqrt(std::max(0.0f, 0.299f * r + 0.587f * g + 0.114f * b));
            float o1 = (r - g) * 0.7071f;
            float o2 = (r + g - 2.0f * b) * 0.4082f;
            cell_csum[cidx * 3 + 0] += lum;
            cell_csum[cidx * 3 + 1] += o1;
            cell_csum[cidx * 3 + 2] += o2;
            cell_csq[cidx * 3 + 0] += lum * lum;
            cell_csq[cidx * 3 + 1] += o1 * o1;
            cell_csq[cidx * 3 + 2] += o2 * o2;
            cell_cnt[cidx] += 1.0f;

            const uint8_t* pl = rgb + (y * W + xm) * 3;
            const uint8_t* pr = rgb + (y * W + xp) * 3;
            const uint8_t* pu = rgb + (ym * W + x) * 3;
            const uint8_t* pd = rgb + (yp * W + x) * 3;

            float best_dx = 0.0f, best_dy = 0.0f, best_v = -1.0f;
            for (int c = 0; c < 3; ++c) {
                float dx = static_cast<float>(pr[c]) - static_cast<float>(pl[c]);
                float dy = static_cast<float>(pd[c]) - static_cast<float>(pu[c]);
                float v = dx * dx + dy * dy;
                if (v > best_v) { best_v = v; best_dx = dx; best_dy = dy; }
            }
            float mag = std::sqrt(std::max(0.0f, best_v)) * (1.0f / 255.0f);
            if (mag > 1e-6f) {
                int best_o = 0;
                float best_dot = -1e9f;
                for (int o = 0; o < 8; ++o) {
                    float dot = cs_x[o] * best_dx + cs_y[o] * best_dy;
                    if (dot > best_dot) { best_dot = dot; best_o = o; }
                }
                int next_o = (best_o + 1) & 7;
                int prev_o = (best_o + 7) & 7;
                float dot_n = std::max(0.0f, cs_x[next_o] * best_dx + cs_y[next_o] * best_dy);
                float dot_p = std::max(0.0f, cs_x[prev_o] * best_dx + cs_y[prev_o] * best_dy);
                int sec_o = (dot_n >= dot_p) ? next_o : prev_o;
                float sec_dot = std::max(dot_n, dot_p);
                float w_sum = std::max(1e-6f, best_dot + sec_dot);
                cell_grad[cidx * 8 + best_o] += mag * (best_dot / w_sum);
                cell_grad[cidx * 8 + sec_o]  += mag * (sec_dot / w_sum);
            }
        }
    }

    std::vector<float> cell_cfeat(Ng * 6, 0.0f);
    for (int i = 0; i < Ng; ++i) {
        float inv = 1.0f / std::max(1.0f, cell_cnt[i]);
        for (int c = 0; c < 3; ++c) {
            float mu = cell_csum[i * 3 + c] * inv;
            float sd = std::sqrt(std::max(0.0f, cell_csq[i * 3 + c] * inv - mu * mu));
            cell_cfeat[i * 6 + c] = mu;
            cell_cfeat[i * 6 + 3 + c] = sd * 2.0f;
        }
    }

    auto get_idx = [&](int y, int x) -> int {
        return std::clamp(y, 0, Hg - 1) * Wg + std::clamp(x, 0, Wg - 1);
    };

    for (int y = 0; y < Hg; ++y) {
        for (int x = 0; x < Wg; ++x) {
            float* dst = out_patches + (y * Wg + x) * RAW_PATCH_DIM;
            int cells4[4] = {get_idx(y, x), get_idx(y, x + 1), get_idx(y + 1, x), get_idx(y + 1, x + 1)};

            float s_l1 = 1e-5f;
            for (int q = 0; q < 4; ++q) {
                const float* g = cell_grad.data() + cells4[q] * 8;
                for (int o = 0; o < 8; ++o) {
                    dst[q * 8 + o] = g[o];
                    s_l1 += g[o];
                }
            }
            float inv_l1 = 1.0f / s_l1;
            float s_l2 = 1e-6f;
            for (int j = 0; j < 32; ++j) {
                float v = std::sqrt(dst[j] * inv_l1);
                dst[j] = v;
                s_l2 += v * v;
            }
            float inv_l2 = 0.65f / std::sqrt(s_l2);
            for (int j = 0; j < 32; ++j) dst[j] *= inv_l2;

            float c_l2 = 1e-6f;
            for (int q = 0; q < 4; ++q) {
                const float* cf = cell_cfeat.data() + cells4[q] * 6;
                for (int c = 0; c < 6; ++c) {
                    float v = cf[c];
                    dst[32 + q * 6 + c] = v;
                    c_l2 += v * v;
                }
            }
            float inv_cl2 = 0.50f / std::sqrt(c_l2);
            for (int j = 32; j < 56; ++j) dst[j] *= inv_cl2;

            float ms_l1 = 1e-5f;
            int dy_off[4] = {-1, -1, 1, 1};
            int dx_off[4] = {-1,  1,-1, 1};
            for (int q = 0; q < 4; ++q) {
                float* mdst = dst + 56 + q * 8;
                std::memset(mdst, 0, 8 * sizeof(float));
                for (int sy = 0; sy < 2; ++sy) {
                    for (int sx = 0; sx < 2; ++sx) {
                        const float* g = cell_grad.data() + get_idx(y + dy_off[q] + sy, x + dx_off[q] + sx) * 8;
                        for (int o = 0; o < 8; ++o) mdst[o] += g[o];
                    }
                }
                for (int o = 0; o < 8; ++o) ms_l1 += mdst[o];
            }
            float inv_ml1 = 1.0f / ms_l1;
            float ms_l2 = 1e-6f;
            for (int j = 56; j < 88; ++j) {
                float v = std::sqrt(dst[j] * inv_ml1);
                dst[j] = v;
                ms_l2 += v * v;
            }
            float inv_ml2 = 0.55f / std::sqrt(ms_l2);
            for (int j = 56; j < 88; ++j) dst[j] *= inv_ml2;
        }
    }
    return Ng;
}

// Unified K=48, D_PCA=24 Codebook:
// - Global SPM FV (direct zero-SAT accumulation in L2 cache!):
//   Full 1st-order (48*24 = 1152) + Full 2nd-order (48*24 = 1152) + Occ (48) = 2352 * 8 SPM regions = 18816 dims!
// - Compact L3-Resident Box SAT FV:
//   1st-order (48*24 = 1152) + Diag-2nd-energy & sub-2nd (48*4 = 192) + Occ (48) = 1392 floats/cell (~25 MB SAT -> L3 resident!)
//   Per-box FV:
//     1392 (interior 1x1)
//   + 1200 (outer context ring: 1152 1st-order + 48 occ)
//   + 1152 (top-half vs bottom-half vertical split: 2 * 48 * 12)
//   = 3744 dims!
static constexpr int K_GMM = 48;
static constexpr int D_PCA = 24;
static constexpr int GLOBAL_CELL_DIM = K_GMM * (2 * D_PCA + 1); // 2352
static constexpr int GLOBAL_FV_DIM = 8 * GLOBAL_CELL_DIM;       // 18816

static constexpr int SAT_SEC_D = 4;
static constexpr int BASE_SAT_DIM = K_GMM * D_PCA + K_GMM * SAT_SEC_D + K_GMM; // 1392
static constexpr int SPLIT_D = 12;
static constexpr int BOX_FV_DIM = BASE_SAT_DIM + (K_GMM * D_PCA + K_GMM) + 2 * (K_GMM * SPLIT_D); // 3744

inline void power_l2_norm(float* vec, int len, float inv_count, float scale_out = 1.0f) {
    float nsq = 1e-8f;
    for (int i = 0; i < len; ++i) {
        float v = vec[i] * inv_count;
        float sv = (v >= 0.0f) ? std::sqrt(v) : -std::sqrt(-v);
        vec[i] = sv;
        nsq += sv * sv;
    }
    float inv_n = scale_out / std::sqrt(nsq);
    for (int i = 0; i < len; ++i) vec[i] *= inv_n;
}

struct FVContext {
    int H, W, Hg, Wg;
    float* sat_ptr = nullptr;
    std::vector<float> global_spm; // [18816]
};

static thread_local std::vector<float> tl_sat_buf[2];

FVContext* build_fv_context(
    const uint8_t* rgb, int H, int W,
    const float* pca_mean,    // [88]
    const float* pca_proj,    // [24, 88]
    const float* gmm_weights, // [48]
    const float* gmm_means,   // [48, 24]
    const float* gmm_inv_std, // [48, 24]
    const float* gmm_log_c,   // [48]
    int build_box_sat,        // 0 = global SPM only (ultra fast ~1.5 ms!), 1 = both global SPM + box SAT (~6 ms!)
    int slot_id)
{
    int Hg = 0, Wg = 0;
    const int max_cells = ((H + STRIDE - 1) / STRIDE + 1) * ((W + STRIDE - 1) / STRIDE + 1);
    std::vector<float> raw_patches(max_cells * RAW_PATCH_DIM);
    int Ng = extract_dense_patches_impl(rgb, H, W, &Hg, &Wg, raw_patches.data());

    std::vector<float> xp(Ng * D_PCA);
    for (int i = 0; i < Ng; ++i) {
        const float* r = raw_patches.data() + i * RAW_PATCH_DIM;
        float centered[RAW_PATCH_DIM];
        for (int j = 0; j < RAW_PATCH_DIM; ++j) centered[j] = r[j] - pca_mean[j];
        float* out_x = xp.data() + i * D_PCA;
        for (int d = 0; d < D_PCA; ++d) {
            const float* pr = pca_proj + d * RAW_PATCH_DIM;
            float s = 0.0f;
            for (int j = 0; j < RAW_PATCH_DIM; ++j) s += pr[j] * centered[j];
            out_x[d] = s;
        }
    }

    float inv_sqrt_w[K_GMM];
    float inv_sqrt_2w[K_GMM];
    float neg_sqrt_w[K_GMM];
    for (int k = 0; k < K_GMM; ++k) {
        float w = std::max(1e-6f, gmm_weights[k]);
        inv_sqrt_w[k] = 1.0f / std::sqrt(w);
        inv_sqrt_2w[k] = 1.0f / std::sqrt(2.0f * w);
        neg_sqrt_w[k] = -std::sqrt(w);
    }

    FVContext* ctx = new FVContext();
    ctx->H = H; ctx->W = W; ctx->Hg = Hg; ctx->Wg = Wg;
    ctx->global_spm.assign(GLOBAL_FV_DIM, 0.0f);
    float spm_counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int W1 = Wg + 1;
    if (build_box_sat) {
        size_t need = static_cast<size_t>(Hg + 1) * W1 * BASE_SAT_DIM;
        auto& buf = tl_sat_buf[slot_id & 1];
        if (buf.size() < need) buf.resize(need, 0.0f);
        ctx->sat_ptr = buf.data();
        std::memset(ctx->sat_ptr, 0, (W1 * BASE_SAT_DIM) * sizeof(float));
    }

    std::vector<float> row_acc;
    if (build_box_sat) row_acc.assign(BASE_SAT_DIM, 0.0f);

    for (int gy = 0; gy < Hg; ++gy) {
        if (build_box_sat) {
            std::fill(row_acc.begin(), row_acc.end(), 0.0f);
            std::memset(ctx->sat_ptr + static_cast<size_t>((gy + 1) * W1) * BASE_SAT_DIM, 0, BASE_SAT_DIM * sizeof(float));
        }
        int h_strip = std::min(2, (gy * 3) / Hg); // 0, 1, 2
        int q_y = (gy * 2) / Hg >= 1 ? 1 : 0;

        for (int gx = 0; gx < Wg; ++gx) {
            const float* x = xp.data() + (gy * Wg + gx) * D_PCA;
            int q_x = (gx * 2) / Wg >= 1 ? 1 : 0;
            int spm_bins[3] = {0, 1 + h_strip, 4 + q_y * 2 + q_x};
            for (int b_i = 0; b_i < 3; ++b_i) spm_counts[spm_bins[b_i]] += 1.0f;

            int top_k[3] = {0, 1, 2};
            float top_ll[3] = {-1e30f, -1e30f, -1e30f};
            for (int k = 0; k < K_GMM; ++k) {
                const float* mu = gmm_means + k * D_PCA;
                const float* istd = gmm_inv_std + k * D_PCA;
                float dist2 = 0.0f;
                for (int d = 0; d < D_PCA; ++d) {
                    float z = (x[d] - mu[d]) * istd[d];
                    dist2 += z * z;
                }
                float ll = gmm_log_c[k] - 0.5f * dist2;
                if (ll > top_ll[2]) {
                    if (ll > top_ll[0]) {
                        top_ll[2] = top_ll[1]; top_k[2] = top_k[1];
                        top_ll[1] = top_ll[0]; top_k[1] = top_k[0];
                        top_ll[0] = ll; top_k[0] = k;
                    } else if (ll > top_ll[1]) {
                        top_ll[2] = top_ll[1]; top_k[2] = top_k[1];
                        top_ll[1] = ll; top_k[1] = k;
                    } else {
                        top_ll[2] = ll; top_k[2] = k;
                    }
                }
            }

            float e0 = 1.0f;
            float e1 = std::exp(std::max(-30.0f, top_ll[1] - top_ll[0]));
            float e2 = std::exp(std::max(-30.0f, top_ll[2] - top_ll[0]));
            float inv_esum = 1.0f / (e0 + e1 + e2);
            float gam[3] = {e0 * inv_esum, e1 * inv_esum, e2 * inv_esum};

            if (build_box_sat) {
                for (int k = 0; k < K_GMM; ++k) {
                    row_acc[K_GMM * (D_PCA + SAT_SEC_D) + k] += neg_sqrt_w[k];
                }
            }

            for (int t = 0; t < 3; ++t) {
                float gk = gam[t];
                if (gk < 1e-3f) continue;
                int k = top_k[t];
                const float* mu = gmm_means + k * D_PCA;
                const float* istd = gmm_inv_std + k * D_PCA;
                float c1 = gk * inv_sqrt_w[k];
                float c2 = gk * inv_sqrt_2w[k];

                float z_vec[D_PCA];
                float z2_vec[D_PCA];
                for (int d = 0; d < D_PCA; ++d) {
                    float z = (x[d] - mu[d]) * istd[d];
                    z_vec[d] = c1 * z;
                    z2_vec[d] = c2 * (z * z - 1.0f);
                }

                // Direct L2-resident accumulation into the 3 active Global SPM regions!
                for (int b_i = 0; b_i < 3; ++b_i) {
                    float* g_dst = ctx->global_spm.data() + spm_bins[b_i] * GLOBAL_CELL_DIM;
                    float* gu = g_dst + k * D_PCA;
                    float* gv = g_dst + K_GMM * D_PCA + k * D_PCA;
                    for (int d = 0; d < D_PCA; ++d) {
                        gu[d] += z_vec[d];
                        gv[d] += z2_vec[d];
                    }
                    g_dst[2 * K_GMM * D_PCA + k] += c1;
                }

                if (build_box_sat) {
                    float* su = row_acc.data() + k * D_PCA;
                    for (int d = 0; d < D_PCA; ++d) su[d] += z_vec[d];
                    float* sv = row_acc.data() + K_GMM * D_PCA + k * SAT_SEC_D;
                    // Group 24 second-order dims into 4 variance bands of 6 dims!
                    for (int b = 0; b < SAT_SEC_D; ++b) {
                        float bsum = 0.0f;
                        for (int d = b * 6; d < (b + 1) * 6; ++d) bsum += z2_vec[d];
                        sv[b] += bsum * 0.408248f; // 1/sqrt(6)
                    }
                    row_acc[K_GMM * (D_PCA + SAT_SEC_D) + k] += c1;
                }
            }

            if (build_box_sat) {
                const float* prev_row = ctx->sat_ptr + static_cast<size_t>(gy * W1 + (gx + 1)) * BASE_SAT_DIM;
                float* cur_row = ctx->sat_ptr + static_cast<size_t>((gy + 1) * W1 + (gx + 1)) * BASE_SAT_DIM;
                for (int j = 0; j < BASE_SAT_DIM; ++j) {
                    cur_row[j] = prev_row[j] + row_acc[j];
                }
            }
        }
    }

    // Add background (-sqrt(w_k) * count) offset & power-L2 normalize Global SPM
    const float spm_scales[8] = {0.50f, 0.32f, 0.32f, 0.32f, 0.28f, 0.28f, 0.28f, 0.28f};
    float tot_nsq = 1e-8f;
    for (int r = 0; r < 8; ++r) {
        float cnt = std::max(1.0f, spm_counts[r]);
        float* g_dst = ctx->global_spm.data() + r * GLOBAL_CELL_DIM;
        for (int k = 0; k < K_GMM; ++k) {
            g_dst[2 * K_GMM * D_PCA + k] += spm_counts[r] * neg_sqrt_w[k];
        }
        power_l2_norm(g_dst, GLOBAL_CELL_DIM, 1.0f / cnt, spm_scales[r]);
        for (int j = 0; j < GLOBAL_CELL_DIM; ++j) tot_nsq += g_dst[j] * g_dst[j];
    }
    float inv_tot = 1.0f / std::sqrt(tot_nsq);
    for (int j = 0; j < GLOBAL_FV_DIM; ++j) ctx->global_spm[j] *= inv_tot;

    return ctx;
}

inline void query_sat(const FVContext* ctx, int gx0, int gy0, int gx1, int gy1, float* dst, int dim_limit, int offset = 0) {
    const int W1 = ctx->Wg + 1;
    gx0 = std::clamp(gx0, 0, ctx->Wg - 1);
    gy0 = std::clamp(gy0, 0, ctx->Hg - 1);
    gx1 = std::clamp(gx1, gx0, ctx->Wg - 1);
    gy1 = std::clamp(gy1, gy0, ctx->Hg - 1);

    const float* p11 = ctx->sat_ptr + static_cast<size_t>((gy1 + 1) * W1 + (gx1 + 1)) * BASE_SAT_DIM + offset;
    const float* p01 = ctx->sat_ptr + static_cast<size_t>(gy0 * W1 + (gx1 + 1)) * BASE_SAT_DIM + offset;
    const float* p10 = ctx->sat_ptr + static_cast<size_t>((gy1 + 1) * W1 + gx0) * BASE_SAT_DIM + offset;
    const float* p00 = ctx->sat_ptr + static_cast<size_t>(gy0 * W1 + gx0) * BASE_SAT_DIM + offset;

    for (int j = 0; j < dim_limit; ++j) {
        dst[j] = (p11[j] - p01[j]) - (p10[j] - p00[j]);
    }
}

void extract_boxes_fv_impl(const FVContext* ctx, const float* boxes4, int num_boxes, float* out_feats) {
    const int Hg = ctx->Hg;
    const int Wg = ctx->Wg;
    const float inv_s = 1.0f / static_cast<float>(STRIDE);

    std::vector<float> exp_buf(K_GMM * D_PCA + K_GMM);
    std::vector<float> top_first(K_GMM * D_PCA);

    for (int i = 0; i < num_boxes; ++i) {
        const float* b = boxes4 + i * 4;
        float x0_px = b[0] - 1.0f;
        float y0_px = b[1] - 1.0f;
        float x1_px = b[2] - 1.0f;
        float y1_px = b[3] - 1.0f;
        float bw = std::max(1.0f, x1_px - x0_px + 1.0f);
        float bh = std::max(1.0f, y1_px - y0_px + 1.0f);

        int gx0 = std::clamp(static_cast<int>(std::floor(x0_px * inv_s)), 0, Wg - 1);
        int gy0 = std::clamp(static_cast<int>(std::floor(y0_px * inv_s)), 0, Hg - 1);
        int gx1 = std::clamp(static_cast<int>(std::floor(x1_px * inv_s)), gx0, Wg - 1);
        int gy1 = std::clamp(static_cast<int>(std::floor(y1_px * inv_s)), gy0, Hg - 1);
        float n_in = static_cast<float>((gx1 - gx0 + 1) * (gy1 - gy0 + 1));

        float* dst = out_feats + static_cast<size_t>(i) * BOX_FV_DIM;

        // 1. Interior 1x1 FV (1392 dims)
        query_sat(ctx, gx0, gy0, gx1, gy1, dst, BASE_SAT_DIM, 0);

        // 2. Outer context ring (1200 dims)
        int ex0 = std::clamp(static_cast<int>(std::floor((x0_px - 0.35f * bw) * inv_s)), 0, Wg - 1);
        int ey0 = std::clamp(static_cast<int>(std::floor((y0_px - 0.35f * bh) * inv_s)), 0, Hg - 1);
        int ex1 = std::clamp(static_cast<int>(std::floor((x1_px + 0.35f * bw) * inv_s)), ex0, Wg - 1);
        int ey1 = std::clamp(static_cast<int>(std::floor((y1_px + 0.35f * bh) * inv_s)), ey0, Hg - 1);
        float n_exp = static_cast<float>((ex1 - ex0 + 1) * (ey1 - ey0 + 1));
        float n_ring = std::max(1.0f, n_exp - n_in);

        query_sat(ctx, ex0, ey0, ex1, ey1, exp_buf.data(), K_GMM * D_PCA, 0);
        query_sat(ctx, ex0, ey0, ex1, ey1, exp_buf.data() + K_GMM * D_PCA, K_GMM, K_GMM * (D_PCA + SAT_SEC_D));

        float* ring_dst = dst + BASE_SAT_DIM;
        for (int j = 0; j < K_GMM * D_PCA; ++j) ring_dst[j] = exp_buf[j] - dst[j];
        const float* in_occ = dst + K_GMM * (D_PCA + SAT_SEC_D);
        for (int k = 0; k < K_GMM; ++k) ring_dst[K_GMM * D_PCA + k] = exp_buf[K_GMM * D_PCA + k] - in_occ[k];

        // 3. Top-half vs bottom-half vertical split (1152 dims)
        int gy_mid = std::clamp((gy0 + gy1) / 2, gy0, gy1);
        float n_top = static_cast<float>((gx1 - gx0 + 1) * (gy_mid - gy0 + 1));
        float n_bot = std::max(1.0f, n_in - n_top);
        query_sat(ctx, gx0, gy0, gx1, gy_mid, top_first.data(), K_GMM * D_PCA, 0);

        float* top_dst = dst + BASE_SAT_DIM + (K_GMM * D_PCA + K_GMM);
        float* bot_dst = top_dst + K_GMM * SPLIT_D;
        for (int k = 0; k < K_GMM; ++k) {
            const float* t_src = top_first.data() + k * D_PCA;
            const float* f_src = dst + k * D_PCA;
            float* td = top_dst + k * SPLIT_D;
            float* bd = bot_dst + k * SPLIT_D;
            for (int d = 0; d < SPLIT_D; ++d) {
                td[d] = t_src[d];
                bd[d] = f_src[d] - t_src[d];
            }
        }

        power_l2_norm(dst, BASE_SAT_DIM, 1.0f / std::max(1.0f, n_in), 0.72f);
        power_l2_norm(ring_dst, K_GMM * D_PCA + K_GMM, 1.0f / n_ring, 0.45f);
        power_l2_norm(top_dst, K_GMM * SPLIT_D, 1.0f / std::max(1.0f, n_top), 0.38f);
        power_l2_norm(bot_dst, K_GMM * SPLIT_D, 1.0f / n_bot, 0.38f);
    }
}

} // namespace

extern "C" {

int fv_raw_patch_dim_c() { return RAW_PATCH_DIM; }
int fv_box_dim_c() { return BOX_FV_DIM; }
int fv_global_dim_c() { return GLOBAL_FV_DIM; }

int extract_dense_patches_c(const uint8_t* rgb, int H, int W, float* out_patches) {
    int Hg = 0, Wg = 0;
    return extract_dense_patches_impl(rgb, H, W, &Hg, &Wg, out_patches);
}

void* create_fv_context_c(
    const uint8_t* rgb, int H, int W,
    const float* pca_mean,
    const float* pca_proj,
    const float* gmm_weights,
    const float* gmm_means,
    const float* gmm_inv_std,
    const float* gmm_log_c,
    int build_box_sat,
    int slot_id)
{
    return static_cast<void*>(build_fv_context(
        rgb, H, W, pca_mean, pca_proj, gmm_weights, gmm_means, gmm_inv_std, gmm_log_c, build_box_sat, slot_id));
}

void free_fv_context_c(void* ptr) {
    delete static_cast<FVContext*>(ptr);
}

void get_global_spm_fv_c(const void* ptr, float* out_global) {
    const FVContext* ctx = static_cast<const FVContext*>(ptr);
    std::memcpy(out_global, ctx->global_spm.data(), GLOBAL_FV_DIM * sizeof(float));
}

void extract_boxes_fv_c(const void* ptr, const float* boxes4, int num_boxes, float* out_feats) {
    extract_boxes_fv_impl(static_cast<const FVContext*>(ptr), boxes4, num_boxes, out_feats);
}

}

namespace {

static constexpr int SEG_C = 21; // ch 0: generic fg log-odds, ch 1..20: class log-odds

struct SegColorSAT {
    int H, W, Hs, Ws;
    std::vector<float> sat; // [(Hs + 1) * (Ws + 1) * 21]
};

// Downsample by 2x during LUT lookup for ultra-fast (< 0.5 ms) 21-channel integral table
SegColorSAT* build_seg_sat(const uint8_t* rgb, int H, int W, const float* lut32k_21) {
    const int Hs = std::max(2, (H + 1) / 2);
    const int Ws = std::max(2, (W + 1) / 2);
    const int W1 = Ws + 1;
    SegColorSAT* sc = new SegColorSAT();
    sc->H = H; sc->W = W; sc->Hs = Hs; sc->Ws = Ws;
    sc->sat.assign(static_cast<size_t>(Hs + 1) * W1 * SEG_C, 0.0f);

    float row_acc[SEG_C];
    for (int ys = 0; ys < Hs; ++ys) {
        std::memset(row_acc, 0, sizeof(row_acc));
        int y = std::min(H - 1, ys * 2);
        for (int xs = 0; xs < Ws; ++xs) {
            int x = std::min(W - 1, xs * 2);
            const uint8_t* p = rgb + (y * W + x) * 3;
            int qidx = ((p[0] >> 3) << 10) | ((p[1] >> 3) << 5) | (p[2] >> 3);
            const float* lv = lut32k_21 + qidx * SEG_C;
            for (int c = 0; c < SEG_C; ++c) row_acc[c] += lv[c];

            const float* prev = sc->sat.data() + static_cast<size_t>(ys * W1 + (xs + 1)) * SEG_C;
            float* cur = sc->sat.data() + static_cast<size_t>((ys + 1) * W1 + (xs + 1)) * SEG_C;
            for (int c = 0; c < SEG_C; ++c) cur[c] = prev[c] + row_acc[c];
        }
    }
    return sc;
}

inline void query_seg_sat(const SegColorSAT* sc, int x0, int y0, int x1, int y1, float* out21, float& area_out) {
    const int W1 = sc->Ws + 1;
    x0 = std::clamp(x0, 0, sc->Ws - 1);
    y0 = std::clamp(y0, 0, sc->Hs - 1);
    x1 = std::clamp(x1, x0, sc->Ws - 1);
    y1 = std::clamp(y1, y0, sc->Hs - 1);
    area_out = static_cast<float>((x1 - x0 + 1) * (y1 - y0 + 1));

    const float* p11 = sc->sat.data() + static_cast<size_t>((y1 + 1) * W1 + (x1 + 1)) * SEG_C;
    const float* p01 = sc->sat.data() + static_cast<size_t>(y0 * W1 + (x1 + 1)) * SEG_C;
    const float* p10 = sc->sat.data() + static_cast<size_t>((y1 + 1) * W1 + x0) * SEG_C;
    const float* p00 = sc->sat.data() + static_cast<size_t>(y0 * W1 + x0) * SEG_C;
    for (int c = 0; c < SEG_C; ++c) {
        out21[c] = (p11[c] - p01[c]) - (p10[c] - p00[c]);
    }
}

// Extract [num_boxes, 63] features: [full_mean(21), core_mean(21), outer_ring_mean(21)]
void extract_boxes_seg_impl(const SegColorSAT* sc, const float* boxes4, int num_boxes, float* out_feats63) {
    float s_full[SEG_C], s_core[SEG_C], s_exp[SEG_C];
    for (int i = 0; i < num_boxes; ++i) {
        const float* b = boxes4 + i * 4;
        float x0 = (b[0] - 1.0f) * 0.5f;
        float y0 = (b[1] - 1.0f) * 0.5f;
        float x1 = (b[2] - 1.0f) * 0.5f;
        float y1 = (b[3] - 1.0f) * 0.5f;
        float bw = std::max(1.0f, x1 - x0 + 1.0f);
        float bh = std::max(1.0f, y1 - y0 + 1.0f);

        float a_full = 1.0f, a_core = 1.0f, a_exp = 1.0f;
        query_seg_sat(sc, static_cast<int>(x0), static_cast<int>(y0), static_cast<int>(x1), static_cast<int>(y1), s_full, a_full);
        query_seg_sat(sc, static_cast<int>(x0 + 0.22f * bw), static_cast<int>(y0 + 0.22f * bh),
                          static_cast<int>(x1 - 0.22f * bw), static_cast<int>(y1 - 0.22f * bh), s_core, a_core);
        query_seg_sat(sc, static_cast<int>(x0 - 0.30f * bw), static_cast<int>(y0 - 0.30f * bh),
                          static_cast<int>(x1 + 0.30f * bw), static_cast<int>(y1 + 0.30f * bh), s_exp, a_exp);

        float a_ring = std::max(1.0f, a_exp - a_full);
        float* dst = out_feats63 + i * 63;
        for (int c = 0; c < SEG_C; ++c) {
            dst[c]      = s_full[c] / std::max(1.0f, a_full);
            dst[21 + c] = s_core[c] / std::max(1.0f, a_core);
            dst[42 + c] = (s_exp[c] - s_full[c]) / a_ring;
        }
    }
}

} // namespace

extern "C" {

void* create_seg_sat_c(const uint8_t* rgb, int H, int W, const float* lut32k_21) {
    return static_cast<void*>(build_seg_sat(rgb, H, W, lut32k_21));
}

void free_seg_sat_c(void* ptr) {
    delete static_cast<SegColorSAT*>(ptr);
}

void extract_boxes_seg_c(const void* ptr, const float* boxes4, int num_boxes, float* out_feats63) {
    extract_boxes_seg_impl(static_cast<const SegColorSAT*>(ptr), boxes4, num_boxes, out_feats63);
}

}
