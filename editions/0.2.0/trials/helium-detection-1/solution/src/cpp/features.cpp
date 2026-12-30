#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

// Fast Dense Multi-Scale Descriptors + Integral Fisher Vector Engine (C++ / OpenMP)
// 100% signal transforms + closed-form GMM moment pooling (no neural nets, no gradient descent).

// Separable box blur (fast O(1) per pixel approximation to Gaussian via 2 passes)
static void box_blur_1d_h(const float* src, float* dst, int H, int W, int rad) {
    if (rad <= 0) { std::memcpy(dst, src, (size_t)H * W * sizeof(float)); return; }
    float inv = 1.0f / (float)(2 * rad + 1);
    for (int y = 0; y < H; ++y) {
        const float* r = src + (size_t)y * W;
        float* o = dst + (size_t)y * W;
        double s = 0.0;
        for (int x = -rad; x <= rad; ++x) s += r[std::max(0, std::min(W - 1, x))];
        for (int x = 0; x < W; ++x) {
            o[x] = (float)(s * inv);
            int xa = std::min(W - 1, x + rad + 1);
            int xs = std::max(0, x - rad);
            s += r[xa] - r[xs];
        }
    }
}

static void box_blur_1d_v(const float* src, float* dst, int H, int W, int rad) {
    if (rad <= 0) { std::memcpy(dst, src, (size_t)H * W * sizeof(float)); return; }
    float inv = 1.0f / (float)(2 * rad + 1);
    std::vector<double> col_sum(W, 0.0);
    for (int y = -rad; y <= rad; ++y) {
        const float* r = src + (size_t)std::max(0, std::min(H - 1, y)) * W;
        for (int x = 0; x < W; ++x) col_sum[x] += r[x];
    }
    for (int y = 0; y < H; ++y) {
        float* o = dst + (size_t)y * W;
        for (int x = 0; x < W; ++x) o[x] = (float)(col_sum[x] * inv);
        const float* ra = src + (size_t)std::min(H - 1, y + rad + 1) * W;
        const float* rs = src + (size_t)std::max(0, y - rad) * W;
        for (int x = 0; x < W; ++x) col_sum[x] += ra[x] - rs[x];
    }
}

static void smooth_plane(const float* src, float* dst, float* tmp, int H, int W, int rad) {
    // 2 box blur passes ≈ triangular/Gaussian filter (matches VLFeat fast DSIFT weighting!)
    box_blur_1d_h(src, tmp, H, W, rad);
    box_blur_1d_v(tmp, dst, H, W, rad);
    box_blur_1d_h(dst, tmp, H, W, rad);
    box_blur_1d_v(tmp, dst, H, W, rad);
}

static void compute_ori_planes(const float* ch, int H, int W, float* ori_planes /* 8 x H x W */) {
    std::memset(ori_planes, 0, (size_t)8 * H * W * sizeof(float));
    const float inv_2pi_8 = 8.0f / (2.0f * 3.14159265358979323846f);
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - 1), y1 = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - 1), x1 = std::min(W - 1, x + 1);
            float gx = ch[y * W + x1] - ch[y * W + x0];
            float gy = ch[y1 * W + x] - ch[y0 * W + x];
            float mag = std::sqrt(gx * gx + gy * gy);
            if (mag < 1e-4f) continue;
            float ang = std::atan2(gy, gx);
            if (ang < 0.0f) ang += 2.0f * 3.14159265358979323846f;
            float bf = ang * inv_2pi_8;
            int b0 = ((int)bf) & 7;
            int b1 = (b0 + 1) & 7;
            float w1 = bf - std::floor(bf);
            float w0 = 1.0f - w1;
            int idx = y * W + x;
            ori_planes[(size_t)b0 * H * W + idx] = mag * w0;
            ori_planes[(size_t)b1 * H * W + idx] = mag * w1;
        }
    }
}

static inline void normalize_rootsift(float* d, int dim, int mode) {
    // mode: 0 = RootSIFT (L1 -> sqrt), 1 = Lowe SIFT (L2 -> clip 0.2 -> L2), 2 = L2
    if (mode == 0) {
        float s = 0.0f;
        for (int i = 0; i < dim; ++i) { if (d[i] < 0.0f) d[i] = 0.0f; s += d[i]; }
        float inv = 1.0f / (s + 1e-6f);
        for (int i = 0; i < dim; ++i) d[i] = std::sqrt(d[i] * inv);
    } else if (mode == 1) {
        float s = 0.0f;
        for (int i = 0; i < dim; ++i) s += d[i] * d[i];
        float inv = 1.0f / (std::sqrt(s) + 1e-6f);
        float s2 = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float v = std::min(0.2f, d[i] * inv);
            d[i] = v;
            s2 += v * v;
        }
        float inv2 = 1.0f / (std::sqrt(s2) + 1e-6f);
        for (int i = 0; i < dim; ++i) d[i] *= inv2;
    } else {
        float s = 0.0f;
        for (int i = 0; i < dim; ++i) s += d[i] * d[i];
        float inv = 1.0f / (std::sqrt(s) + 1e-6f);
        for (int i = 0; i < dim; ++i) d[i] *= inv;
    }
}

// Compute dense SIFT descriptors for a single channel at a grid of (gx, gy) points and given bin_sizes.
// Output layout: n_pts x 128, plus energy[n_pts] (raw gradient sum for filtering flat patches).
static int extract_channel_dsift_at_scale(
    const float* ch, int H, int W, int stride, int bin_size, int norm_mode,
    float* out_desc, float* out_energy, int* out_xs, int* out_ys, int max_pts)
{
    size_t HW = (size_t)H * W;
    std::vector<float> ori(8 * HW), sm(8 * HW), tmp(HW);
    compute_ori_planes(ch, H, W, ori.data());
    int rad = std::max(1, bin_size / 2);
    for (int o = 0; o < 8; ++o) {
        smooth_plane(ori.data() + (size_t)o * HW, sm.data() + (size_t)o * HW, tmp.data(), H, W, rad);
    }

    int n = 0;
    int off0 = (int)std::round(-1.5f * bin_size);
    int offsets[4] = {off0, off0 + bin_size, off0 + 2 * bin_size, off0 + 3 * bin_size};
    int start_y = stride / 2;
    int start_x = stride / 2;
    for (int y = start_y; y < H && n < max_pts; y += stride) {
        for (int x = start_x; x < W && n < max_pts; x += stride) {
            float* d = out_desc + (size_t)n * 128;
            float energy = 0.0f;
            int k = 0;
            for (int sy = 0; sy < 4; ++sy) {
                int py = std::max(0, std::min(H - 1, y + offsets[sy]));
                for (int sx = 0; sx < 4; ++sx) {
                    int px = std::max(0, std::min(W - 1, x + offsets[sx]));
                    size_t pidx = (size_t)py * W + px;
                    for (int o = 0; o < 8; ++o) {
                        float v = sm[(size_t)o * HW + pidx];
                        d[k++] = v;
                        energy += v;
                    }
                }
            }
            if (out_energy) out_energy[n] = energy;
            if (out_xs) out_xs[n] = x;
            if (out_ys) out_ys[n] = y;
            normalize_rootsift(d, 128, norm_mode);
            n++;
        }
    }
    return n;
}

extern "C" {

// Compute dense multi-scale descriptors on an image grid.
// desc_type:
//   0 = RootSIFT (gray, 128-dim per point)
//   1 = OpponentSIFT (O1, O2, O3 => 384-dim per point; or just 128*3 concatenated & RootSIFT per channel)
//   2 = ColorSIFT/Moments (O1,O2,O3 2x2 subcell mean + std + HSV S/V + Lab mean/std => 48-dim per point)
//   3 = Chromaticity+Gradient (O1-SIFT + O2-SIFT => 256-dim; wait: use 1 for full OpponentSIFT)
// Returns number of grid cells (gh * gw) * n_scales.
// out_gx, out_gy give grid coords in [0..gw-1], [0..gh-1] (stride-quantized!)
int get_dense_desc_dim(int desc_type) {
    if (desc_type == 0) return 128;
    if (desc_type == 1) return 384;
    if (desc_type == 2) return 48;
    if (desc_type == 3) return 256;
    if (desc_type == 4) return 128; // Intensity+Lab-a+Lab-b compact color-edge
    return 128;
}

// Extract descriptors aligned to grid (gh, gw) with given stride and list of bin_sizes.
// Total points = gh * gw * n_scales.
// out_desc: float[gh * gw * n_scales * dim]
// out_weight: float[gh * gw * n_scales] (0 if flat patch below threshold, else 1)
// Note: fast & exact alignment to the SAME (gh, gw) grid across scales!
int extract_dense_grid_desc(
    const uint8_t* rgb, int H, int W, int stride,
    const int* bin_sizes, int n_scales, int desc_type, int norm_mode,
    float* out_desc, float* out_weight, int* out_gh, int* out_gw)
{
    int gh = (H - stride / 2 + stride - 1) / stride;
    int gw = (W - stride / 2 + stride - 1) / stride;
    if (gh < 1) gh = 1;
    if (gw < 1) gw = 1;
    *out_gh = gh; *out_gw = gw;
    int ngrid = gh * gw;
    int N = H * W;
    size_t HW = (size_t)N;
    int dim = get_dense_desc_dim(desc_type);

    if (desc_type == 0) {
        std::vector<float> gray(HW);
        for (int i = 0; i < N; ++i) {
            gray[i] = 0.299f * rgb[3 * i] + 0.587f * rgb[3 * i + 1] + 0.114f * rgb[3 * i + 2];
        }
        std::vector<float> ori(8 * HW), sm(8 * HW), tmp(HW);
        compute_ori_planes(gray.data(), H, W, ori.data());
        for (int s = 0; s < n_scales; ++s) {
            int bs = bin_sizes[s];
            int rad = std::max(1, bs / 2);
            for (int o = 0; o < 8; ++o) {
                smooth_plane(ori.data() + (size_t)o * HW, sm.data() + (size_t)o * HW, tmp.data(), H, W, rad);
            }
            int off0 = (int)std::round(-1.5f * bs);
            int offsets[4] = {off0, off0 + bs, off0 + 2 * bs, off0 + 3 * bs};
            for (int gy = 0; gy < gh; ++gy) {
                int y = std::min(H - 1, stride / 2 + gy * stride);
                for (int gx = 0; gx < gw; ++gx) {
                    int x = std::min(W - 1, stride / 2 + gx * stride);
                    int pi = s * ngrid + gy * gw + gx;
                    float* d = out_desc + (size_t)pi * 128;
                    float energy = 0.0f;
                    int k = 0;
                    for (int sy = 0; sy < 4; ++sy) {
                        int py = std::max(0, std::min(H - 1, y + offsets[sy]));
                        for (int sx = 0; sx < 4; ++sx) {
                            int px = std::max(0, std::min(W - 1, x + offsets[sx]));
                            size_t pidx = (size_t)py * W + px;
                            for (int o = 0; o < 8; ++o) {
                                float v = sm[(size_t)o * HW + pidx];
                                d[k++] = v;
                                energy += v;
                            }
                        }
                    }
                    out_weight[pi] = energy;
                    normalize_rootsift(d, 128, norm_mode);
                }
            }
        }
    } else if (desc_type == 1 || desc_type == 3) {
        // Opponent channels: O1 = (R-G)/sqrt(2), O2 = (R+G-2B)/sqrt(6), O3 = (R+G+B)/sqrt(3)
        int nch = (desc_type == 1) ? 3 : 2;
        std::vector<float> chs[3];
        chs[0].resize(HW); chs[1].resize(HW); chs[2].resize(HW);
        for (int i = 0; i < N; ++i) {
            float r = (float)rgb[3 * i], g = (float)rgb[3 * i + 1], b = (float)rgb[3 * i + 2];
            chs[0][i] = (r - g) * 0.70710678f;
            chs[1][i] = (r + g - 2.0f * b) * 0.40824829f;
            chs[2][i] = (r + g + b) * 0.57735027f;
        }
        std::vector<float> ori(8 * HW), sm(8 * HW), tmp(HW);
        std::memset(out_weight, 0, (size_t)n_scales * ngrid * sizeof(float));
        for (int c = 0; c < nch; ++c) {
            compute_ori_planes(chs[c].data(), H, W, ori.data());
            for (int s = 0; s < n_scales; ++s) {
                int bs = bin_sizes[s];
                int rad = std::max(1, bs / 2);
                for (int o = 0; o < 8; ++o) {
                    smooth_plane(ori.data() + (size_t)o * HW, sm.data() + (size_t)o * HW, tmp.data(), H, W, rad);
                }
                int off0 = (int)std::round(-1.5f * bs);
                int offsets[4] = {off0, off0 + bs, off0 + 2 * bs, off0 + 3 * bs};
                for (int gy = 0; gy < gh; ++gy) {
                    int y = std::min(H - 1, stride / 2 + gy * stride);
                    for (int gx = 0; gx < gw; ++gx) {
                        int x = std::min(W - 1, stride / 2 + gx * stride);
                        int pi = s * ngrid + gy * gw + gx;
                        float* d = out_desc + (size_t)pi * dim + c * 128;
                        float energy = 0.0f;
                        int k = 0;
                        for (int sy = 0; sy < 4; ++sy) {
                            int py = std::max(0, std::min(H - 1, y + offsets[sy]));
                            for (int sx = 0; sx < 4; ++sx) {
                                int px = std::max(0, std::min(W - 1, x + offsets[sx]));
                                size_t pidx = (size_t)py * W + px;
                                for (int o = 0; o < 8; ++o) {
                                    float v = sm[(size_t)o * HW + pidx];
                                    d[k++] = v;
                                    energy += v;
                                }
                            }
                        }
                        if (c == nch - 1 || desc_type == 3) out_weight[pi] += energy;
                        normalize_rootsift(d, 128, norm_mode);
                    }
                }
            }
        }
    } else if (desc_type == 2) {
        // Local Color descriptor (48-dim): Lab (3) + RGB (3) mean & std over patch + 2x2 subcell Lab+RGB means (24) + Hue/Sat sin/cos/mean/std (6) + gradient energy (3) + color ratios (3)
        // Compute 6 channels: L, a, b, R, G, B (scaled roughly to [-1, 1] or [0, 1])
        std::vector<float> pl[6];
        std::vector<float> pl2[6];
        for (int c = 0; c < 6; ++c) { pl[c].resize(HW); pl2[c].resize(HW); }
        std::vector<float> hsv_x(HW), hsv_y(HW), hsv_s(HW);
        for (int i = 0; i < N; ++i) {
            float r = rgb[3 * i] * (1.0f / 255.0f);
            float g = rgb[3 * i + 1] * (1.0f / 255.0f);
            float b = rgb[3 * i + 2] * (1.0f / 255.0f);
            float mx = std::max({r, g, b}), mn = std::min({r, g, b}), dv = mx - mn;
            float h = 0.0f;
            if (dv > 1e-5f) {
                if (mx == r) h = (g - b) / dv + (g < b ? 6.0f : 0.0f);
                else if (mx == g) h = (b - r) / dv + 2.0f;
                else h = (r - g) / dv + 4.0f;
                h *= (3.14159265f / 3.0f);
            }
            float sat = mx > 1e-5f ? dv / mx : 0.0f;
            hsv_x[i] = sat * std::cos(h);
            hsv_y[i] = sat * std::sin(h);
            hsv_s[i] = sat;

            float o1 = (r - g) * 0.7071f;
            float o2 = (r + g - 2.0f * b) * 0.4082f;
            float o3 = (r + g + b) * 0.3333f;
            pl[0][i] = o3; pl[1][i] = o1; pl[2][i] = o2;
            pl[3][i] = r;  pl[4][i] = g;  pl[5][i] = b;
            for (int c = 0; c < 6; ++c) pl2[c][i] = pl[c][i] * pl[c][i];
        }
        std::vector<float> sm[6], sm2[6], sm_hx(HW), sm_hy(HW), sm_s(HW), tmp(HW);
        for (int c = 0; c < 6; ++c) { sm[c].resize(HW); sm2[c].resize(HW); }
        for (int s = 0; s < n_scales; ++s) {
            int bs = bin_sizes[s];
            int rad = std::max(2, bs);
            for (int c = 0; c < 6; ++c) {
                smooth_plane(pl[c].data(), sm[c].data(), tmp.data(), H, W, rad);
                smooth_plane(pl2[c].data(), sm2[c].data(), tmp.data(), H, W, rad);
            }
            smooth_plane(hsv_x.data(), sm_hx.data(), tmp.data(), H, W, rad);
            smooth_plane(hsv_y.data(), sm_hy.data(), tmp.data(), H, W, rad);
            smooth_plane(hsv_s.data(), sm_s.data(), tmp.data(), H, W, rad);

            // Also compute finer subcell smooth for 2x2
            int rad_sub = std::max(1, bs / 2);
            std::vector<float> sub[3];
            for (int c = 0; c < 3; ++c) {
                sub[c].resize(HW);
                smooth_plane(pl[c].data(), sub[c].data(), tmp.data(), H, W, rad_sub);
            }

            int off = std::max(1, bs);
            int ox[4] = {-off, off, -off, off};
            int oy[4] = {-off, -off, off, off};
            for (int gy = 0; gy < gh; ++gy) {
                int y = std::min(H - 1, stride / 2 + gy * stride);
                for (int gx = 0; gx < gw; ++gx) {
                    int x = std::min(W - 1, stride / 2 + gx * stride);
                    int pi = s * ngrid + gy * gw + gx;
                    size_t pidx = (size_t)y * W + x;
                    float* d = out_desc + (size_t)pi * 48;
                    int k = 0;
                    // 0..11: mean and std of O3,O1,O2,R,G,B
                    for (int c = 0; c < 6; ++c) {
                        float m = sm[c][pidx];
                        float v = std::max(0.0f, sm2[c][pidx] - m * m);
                        d[k++] = m;
                        d[k++] = std::sqrt(v);
                    }
                    // 12..14: hue/sat
                    d[k++] = sm_hx[pidx];
                    d[k++] = sm_hy[pidx];
                    d[k++] = sm_s[pidx];
                    // 15..26: 2x2 subcell O3,O1,O2 means
                    for (int q = 0; q < 4; ++q) {
                        int py = std::max(0, std::min(H - 1, y + oy[q]));
                        int px = std::max(0, std::min(W - 1, x + ox[q]));
                        size_t qidx = (size_t)py * W + px;
                        d[k++] = sub[0][qidx];
                        d[k++] = sub[1][qidx];
                        d[k++] = sub[2][qidx];
                    }
                    // 27..38: 2x2 subcell R,G,B differences from patch mean
                    for (int q = 0; q < 4; ++q) {
                        int py = std::max(0, std::min(H - 1, y + oy[q]));
                        int px = std::max(0, std::min(W - 1, x + ox[q]));
                        size_t qidx = (size_t)py * W + px;
                        d[k++] = pl[3][qidx] - sm[3][pidx];
                        d[k++] = pl[4][qidx] - sm[4][pidx];
                        d[k++] = pl[5][qidx] - sm[5][pidx];
                    }
                    // 39..47: rg, rb, gb chromaticity + local contrast + normalized stats
                    float sr = sm[3][pidx], sg = sm[4][pidx], sb = sm[5][pidx];
                    float rgb_sum = sr + sg + sb + 1e-4f;
                    d[k++] = sr / rgb_sum;
                    d[k++] = sg / rgb_sum;
                    d[k++] = sb / rgb_sum;
                    d[k++] = (sr - sb) / rgb_sum;
                    d[k++] = std::max({sr, sg, sb}) - std::min({sr, sg, sb});
                    d[k++] = d[1] + d[3] + d[5]; // total std
                    d[k++] = sm[1][pidx] * sm[1][pidx];
                    d[k++] = sm[2][pidx] * sm[2][pidx];
                    d[k++] = sm_s[pidx] * sm[0][pidx];
                    out_weight[pi] = 1.0f;
                }
            }
        }
    }
    return n_scales * ngrid;
}

// Compute Integral Fisher Vector table on grid (gh, gw) directly from RGB image!
// Returns float[(gh+1)*(gw+1)*F] where F = K * d_pca * (use_var ? 2 : 1)
// Uses top-m soft assignments for speed and sparsity.
// Note: PCA projection: z = (x - pca_mean) @ pca_proj^T  (pca_proj is d_pca x d_raw row-major)
static void build_integral_fv(
    const float* desc, const float* weight, int gh, int gw, int n_scales,
    int d_raw, int d_pca, int K, int use_var, int top_m, float min_weight,
    const float* pca_mean, const float* pca_proj,
    const float* gmm_w, const float* gmm_mu, const float* gmm_inv_std,
    const float* gmm_log_coef, // log(w_k) - 0.5*sum(log(var_k))
    float* ii_out, int* ii_cnt_out)
{
    int ngrid = gh * gw;
    int F = K * d_pca * (use_var ? 2 : 1);
    int stride_x = gw + 1;
    std::memset(ii_out, 0, (size_t)(gh + 1) * (gw + 1) * F * sizeof(float));
    if (ii_cnt_out) std::memset(ii_cnt_out, 0, (size_t)(gh + 1) * (gw + 1) * sizeof(int));

    std::vector<float> xc(d_raw);
    std::vector<float> z(d_pca);
    std::vector<float> logp(K);
    std::vector<int> idx_k(K);
    float inv_sqrt2 = 0.70710678f;

    // Precompute 1/sqrt(w_k)
    std::vector<float> inv_sw(K);
    for (int k = 0; k < K; ++k) inv_sw[k] = 1.0f / std::sqrt(std::max(1e-8f, gmm_w[k]));

    // Directly accumulate per-grid-cell vectors into ii_out[(gy+1)*(gw+1) + (gx+1)], then 2D prefix sum!
    int tm = std::max(1, std::min(K, top_m));
    for (int s = 0; s < n_scales; ++s) {
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx) {
                int pi = s * ngrid + gy * gw + gx;
                if (weight[pi] < min_weight) continue;
                const float* raw = desc + (size_t)pi * d_raw;
                for (int j = 0; j < d_raw; ++j) xc[j] = raw[j] - pca_mean[j];
                // Project to d_pca
                for (int i = 0; i < d_pca; ++i) {
                    const float* pr = pca_proj + (size_t)i * d_raw;
                    float acc = 0.0f;
                    for (int j = 0; j < d_raw; ++j) acc += pr[j] * xc[j];
                    z[i] = acc;
                }
                // Compute GMM log-posteriors
                for (int k = 0; k < K; ++k) {
                    const float* mu = gmm_mu + (size_t)k * d_pca;
                    const float* istd = gmm_inv_std + (size_t)k * d_pca;
                    float dist = 0.0f;
                    for (int i = 0; i < d_pca; ++i) {
                        float t = (z[i] - mu[i]) * istd[i];
                        dist += t * t;
                    }
                    logp[k] = gmm_log_coef[k] - 0.5f * dist;
                    idx_k[k] = k;
                }
                if (tm < K) {
                    std::partial_sort(idx_k.begin(), idx_k.begin() + tm, idx_k.end(),
                        [&](int a, int b) { return logp[a] > logp[b]; });
                }
                float mx = logp[idx_k[0]];
                float qsum = 0.0f;
                float qvals[64];
                std::vector<float> qbuf;
                float* q = (tm <= 64) ? qvals : (qbuf.resize(tm), qbuf.data());
                for (int m = 0; m < tm; ++m) {
                    float e = std::exp(logp[idx_k[m]] - mx);
                    q[m] = e; qsum += e;
                }
                float iq = 1.0f / (qsum + 1e-12f);

                float* cell = ii_out + ((size_t)(gy + 1) * stride_x + (gx + 1)) * F;
                if (ii_cnt_out) ii_cnt_out[(gy + 1) * stride_x + (gx + 1)]++;
                for (int m = 0; m < tm; ++m) {
                    int k = idx_k[m];
                    float qk = q[m] * iq;
                    if (qk < 1e-4f) continue;
                    const float* mu = gmm_mu + (size_t)k * d_pca;
                    const float* istd = gmm_inv_std + (size_t)k * d_pca;
                    float c1 = qk * inv_sw[k];
                    float* f1 = cell + (size_t)k * d_pca;
                    if (!use_var) {
                        for (int i = 0; i < d_pca; ++i) {
                            float t = (z[i] - mu[i]) * istd[i];
                            f1[i] += c1 * t;
                        }
                    } else {
                        float* f2 = cell + (size_t)(K + k) * d_pca;
                        float c2 = c1 * inv_sqrt2;
                        for (int i = 0; i < d_pca; ++i) {
                            float t = (z[i] - mu[i]) * istd[i];
                            f1[i] += c1 * t;
                            f2[i] += c2 * (t * t - 1.0f);
                        }
                    }
                }
            }
        }
    }

    // 2D prefix sum in-place (row pass then col pass)
    for (int gy = 1; gy <= gh; ++gy) {
        for (int gx = 1; gx <= gw; ++gx) {
            float* cur = ii_out + ((size_t)gy * stride_x + gx) * F;
            const float* left = ii_out + ((size_t)gy * stride_x + (gx - 1)) * F;
            for (int f = 0; f < F; ++f) cur[f] += left[f];
            if (ii_cnt_out) ii_cnt_out[gy * stride_x + gx] += ii_cnt_out[gy * stride_x + gx - 1];
        }
    }
    for (int gy = 1; gy <= gh; ++gy) {
        for (int gx = 1; gx <= gw; ++gx) {
            float* cur = ii_out + ((size_t)gy * stride_x + gx) * F;
            const float* up = ii_out + ((size_t)(gy - 1) * stride_x + gx) * F;
            for (int f = 0; f < F; ++f) cur[f] += up[f];
            if (ii_cnt_out) ii_cnt_out[gy * stride_x + gx] += ii_cnt_out[(gy - 1) * stride_x + gx];
        }
    }
}

// Pooling helper: sum rect [gx1..gx2, gy1..gy2] inclusive in grid coords [0..gw-1, 0..gh-1]
static inline void rect_sum_fv(
    const float* ii, int gh, int gw, int F,
    int gx1, int gy1, int gx2, int gy2, float* dst, bool add_mode)
{
    gx1 = std::max(0, std::min(gw - 1, gx1));
    gy1 = std::max(0, std::min(gh - 1, gy1));
    gx2 = std::max(gx1, std::min(gw - 1, gx2));
    gy2 = std::max(gy1, std::min(gh - 1, gy2));
    int sx = gw + 1;
    const float* a = ii + ((size_t)(gy2 + 1) * sx + (gx2 + 1)) * F;
    const float* b = ii + ((size_t)gy1 * sx + (gx2 + 1)) * F;
    const float* c = ii + ((size_t)(gy2 + 1) * sx + gx1) * F;
    const float* d = ii + ((size_t)gy1 * sx + gx1) * F;
    if (!add_mode) {
        for (int f = 0; f < F; ++f) dst[f] = (a[f] - b[f]) - (c[f] - d[f]);
    } else {
        for (int f = 0; f < F; ++f) dst[f] += (a[f] - b[f]) - (c[f] - d[f]);
    }
}

static inline void rect_sub_fv(
    const float* ii, int gh, int gw, int F,
    int ox1, int oy1, int ox2, int oy2,
    int ix1, int iy1, int ix2, int iy2, float* dst)
{
    rect_sum_fv(ii, gh, gw, F, ox1, oy1, ox2, oy2, dst, false);
    ix1 = std::max(0, std::min(gw - 1, ix1));
    iy1 = std::max(0, std::min(gh - 1, iy1));
    ix2 = std::max(ix1, std::min(gw - 1, ix2));
    iy2 = std::max(iy1, std::min(gh - 1, iy2));
    int sx = gw + 1;
    const float* a = ii + ((size_t)(iy2 + 1) * sx + (ix2 + 1)) * F;
    const float* b = ii + ((size_t)iy1 * sx + (ix2 + 1)) * F;
    const float* c = ii + ((size_t)(iy2 + 1) * sx + ix1) * F;
    const float* d = ii + ((size_t)iy1 * sx + ix1) * F;
    for (int f = 0; f < F; ++f) dst[f] -= ((a[f] - b[f]) - (c[f] - d[f]));
}

static inline void power_l2_norm(float* v, int F, float alpha, float block_weight) {
    float n2 = 0.0f;
    if (alpha == 0.5f) {
        for (int f = 0; f < F; ++f) {
            float x = v[f];
            float y = (x >= 0.0f) ? std::sqrt(x) : -std::sqrt(-x);
            v[f] = y;
            n2 += y * y;
        }
    } else if (alpha == 1.0f) {
        for (int f = 0; f < F; ++f) n2 += v[f] * v[f];
    } else {
        for (int f = 0; f < F; ++f) {
            float x = v[f];
            float y = (x >= 0.0f) ? std::pow(x, alpha) : -std::pow(-x, alpha);
            v[f] = y;
            n2 += y * y;
        }
    }
    if (n2 > 1e-12f) {
        float inv = block_weight / std::sqrt(n2);
        for (int f = 0; f < F; ++f) v[f] *= inv;
    }
}

// SPM Layout specs:
// spm_mode 0: [1x1] => 1 block (weight 1.0)
// spm_mode 1: [1x1, 2x2] => 5 blocks (weights 1.0, 0.5*4)
// spm_mode 2: [1x1, 2x2, 1x3] => 8 blocks (weights 1.0, 0.5*4, 0.577*3)
// spm_mode 3: [1x1, 2x2, 1x3, ring1.5x] => 9 blocks (weights 1.0, 0.5*4, 0.577*3, 0.7)
// spm_mode 4: [1x1, 2x2, ring1.5x] => 6 blocks (weights 1.0, 0.5*4, 0.7)
// spm_mode 5: [1x1, 2x2, 1x3, 3x1, ring1.5x] => 12 blocks (weights 1.0, 0.5*4, 0.5*3, 0.5*3, 0.7)
int get_spm_blocks(int spm_mode) {
    if (spm_mode == 0) return 1;
    if (spm_mode == 1) return 5;
    if (spm_mode == 2) return 8;
    if (spm_mode == 3) return 9;
    if (spm_mode == 4) return 6;
    if (spm_mode == 5) return 12;
    return 5;
}

static inline void box_to_grid(float bx1, float by1, float bx2, float by2,
                               int H, int W, int stride, int gh, int gw,
                               int& gx1, int& gy1, int& gx2, int& gy2)
{
    // Convert 1-based inclusive pixel coords to 0-based grid coords inclusive
    float x1 = bx1 - 1.0f, y1 = by1 - 1.0f, x2 = bx2 - 1.0f, y2 = by2 - 1.0f;
    gx1 = (int)std::floor((x1 - stride / 2.0f) / (float)stride + 0.5f);
    gy1 = (int)std::floor((y1 - stride / 2.0f) / (float)stride + 0.5f);
    gx2 = (int)std::floor((x2 - stride / 2.0f) / (float)stride + 0.5f);
    gy2 = (int)std::floor((y2 - stride / 2.0f) / (float)stride + 0.5f);
    gx1 = std::max(0, std::min(gw - 1, gx1));
    gy1 = std::max(0, std::min(gh - 1, gy1));
    gx2 = std::max(gx1, std::min(gw - 1, gx2));
    gy2 = std::max(gy1, std::min(gh - 1, gy2));
}

// Compute all SPM blocks of one box into out_vec (size n_blocks * F).
// Optionally normalizes global concatenated vector to unit L2 norm.
static void pool_box_spm(
    const float* ii, int gh, int gw, int H, int W, int stride, int F,
    int spm_mode, float alpha, float bx1, float by1, float bx2, float by2,
    float* out_vec, bool global_l2)
{
    int gx1, gy1, gx2, gy2;
    box_to_grid(bx1, by1, bx2, by2, H, W, stride, gh, gw, gx1, gy1, gx2, gy2);
    int gxm = (gx1 + gx2) / 2;
    int gym = (gy1 + gy2) / 2;

    int nb = get_spm_blocks(spm_mode);
    // Block 0: 1x1
    // If spm_mode >= 1, compute 2x2 first and sum for 1x1 (saves 1 full lookup!)
    if (spm_mode == 0) {
        rect_sum_fv(ii, gh, gw, F, gx1, gy1, gx2, gy2, out_vec, false);
        power_l2_norm(out_vec, F, alpha, 1.0f);
    } else {
        float* b0 = out_vec;
        float* b1 = out_vec + (size_t)1 * F;
        float* b2 = out_vec + (size_t)2 * F;
        float* b3 = out_vec + (size_t)3 * F;
        float* b4 = out_vec + (size_t)4 * F;
        int gxm_r = std::min(gx2, gxm + (gx2 > gx1 ? 1 : 0));
        int gym_b = std::min(gy2, gym + (gy2 > gy1 ? 1 : 0));
        rect_sum_fv(ii, gh, gw, F, gx1, gy1, gxm, gym, b1, false);
        rect_sum_fv(ii, gh, gw, F, gxm_r, gy1, gx2, gym, b2, false);
        rect_sum_fv(ii, gh, gw, F, gx1, gym_b, gxm, gy2, b3, false);
        rect_sum_fv(ii, gh, gw, F, gxm_r, gym_b, gx2, gy2, b4, false);
        for (int f = 0; f < F; ++f) b0[f] = b1[f] + b2[f] + b3[f] + b4[f];
        power_l2_norm(b0, F, alpha, 1.0f);
        power_l2_norm(b1, F, alpha, 0.5f);
        power_l2_norm(b2, F, alpha, 0.5f);
        power_l2_norm(b3, F, alpha, 0.5f);
        power_l2_norm(b4, F, alpha, 0.5f);
        int cur = 5;
        if (spm_mode == 2 || spm_mode == 3 || spm_mode == 5) {
            // 1x3 horizontal strips (top, middle, bottom)
            int y_t = gy1 + (gy2 - gy1) / 3;
            int y_b = gy1 + (2 * (gy2 - gy1)) / 3;
            int y_m1 = std::min(gy2, y_t + (gy2 - gy1 >= 2 ? 1 : 0));
            int y_b1 = std::min(gy2, y_b + (gy2 - gy1 >= 2 ? 1 : 0));
            float w3 = (spm_mode == 5) ? 0.5f : 0.57735f;
            float* s0 = out_vec + (size_t)(cur++) * F;
            float* s1 = out_vec + (size_t)(cur++) * F;
            float* s2 = out_vec + (size_t)(cur++) * F;
            rect_sum_fv(ii, gh, gw, F, gx1, gy1, gx2, y_t, s0, false);
            rect_sum_fv(ii, gh, gw, F, gx1, y_m1, gx2, y_b, s1, false);
            rect_sum_fv(ii, gh, gw, F, gx1, y_b1, gx2, gy2, s2, false);
            power_l2_norm(s0, F, alpha, w3);
            power_l2_norm(s1, F, alpha, w3);
            power_l2_norm(s2, F, alpha, w3);
        }
        if (spm_mode == 5) {
            // 3x1 vertical strips (left, center, right)
            int x_l = gx1 + (gx2 - gx1) / 3;
            int x_r = gx1 + (2 * (gx2 - gx1)) / 3;
            int x_m1 = std::min(gx2, x_l + (gx2 - gx1 >= 2 ? 1 : 0));
            int x_r1 = std::min(gx2, x_r + (gx2 - gx1 >= 2 ? 1 : 0));
            float* s0 = out_vec + (size_t)(cur++) * F;
            float* s1 = out_vec + (size_t)(cur++) * F;
            float* s2 = out_vec + (size_t)(cur++) * F;
            rect_sum_fv(ii, gh, gw, F, gx1, gy1, x_l, gy2, s0, false);
            rect_sum_fv(ii, gh, gw, F, x_m1, gy1, x_r, gy2, s1, false);
            rect_sum_fv(ii, gh, gw, F, x_r1, gy1, gx2, gy2, s2, false);
            power_l2_norm(s0, F, alpha, 0.5f);
            power_l2_norm(s1, F, alpha, 0.5f);
            power_l2_norm(s2, F, alpha, 0.5f);
        }
        if (spm_mode == 3 || spm_mode == 4 || spm_mode == 5) {
            // Expanded context ring: 1.6x box minus 1.0x box
            float bw = bx2 - bx1 + 1.0f, bh = by2 - by1 + 1.0f;
            float ex = 0.30f * bw, ey = 0.30f * bh;
            int ox1, oy1, ox2, oy2;
            box_to_grid(bx1 - ex, by1 - ey, bx2 + ex, by2 + ey, H, W, stride, gh, gw, ox1, oy1, ox2, oy2);
            float* r = out_vec + (size_t)(cur++) * F;
            rect_sub_fv(ii, gh, gw, F, ox1, oy1, ox2, oy2, gx1, gy1, gx2, gy2, r);
            power_l2_norm(r, F, alpha, 0.70f);
        }
    }
    if (global_l2) {
        size_t D = (size_t)nb * F;
        float n2 = 0.0f;
        for (size_t i = 0; i < D; ++i) n2 += out_vec[i] * out_vec[i];
        if (n2 > 1e-12f) {
            float inv = 1.0f / std::sqrt(n2);
            for (size_t i = 0; i < D; ++i) out_vec[i] *= inv;
        }
    }
}

// Compute global whole-image FV directly (single call per image, very fast!)
// Used for global scene classification & for extracting PCA/GMM training samples.
void extract_image_fv_and_boxes(
    const uint8_t* rgb, int H, int W, int stride,
    const int* bin_sizes, int n_scales, int desc_type, int norm_mode,
    int d_pca, int K, int use_var, int top_m, float min_weight,
    int spm_mode, float alpha,
    const float* pca_mean, const float* pca_proj,
    const float* gmm_w, const float* gmm_mu, const float* gmm_inv_std, const float* gmm_log_coef,
    const float* boxes, int n_boxes, // float[n_boxes * 4]
    float* out_feats)                // float[n_boxes * nb * F]
{
    int gh = (H - stride / 2 + stride - 1) / stride;
    int gw = (W - stride / 2 + stride - 1) / stride;
    if (gh < 1) gh = 1; if (gw < 1) gw = 1;
    int d_raw = get_dense_desc_dim(desc_type);
    int npts = n_scales * gh * gw;
    std::vector<float> desc((size_t)npts * d_raw);
    std::vector<float> weight(npts);
    int ogh, ogw;
    extract_dense_grid_desc(rgb, H, W, stride, bin_sizes, n_scales, desc_type, norm_mode,
                            desc.data(), weight.data(), &ogh, &ogw);
    int F = K * d_pca * (use_var ? 2 : 1);
    std::vector<float> ii((size_t)(gh + 1) * (gw + 1) * F);
    build_integral_fv(desc.data(), weight.data(), gh, gw, n_scales,
                      d_raw, d_pca, K, use_var, top_m, min_weight,
                      pca_mean, pca_proj, gmm_w, gmm_mu, gmm_inv_std, gmm_log_coef,
                      ii.data(), nullptr);
    int nb = get_spm_blocks(spm_mode);
    size_t D = (size_t)nb * F;
    for (int i = 0; i < n_boxes; ++i) {
        pool_box_spm(ii.data(), gh, gw, H, W, stride, F, spm_mode, alpha,
                     boxes[4 * i + 0], boxes[4 * i + 1], boxes[4 * i + 2], boxes[4 * i + 3],
                     out_feats + (size_t)i * D, true);
    }
}

// Batch extract FV features for selected boxes across multiple images in parallel (OpenMP!)
void extract_boxes_fv_batch(
    const uint8_t* const* rgbs, const int* Hs, const int* Ws, int n_imgs,
    int stride, const int* bin_sizes, int n_scales, int desc_type, int norm_mode,
    int d_pca, int K, int use_var, int top_m, float min_weight,
    int spm_mode, float alpha,
    const float* pca_mean, const float* pca_proj,
    const float* gmm_w, const float* gmm_mu, const float* gmm_inv_std, const float* gmm_log_coef,
    const float* const* boxes_list, const int* n_boxes_list,
    float* const* out_feats_list)
{
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n_imgs; ++i) {
        if (n_boxes_list[i] <= 0) continue;
        extract_image_fv_and_boxes(
            rgbs[i], Hs[i], Ws[i], stride, bin_sizes, n_scales, desc_type, norm_mode,
            d_pca, K, use_var, top_m, min_weight, spm_mode, alpha,
            pca_mean, pca_proj, gmm_w, gmm_mu, gmm_inv_std, gmm_log_coef,
            boxes_list[i], n_boxes_list[i], out_feats_list[i]);
    }
}

// Score ALL proposal boxes on a batch of images across C linear models (W: C x D, b: C) in parallel!
// Huge speed win: integral FV table is built once per image, kept in RAM, discarded after scoring!
void score_boxes_fv_batch(
    const uint8_t* const* rgbs, const int* Hs, const int* Ws, int n_imgs,
    int stride, const int* bin_sizes, int n_scales, int desc_type, int norm_mode,
    int d_pca, int K, int use_var, int top_m, float min_weight,
    int spm_mode, float alpha,
    const float* pca_mean, const float* pca_proj,
    const float* gmm_w, const float* gmm_mu, const float* gmm_inv_std, const float* gmm_log_coef,
    const float* W_mat, const float* bias, int C,
    const float* const* boxes_list, const int* n_boxes_list,
    float* const* out_scores_list) // each out_scores_list[i]: float[n_boxes_i * C]
{
    int nb = get_spm_blocks(spm_mode);
    int F = K * d_pca * (use_var ? 2 : 1);
    size_t D = (size_t)nb * F;
    int d_raw = get_dense_desc_dim(desc_type);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_imgs; ++im) {
        int nb_img = n_boxes_list[im];
        if (nb_img <= 0) continue;
        int H = Hs[im], W = Ws[im];
        int gh = (H - stride / 2 + stride - 1) / stride;
        int gw = (W - stride / 2 + stride - 1) / stride;
        if (gh < 1) gh = 1; if (gw < 1) gw = 1;
        int npts = n_scales * gh * gw;
        std::vector<float> desc((size_t)npts * d_raw);
        std::vector<float> weight(npts);
        int ogh, ogw;
        extract_dense_grid_desc(rgbs[im], H, W, stride, bin_sizes, n_scales, desc_type, norm_mode,
                                desc.data(), weight.data(), &ogh, &ogw);
        std::vector<float> ii((size_t)(gh + 1) * (gw + 1) * F);
        build_integral_fv(desc.data(), weight.data(), gh, gw, n_scales,
                          d_raw, d_pca, K, use_var, top_m, min_weight,
                          pca_mean, pca_proj, gmm_w, gmm_mu, gmm_inv_std, gmm_log_coef,
                          ii.data(), nullptr);

        std::vector<float> vec(D);
        const float* bx = boxes_list[im];
        float* sc = out_scores_list[im];
        for (int i = 0; i < nb_img; ++i) {
            pool_box_spm(ii.data(), gh, gw, H, W, stride, F, spm_mode, alpha,
                         bx[4 * i + 0], bx[4 * i + 1], bx[4 * i + 2], bx[4 * i + 3],
                         vec.data(), true);
            float* out = sc + (size_t)i * C;
            for (int c = 0; c < C; ++c) {
                const float* wc = W_mat + (size_t)c * D;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (size_t d = 0; d < D; ++d) dot += wc[d] * vec[d];
                out[c] = dot + bias[c];
            }
        }
    }
}

// Fast dense descriptor sampling across many images for PCA / GMM fitting
int sample_descriptors_batch(
    const uint8_t* const* rgbs, const int* Hs, const int* Ws, int n_imgs,
    int stride, const int* bin_sizes, int n_scales, int desc_type, int norm_mode,
    float min_weight, int max_per_img, uint32_t seed,
    float* out_samples)
{
    int d_raw = get_dense_desc_dim(desc_type);
    std::vector<int> counts(n_imgs, 0);
    std::vector<std::vector<float>> bufs(n_imgs);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_imgs; ++im) {
        int H = Hs[im], W = Ws[im];
        int gh = (H - stride / 2 + stride - 1) / stride;
        int gw = (W - stride / 2 + stride - 1) / stride;
        if (gh < 1) gh = 1; if (gw < 1) gw = 1;
        int npts = n_scales * gh * gw;
        std::vector<float> desc((size_t)npts * d_raw);
        std::vector<float> weight(npts);
        int ogh, ogw;
        extract_dense_grid_desc(rgbs[im], H, W, stride, bin_sizes, n_scales, desc_type, norm_mode,
                                desc.data(), weight.data(), &ogh, &ogw);
        std::vector<int> valid;
        valid.reserve(npts);
        for (int p = 0; p < npts; ++p) if (weight[p] >= min_weight) valid.push_back(p);
        uint32_t st = seed ^ (uint32_t)(im * 2654435761u + 17);
        auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
        int take = std::min((int)valid.size(), max_per_img);
        for (int k = 0; k < take; ++k) {
            int j = k + (rnd() % (valid.size() - k));
            std::swap(valid[k], valid[j]);
        }
        bufs[im].resize((size_t)take * d_raw);
        for (int k = 0; k < take; ++k) {
            std::memcpy(bufs[im].data() + (size_t)k * d_raw,
                        desc.data() + (size_t)valid[k] * d_raw,
                        (size_t)d_raw * sizeof(float));
        }
        counts[im] = take;
    }
    int total = 0;
    for (int im = 0; im < n_imgs; ++im) {
        if (counts[im] > 0) {
            std::memcpy(out_samples + (size_t)total * d_raw, bufs[im].data(),
                        (size_t)counts[im] * d_raw * sizeof(float));
            total += counts[im];
        }
    }
    return total;
}

} // extern "C"
