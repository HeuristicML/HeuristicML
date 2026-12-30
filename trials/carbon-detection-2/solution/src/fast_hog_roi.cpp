#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static const float UU[9] = {
    1.0000f, 0.9397f, 0.7660f, 0.5000f, 0.1736f,
   -0.1736f,-0.5000f,-0.7660f,-0.9397f
};
static const float VV[9] = {
    0.0000f, 0.3420f, 0.6428f, 0.8660f, 0.9848f,
    0.9848f, 0.8660f, 0.6428f, 0.3420f
};

void resize_rgb_fast(const uint8_t* src, int sh, int sw, uint8_t* dst, int dh, int dw) {
    if (sh == dh && sw == dw) {
        std::memcpy(dst, src, sh * sw * 3);
        return;
    }
    const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
    const float sx_scale = static_cast<float>(sw) / static_cast<float>(dw);
    for (int y = 0; y < dh; ++y) {
        float fy = (y + 0.5f) * sy_scale - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int y1 = std::min(sh - 1, y0 + 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = (x + 0.5f) * sx_scale - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            int x1 = std::min(sw - 1, x0 + 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            const uint8_t* p00 = src + (y0 * sw + x0) * 3;
            const uint8_t* p01 = src + (y0 * sw + x1) * 3;
            const uint8_t* p10 = src + (y1 * sw + x0) * 3;
            const uint8_t* p11 = src + (y1 * sw + x1) * 3;
            uint8_t* out = dst + (y * dw + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v0 = p00[c] * (1.0f - wx) + p01[c] * wx;
                float v1 = p10[c] * (1.0f - wx) + p11[c] * wx;
                out[c] = static_cast<uint8_t>(std::clamp(v0 * (1.0f - wy) + v1 * wy + 0.5f, 0.0f, 255.0f));
            }
        }
    }
}

struct LevelFeat {
    int ch = 0, cw = 0;
    float scale = 1.0f;
    static constexpr int C = 42;
    std::vector<float> grid;
};

struct HogPyramid {
    int H = 0, W = 0;
    LevelFeat pyr[5];
};

void compute_level_hog_color(const uint8_t* rgb, int H, int W, float scale, LevelFeat& lf) {
    const int sbin = 4;
    const int ch = std::max(2, (H + sbin - 1) / sbin);
    const int cw = std::max(2, (W + sbin - 1) / sbin);
    lf.ch = ch;
    lf.cw = cw;
    lf.scale = scale;
    lf.grid.assign(ch * cw * LevelFeat::C, 0.0f);

    std::vector<float> hist(ch * cw * 18, 0.0f);
    std::vector<float> c_sum(ch * cw * 3, 0.0f);
    std::vector<float> c_sq(ch * cw * 3, 0.0f);
    std::vector<float> c_hue(ch * cw * 5, 0.0f);
    std::vector<float> c_cnt(ch * cw, 0.0f);

    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        float yp_f = (static_cast<float>(y) + 0.5f) / static_cast<float>(sbin) - 0.5f;
        int iy = static_cast<int>(std::floor(yp_f));
        float vy0 = yp_f - iy;
        float vy1 = 1.0f - vy0;
        int cy_color = std::min(ch - 1, y / sbin);

        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            const uint8_t* px = rgb + (y * W + x) * 3;
            int cx_color = std::min(cw - 1, x / sbin);
            int cidx = cy_color * cw + cx_color;
            float r = px[0] * (1.0f / 255.0f);
            float g = px[1] * (1.0f / 255.0f);
            float b = px[2] * (1.0f / 255.0f);

            float lum = 0.299f * r + 0.587f * g + 0.114f * b;
            float o1 = (r - g) * 0.7071f;
            float o2 = (r + g - 2.0f * b) * 0.4082f;
            c_sum[cidx * 3 + 0] += lum;
            c_sum[cidx * 3 + 1] += o1;
            c_sum[cidx * 3 + 2] += o2;
            c_sq[cidx * 3 + 0] += lum * lum;
            c_sq[cidx * 3 + 1] += o1 * o1;
            c_sq[cidx * 3 + 2] += o2 * o2;
            c_cnt[cidx] += 1.0f;

            float mx = std::max({r, g, b}), mn = std::min({r, g, b});
            float sat = (mx > 1e-4f) ? (mx - mn) / mx : 0.0f;
            c_hue[cidx * 5 + 0] += std::max(0.0f, b - 0.5f * (r + g));
            c_hue[cidx * 5 + 1] += std::max(0.0f, g - 0.5f * (r + b));
            c_hue[cidx * 5 + 2] += std::max(0.0f, 0.5f * (r + g) - b) * (r >= g * 0.7f ? 1.0f : 0.3f);
            c_hue[cidx * 5 + 3] += sat;
            c_hue[cidx * 5 + 4] += (1.0f - sat) * lum;

            const uint8_t* px_l = rgb + (y * W + xm) * 3;
            const uint8_t* px_r = rgb + (y * W + xp) * 3;
            const uint8_t* px_u = rgb + (ym * W + x) * 3;
            const uint8_t* px_d = rgb + (yp * W + x) * 3;

            float best_dx = 0.0f, best_dy = 0.0f, best_v = -1.0f;
            for (int c = 0; c < 3; ++c) {
                float dx = static_cast<float>(px_r[c]) - static_cast<float>(px_l[c]);
                float dy = static_cast<float>(px_d[c]) - static_cast<float>(px_u[c]);
                float v = dx * dx + dy * dy;
                if (v > best_v) { best_v = v; best_dx = dx; best_dy = dy; }
            }
            float mag = std::sqrt(std::max(0.0f, best_v)) * (1.0f / 255.0f);
            if (mag > 1e-6f) {
                float best_dot = 0.0f;
                int best_o = 0;
                for (int o = 0; o < 9; ++o) {
                    float dot = UU[o] * best_dx + VV[o] * best_dy;
                    if (dot > best_dot) {
                        best_dot = dot;
                        best_o = o;
                    } else if (-dot > best_dot) {
                        best_dot = -dot;
                        best_o = o + 9;
                    }
                }

                float xp_f = (static_cast<float>(x) + 0.5f) / static_cast<float>(sbin) - 0.5f;
                int ix = static_cast<int>(std::floor(xp_f));
                float vx0 = xp_f - ix;
                float vx1 = 1.0f - vx0;

                if (ix >= 0 && iy >= 0 && ix < cw && iy < ch)
                    hist[(iy * cw + ix) * 18 + best_o] += vx1 * vy1 * mag;
                if (ix + 1 >= 0 && iy >= 0 && ix + 1 < cw && iy < ch)
                    hist[(iy * cw + (ix + 1)) * 18 + best_o] += vx0 * vy1 * mag;
                if (ix >= 0 && iy + 1 >= 0 && ix < cw && iy + 1 < ch)
                    hist[((iy + 1) * cw + ix) * 18 + best_o] += vx1 * vy0 * mag;
                if (ix + 1 >= 0 && iy + 1 >= 0 && ix + 1 < cw && iy + 1 < ch)
                    hist[((iy + 1) * cw + (ix + 1)) * 18 + best_o] += vx0 * vy0 * mag;
            }
        }
    }

    std::vector<float> norm(ch * cw, 0.0f);
    for (int i = 0; i < ch * cw; ++i) {
        const float* h = hist.data() + i * 18;
        float s = 0.0f;
        for (int o = 0; o < 9; ++o) {
            float u = h[o] + h[o + 9];
            s += u * u;
        }
        norm[i] = s;
    }

    auto get_norm = [&](int y, int x) -> float {
        y = std::clamp(y, 0, ch - 1);
        x = std::clamp(x, 0, cw - 1);
        return norm[y * cw + x];
    };

    const float eps = 1e-4f;
    for (int y = 0; y < ch; ++y) {
        for (int x = 0; x < cw; ++x) {
            int idx = y * cw + x;
            float* dst = lf.grid.data() + idx * LevelFeat::C;
            const float* src = hist.data() + idx * 18;

            float n0 = 1.0f / std::sqrt(get_norm(y - 1, x - 1) + get_norm(y - 1, x) + get_norm(y, x - 1) + get_norm(y, x) + eps);
            float n1 = 1.0f / std::sqrt(get_norm(y - 1, x) + get_norm(y - 1, x + 1) + get_norm(y, x) + get_norm(y, x + 1) + eps);
            float n2 = 1.0f / std::sqrt(get_norm(y, x - 1) + get_norm(y, x) + get_norm(y + 1, x - 1) + get_norm(y + 1, x) + eps);
            float n3 = 1.0f / std::sqrt(get_norm(y, x) + get_norm(y, x + 1) + get_norm(y + 1, x) + get_norm(y + 1, x + 1) + eps);

            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

            for (int o = 0; o < 18; ++o) {
                float h0 = std::min(src[o] * n0, 0.2f);
                float h1 = std::min(src[o] * n1, 0.2f);
                float h2 = std::min(src[o] * n2, 0.2f);
                float h3 = std::min(src[o] * n3, 0.2f);
                dst[o] = 0.5f * (h0 + h1 + h2 + h3);
                t0 += h0; t1 += h1; t2 += h2; t3 += h3;
            }
            for (int o = 0; o < 9; ++o) {
                float sum = src[o] + src[o + 9];
                float h0 = std::min(sum * n0, 0.2f);
                float h1 = std::min(sum * n1, 0.2f);
                float h2 = std::min(sum * n2, 0.2f);
                float h3 = std::min(sum * n3, 0.2f);
                dst[18 + o] = 0.5f * (h0 + h1 + h2 + h3);
            }
            dst[27] = 0.2357f * t0;
            dst[28] = 0.2357f * t1;
            dst[29] = 0.2357f * t2;
            dst[30] = 0.2357f * t3;

            float inv_cnt = 1.0f / std::max(1.0f, c_cnt[idx]);
            for (int c = 0; c < 3; ++c) {
                float mu = c_sum[idx * 3 + c] * inv_cnt;
                float var = std::max(0.0f, c_sq[idx * 3 + c] * inv_cnt - mu * mu);
                dst[31 + c] = mu;
                dst[34 + c] = std::sqrt(var) * 2.0f;
            }
            for (int b = 0; b < 5; ++b) {
                dst[37 + b] = c_hue[idx * 5 + b] * inv_cnt;
            }
        }
    }
}

inline void sample_bilinear(const LevelFeat& lf, float cy, float cx, float* out42) {
    cy = std::clamp(cy, 0.0f, static_cast<float>(lf.ch - 1));
    cx = std::clamp(cx, 0.0f, static_cast<float>(lf.cw - 1));
    int y0 = static_cast<int>(std::floor(cy));
    int x0 = static_cast<int>(std::floor(cx));
    int y1 = std::min(lf.ch - 1, y0 + 1);
    int x1 = std::min(lf.cw - 1, x0 + 1);
    float wy = cy - y0;
    float wx = cx - x0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    const float* p00 = lf.grid.data() + (y0 * lf.cw + x0) * LevelFeat::C;
    const float* p01 = lf.grid.data() + (y0 * lf.cw + x1) * LevelFeat::C;
    const float* p10 = lf.grid.data() + (y1 * lf.cw + x0) * LevelFeat::C;
    const float* p11 = lf.grid.data() + (y1 * lf.cw + x1) * LevelFeat::C;

    for (int c = 0; c < LevelFeat::C; ++c) {
        out42[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
    }
}

// Pure visual + normalized box geometry (NO proposal generator metadata leak!):
// 7*7*42 = 2058 (fine HOG+Color with 12.5% context border)
// + 2 * 4*4*31 = 992 (aspect-ratio modulated coarse 4x4 HOG: a1 * hog4x4 and a2 * hog4x4)
// + 12 (pure box geometry: x0/W, y0/H, x1/W, y1/H, cx/W, cy/H, (cy/H)^2, w/W, h/H, a1, a2, log(area_n))
// = 3062 dims!
static constexpr int FEAT_DIM = 3062;

HogPyramid* build_pyramid(const uint8_t* rgb, int H, int W) {
    HogPyramid* hp = new HogPyramid();
    hp->H = H;
    hp->W = W;
    const float scales[5] = {1.0f, 0.7071f, 0.50f, 0.3536f, 0.25f};
    std::vector<uint8_t> scaled_buf;
    for (int l = 0; l < 5; ++l) {
        int sH = std::max(12, static_cast<int>(std::round(H * scales[l])));
        int sW = std::max(12, static_cast<int>(std::round(W * scales[l])));
        float eff_scale = static_cast<float>(sW) / static_cast<float>(W);
        if (l == 0) {
            compute_level_hog_color(rgb, H, W, 1.0f, hp->pyr[l]);
        } else {
            scaled_buf.resize(sH * sW * 3);
            resize_rgb_fast(rgb, H, W, scaled_buf.data(), sH, sW);
            compute_level_hog_color(scaled_buf.data(), sH, sW, eff_scale, hp->pyr[l]);
        }
    }
    return hp;
}

// boxes4 is [num_boxes, 4] (1-based inclusive xmin, ymin, xmax, ymax)
void extract_from_pyramid(const HogPyramid* hp, const float* boxes4, int num_boxes, float* out_feats) {
    const int H = hp->H;
    const int W = hp->W;
    const float invW = 1.0f / static_cast<float>(W);
    const float invH = 1.0f / static_cast<float>(H);
    const float invArea = invW * invH;

    for (int i = 0; i < num_boxes; ++i) {
        const float* b = boxes4 + i * 4;
        float x0 = b[0] - 1.0f;
        float y0 = b[1] - 1.0f;
        float x1 = b[2] - 1.0f;
        float y1 = b[3] - 1.0f;
        float bw = std::max(1.0f, x1 - x0 + 1.0f);
        float bh = std::max(1.0f, y1 - y0 + 1.0f);

        float target_s = 34.0f / std::sqrt(bw * bh);
        int best_l = 0;
        float best_diff = 1e9f;
        for (int l = 0; l < 5; ++l) {
            float d = std::abs(std::log(hp->pyr[l].scale / std::min(1.0f, target_s)));
            if (d < best_diff) { best_diff = d; best_l = l; }
        }
        const LevelFeat& lf = hp->pyr[best_l];
        const float cell_scale = lf.scale * 0.25f;

        float pad_x = 0.125f * bw;
        float pad_y = 0.125f * bh;
        float ex0 = x0 - pad_x;
        float ey0 = y0 - pad_y;
        float ebw = bw + 2.0f * pad_x;
        float ebh = bh + 2.0f * pad_y;

        float* dst = out_feats + static_cast<size_t>(i) * FEAT_DIM;

        float fine_norm_sq = 1e-6f;
        for (int gy = 0; gy < 7; ++gy) {
            float py = ey0 + (gy + 0.5f) * (ebh / 7.0f);
            float cy = py * cell_scale - 0.5f;
            for (int gx = 0; gx < 7; ++gx) {
                float px = ex0 + (gx + 0.5f) * (ebw / 7.0f);
                float cx = px * cell_scale - 0.5f;
                float* cell_dst = dst + (gy * 7 + gx) * 42;
                sample_bilinear(lf, cy, cx, cell_dst);
                for (int c = 0; c < 42; ++c) {
                    float v = cell_dst[c];
                    float sv = (v >= 0.0f) ? std::sqrt(v) : -std::sqrt(-v);
                    cell_dst[c] = sv;
                    fine_norm_sq += sv * sv;
                }
            }
        }
        float inv_fine_norm = 1.0f / std::sqrt(fine_norm_sq);
        for (int j = 0; j < 2058; ++j) dst[j] *= inv_fine_norm;

        float log_ar = std::log(bw / bh);
        float a1 = std::tanh(log_ar);
        float a2 = a1 * a1 - 0.33f;

        float tmp42[42];
        float coarse_hog[16 * 31];
        float coarse_norm_sq = 1e-6f;
        for (int gy = 0; gy < 4; ++gy) {
            float py = y0 + (gy + 0.5f) * (bh / 4.0f);
            float cy = py * cell_scale - 0.5f;
            for (int gx = 0; gx < 4; ++gx) {
                float px = x0 + (gx + 0.5f) * (bw / 4.0f);
                float cx = px * cell_scale - 0.5f;
                sample_bilinear(lf, cy, cx, tmp42);
                float* ch_dst = coarse_hog + (gy * 4 + gx) * 31;
                for (int c = 0; c < 31; ++c) {
                    float v = std::sqrt(std::max(0.0f, tmp42[c]));
                    ch_dst[c] = v;
                    coarse_norm_sq += v * v;
                }
            }
        }
        float inv_c_norm = 0.65f / std::sqrt(coarse_norm_sq);
        float* mod1 = dst + 2058;
        float* mod2 = dst + 2058 + 496;
        for (int j = 0; j < 496; ++j) {
            float nv = coarse_hog[j] * inv_c_norm;
            mod1[j] = a1 * nv;
            mod2[j] = a2 * nv;
        }

        float* geo = dst + 3050;
        float cx_n = (x0 + 0.5f * bw) * invW;
        float cy_n = (y0 + 0.5f * bh) * invH;
        float w_n = bw * invW;
        float h_n = bh * invH;
        float area_n = std::max(1e-5f, bw * bh * invArea);
        geo[0]  = 0.18f * (x0 * invW);
        geo[1]  = 0.18f * (y0 * invH);
        geo[2]  = 0.18f * ((x1 + 1.0f) * invW);
        geo[3]  = 0.18f * ((y1 + 1.0f) * invH);
        geo[4]  = 0.18f * cx_n;
        geo[5]  = 0.18f * cy_n;
        geo[6]  = 0.18f * (cy_n * cy_n);
        geo[7]  = 0.18f * w_n;
        geo[8]  = 0.18f * h_n;
        geo[9]  = 0.22f * a1;
        geo[10] = 0.22f * a2;
        geo[11] = 0.08f * std::log(area_n);
    }
}

} // namespace

extern "C" {

int hog_feat_dim_c() {
    return FEAT_DIM;
}

void* create_hog_pyramid_c(const uint8_t* rgb, int H, int W) {
    return static_cast<void*>(build_pyramid(rgb, H, W));
}

void free_hog_pyramid_c(void* ptr) {
    delete static_cast<HogPyramid*>(ptr);
}

void extract_pyramid_boxes_c(const void* ptr, const float* boxes4, int num_boxes, float* out_feats) {
    extract_from_pyramid(static_cast<const HogPyramid*>(ptr), boxes4, num_boxes, out_feats);
}

}
