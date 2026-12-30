#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

float g_lin_lut[256];
std::once_flag g_feat_lut_flag;

void init_feat_luts() {
    for (int i = 0; i < 256; ++i) {
        float u = i / 255.0f;
        g_lin_lut[i] = (u > 0.04045f) ? std::pow((u + 0.055f) / 1.055f, 2.4f) : (u / 12.92f);
    }
}

inline float cbrt_lab(float t) {
    return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + (16.0f / 116.0f));
}

constexpr int CELL = 6;
constexpr int C_TOT = 44; // 31 FHOG + 6 Lab mean/std + 3 Sat/rg + 4 grad/microtex
constexpr int TEMPLATE_DIM = 2424; // 1584 + 198 + 44 + 576 + 22

// Mirror mapping for 18 signed bins where bin b covers [b*20, (b+1)*20) degrees,
// under horizontal reflection gx -> -gx, gy -> gy (theta -> pi - theta mod 2pi):
// b in 0..8 -> 8 - b; b in 9..17 -> 26 - b
constexpr int MIRROR_18[18] = {
    8, 7, 6, 5, 4, 3, 2, 1, 0,
    17, 16, 15, 14, 13, 12, 11, 10, 9
};
constexpr int MIRROR_9[9] = {8, 7, 6, 5, 4, 3, 2, 1, 0};
// 4 block norm order: (0: top-left, 1: top-right, 2: bot-left, 3: bot-right) -> swap L/R
constexpr int MIRROR_4[4] = {1, 0, 3, 2};

inline void l2_norm_block(float* v, int n, float scale = 1.0f) {
    float s = 1e-6f;
    for (int i = 0; i < n; ++i) s += v[i] * v[i];
    float inv = scale / std::sqrt(s);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

inline void power_l2_norm(float* v, int n, float scale = 1.0f) {
    float s = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float x = v[i];
        float px = (x >= 0.0f) ? std::sqrt(x) : -std::sqrt(-x);
        v[i] = px;
        s += px * px;
    }
    float inv = scale / std::sqrt(s);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

// Build 44-channel cell integral image (Hc+1) x (Wc+1) x 44
void build_cell_integral(const uint8_t* rgb, int H, int W, int& Hc, int& Wc, std::vector<float>& ii) {
    std::call_once(g_feat_lut_flag, init_feat_luts);
    Hc = (H + CELL - 1) / CELL;
    Wc = (W + CELL - 1) / CELL;
    int Nc = Hc * Wc;

    // Raw 18-bin orientation histogram on padded cell grid (Hc+2)*(Wc+2)
    int Hp = Hc + 2, Wp = Wc + 2;
    std::vector<float> h18(Hp * Wp * 18, 0.0f);

    // Per-cell accumulators for auxiliary 13 channels + pixel count
    std::vector<float> c_sum(Nc * 13, 0.0f); // L,a,b, L2,a2,b2, S,rn,gn, mag,aniso,lap,corn
    std::vector<float> c_cnt(Nc, 0.0f);

    const float rad_to_bin = 18.0f / (2.0f * 3.14159265358979323846f);

    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        int cy = y / CELL;
        float fy = (y + 0.5f) / (float)CELL - 0.5f;
        int iy0 = (int)std::floor(fy); // in [-1, Hc-1]
        float wy1 = fy - iy0, wy0 = 1.0f - wy1;
        int py0 = iy0 + 1, py1 = iy0 + 2; // shifted by +1 into [0, Hc+1]

        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            int cx = x / CELL;
            int cidx = cy * Wc + cx;

            const uint8_t* p = rgb + (y * W + x) * 3;
            uint8_t ru = p[0], gu = p[1], bu = p[2];
            float r = ru, g = gu, b = bu;

            // CIE Lab in [0, 1]
            float rl = g_lin_lut[ru], gl = g_lin_lut[gu], bl = g_lin_lut[bu];
            float X = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) * (1.0f / 0.95047f);
            float Y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
            float Z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) * (1.0f / 1.08883f);
            float fx_l = cbrt_lab(X), fy_l = cbrt_lab(Y), fz_l = cbrt_lab(Z);
            float L = (1.16f * fy_l - 0.16f);
            float A = (5.0f * (fx_l - fy_l)) * 0.5f + 0.5f;
            float Bv = (2.0f * (fy_l - fz_l)) * 0.5f + 0.5f;

            float mx = std::max({r, g, b});
            float mn = std::min({r, g, b});
            float sat = (mx > 1e-3f) ? ((mx - mn) / mx) : 0.0f;
            float inv_rgb = 1.0f / (r + g + b + 1.0f);
            float rn = r * inv_rgb, gn = g * inv_rgb;

            // Max-channel gradient
            float best_m2 = -1.0f, gx = 0.0f, gy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float dx = (float)rgb[(y * W + xp) * 3 + c] - (float)rgb[(y * W + xm) * 3 + c];
                float dy = (float)rgb[(yp * W + x) * 3 + c] - (float)rgb[(ym * W + x) * 3 + c];
                float m2 = dx * dx + dy * dy;
                if (m2 > best_m2) { best_m2 = m2; gx = dx; gy = dy; }
            }
            float mag = std::sqrt(std::max(0.0f, best_m2));

            // Laplacian high-freq micro-texture on intensity
            float ic = (r + g + b) * (1.0f / 3.0f);
            const uint8_t* pu = rgb + (ym * W + x) * 3;
            const uint8_t* pd = rgb + (yp * W + x) * 3;
            const uint8_t* pl = rgb + (y * W + xm) * 3;
            const uint8_t* pr = rgb + (y * W + xp) * 3;
            float inbr = ((pu[0]+pu[1]+pu[2]) + (pd[0]+pd[1]+pd[2]) + (pl[0]+pl[1]+pl[2]) + (pr[0]+pr[1]+pr[2])) * (1.0f / 12.0f);
            float lap = std::fabs(ic - inbr) * (1.0f / 40.0f);
            float aniso = (std::fabs(gx) - std::fabs(gy)) / (mag + 6.0f);
            float corn = std::sqrt(std::fabs(gx * gy)) * (1.0f / 50.0f);

            float* cs = c_sum.data() + cidx * 13;
            cs[0] += L; cs[1] += A; cs[2] += Bv;
            cs[3] += L * L; cs[4] += A * A; cs[5] += Bv * Bv;
            cs[6] += sat; cs[7] += rn; cs[8] += gn;
            cs[9] += std::log1p(mag * 0.125f) * 0.35f;
            cs[10] += aniso; cs[11] += lap; cs[12] += corn;
            c_cnt[cidx] += 1.0f;

            if (mag > 1e-4f) {
                // Orientation bin center at (b + 0.5)*20 deg so horizontal flip -> 8-b / 26-b is exact!
                float ang = std::atan2(gy, gx);
                if (ang < 0.0f) ang += 2.0f * 3.14159265358979323846f;
                float fbin = ang * rad_to_bin - 0.5f;
                int b0 = (int)std::floor(fbin);
                float wb1 = fbin - b0, wb0 = 1.0f - wb1;
                b0 = (b0 + 18) % 18;
                int b1 = (b0 + 1) % 18;

                float fx = (x + 0.5f) / (float)CELL - 0.5f;
                int ix0 = (int)std::floor(fx);
                float wx1 = fx - ix0, wx0 = 1.0f - wx1;
                int px0 = ix0 + 1, px1 = ix0 + 2;

                float m00 = mag * wy0 * wx0, m01 = mag * wy0 * wx1;
                float m10 = mag * wy1 * wx0, m11 = mag * wy1 * wx1;

                float* p00 = h18.data() + (py0 * Wp + px0) * 18;
                float* p01 = h18.data() + (py0 * Wp + px1) * 18;
                float* p10 = h18.data() + (py1 * Wp + px0) * 18;
                float* p11 = h18.data() + (py1 * Wp + px1) * 18;
                p00[b0] += m00 * wb0; p00[b1] += m00 * wb1;
                p01[b0] += m01 * wb0; p01[b1] += m01 * wb1;
                p10[b0] += m10 * wb0; p10[b1] += m10 * wb1;
                p11[b0] += m11 * wb0; p11[b1] += m11 * wb1;
            }
        }
    }

    // Replicate border energy on padded grid so edge cells normalize cleanly
    for (int x = 1; x <= Wc; ++x) {
        std::memcpy(h18.data() + (0 * Wp + x) * 18, h18.data() + (1 * Wp + x) * 18, 18 * sizeof(float));
        std::memcpy(h18.data() + ((Hc + 1) * Wp + x) * 18, h18.data() + (Hc * Wp + x) * 18, 18 * sizeof(float));
    }
    for (int y = 0; y <= Hc + 1; ++y) {
        std::memcpy(h18.data() + (y * Wp + 0) * 18, h18.data() + (y * Wp + 1) * 18, 18 * sizeof(float));
        std::memcpy(h18.data() + (y * Wp + (Wc + 1)) * 18, h18.data() + (y * Wp + Wc) * 18, 18 * sizeof(float));
    }

    std::vector<float> energy(Hp * Wp, 0.0f);
    for (int idx = 0; idx < Hp * Wp; ++idx) {
        const float* h = h18.data() + idx * 18;
        float e = 0.0f;
        for (int o = 0; o < 9; ++o) {
            float u = h[o] + h[o + 9];
            e += u * u;
        }
        energy[idx] = e;
    }

    // Build 44-ch integral map (Hc+1) x (Wc+1) x 44
    int IW = Wc + 1;
    ii.assign((Hc + 1) * IW * C_TOT, 0.0f);
    std::vector<float> row_acc(C_TOT, 0.0f);

    for (int cy = 0; cy < Hc; ++cy) {
        std::fill(row_acc.begin(), row_acc.end(), 0.0f);
        int py = cy + 1;
        for (int cx = 0; cx < Wc; ++cx) {
            int px = cx + 1;
            const float* h = h18.data() + (py * Wp + px) * 18;
            // 4 block normalizers: TL(0), TR(1), BL(2), BR(3)
            float e00 = energy[(py - 1) * Wp + (px - 1)] + energy[(py - 1) * Wp + px]
                      + energy[py * Wp + (px - 1)]       + energy[py * Wp + px];
            float e01 = energy[(py - 1) * Wp + px]       + energy[(py - 1) * Wp + (px + 1)]
                      + energy[py * Wp + px]             + energy[py * Wp + (px + 1)];
            float e10 = energy[py * Wp + (px - 1)]       + energy[py * Wp + px]
                      + energy[(py + 1) * Wp + (px - 1)] + energy[(py + 1) * Wp + px];
            float e11 = energy[py * Wp + px]             + energy[py * Wp + (px + 1)]
                      + energy[(py + 1) * Wp + px]       + energy[(py + 1) * Wp + (px + 1)];
            float nrm[4] = {
                1.0f / std::sqrt(e00 + 1e-4f),
                1.0f / std::sqrt(e01 + 1e-4f),
                1.0f / std::sqrt(e10 + 1e-4f),
                1.0f / std::sqrt(e11 + 1e-4f)
            };

            float feat[C_TOT];
            float tsum[4] = {0, 0, 0, 0};
            for (int o = 0; o < 18; ++o) {
                float ho = h[o];
                float v0 = std::min(ho * nrm[0], 0.2f);
                float v1 = std::min(ho * nrm[1], 0.2f);
                float v2 = std::min(ho * nrm[2], 0.2f);
                float v3 = std::min(ho * nrm[3], 0.2f);
                feat[o] = 0.5f * (v0 + v1 + v2 + v3);
                tsum[0] += v0; tsum[1] += v1; tsum[2] += v2; tsum[3] += v3;
            }
            for (int o = 0; o < 9; ++o) {
                float hu = h[o] + h[o + 9];
                feat[18 + o] = 0.5f * (
                    std::min(hu * nrm[0], 0.2f) + std::min(hu * nrm[1], 0.2f) +
                    std::min(hu * nrm[2], 0.2f) + std::min(hu * nrm[3], 0.2f)
                );
            }
            for (int k = 0; k < 4; ++k) feat[27 + k] = 0.2357f * tsum[k];

            int cidx = cy * Wc + cx;
            float inv_cnt = 1.0f / std::max(1.0f, c_cnt[cidx]);
            const float* cs = c_sum.data() + cidx * 13;
            float mL = cs[0] * inv_cnt, mA = cs[1] * inv_cnt, mB = cs[2] * inv_cnt;
            float sL = std::sqrt(std::max(0.0f, cs[3] * inv_cnt - mL * mL)) * 2.5f;
            float sA = std::sqrt(std::max(0.0f, cs[4] * inv_cnt - mA * mA)) * 3.0f;
            float sB = std::sqrt(std::max(0.0f, cs[5] * inv_cnt - mB * mB)) * 3.0f;
            feat[31] = mL; feat[32] = mA; feat[33] = mB;
            feat[34] = sL; feat[35] = sA; feat[36] = sB;
            feat[37] = cs[6] * inv_cnt;
            feat[38] = cs[7] * inv_cnt;
            feat[39] = cs[8] * inv_cnt;
            feat[40] = cs[9] * inv_cnt;
            feat[41] = cs[10] * inv_cnt;
            feat[42] = cs[11] * inv_cnt;
            feat[43] = cs[12] * inv_cnt;

            float* dst = ii.data() + ((cy + 1) * IW + (cx + 1)) * C_TOT;
            const float* up = ii.data() + (cy * IW + (cx + 1)) * C_TOT;
            for (int c = 0; c < C_TOT; ++c) {
                row_acc[c] += feat[c];
                dst[c] = up[c] + row_acc[c];
            }
        }
    }
}

// Continuous bilinear query on integral image at (fx, fy) in [0, Wc] x [0, Hc]
inline void ii_point(const float* ii, int Hc, int Wc, float fx, float fy, float* out, int C = C_TOT) {
    fx = std::max(0.0f, std::min((float)Wc, fx));
    fy = std::max(0.0f, std::min((float)Hc, fy));
    int x0 = std::min(Wc, (int)std::floor(fx));
    int y0 = std::min(Hc, (int)std::floor(fy));
    int x1 = std::min(Wc, x0 + 1);
    int y1 = std::min(Hc, y0 + 1);
    float wx = fx - x0, wy = fy - y0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;
    int IW = Wc + 1;
    const float* p00 = ii + (y0 * IW + x0) * C_TOT;
    const float* p01 = ii + (y0 * IW + x1) * C_TOT;
    const float* p10 = ii + (y1 * IW + x0) * C_TOT;
    const float* p11 = ii + (y1 * IW + x1) * C_TOT;
    for (int c = 0; c < C; ++c) {
        out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
    }
}

inline void ii_rect_mean(const float* ii, int Hc, int Wc, float x1, float y1, float x2, float y2, float* out) {
    x1 = std::max(0.0f, std::min((float)Wc, x1));
    x2 = std::max(0.0f, std::min((float)Wc, x2));
    y1 = std::max(0.0f, std::min((float)Hc, y1));
    y2 = std::max(0.0f, std::min((float)Hc, y2));
    float area = std::max(1e-4f, (x2 - x1) * (y2 - y1));
    if (x2 <= x1 + 1e-4f || y2 <= y1 + 1e-4f) {
        std::memset(out, 0, C_TOT * sizeof(float));
        return;
    }
    float p00[C_TOT], p01[C_TOT], p10[C_TOT], p11[C_TOT];
    ii_point(ii, Hc, Wc, x1, y1, p00);
    ii_point(ii, Hc, Wc, x2, y1, p01);
    ii_point(ii, Hc, Wc, x1, y2, p10);
    ii_point(ii, Hc, Wc, x2, y2, p11);
    float inv = 1.0f / area;
    for (int c = 0; c < C_TOT; ++c) {
        out[c] = (p11[c] - p01[c] - p10[c] + p00[c]) * inv;
    }
}

// Mirror a 44-ch cell feature vector horizontally in-place
inline void mirror_44(float* f) {
    float tmp18[18];
    for (int o = 0; o < 18; ++o) tmp18[o] = f[MIRROR_18[o]];
    std::memcpy(f, tmp18, 18 * sizeof(float));
    float tmp9[9];
    for (int o = 0; o < 9; ++o) tmp9[o] = f[18 + MIRROR_9[o]];
    std::memcpy(f + 18, tmp9, 9 * sizeof(float));
    float tmp4[4];
    for (int k = 0; k < 4; ++k) tmp4[k] = f[27 + MIRROR_4[k]];
    std::memcpy(f + 27, tmp4, 4 * sizeof(float));
    // Channels 31..43 are horizontally symmetric! (Lab mean/std, Sat, r, g, mag, |gx|-|gy|, lap, |gx*gy|)
}

void pool_one_box_template(
    const float* ii, int Hc, int Wc, int H, int W,
    float bx1, float by1, float bx2, float by2,
    int flip, float* out
) {
    // 1-based inclusive pixels [bx1, bx2] corresponds to continuous 0-based [bx1-1, bx2]
    float px1 = std::max(0.0f, std::min((float)W, bx1 - 1.0f));
    float py1 = std::max(0.0f, std::min((float)H, by1 - 1.0f));
    float px2 = std::max(px1 + 1.0f, std::min((float)W, bx2));
    float py2 = std::max(py1 + 1.0f, std::min((float)H, by2));

    float bw = px2 - px1;
    float bh = py2 - py1;
    const float invC = 1.0f / (float)CELL;
    float cx1 = px1 * invC, cy1 = py1 * invC, cx2 = px2 * invC, cy2 = py2 * invC;

    // 1. 6x6 interior grid: 1116 FHOG + 468 Color/Tex = 1584 dims
    float* fhog_blk = out;              // [0 .. 1116)
    float* col_blk  = out + 1116;       // [1116 .. 1584)
    float x_pts[7], y_pts[7];
    for (int i = 0; i <= 6; ++i) {
        x_pts[i] = cx1 + (cx2 - cx1) * (i / 6.0f);
        y_pts[i] = cy1 + (cy2 - cy1) * (i / 6.0f);
    }
    float gp[7][7][C_TOT];
    for (int gy = 0; gy <= 6; ++gy) {
        for (int gx = 0; gx <= 6; ++gx) {
            ii_point(ii, Hc, Wc, x_pts[gx], y_pts[gy], gp[gy][gx]);
        }
    }

    float top_L = 0.0f, bot_L = 0.0f;
    for (int gy = 0; gy < 6; ++gy) {
        for (int gx = 0; gx < 6; ++gx) {
            int sx = flip ? (5 - gx) : gx;
            float area = std::max(1e-4f, (x_pts[sx + 1] - x_pts[sx]) * (y_pts[gy + 1] - y_pts[gy]));
            float inv_a = 1.0f / area;
            float cell_f[C_TOT];
            for (int c = 0; c < C_TOT; ++c) {
                cell_f[c] = (gp[gy + 1][sx + 1][c] - gp[gy][sx + 1][c] - gp[gy + 1][sx][c] + gp[gy][sx][c]) * inv_a;
            }
            if (flip) mirror_44(cell_f);
            int idx = gy * 6 + gx;
            std::memcpy(fhog_blk + idx * 31, cell_f, 31 * sizeof(float));
            std::memcpy(col_blk + idx * 13, cell_f + 31, 13 * sizeof(float));
            if (gy < 2) top_L += cell_f[31];
            if (gy >= 4) bot_L += cell_f[31];
        }
    }
    l2_norm_block(fhog_blk, 1116, 1.0f);
    l2_norm_block(col_blk, 468, 0.85f);

    // 2. 3x3 Context-padded grid (+25% each side) x 22 channels (ch 18..39) = 198 dims
    float* ctx_blk = out + 1584; // [1584 .. 1782)
    float pad_x = 0.25f * bw, pad_y = 0.25f * bh;
    float ex1 = std::max(0.0f, px1 - pad_x) * invC;
    float ey1 = std::max(0.0f, py1 - pad_y) * invC;
    float ex2 = std::min((float)W, px2 + pad_x) * invC;
    float ey2 = std::min((float)H, py2 + pad_y) * invC;
    for (int gy = 0; gy < 3; ++gy) {
        float ry1 = ey1 + (ey2 - ey1) * (gy / 3.0f);
        float ry2 = ey1 + (ey2 - ey1) * ((gy + 1) / 3.0f);
        for (int gx = 0; gx < 3; ++gx) {
            int sx = flip ? (2 - gx) : gx;
            float rx1 = ex1 + (ex2 - ex1) * (sx / 3.0f);
            float rx2 = ex1 + (ex2 - ex1) * ((sx + 1) / 3.0f);
            float cell_f[C_TOT];
            ii_rect_mean(ii, Hc, Wc, rx1, ry1, rx2, ry2, cell_f);
            if (flip) mirror_44(cell_f);
            // 22 channels: 9 insens FHOG (18..26), 4 block norms (27..30), 6 Lab mean/std (31..36), 3 Sat/rg/mag (37,38,40)
            float* dst = ctx_blk + (gy * 3 + gx) * 22;
            std::memcpy(dst, cell_f + 18, 19 * sizeof(float));
            dst[19] = cell_f[37];
            dst[20] = cell_f[40];
            dst[21] = cell_f[42];
        }
    }
    l2_norm_block(ctx_blk, 198, 0.65f);

    // 3. Interior vs Exterior Ring Contrast (1.35x outer ring minus interior) = 44 dims
    float* ring_blk = out + 1782; // [1782 .. 1826)
    float in_mean[C_TOT], out_tot[C_TOT];
    float in_area = std::max(1e-4f, (cx2 - cx1) * (cy2 - cy1));
    for (int c = 0; c < C_TOT; ++c) {
        in_mean[c] = (gp[6][6][c] - gp[0][6][c] - gp[6][0][c] + gp[0][0][c]) / in_area;
    }
    float rx1 = std::max(0.0f, px1 - 0.18f * bw) * invC;
    float ry1 = std::max(0.0f, py1 - 0.18f * bh) * invC;
    float rx2 = std::min((float)W, px2 + 0.18f * bw) * invC;
    float ry2 = std::min((float)H, py2 + 0.18f * bh) * invC;
    float out_area = std::max(1e-4f, (rx2 - rx1) * (ry2 - ry1));
    ii_rect_mean(ii, Hc, Wc, rx1, ry1, rx2, ry2, out_tot);
    float ring_area = out_area - in_area;
    float mag_contrast = 0.0f;
    if (ring_area > 0.05f * in_area) {
        for (int c = 0; c < C_TOT; ++c) {
            float ring_m = (out_tot[c] * out_area - in_mean[c] * in_area) / ring_area;
            ring_blk[c] = in_mean[c] - ring_m;
        }
        mag_contrast = ring_blk[40];
    } else {
        std::memset(ring_blk, 0, C_TOT * sizeof(float));
    }
    if (flip) mirror_44(ring_blk);
    l2_norm_block(ring_blk, 44, 0.55f);

    // 4. Aspect-Ratio Modulated 4x4 Coarse Grid (16 * 18 = 288 * 2 = 576 dims)
    float* ar_blk = out + 1826; // [1826 .. 2402)
    float log_ar = std::log(std::max(0.05f, bw / bh));
    float a1 = std::tanh(1.1f * log_ar);
    float a2 = a1 * a1 - 0.35f;
    float base288[288];
    for (int gy = 0; gy < 4; ++gy) {
        float qy1 = cy1 + (cy2 - cy1) * (gy * 0.25f);
        float qy2 = cy1 + (cy2 - cy1) * ((gy + 1) * 0.25f);
        for (int gx = 0; gx < 4; ++gx) {
            int sx = flip ? (3 - gx) : gx;
            float qx1 = cx1 + (cx2 - cx1) * (sx * 0.25f);
            float qx2 = cx1 + (cx2 - cx1) * ((sx + 1) * 0.25f);
            float cf[C_TOT];
            ii_rect_mean(ii, Hc, Wc, qx1, qy1, qx2, qy2, cf);
            if (flip) mirror_44(cf);
            float* d = base288 + (gy * 4 + gx) * 18;
            // 9 insens FHOG + 3 texture/energy + 6 Lab mean/std = 18
            std::memcpy(d, cf + 18, 9 * sizeof(float));
            d[9]  = 0.25f * (cf[27] + cf[28] + cf[29] + cf[30]);
            d[10] = cf[40];
            d[11] = cf[42];
            std::memcpy(d + 12, cf + 31, 6 * sizeof(float));
        }
    }
    l2_norm_block(base288, 288, 0.55f);
    for (int i = 0; i < 288; ++i) {
        ar_blk[i] = base288[i] * a1;
        ar_blk[288 + i] = base288[i] * a2;
    }

    // 5. Box Geometry & Prior Basis = 22 dims [2402 .. 2424)
    float* geo = out + 2402;
    float rw = bw / (float)W, rh = bh / (float)H;
    float rel_area = rw * rh;
    float fcx = (px1 + 0.5f * bw) / (float)W;
    if (flip) fcx = 1.0f - fcx;
    float fcy = (py1 + 0.5f * bh) / (float)H;
    float fy1n = py1 / (float)H, fy2n = py2 / (float)H;
    float t_left  = (px1 <= 2.0f) ? 1.0f : 0.0f;
    float t_right = (px2 >= W - 2.0f) ? 1.0f : 0.0f;
    if (flip) std::swap(t_left, t_right);

    const float gs = 0.35f;
    geo[0]  = gs * 1.0f;
    geo[1]  = gs * rw;
    geo[2]  = gs * rh;
    geo[3]  = gs * std::sqrt(rel_area);
    geo[4]  = gs * rel_area;
    geo[5]  = gs * (0.3f * log_ar);
    geo[6]  = gs * a1;
    geo[7]  = gs * a2;
    geo[8]  = gs * (fcx - 0.5f);
    geo[9]  = gs * (fcy - 0.5f);
    geo[10] = gs * fy1n;
    geo[11] = gs * fy2n;
    geo[12] = gs * (fcx - 0.5f) * (fcx - 0.5f);
    geo[13] = gs * (fcy - 0.5f) * (fcy - 0.5f);
    geo[14] = gs * t_left;
    geo[15] = gs * ((py1 <= 2.0f) ? 1.0f : 0.0f);
    geo[16] = gs * t_right;
    geo[17] = gs * ((py2 >= H - 2.0f) ? 1.0f : 0.0f);
    geo[18] = gs * (std::log(std::sqrt(bw * bh)) * 0.2f);
    geo[19] = gs * ((float)W / (float)H - 1.2f);
    geo[20] = gs * ((top_L - bot_L) * (1.0f / 12.0f));
    geo[21] = gs * mag_contrast;
}

// Fast Dense Multi-Scale Patch Descriptors on stride-4 grid:
// sift64: two scales (r=6, r=12) of 2x2x8 RootSIFT (64 dims)
// col36:  two scales (r=6, r=14) of 2x2x4 (L,a,b,S) + 4 local std/tex (36 dims)
void extract_dense_patches_impl(
    const uint8_t* rgb, int H, int W, int stride,
    float* out_sift64, float* out_col36, int& GH, int& GW
) {
    std::call_once(g_feat_lut_flag, init_feat_luts);
    GH = (H + stride - 1) / stride;
    GW = (W + stride - 1) / stride;

    // Build 12-channel pixel integral image: 8 unsigned gradient orientations + (L, a, b, S)
    // plus 4-channel (L^2, a^2, b^2, lap) -> 16 channels total!
    constexpr int PC = 16;
    int IW = W + 1;
    std::vector<float> pii((H + 1) * IW * PC, 0.0f);
    float row_acc[PC];
    const float rad_to_8 = 8.0f / 3.14159265358979323846f;

    for (int y = 0; y < H; ++y) {
        std::memset(row_acc, 0, sizeof(row_acc));
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            const uint8_t* p = rgb + (y * W + x) * 3;
            uint8_t ru = p[0], gu = p[1], bu = p[2];
            float r = ru, g = gu, b = bu;

            float rl = g_lin_lut[ru], gl = g_lin_lut[gu], bl = g_lin_lut[bu];
            float X = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) * (1.0f / 0.95047f);
            float Y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
            float Z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) * (1.0f / 1.08883f);
            float fx_l = cbrt_lab(X), fy_l = cbrt_lab(Y), fz_l = cbrt_lab(Z);
            float L = (1.16f * fy_l - 0.16f);
            float A = (5.0f * (fx_l - fy_l)) * 0.5f + 0.5f;
            float Bv = (2.0f * (fy_l - fz_l)) * 0.5f + 0.5f;
            float mx = std::max({r, g, b}), mn = std::min({r, g, b});
            float sat = (mx > 1e-3f) ? ((mx - mn) / mx) : 0.0f;

            float best_m2 = -1.0f, gx = 0.0f, gy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float dx = (float)rgb[(y * W + xp) * 3 + c] - (float)rgb[(y * W + xm) * 3 + c];
                float dy = (float)rgb[(yp * W + x) * 3 + c] - (float)rgb[(ym * W + x) * 3 + c];
                float m2 = dx * dx + dy * dy;
                if (m2 > best_m2) { best_m2 = m2; gx = dx; gy = dy; }
            }
            float mag = std::sqrt(std::max(0.0f, best_m2));

            float pf[PC] = {0};
            if (mag > 1e-4f) {
                // Unsigned angle in [0, pi): map (gy < 0) to (-gx, -gy)
                float ugx = (gy >= 0.0f) ? gx : -gx;
                float ugy = std::fabs(gy);
                float ang = std::atan2(ugy, ugx); // [0, pi]
                float fb = ang * rad_to_8 - 0.5f;
                int b0 = (int)std::floor(fb);
                float wb1 = fb - b0, wb0 = 1.0f - wb1;
                b0 = (b0 + 8) % 8;
                int b1 = (b0 + 1) % 8;
                pf[b0] = mag * wb0;
                pf[b1] = mag * wb1;
            }
            const uint8_t* pu = rgb + (ym * W + x) * 3;
            const uint8_t* pd = rgb + (yp * W + x) * 3;
            const uint8_t* pl = rgb + (y * W + xm) * 3;
            const uint8_t* pr = rgb + (y * W + xp) * 3;
            float ic = (r + g + b) * (1.0f / 3.0f);
            float inbr = ((pu[0]+pu[1]+pu[2]) + (pd[0]+pd[1]+pd[2]) + (pl[0]+pl[1]+pl[2]) + (pr[0]+pr[1]+pr[2])) * (1.0f / 12.0f);

            pf[8]  = L; pf[9] = A; pf[10] = Bv; pf[11] = sat;
            pf[12] = L * L; pf[13] = A * A; pf[14] = Bv * Bv;
            pf[15] = std::fabs(ic - inbr) * (1.0f / 40.0f);

            float* dst = pii.data() + ((y + 1) * IW + (x + 1)) * PC;
            const float* up = pii.data() + (y * IW + (x + 1)) * PC;
            for (int c = 0; c < PC; ++c) {
                row_acc[c] += pf[c];
                dst[c] = up[c] + row_acc[c];
            }
        }
    }

    auto rect_pc = [&](int x1, int y1, int x2, int y2, int c_off, int c_len, float* dst, bool mean_norm) {
        x1 = std::max(0, std::min(W, x1));
        x2 = std::max(0, std::min(W, x2));
        y1 = std::max(0, std::min(H, y1));
        y2 = std::max(0, std::min(H, y2));
        int area = std::max(1, (x2 - x1) * (y2 - y1));
        float inv = mean_norm ? (1.0f / (float)area) : 1.0f;
        const float* p00 = pii.data() + (y1 * IW + x1) * PC + c_off;
        const float* p01 = pii.data() + (y1 * IW + x2) * PC + c_off;
        const float* p10 = pii.data() + (y2 * IW + x1) * PC + c_off;
        const float* p11 = pii.data() + (y2 * IW + x2) * PC + c_off;
        for (int c = 0; c < c_len; ++c) {
            dst[c] = std::max(0.0f, (p11[c] - p01[c] - p10[c] + p00[c]) * inv);
        }
    };

    for (int gy = 0; gy < GH; ++gy) {
        int yc = std::min(H - 1, gy * stride + stride / 2);
        for (int gx = 0; gx < GW; ++gx) {
            int xc = std::min(W - 1, gx * stride + stride / 2);
            int idx = gy * GW + gx;
            float* sf = out_sift64 + idx * 64;
            float* cf = out_col36 + idx * 36;

            // Scale 1: r = 6, Scale 2: r = 12 for RootSIFT
            const int radii_s[2] = {6, 12};
            for (int si = 0; si < 2; ++si) {
                int r = radii_s[si];
                float* blk = sf + si * 32;
                rect_pc(xc - r, yc - r, xc,     yc,     0, 8, blk + 0,  false);
                rect_pc(xc,     yc - r, xc + r, yc,     0, 8, blk + 8,  false);
                rect_pc(xc - r, yc,     xc,     yc + r, 0, 8, blk + 16, false);
                rect_pc(xc,     yc,     xc + r, yc + r, 0, 8, blk + 24, false);
                float l1 = 1e-4f;
                for (int k = 0; k < 32; ++k) l1 += blk[k];
                float inv = 1.0f / l1;
                for (int k = 0; k < 32; ++k) blk[k] = std::sqrt(blk[k] * inv);
            }

            // Scale 1: r = 6, Scale 2: r = 14 for Color-Texture
            const int radii_c[2] = {6, 14};
            for (int si = 0; si < 2; ++si) {
                int r = radii_c[si];
                float* blk = cf + si * 16;
                rect_pc(xc - r, yc - r, xc,     yc,     8, 4, blk + 0,  true);
                rect_pc(xc,     yc - r, xc + r, yc,     8, 4, blk + 4,  true);
                rect_pc(xc - r, yc,     xc,     yc + r, 8, 4, blk + 8,  true);
                rect_pc(xc,     yc,     xc + r, yc + r, 8, 4, blk + 12, true);
            }
            float m1[4], m2[4];
            rect_pc(xc - 10, yc - 10, xc + 10, yc + 10, 8,  4, m1, true);
            rect_pc(xc - 10, yc - 10, xc + 10, yc + 10, 12, 4, m2, true);
            cf[32] = std::sqrt(std::max(0.0f, m2[0] - m1[0] * m1[0])) * 2.5f;
            cf[33] = std::sqrt(std::max(0.0f, m2[1] - m1[1] * m1[1])) * 3.0f;
            cf[34] = std::sqrt(std::max(0.0f, m2[2] - m1[2] * m1[2])) * 3.0f;
            cf[35] = m2[3];
        }
    }
}

// Integral Spatial-Pyramid Fisher Vector Pooler:
// Given whitened descriptors Z [GH*GW, D], diagonal GMM (weights[K], means[K,D], inv_std[K,D], log_norm[K]):
// Computes top-2 soft assignment per grid cell, builds cell-8 integral Fisher table, and pools:
// 1. Whole-box (1x1) 0th + 1st + 2nd order Fisher Vector: K*(1 + 2*D) dims
// 2. 1x3 Vertical Strips (Top/Mid/Bot) 1st-order Fisher Vector on first D_sp dims: 3 * K * D_sp dims
// 3. Exterior Context Ring (1.5x box \ box) 1st-order Fisher Vector on first D_ctx dims: K * D_ctx dims
// Also outputs global whole-image (1x1 + 1x3 + 2x2) full Fisher Vector: 8 * K * (1 + 2*D) dims!
void pool_integral_fisher_impl(
    const float* Z, int GH, int GW, int stride, int H, int W,
    int K, int D, int D_sp, int D_ctx,
    const float* weights, const float* means, const float* inv_std, const float* log_norm,
    const float* boxes, int n_boxes,
    float* out_box_fv, float* out_img_fv
) {
    const int F_FULL = K * (1 + 2 * D);
    const int F_SP   = K * D_sp;
    const int F_CTX  = K * D_ctx;
    const int BOX_DIM = F_FULL + 3 * F_SP + F_CTX;

    // Pool on 8-pixel cell grid (2x2 of stride-4 points when stride=4)
    const int PCELL = 8;
    int PH = (H + PCELL - 1) / PCELL;
    int PW = (W + PCELL - 1) / PCELL;
    int PIW = PW + 1;

    std::vector<float> fii((PH + 1) * PIW * F_FULL, 0.0f);
    std::vector<float> inv_sqrt_w(K), inv_sqrt_2w(K);
    for (int k = 0; k < K; ++k) {
        float w = std::max(1e-6f, weights[k]);
        inv_sqrt_w[k]  = 1.0f / std::sqrt(w);
        inv_sqrt_2w[k] = 1.0f / std::sqrt(2.0f * w);
    }

    const float SQRT_half_inv = 0.70710678f;
    // Accumulate sparse top-3 GMM posteriors into (py+1, px+1) slots of fii first
    std::vector<float> log_p(K);
    for (int gy = 0; gy < GH; ++gy) {
        int py = std::min(PH - 1, (gy * stride + stride / 2) / PCELL);
        for (int gx = 0; gx < GW; ++gx) {
            int px = std::min(PW - 1, (gx * stride + stride / 2) / PCELL);
            const float* z = Z + (gy * GW + gx) * D;

            int b0 = 0, b1 = 1, b2 = 2;
            float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
            for (int k = 0; k < K; ++k) {
                const float* mu = means + k * D;
                const float* is = inv_std + k * D;
                float dist2 = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float df = (z[d] - mu[d]) * is[d];
                    dist2 += df * df;
                }
                float lp = log_norm[k] - 0.5f * dist2;
                if (lp > v0) {
                    v2 = v1; b2 = b1;
                    v1 = v0; b1 = b0;
                    v0 = lp; b0 = k;
                } else if (lp > v1) {
                    v2 = v1; b2 = b1;
                    v1 = lp; b1 = k;
                } else if (lp > v2) {
                    v2 = lp; b2 = k;
                }
            }
            float e0 = 1.0f;
            float e1 = std::exp(std::max(-30.0f, v1 - v0));
            float e2 = std::exp(std::max(-30.0f, v2 - v0));
            float inv_s = 1.0f / (e0 + e1 + e2);
            int top_k[3] = {b0, b1, b2};
            float gam[3] = {e0 * inv_s, e1 * inv_s, e2 * inv_s};

            float* cell_dst = fii.data() + ((py + 1) * PIW + (px + 1)) * F_FULL;
            for (int ti = 0; ti < 3; ++ti) {
                float g = gam[ti];
                if (g < 1e-3f) continue;
                int k = top_k[ti];
                const float* mu = means + k * D;
                const float* is = inv_std + k * D;
                float g_w1 = g * inv_sqrt_w[k];
                float g_w2 = g * inv_sqrt_2w[k];
                // Layout: [0..K): 0th order; [K .. K+K*D): 1st order (k*D + d); [K+K*D .. F_FULL): 2nd order (k*D + d)
                cell_dst[k] += (g - weights[k]) * inv_sqrt_w[k];
                float* d1 = cell_dst + K + k * D;
                float* d2 = cell_dst + K + K * D + k * D;
                for (int d = 0; d < D; ++d) {
                    float u = (z[d] - mu[d]) * is[d];
                    d1[d] += g_w1 * u;
                    d2[d] += g_w2 * (u * u - 1.0f);
                }
            }
        }
    }

    // 2D prefix sum over (PH+1) x (PW+1) x F_FULL
    for (int py = 1; py <= PH; ++py) {
        for (int px = 1; px <= PW; ++px) {
            float* cur = fii.data() + (py * PIW + px) * F_FULL;
            const float* lft = fii.data() + (py * PIW + (px - 1)) * F_FULL;
            for (int f = 0; f < F_FULL; ++f) cur[f] += lft[f];
        }
        for (int px = 1; px <= PW; ++px) {
            float* cur = fii.data() + (py * PIW + px) * F_FULL;
            const float* up  = fii.data() + ((py - 1) * PIW + px) * F_FULL;
            for (int f = 0; f < F_FULL; ++f) cur[f] += up[f];
        }
    }

    auto query_full = [&](int x1, int y1, int x2, int y2, float* dst) {
        x1 = std::max(0, std::min(PW, x1));
        x2 = std::max(0, std::min(PW, x2));
        y1 = std::max(0, std::min(PH, y1));
        y2 = std::max(0, std::min(PH, y2));
        if (x2 <= x1 || y2 <= y1) {
            std::memset(dst, 0, F_FULL * sizeof(float));
            return;
        }
        const float* p00 = fii.data() + (y1 * PIW + x1) * F_FULL;
        const float* p01 = fii.data() + (y1 * PIW + x2) * F_FULL;
        const float* p10 = fii.data() + (y2 * PIW + x1) * F_FULL;
        const float* p11 = fii.data() + (y2 * PIW + x2) * F_FULL;
        for (int f = 0; f < F_FULL; ++f) {
            dst[f] = p11[f] - p01[f] - p10[f] + p00[f];
        }
    };

    auto query_sub1st = [&](int x1, int y1, int x2, int y2, int d_sub, float* dst) {
        x1 = std::max(0, std::min(PW, x1));
        x2 = std::max(0, std::min(PW, x2));
        y1 = std::max(0, std::min(PH, y1));
        y2 = std::max(0, std::min(PH, y2));
        if (x2 <= x1 || y2 <= y1) {
            std::memset(dst, 0, K * d_sub * sizeof(float));
            return;
        }
        const float* p00 = fii.data() + (y1 * PIW + x1) * F_FULL + K;
        const float* p01 = fii.data() + (y1 * PIW + x2) * F_FULL + K;
        const float* p10 = fii.data() + (y2 * PIW + x1) * F_FULL + K;
        const float* p11 = fii.data() + (y2 * PIW + x2) * F_FULL + K;
        for (int k = 0; k < K; ++k) {
            int src_off = k * D;
            float* d_out = dst + k * d_sub;
            for (int d = 0; d < d_sub; ++d) {
                int idx = src_off + d;
                d_out[d] = p11[idx] - p01[idx] - p10[idx] + p00[idx];
            }
        }
    };

    // Global image Spatial Pyramid (1x1 + 1x3 + 2x2 = 8 regions * F_FULL)
    if (out_img_fv != nullptr) {
        query_full(0, 0, PW, PH, out_img_fv);
        power_l2_norm(out_img_fv, F_FULL, 1.0f);
        for (int s = 0; s < 3; ++s) {
            int y1 = (PH * s) / 3, y2 = (PH * (s + 1)) / 3;
            float* reg = out_img_fv + (1 + s) * F_FULL;
            query_full(0, y1, PW, std::max(y1 + 1, y2), reg);
            power_l2_norm(reg, F_FULL, 0.6f);
        }
        int qidx = 4;
        for (int qy = 0; qy < 2; ++qy) {
            int y1 = (PH * qy) / 2, y2 = (PH * (qy + 1)) / 2;
            for (int qx = 0; qx < 2; ++qx) {
                int x1 = (PW * qx) / 2, x2 = (PW * (qx + 1)) / 2;
                float* reg = out_img_fv + (qidx++) * F_FULL;
                query_full(x1, y1, std::max(x1 + 1, x2), std::max(y1 + 1, y2), reg);
                power_l2_norm(reg, F_FULL, 0.5f);
            }
        }
    }

    // Per-box pooling
    const float invP = 1.0f / (float)PCELL;
    std::vector<float> tmp_in(F_CTX), tmp_out(F_CTX);

    for (int i = 0; i < n_boxes; ++i) {
        float bx1 = boxes[4 * i + 0] - 1.0f;
        float by1 = boxes[4 * i + 1] - 1.0f;
        float bx2 = boxes[4 * i + 2];
        float by2 = boxes[4 * i + 3];
        float bw = std::max(1.0f, bx2 - bx1);
        float bh = std::max(1.0f, by2 - by1);

        int ix1 = std::max(0, std::min(PW - 1, (int)std::floor(bx1 * invP)));
        int iy1 = std::max(0, std::min(PH - 1, (int)std::floor(by1 * invP)));
        int ix2 = std::max(ix1 + 1, std::min(PW, (int)std::ceil(bx2 * invP)));
        int iy2 = std::max(iy1 + 1, std::min(PH, (int)std::ceil(by2 * invP)));

        float* dst = out_box_fv + (size_t)i * BOX_DIM;

        // 1. Whole-box 1x1 full FV
        query_full(ix1, iy1, ix2, iy2, dst);
        power_l2_norm(dst, F_FULL, 1.0f);

        // 2. 1x3 Vertical Strips (Top, Mid, Bot)
        if (D_sp > 0) {
            float* sp_dst = dst + F_FULL;
            for (int s = 0; s < 3; ++s) {
                float sy1f = by1 + bh * (s / 3.0f);
                float sy2f = by1 + bh * ((s + 1) / 3.0f);
                int sy1 = std::max(0, std::min(PH - 1, (int)std::floor(sy1f * invP)));
                int sy2 = std::max(sy1 + 1, std::min(PH, (int)std::ceil(sy2f * invP)));
                float* strip = sp_dst + s * F_SP;
                query_sub1st(ix1, sy1, ix2, sy2, D_sp, strip);
                power_l2_norm(strip, F_SP, 0.55f);
            }
        }

        // 3. Exterior Context Ring (1.5x box \ box)
        if (D_ctx > 0) {
            float* ctx_dst = dst + F_FULL + 3 * F_SP;
            int ox1 = std::max(0, (int)std::floor((bx1 - 0.25f * bw) * invP));
            int oy1 = std::max(0, (int)std::floor((by1 - 0.25f * bh) * invP));
            int ox2 = std::min(PW, (int)std::ceil((bx2 + 0.25f * bw) * invP));
            int oy2 = std::min(PH, (int)std::ceil((by2 + 0.25f * bh) * invP));
            query_sub1st(ix1, iy1, ix2, iy2, D_ctx, tmp_in.data());
            query_sub1st(ox1, oy1, ox2, oy2, D_ctx, tmp_out.data());
            for (int f = 0; f < F_CTX; ++f) ctx_dst[f] = tmp_out[f] - tmp_in[f];
            power_l2_norm(ctx_dst, F_CTX, 0.50f);
        }
    }
}

} // namespace

extern "C" {

int get_template_dim() {
    return TEMPLATE_DIM;
}

// Extract 2424-dim canonical templates for n_boxes on rgb [H, W, 3].
// If also_flip == 1, out_feats_flip [n_boxes, 2424] receives the horizontally-mirrored features from the SAME integral map!
void extract_box_templates(
    const uint8_t* rgb, int H, int W,
    const float* boxes, int n_boxes,
    float* out_feats, int also_flip, float* out_feats_flip
) {
    int Hc = 0, Wc = 0;
    std::vector<float> ii;
    build_cell_integral(rgb, H, W, Hc, Wc, ii);

    for (int i = 0; i < n_boxes; ++i) {
        float x1 = boxes[4 * i + 0];
        float y1 = boxes[4 * i + 1];
        float x2 = boxes[4 * i + 2];
        float y2 = boxes[4 * i + 3];
        pool_one_box_template(ii.data(), Hc, Wc, H, W, x1, y1, x2, y2, 0, out_feats + (size_t)i * TEMPLATE_DIM);
        if (also_flip && out_feats_flip != nullptr) {
            pool_one_box_template(ii.data(), Hc, Wc, H, W, x1, y1, x2, y2, 1, out_feats_flip + (size_t)i * TEMPLATE_DIM);
        }
    }
}

void extract_dense_patches(
    const uint8_t* rgb, int H, int W, int stride,
    float* out_sift64, float* out_col36, int* out_gh, int* out_gw
) {
    int gh = 0, gw = 0;
    extract_dense_patches_impl(rgb, H, W, stride, out_sift64, out_col36, gh, gw);
    *out_gh = gh;
    *out_gw = gw;
}

void pool_integral_fisher(
    const float* Z, int GH, int GW, int stride, int H, int W,
    int K, int D, int D_sp, int D_ctx,
    const float* weights, const float* means, const float* inv_std, const float* log_norm,
    const float* boxes, int n_boxes,
    float* out_box_fv, float* out_img_fv
) {
    pool_integral_fisher_impl(
        Z, GH, GW, stride, H, W, K, D, D_sp, D_ctx,
        weights, means, inv_std, log_norm,
        boxes, n_boxes, out_box_fv, out_img_fv
    );
}

}
