#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <queue>
#include <vector>

namespace {

float g_srgb_lin_lut[256];
std::once_flag g_lut_flag;

void init_luts() {
    for (int i = 0; i < 256; ++i) {
        float u = i / 255.0f;
        g_srgb_lin_lut[i] = (u > 0.04045f) ? std::pow((u + 0.055f) / 1.055f, 2.4f) : (u / 12.92f);
    }
}

inline float fast_cbrt_lab(float t) {
    return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + (16.0f / 116.0f));
}

struct DSU {
    std::vector<int> parent;
    std::vector<int> sz;
    std::vector<float> internal_diff;

    void init(int n) {
        parent.resize(n);
        sz.assign(n, 1);
        internal_diff.assign(n, 0.0f);
        for (int i = 0; i < n; ++i) parent[i] = i;
    }
    inline int find(int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            int nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        return r;
    }
};

// Bilinear resize RGB uint8
void resize_rgb(const uint8_t* src, int H, int W, uint8_t* dst, int Hd, int Wd) {
    if (H == Hd && W == Wd) {
        std::memcpy(dst, src, H * W * 3);
        return;
    }
    float sy = (float)H / (float)Hd;
    float sx = (float)W / (float)Wd;
    for (int y = 0; y < Hd; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = std::max(0, std::min(H - 1, (int)std::floor(fy)));
        int y1 = std::min(H - 1, y0 + 1);
        float wy = std::max(0.0f, fy - y0);
        for (int x = 0; x < Wd; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = std::max(0, std::min(W - 1, (int)std::floor(fx)));
            int x1 = std::min(W - 1, x0 + 1);
            float wx = std::max(0.0f, fx - x0);
            const uint8_t* p00 = src + (y0 * W + x0) * 3;
            const uint8_t* p01 = src + (y0 * W + x1) * 3;
            const uint8_t* p10 = src + (y1 * W + x0) * 3;
            const uint8_t* p11 = src + (y1 * W + x1) * 3;
            float w00 = (1.0f - wy) * (1.0f - wx);
            float w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx);
            float w11 = wy * wx;
            uint8_t* out = dst + (y * Wd + x) * 3;
            for (int c = 0; c < 3; ++c) {
                out[c] = (uint8_t)(w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c] + 0.5f);
            }
        }
    }
}

void gaussian_blur_3ch(const uint8_t* src, float* dst, int H, int W) {
    const float k[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
    std::vector<float> tmp(H * W * 3);
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = src + y * W * 3;
        float* trow = tmp.data() + y * W * 3;
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - 2), x1 = std::max(0, x - 1), x2 = x;
            int x3 = std::min(W - 1, x + 1), x4 = std::min(W - 1, x + 2);
            for (int c = 0; c < 3; ++c) {
                trow[3 * x + c] = k[0] * row[3 * x0 + c] + k[1] * row[3 * x1 + c]
                                + k[2] * row[3 * x2 + c] + k[3] * row[3 * x3 + c] + k[4] * row[3 * x4 + c];
            }
        }
    }
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - 2), y1 = std::max(0, y - 1), y2 = y;
        int y3 = std::min(H - 1, y + 1), y4 = std::min(H - 1, y + 2);
        const float* r0 = tmp.data() + y0 * W * 3;
        const float* r1 = tmp.data() + y1 * W * 3;
        const float* r2 = tmp.data() + y2 * W * 3;
        const float* r3 = tmp.data() + y3 * W * 3;
        const float* r4 = tmp.data() + y4 * W * 3;
        float* drow = dst + y * W * 3;
        for (int i = 0; i < W * 3; ++i) {
            drow[i] = k[0] * r0[i] + k[1] * r1[i] + k[2] * r2[i] + k[3] * r3[i] + k[4] * r4[i];
        }
    }
}

void convert_colorspace(const uint8_t* rgb, uint8_t* out, int N, int mode) {
    std::call_once(g_lut_flag, init_luts);
    for (int i = 0; i < N; ++i) {
        uint8_t ru = rgb[3 * i + 0], gu = rgb[3 * i + 1], bu = rgb[3 * i + 2];
        float r = ru, g = gu, b = bu;
        float c0 = 0, c1 = 0, c2 = 0;
        if (mode == 0) { // HSV
            float mx = std::max({r, g, b});
            float mn = std::min({r, g, b});
            float df = mx - mn;
            float h = 0.0f;
            if (df > 1e-4f) {
                if (mx == r) {
                    h = (g - b) / df;
                    if (h < 0.0f) h += 6.0f;
                } else if (mx == g) {
                    h = (b - r) / df + 2.0f;
                } else {
                    h = (r - g) / df + 4.0f;
                }
            }
            c0 = h * (255.0f / 6.0f);
            c1 = (mx > 1e-4f) ? (df / mx) * 255.0f : 0.0f;
            c2 = mx;
        } else if (mode == 1) { // CIE Lab via fast LUT
            float rl = g_srgb_lin_lut[ru], gl = g_srgb_lin_lut[gu], bl = g_srgb_lin_lut[bu];
            float X = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) * (1.0f / 0.95047f);
            float Y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
            float Z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) * (1.0f / 1.08883f);
            float fx = fast_cbrt_lab(X), fy = fast_cbrt_lab(Y), fz = fast_cbrt_lab(Z);
            c0 = (116.0f * fy - 16.0f) * (255.0f / 100.0f);
            c1 = 500.0f * (fx - fy) + 128.0f;
            c2 = 200.0f * (fy - fz) + 128.0f;
        } else if (mode == 2) { // rgI
            float inv = 1.0f / (r + g + b + 1.0f);
            c0 = 255.0f * r * inv;
            c1 = 255.0f * g * inv;
            c2 = (r + g + b) * (1.0f / 3.0f);
        } else { // Opponent
            c0 = (r + g + b) * (1.0f / 3.0f);
            c1 = (r - g + 255.0f) * 0.5f;
            c2 = (r + g - 2.0f * b + 510.0f) * 0.25f;
        }
        out[3 * i + 0] = (uint8_t)std::min(std::max((int)(c0 + 0.5f), 0), 255);
        out[3 * i + 1] = (uint8_t)std::min(std::max((int)(c1 + 0.5f), 0), 255);
        out[3 * i + 2] = (uint8_t)std::min(std::max((int)(c2 + 0.5f), 0), 255);
    }
}

// Fast 0..7 orientation bin for (gx, |gy|) in [0, pi] without atan2!
inline int fast_orient8(float gx, float agy) {
    // tan(pi/8)=0.41421356, tan(2pi/8)=1.0, tan(3pi/8)=2.41421356
    float ax = std::fabs(gx);
    int b;
    if (agy <= 0.41421356f * ax) b = 0;
    else if (agy <= ax) b = 1;
    else if (agy <= 2.41421356f * ax) b = 2;
    else b = 3;
    return (gx >= 0.0f) ? b : (7 - b);
}

struct Edge {
    int a, b;
    float w;
};

int felzenszwalb_segment(const float* smooth_img, int H, int W, float k_thr, int min_size, std::vector<int>& labels) {
    int N = H * W;
    std::vector<Edge> edges;
    edges.reserve(N * 4);
    const int NBINS = 1024;
    const float scale = (NBINS - 1) / 445.0f;
    int counts[NBINS] = {0};

    auto add_edge = [&](int p1, int p2) {
        const float* c1 = smooth_img + 3 * p1;
        const float* c2 = smooth_img + 3 * p2;
        float d0 = c1[0] - c2[0], d1 = c1[1] - c2[1], d2 = c1[2] - c2[2];
        float w = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        edges.push_back({p1, p2, w});
        int bin = std::min((int)(w * scale), NBINS - 1);
        counts[bin]++;
    };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int p = y * W + x;
            if (x + 1 < W) add_edge(p, p + 1);
            if (y + 1 < H) add_edge(p, p + W);
            if (x + 1 < W && y + 1 < H) add_edge(p, p + W + 1);
            if (x + 1 < W && y - 1 >= 0) add_edge(p, p - W + 1);
        }
    }

    int E = (int)edges.size();
    int offsets[NBINS + 1];
    offsets[0] = 0;
    for (int b = 0; b < NBINS; ++b) offsets[b + 1] = offsets[b] + counts[b];
    std::vector<Edge> sorted_edges(E);
    for (int i = 0; i < E; ++i) {
        int bin = std::min((int)(edges[i].w * scale), NBINS - 1);
        sorted_edges[offsets[bin]++] = edges[i];
    }

    DSU dsu;
    dsu.init(N);
    for (int i = 0; i < E; ++i) {
        int a = dsu.find(sorted_edges[i].a);
        int b = dsu.find(sorted_edges[i].b);
        if (a != b) {
            float w = sorted_edges[i].w;
            float ma = dsu.internal_diff[a] + k_thr / dsu.sz[a];
            float mb = dsu.internal_diff[b] + k_thr / dsu.sz[b];
            if (w <= std::min(ma, mb)) {
                if (dsu.sz[a] < dsu.sz[b]) std::swap(a, b);
                dsu.parent[b] = a;
                dsu.sz[a] += dsu.sz[b];
                dsu.internal_diff[a] = std::max({dsu.internal_diff[a], dsu.internal_diff[b], w});
            }
        }
    }
    for (int i = 0; i < E; ++i) {
        int a = dsu.find(sorted_edges[i].a);
        int b = dsu.find(sorted_edges[i].b);
        if (a != b && (dsu.sz[a] < min_size || dsu.sz[b] < min_size)) {
            if (dsu.sz[a] < dsu.sz[b]) std::swap(a, b);
            dsu.parent[b] = a;
            dsu.sz[a] += dsu.sz[b];
        }
    }

    labels.resize(N);
    std::vector<int> remap(N, -1);
    int num_comp = 0;
    for (int i = 0; i < N; ++i) {
        int r = dsu.find(i);
        if (remap[r] == -1) remap[r] = num_comp++;
        labels[i] = remap[r];
    }
    return num_comp;
}

struct CandBox {
    float x1, y1, x2, y2;
    float priority;
};

struct Region {
    int x1, y1, x2, y2;
    int area;
    bool alive;
    float chist[75];
    float thist[24];
    std::vector<int> nbrs;
};

struct MergeItem {
    float sim;
    int i, j;
    bool operator<(const MergeItem& o) const { return sim < o.sim; }
};

inline float compute_sim(const Region& a, const Region& b, float inv_img_area, int strat_mask) {
    float sim = 0.0f;
    if (strat_mask & 1) {
        float sc = 0.0f;
        for (int k = 0; k < 75; ++k) sc += std::min(a.chist[k], b.chist[k]);
        sim += sc;
    }
    if (strat_mask & 2) {
        float st = 0.0f;
        for (int k = 0; k < 24; ++k) st += std::min(a.thist[k], b.thist[k]);
        sim += st;
    }
    if (strat_mask & 4) {
        sim += 1.0f - (float)(a.area + b.area) * inv_img_area;
    }
    if (strat_mask & 8) {
        int ux1 = std::min(a.x1, b.x1), uy1 = std::min(a.y1, b.y1);
        int ux2 = std::max(a.x2, b.x2), uy2 = std::max(a.y2, b.y2);
        int bba = (ux2 - ux1 + 1) * (uy2 - uy1 + 1);
        sim += 1.0f - (float)(bba - a.area - b.area) * inv_img_area;
    }
    return sim;
}

inline uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

void run_ss_hierarchy(
    const std::vector<Region>& base_regions,
    int Hs, int Ws, float sx_back, float sy_back, int Horig, int Worig,
    int strat_mask,
    uint32_t& rng,
    std::vector<CandBox>& out_boxes
) {
    int R0 = (int)base_regions.size();
    if (R0 == 0) return;
    std::vector<Region> regs = base_regions;
    regs.reserve(2 * R0);
    float inv_area = 1.0f / (float)(Hs * Ws);

    auto push_mapped = [&](int x1, int y1, int x2, int y2, float rank_val) {
        float ox1 = std::max(1.0f, std::min((float)Worig, std::floor(x1 * sx_back) + 1.0f));
        float oy1 = std::max(1.0f, std::min((float)Horig, std::floor(y1 * sy_back) + 1.0f));
        float ox2 = std::max(1.0f, std::min((float)Worig, std::ceil((x2 + 1) * sx_back)));
        float oy2 = std::max(1.0f, std::min((float)Horig, std::ceil((y2 + 1) * sy_back)));
        if (ox2 - ox1 + 1.0f >= 8.0f && oy2 - oy1 + 1.0f >= 8.0f) {
            float u = 0.5f + (xorshift32(rng) & 0xFFFF) / 65535.0f;
            out_boxes.push_back({ox1, oy1, ox2, oy2, rank_val * u});
        }
    };

    for (int i = 0; i < R0; ++i) {
        push_mapped(regs[i].x1, regs[i].y1, regs[i].x2, regs[i].y2, (float)R0);
    }

    std::priority_queue<MergeItem> pq;
    for (int i = 0; i < R0; ++i) {
        for (int j : regs[i].nbrs) {
            if (i < j) pq.push({compute_sim(regs[i], regs[j], inv_area, strat_mask), i, j});
        }
    }

    int step = 0;
    while (!pq.empty()) {
        MergeItem top = pq.top();
        pq.pop();
        if (!regs[top.i].alive || !regs[top.j].alive) continue;

        int i = top.i, j = top.j;
        regs[i].alive = false;
        regs[j].alive = false;

        Region nr;
        nr.x1 = std::min(regs[i].x1, regs[j].x1);
        nr.y1 = std::min(regs[i].y1, regs[j].y1);
        nr.x2 = std::max(regs[i].x2, regs[j].x2);
        nr.y2 = std::max(regs[i].y2, regs[j].y2);
        nr.area = regs[i].area + regs[j].area;
        nr.alive = true;

        float wi = (float)regs[i].area / (float)nr.area;
        float wj = (float)regs[j].area / (float)nr.area;
        for (int k = 0; k < 75; ++k) nr.chist[k] = wi * regs[i].chist[k] + wj * regs[j].chist[k];
        for (int k = 0; k < 24; ++k) nr.thist[k] = wi * regs[i].thist[k] + wj * regs[j].thist[k];

        nr.nbrs.reserve(regs[i].nbrs.size() + regs[j].nbrs.size());
        for (int nb : regs[i].nbrs) if (nb != j && regs[nb].alive) nr.nbrs.push_back(nb);
        for (int nb : regs[j].nbrs) if (nb != i && regs[nb].alive) nr.nbrs.push_back(nb);
        std::sort(nr.nbrs.begin(), nr.nbrs.end());
        nr.nbrs.erase(std::unique(nr.nbrs.begin(), nr.nbrs.end()), nr.nbrs.end());

        int t = (int)regs.size();
        regs.push_back(std::move(nr));

        for (int nb : regs[t].nbrs) {
            regs[nb].nbrs.push_back(t);
            pq.push({compute_sim(regs[t], regs[nb], inv_area, strat_mask), t, nb});
        }

        step++;
        int rank_from_top = std::max(1, R0 - step);
        if (!(regs[t].x2 - regs[t].x1 + 1 == Ws && regs[t].y2 - regs[t].y1 + 1 == Hs)) {
            push_mapped(regs[t].x1, regs[t].y1, regs[t].x2, regs[t].y2, (float)rank_from_top);
        }
    }
}

void add_edge_contour_windows(const uint8_t* rgb, int H, int W, std::vector<CandBox>& out_boxes) {
    int IW = W + 1;
    std::vector<float> i_mag((H + 1) * IW, 0.0f);
    std::vector<float> i_gx((H + 1) * IW, 0.0f);
    std::vector<float> i_gy((H + 1) * IW, 0.0f);

    for (int y = 0; y < H; ++y) {
        float r_mag = 0, r_gx = 0, r_gy = 0;
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            float max_m2 = 0, best_ax = 0, best_ay = 0;
            for (int c = 0; c < 3; ++c) {
                float gx = (float)rgb[(y * W + xp) * 3 + c] - (float)rgb[(y * W + xm) * 3 + c];
                float gy = (float)rgb[(yp * W + x) * 3 + c] - (float)rgb[(ym * W + x) * 3 + c];
                float m2 = gx * gx + gy * gy;
                if (m2 > max_m2) {
                    max_m2 = m2;
                    best_ax = std::fabs(gx);
                    best_ay = std::fabs(gy);
                }
            }
            r_mag += std::sqrt(max_m2);
            r_gx += best_ax;
            r_gy += best_ay;
            i_mag[(y + 1) * IW + (x + 1)] = i_mag[y * IW + (x + 1)] + r_mag;
            i_gx[(y + 1) * IW + (x + 1)] = i_gx[y * IW + (x + 1)] + r_gx;
            i_gy[(y + 1) * IW + (x + 1)] = i_gy[y * IW + (x + 1)] + r_gy;
        }
    }

    auto rect_sum = [&](const std::vector<float>& ii, int x1, int y1, int x2, int y2) -> float {
        x1 = std::max(0, std::min(W, x1));
        x2 = std::max(0, std::min(W, x2));
        y1 = std::max(0, std::min(H, y1));
        y2 = std::max(0, std::min(H, y2));
        if (x2 <= x1 || y2 <= y1) return 0.0f;
        return ii[y2 * IW + x2] - ii[y1 * IW + x2] - ii[y2 * IW + x1] + ii[y1 * IW + x1];
    };

    // Added fine scale 0.055 and tall bottle/person AR 0.24!
    const float scales[] = {0.055f, 0.085f, 0.13f, 0.20f, 0.30f, 0.44f, 0.64f};
    const float ars[] = {0.24f, 0.38f, 0.62f, 1.0f, 1.65f, 2.65f};
    float base_dim = std::sqrt((float)(H * W));

    struct ScoredWin {
        float score;
        int x1, y1, x2, y2;
    };
    std::vector<ScoredWin> wins;
    wins.reserve(5500);

    for (float sc : scales) {
        float area_s = base_dim * sc;
        for (float ar : ars) {
            int bw = (int)(area_s * std::sqrt(ar) + 0.5f);
            int bh = (int)(area_s / std::sqrt(ar) + 0.5f);
            if (bw < 10 || bh < 12 || bw > W || bh > H) continue;
            int sx = std::max(4, bw / 4);
            int sy = std::max(4, bh / 4);
            int pad = std::max(2, std::min(bw, bh) / 9);
            float perim_norm = 1.0f / std::pow((float)(bw + bh), 1.15f);

            for (int y1 = 0; y1 + bh <= H; y1 += sy) {
                for (int x1 = 0; x1 + bw <= W; x1 += sx) {
                    int x2 = x1 + bw, y2 = y1 + bh;
                    float top_e = rect_sum(i_gy, x1, y1, x2, y1 + pad);
                    float bot_e = rect_sum(i_gy, x1, y2 - pad, x2, y2);
                    float lft_e = rect_sum(i_gx, x1, y1, x1 + pad, y2);
                    float rgt_e = rect_sum(i_gx, x2 - pad, y1, x2, y2);
                    float bleed = rect_sum(i_gx, x1, y1, x2, y1 + pad) + rect_sum(i_gx, x1, y2 - pad, x2, y2)
                                + rect_sum(i_gy, x1, y1, x1 + pad, y2) + rect_sum(i_gy, x2 - pad, y1, x2, y2);
                    float in_mag = rect_sum(i_mag, x1, y1, x2, y2) / (float)(bw * bh);
                    int ox1 = std::max(0, x1 - pad * 2), oy1 = std::max(0, y1 - pad * 2);
                    int ox2 = std::min(W, x2 + pad * 2), oy2 = std::min(H, y2 + pad * 2);
                    int o_area = std::max(1, (ox2 - ox1) * (oy2 - oy1) - bw * bh);
                    float out_mag = (rect_sum(i_mag, ox1, oy1, ox2, oy2) - rect_sum(i_mag, x1, y1, x2, y2)) / (float)o_area;

                    float sc_val = (top_e + bot_e + lft_e + rgt_e - 0.45f * bleed) * perim_norm / (float)pad + 0.3f * (in_mag - out_mag);
                    wins.push_back({sc_val, x1, y1, x2 - 1, y2 - 1});
                }
            }
        }
    }

    std::sort(wins.begin(), wins.end(), [](const ScoredWin& a, const ScoredWin& b) {
        return a.score > b.score;
    });

    std::vector<ScoredWin> kept;
    kept.reserve(300);
    for (const auto& w : wins) {
        if ((int)kept.size() >= 300) break;
        bool sup = false;
        float aw = (float)(w.x2 - w.x1 + 1) * (w.y2 - w.y1 + 1);
        for (const auto& k : kept) {
            float ak = (float)(k.x2 - k.x1 + 1) * (k.y2 - k.y1 + 1);
            if (aw > 1.8f * ak || ak > 1.8f * aw) continue;
            int ix1 = std::max(w.x1, k.x1), iy1 = std::max(w.y1, k.y1);
            int ix2 = std::min(w.x2, k.x2), iy2 = std::min(w.y2, k.y2);
            if (ix2 >= ix1 && iy2 >= iy1) {
                float inter = (float)(ix2 - ix1 + 1) * (iy2 - iy1 + 1);
                if (inter / (aw + ak - inter) > 0.65f) {
                    sup = true;
                    break;
                }
            }
        }
        if (!sup) {
            kept.push_back(w);
            float prio = 20.0f + 0.45f * (float)kept.size();
            out_boxes.push_back({(float)(w.x1 + 1), (float)(w.y1 + 1), (float)(w.x2 + 1), (float)(w.y2 + 1), prio});
        }
    }
}

void run_cs_pass(const uint8_t* rgb_work, int Hs, int Ws, int Horig, int Worig, int cs_mode,
                 const float* k_vals, const int* min_sz, int n_scales,
                 uint32_t& rng, std::vector<CandBox>& cands) {
    int N = Hs * Ws;
    float sx_back = (float)Worig / (float)Ws;
    float sy_back = (float)Horig / (float)Hs;

    std::vector<uint8_t> cs_img(N * 3);
    std::vector<float> smooth_img(N * 3);
    std::vector<uint8_t> orient_bin(N * 3);
    std::vector<float> grad_mag(N * 3);
    std::vector<int> labels;

    convert_colorspace(rgb_work, cs_img.data(), N, cs_mode);
    gaussian_blur_3ch(cs_img.data(), smooth_img.data(), Hs, Ws);

    for (int y = 0; y < Hs; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(Hs - 1, y + 1);
        for (int x = 0; x < Ws; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(Ws - 1, x + 1);
            int idx = y * Ws + x;
            for (int c = 0; c < 3; ++c) {
                float gx = (float)cs_img[(y * Ws + xp) * 3 + c] - (float)cs_img[(y * Ws + xm) * 3 + c];
                float gy = (float)cs_img[(yp * Ws + x) * 3 + c] - (float)cs_img[(ym * Ws + x) * 3 + c];
                float agy = std::fabs(gy);
                orient_bin[idx * 3 + c] = (uint8_t)fast_orient8(gx, agy);
                grad_mag[idx * 3 + c] = std::sqrt(gx * gx + agy * agy);
            }
        }
    }

    for (int sc = 0; sc < n_scales; ++sc) {
        int R = felzenszwalb_segment(smooth_img.data(), Hs, Ws, k_vals[sc], min_sz[sc], labels);
        std::vector<Region> base(R);
        for (int r = 0; r < R; ++r) {
            base[r].x1 = Ws; base[r].y1 = Hs; base[r].x2 = -1; base[r].y2 = -1;
            base[r].area = 0; base[r].alive = true;
            std::memset(base[r].chist, 0, sizeof(base[r].chist));
            std::memset(base[r].thist, 0, sizeof(base[r].thist));
        }
        for (int y = 0; y < Hs; ++y) {
            for (int x = 0; x < Ws; ++x) {
                int p = y * Ws + x;
                int r = labels[p];
                Region& reg = base[r];
                if (x < reg.x1) reg.x1 = x;
                if (x > reg.x2) reg.x2 = x;
                if (y < reg.y1) reg.y1 = y;
                if (y > reg.y2) reg.y2 = y;
                reg.area++;
                for (int c = 0; c < 3; ++c) {
                    int cb = ((int)cs_img[p * 3 + c] * 25) >> 8;
                    reg.chist[c * 25 + cb] += 1.0f;
                    reg.thist[c * 8 + orient_bin[p * 3 + c]] += grad_mag[p * 3 + c];
                }
                if (x + 1 < Ws) {
                    int r2 = labels[p + 1];
                    if (r != r2) { reg.nbrs.push_back(r2); base[r2].nbrs.push_back(r); }
                }
                if (y + 1 < Hs) {
                    int r2 = labels[p + Ws];
                    if (r != r2) { reg.nbrs.push_back(r2); base[r2].nbrs.push_back(r); }
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            std::sort(base[r].nbrs.begin(), base[r].nbrs.end());
            base[r].nbrs.erase(std::unique(base[r].nbrs.begin(), base[r].nbrs.end()), base[r].nbrs.end());
            float inv_c = 1.0f / std::max(1.0f, (float)(base[r].area * 3));
            for (int k = 0; k < 75; ++k) base[r].chist[k] *= inv_c;
            float tsum = 0.0f;
            for (int k = 0; k < 24; ++k) tsum += base[r].thist[k];
            float inv_t = 1.0f / std::max(1e-5f, tsum);
            for (int k = 0; k < 24; ++k) base[r].thist[k] *= inv_t;
        }
        run_ss_hierarchy(base, Hs, Ws, sx_back, sy_back, Horig, Worig, 15, rng, cands);
        int alt_strat = (sc == 0) ? 14 : ((sc == 1) ? 12 : 9);
        run_ss_hierarchy(base, Hs, Ws, sx_back, sy_back, Horig, Worig, alt_strat, rng, cands);
    }
}

void extract_proposals_single(const uint8_t* rgb, int H, int W, int max_props, float dedup_iou, std::vector<float>& out_flat) {
    std::vector<CandBox> cands;
    cands.reserve(14000);
    uint32_t rng = (uint32_t)(H * 73856093u ^ W * 19349663u ^ (rgb[0] + 17u));
    if (rng == 0) rng = 1234567u;

    // Working resolution max_side=320 for fast 4-colorspace 3-scale Selective Search!
    int max_side = std::max(H, W);
    int Hs = H, Ws = W;
    std::vector<uint8_t> rgb_small;
    const uint8_t* work_ptr = rgb;
    if (max_side > 320) {
        float sc = 320.0f / (float)max_side;
        Hs = std::max(16, (int)(H * sc + 0.5f));
        Ws = std::max(16, (int)(W * sc + 0.5f));
        rgb_small.resize(Hs * Ws * 3);
        resize_rgb(rgb, H, W, rgb_small.data(), Hs, Ws);
        work_ptr = rgb_small.data();
    }

    const float k_vals[3] = {35.0f, 85.0f, 180.0f};
    const int min_sz[3] = {20, 55, 110};
    for (int cs = 0; cs < 4; ++cs) {
        run_cs_pass(work_ptr, Hs, Ws, H, W, cs, k_vals, min_sz, 3, rng, cands);
    }

    // Also run 1 ultra-fine full-resolution Opponent pass for tiny bottles/birds/cars!
    const float k_fine[1] = {28.0f};
    const int min_fine[1] = {18};
    run_cs_pass(rgb, H, W, H, W, 3, k_fine, min_fine, 1, rng, cands);

    cands.push_back({1.0f, 1.0f, (float)W, (float)H, 10.0f});
    add_edge_contour_windows(rgb, H, W, cands);

    std::sort(cands.begin(), cands.end(), [](const CandBox& a, const CandBox& b) {
        return a.priority < b.priority;
    });

    struct Kept {
        float x1, y1, x2, y2, area;
    };
    std::vector<Kept> kept;
    kept.reserve(max_props);
    float inv_ratio_lim = 1.0f / dedup_iou;

    for (const auto& c : cands) {
        if ((int)kept.size() >= max_props) break;
        float ca = (c.x2 - c.x1 + 1.0f) * (c.y2 - c.y1 + 1.0f);
        bool dup = false;
        for (int k = (int)kept.size() - 1; k >= 0; --k) {
            const auto& kb = kept[k];
            // Fast area ratio bound: IoU <= min(ca, kb.area)/max(ca, kb.area)
            if (ca > inv_ratio_lim * kb.area || kb.area > inv_ratio_lim * ca) continue;
            if (c.x2 < kb.x1 || c.x1 > kb.x2 || c.y2 < kb.y1 || c.y1 > kb.y2) continue;
            float ix1 = std::max(c.x1, kb.x1), iy1 = std::max(c.y1, kb.y1);
            float ix2 = std::min(c.x2, kb.x2), iy2 = std::min(c.y2, kb.y2);
            float inter = (ix2 - ix1 + 1.0f) * (iy2 - iy1 + 1.0f);
            if (inter > dedup_iou * (ca + kb.area - inter)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            kept.push_back({c.x1, c.y1, c.x2, c.y2, ca});
        }
    }

    out_flat.resize(kept.size() * 4);
    for (size_t i = 0; i < kept.size(); ++i) {
        out_flat[4 * i + 0] = kept[i].x1;
        out_flat[4 * i + 1] = kept[i].y1;
        out_flat[4 * i + 2] = kept[i].x2;
        out_flat[4 * i + 3] = kept[i].y2;
    }
}

} // namespace

extern "C" {

int extract_proposals(const uint8_t* rgb, int H, int W, int max_props, float dedup_iou, float* out_boxes) {
    std::vector<float> flat;
    extract_proposals_single(rgb, H, W, max_props, dedup_iou, flat);
    int n = (int)(flat.size() / 4);
    std::memcpy(out_boxes, flat.data(), flat.size() * sizeof(float));
    return n;
}

}
