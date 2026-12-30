#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace {

struct DSU {
    std::vector<int> parent;
    std::vector<int> sz;
    std::vector<float> thresh;

    void init(int n, float k) {
        parent.resize(n);
        sz.assign(n, 1);
        thresh.assign(n, k);
        for (int i = 0; i < n; ++i) parent[i] = i;
    }
    inline int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    inline void unite_fh(int a, int b, float w, float k) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (w <= thresh[a] && w <= thresh[b]) {
            if (sz[a] < sz[b]) std::swap(a, b);
            parent[b] = a;
            sz[a] += sz[b];
            thresh[a] = w + k / static_cast<float>(sz[a]);
        }
    }
    inline void force_unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (sz[a] < sz[b]) std::swap(a, b);
        parent[b] = a;
        sz[a] += sz[b];
    }
};

struct Edge {
    int a, b;
    uint16_t qw;
    float w;
};

// Fast bilinear resize of uint8 RGB image
void resize_rgb(const uint8_t* src, int sh, int sw, uint8_t* dst, int dh, int dw) {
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

void gaussian_blur3(const float* src, float* tmp, float* dst, int H, int W) {
    const float k0 = 0.06136f, k1 = 0.24477f, k2 = 0.38774f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int xm2 = std::max(0, x - 2), xm1 = std::max(0, x - 1);
            int xp1 = std::min(W - 1, x + 1), xp2 = std::min(W - 1, x + 2);
            const float* p0 = src + (y * W + xm2) * 3;
            const float* p1 = src + (y * W + xm1) * 3;
            const float* p2 = src + (y * W + x) * 3;
            const float* p3 = src + (y * W + xp1) * 3;
            const float* p4 = src + (y * W + xp2) * 3;
            float* out = tmp + (y * W + x) * 3;
            for (int c = 0; c < 3; ++c)
                out[c] = k0 * (p0[c] + p4[c]) + k1 * (p1[c] + p3[c]) + k2 * p2[c];
        }
    }
    for (int y = 0; y < H; ++y) {
        int ym2 = std::max(0, y - 2), ym1 = std::max(0, y - 1);
        int yp1 = std::min(H - 1, y + 1), yp2 = std::min(H - 1, y + 2);
        for (int x = 0; x < W; ++x) {
            const float* p0 = tmp + (ym2 * W + x) * 3;
            const float* p1 = tmp + (ym1 * W + x) * 3;
            const float* p2 = tmp + (y * W + x) * 3;
            const float* p3 = tmp + (yp1 * W + x) * 3;
            const float* p4 = tmp + (yp2 * W + x) * 3;
            float* out = dst + (y * W + x) * 3;
            for (int c = 0; c < 3; ++c)
                out[c] = k0 * (p0[c] + p4[c]) + k1 * (p1[c] + p3[c]) + k2 * p2[c];
        }
    }
}

void convert_color(const uint8_t* rgb, float* out, int N, int mode) {
    for (int i = 0; i < N; ++i) {
        float r = rgb[i * 3 + 0];
        float g = rgb[i * 3 + 1];
        float b = rgb[i * 3 + 2];
        float c0, c1, c2;
        if (mode == 0) {
            c0 = (r - g + 255.0f) * 0.5f;
            c1 = (r + g - 2.0f * b + 510.0f) * 0.25f;
            c2 = (r + g + b) * (1.0f / 3.0f);
        } else if (mode == 1) {
            float mx = std::max({r, g, b});
            float mn = std::min({r, g, b});
            float d = mx - mn;
            float h = 0.0f;
            if (d > 1e-5f) {
                if (mx == r) h = (g - b) / d + (g < b ? 6.0f : 0.0f);
                else if (mx == g) h = (b - r) / d + 2.0f;
                else h = (r - g) / d + 4.0f;
                h *= (255.0f / 6.0f);
            }
            float s = (mx > 1e-5f) ? (d / mx) * 255.0f : 0.0f;
            c0 = h; c1 = s; c2 = mx;
        } else if (mode == 2) {
            float y = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
            c0 = std::cbrt(std::max(0.0f, y)) * 255.0f;
            c1 = std::clamp(128.0f + 0.5f * (r - y * 255.0f), 0.0f, 255.0f);
            c2 = std::clamp(128.0f + 0.5f * (b - y * 255.0f), 0.0f, 255.0f);
        } else {
            float sum = r + g + b + 1.0f;
            c0 = (r / sum) * 255.0f;
            c1 = (g / sum) * 255.0f;
            c2 = (r + g + b) * (1.0f / 3.0f);
        }
        out[i * 3 + 0] = std::clamp(c0, 0.0f, 255.0f);
        out[i * 3 + 1] = std::clamp(c1, 0.0f, 255.0f);
        out[i * 3 + 2] = std::clamp(c2, 0.0f, 255.0f);
    }
}

int fh_segment(const float* smooth_img, int H, int W, float k, int min_size, std::vector<int>& labels) {
    const int N = H * W;
    std::vector<Edge> edges;
    edges.reserve(N * 4);

    auto add_edge = [&](int a, int b) {
        const float* pa = smooth_img + a * 3;
        const float* pb = smooth_img + b * 3;
        float d0 = pa[0] - pb[0];
        float d1 = pa[1] - pb[1];
        float d2 = pa[2] - pb[2];
        float w = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        int qw = std::min(1023, static_cast<int>(w * 2.25f));
        edges.push_back({a, b, static_cast<uint16_t>(qw), w});
    };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            if (x + 1 < W) add_edge(idx, idx + 1);
            if (y + 1 < H) add_edge(idx, idx + W);
            if (x + 1 < W && y + 1 < H) add_edge(idx, idx + W + 1);
            if (x > 0 && y + 1 < H) add_edge(idx, idx + W - 1);
        }
    }

    const int E = static_cast<int>(edges.size());
    int counts[1025];
    std::memset(counts, 0, sizeof(counts));
    for (int i = 0; i < E; ++i) counts[edges[i].qw + 1]++;
    for (int b = 0; b < 1024; ++b) counts[b + 1] += counts[b];

    std::vector<Edge> sorted_edges(E);
    for (int i = 0; i < E; ++i) {
        sorted_edges[counts[edges[i].qw]++] = edges[i];
    }

    DSU dsu;
    dsu.init(N, k);
    for (int i = 0; i < E; ++i) {
        dsu.unite_fh(sorted_edges[i].a, sorted_edges[i].b, sorted_edges[i].w, k);
    }
    for (int i = 0; i < E; ++i) {
        int ca = dsu.find(sorted_edges[i].a);
        int cb = dsu.find(sorted_edges[i].b);
        if (ca != cb && (dsu.sz[ca] < min_size || dsu.sz[cb] < min_size)) {
            dsu.force_unite(ca, cb);
        }
    }

    labels.resize(N);
    std::vector<int> remap(N, -1);
    int num_comp = 0;
    for (int i = 0; i < N; ++i) {
        int r = dsu.find(i);
        if (remap[r] < 0) remap[r] = num_comp++;
        labels[i] = remap[r];
    }
    return num_comp;
}

struct Region {
    int sz = 0;
    int x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
    bool active = true;
    float chist[75];
    float thist[24];
};

struct RawBox {
    int x0, y0, x1, y1; // 0-based inclusive in original image coords
    float priority;
    int source;
};

inline float box_iou_int(int ax0, int ay0, int ax1, int ay1,
                         int bx0, int by0, int bx1, int by1) {
    int ix0 = std::max(ax0, bx0);
    int iy0 = std::max(ay0, by0);
    int ix1 = std::min(ax1, bx1);
    int iy1 = std::min(ay1, by1);
    int iw = ix1 - ix0 + 1;
    int ih = iy1 - iy0 + 1;
    if (iw <= 0 || ih <= 0) return 0.0f;
    float inter = static_cast<float>(iw * ih);
    float aa = static_cast<float>((ax1 - ax0 + 1) * (ay1 - ay0 + 1));
    float ab = static_cast<float>((bx1 - bx0 + 1) * (by1 - by0 + 1));
    return inter / (aa + ab - inter);
}

void run_ss_hierarchy(
    const std::vector<Region>& base_regions,
    const std::vector<std::pair<int, int>>& adj_pairs,
    int sH, int sW, int origH, int origW,
    float wc, float wt, float ws, float wf,
    float rank_scale,
    std::vector<RawBox>& out_boxes)
{
    int M = static_cast<int>(base_regions.size());
    if (M <= 1) return;
    const float inv_area = 1.0f / static_cast<float>(sH * sW);
    const float sx = static_cast<float>(origW) / static_cast<float>(sW);
    const float sy = static_cast<float>(origH) / static_cast<float>(sH);

    auto push_scaled = [&](int rx0, int ry0, int rx1, int ry1, float prio) {
        int ox0 = std::clamp(static_cast<int>(std::floor(rx0 * sx)), 0, origW - 1);
        int oy0 = std::clamp(static_cast<int>(std::floor(ry0 * sy)), 0, origH - 1);
        int ox1 = std::clamp(static_cast<int>(std::ceil((rx1 + 1) * sx) - 1), 0, origW - 1);
        int oy1 = std::clamp(static_cast<int>(std::ceil((ry1 + 1) * sy) - 1), 0, origH - 1);
        if (ox1 - ox0 + 1 >= 8 && oy1 - oy0 + 1 >= 10) {
            out_boxes.push_back({ox0, oy0, ox1, oy1, prio, 0});
        }
    };

    std::vector<Region> regs;
    regs.reserve(2 * M);
    for (const auto& r : base_regions) regs.push_back(r);

    for (int i = 0; i < M; ++i) {
        push_scaled(regs[i].x0, regs[i].y0, regs[i].x1, regs[i].y1,
                    rank_scale * (0.85f + 0.15f * (i % 17) / 17.0f));
    }

    auto calc_sim = [&](int a, int b) -> float {
        const Region& ra = regs[a];
        const Region& rb = regs[b];
        float sc = 0.0f;
        if (wc > 0.0f) {
            for (int j = 0; j < 75; ++j) sc += std::min(ra.chist[j], rb.chist[j]);
            sc *= (1.0f / 3.0f);
        }
        float st = 0.0f;
        if (wt > 0.0f) {
            for (int j = 0; j < 24; ++j) st += std::min(ra.thist[j], rb.thist[j]);
            st *= (1.0f / 3.0f);
        }
        float ss = 1.0f - static_cast<float>(ra.sz + rb.sz) * inv_area;
        int ux0 = std::min(ra.x0, rb.x0), uy0 = std::min(ra.y0, rb.y0);
        int ux1 = std::max(ra.x1, rb.x1), uy1 = std::max(ra.y1, rb.y1);
        float bbox_area = static_cast<float>((ux1 - ux0 + 1) * (uy1 - uy0 + 1));
        float sf = 1.0f - (bbox_area - static_cast<float>(ra.sz + rb.sz)) * inv_area;
        return wc * sc + wt * st + ws * ss + wf * sf;
    };

    struct SimPair { float sim; int a, b; };
    std::vector<std::vector<int>> nbrs(2 * M);
    std::vector<SimPair> heap;
    heap.reserve(adj_pairs.size() * 3);
    auto heap_cmp = [](const SimPair& x, const SimPair& y) { return x.sim < y.sim; };

    for (const auto& pr : adj_pairs) {
        int a = pr.first, b = pr.second;
        nbrs[a].push_back(b);
        nbrs[b].push_back(a);
        heap.push_back({calc_sim(a, b), a, b});
    }
    std::make_heap(heap.begin(), heap.end(), heap_cmp);

    int merges = 0;
    int total_merges = M - 1;
    std::vector<int> seen_stamp(2 * M, 0);
    int cur_stamp = 1;

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), heap_cmp);
        SimPair top = heap.back();
        heap.pop_back();
        int a = top.a, b = top.b;
        if (!regs[a].active || !regs[b].active) continue;

        regs[a].active = false;
        regs[b].active = false;
        int c = static_cast<int>(regs.size());
        Region rc;
        rc.sz = regs[a].sz + regs[b].sz;
        rc.x0 = std::min(regs[a].x0, regs[b].x0);
        rc.y0 = std::min(regs[a].y0, regs[b].y0);
        rc.x1 = std::max(regs[a].x1, regs[b].x1);
        rc.y1 = std::max(regs[a].y1, regs[b].y1);
        rc.active = true;
        float wa = static_cast<float>(regs[a].sz) / static_cast<float>(rc.sz);
        float wb = static_cast<float>(regs[b].sz) / static_cast<float>(rc.sz);
        for (int j = 0; j < 75; ++j) rc.chist[j] = wa * regs[a].chist[j] + wb * regs[b].chist[j];
        for (int j = 0; j < 24; ++j) rc.thist[j] = wa * regs[a].thist[j] + wb * regs[b].thist[j];
        regs.push_back(rc);

        merges++;
        float pos_from_top = static_cast<float>(total_merges - merges + 1) / static_cast<float>(total_merges + 1);
        uint32_t hval = static_cast<uint32_t>(c * 2654435761u) ^ static_cast<uint32_t>(rc.x0 * 73856093u);
        float rnd = 0.5f + 0.5f * static_cast<float>(hval & 0xFFFFu) / 65535.0f;
        push_scaled(rc.x0, rc.y0, rc.x1, rc.y1, rank_scale * pos_from_top * rnd);

        cur_stamp++;
        seen_stamp[a] = cur_stamp;
        seen_stamp[b] = cur_stamp;
        for (int nb : nbrs[a]) {
            if (regs[nb].active && seen_stamp[nb] != cur_stamp) {
                seen_stamp[nb] = cur_stamp;
                nbrs[c].push_back(nb);
                nbrs[nb].push_back(c);
                heap.push_back({calc_sim(c, nb), c, nb});
                std::push_heap(heap.begin(), heap.end(), heap_cmp);
            }
        }
        for (int nb : nbrs[b]) {
            if (regs[nb].active && seen_stamp[nb] != cur_stamp) {
                seen_stamp[nb] = cur_stamp;
                nbrs[c].push_back(nb);
                nbrs[nb].push_back(c);
                heap.push_back({calc_sim(c, nb), c, nb});
                std::push_heap(heap.begin(), heap.end(), heap_cmp);
            }
        }
        // Free old neighbor vectors immediately to save memory & cache
        std::vector<int>().swap(nbrs[a]);
        std::vector<int>().swap(nbrs[b]);
    }
}

void build_regions_and_adj(
    const float* cimg,
    const int* ori_bin,
    const float* grad_mag,
    const std::vector<int>& labels,
    int M, int H, int W,
    std::vector<Region>& regs,
    std::vector<std::pair<int, int>>& adj_pairs)
{
    regs.assign(M, Region());
    for (int i = 0; i < M; ++i) {
        std::memset(regs[i].chist, 0, sizeof(regs[i].chist));
        std::memset(regs[i].thist, 0, sizeof(regs[i].thist));
    }

    std::vector<std::pair<int, int>> raw_adj;
    raw_adj.reserve(H * W);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            int r = labels[idx];
            Region& reg = regs[r];
            reg.sz++;
            if (x < reg.x0) reg.x0 = x;
            if (x > reg.x1) reg.x1 = x;
            if (y < reg.y0) reg.y0 = y;
            if (y > reg.y1) reg.y1 = y;

            for (int c = 0; c < 3; ++c) {
                int cb = std::min(24, std::max(0, static_cast<int>(cimg[idx * 3 + c] * (25.0f / 256.0f))));
                reg.chist[c * 25 + cb] += 1.0f;
                int ob = ori_bin[idx * 3 + c];
                reg.thist[c * 8 + ob] += grad_mag[idx * 3 + c];
            }

            if (x + 1 < W) {
                int r2 = labels[idx + 1];
                if (r != r2) raw_adj.push_back({std::min(r, r2), std::max(r, r2)});
            }
            if (y + 1 < H) {
                int r2 = labels[idx + W];
                if (r != r2) raw_adj.push_back({std::min(r, r2), std::max(r, r2)});
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        float inv_sz = 1.0f / std::max(1, regs[i].sz);
        for (int j = 0; j < 75; ++j) regs[i].chist[j] *= inv_sz;
        for (int c = 0; c < 3; ++c) {
            float tsum = 1e-6f;
            for (int b = 0; b < 8; ++b) tsum += regs[i].thist[c * 8 + b];
            float inv_t = 1.0f / tsum;
            for (int b = 0; b < 8; ++b) regs[i].thist[c * 8 + b] *= inv_t;
        }
    }

    std::sort(raw_adj.begin(), raw_adj.end());
    raw_adj.erase(std::unique(raw_adj.begin(), raw_adj.end()), raw_adj.end());
    adj_pairs.swap(raw_adj);
}

void add_edge_contrast_windows(const uint8_t* rgb, int H, int W, int max_edge_boxes, std::vector<RawBox>& out_boxes) {
    const int W1 = W + 1;
    std::vector<double> int_g((H + 1) * W1, 0.0);
    std::vector<double> int_gx((H + 1) * W1, 0.0);
    std::vector<double> int_gy((H + 1) * W1, 0.0);

    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        double rs_g = 0.0, rs_gx = 0.0, rs_gy = 0.0;
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            float m_gx = 0.0f, m_gy = 0.0f, m_g = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float dx = std::abs(static_cast<float>(rgb[(y * W + xp) * 3 + c]) - static_cast<float>(rgb[(y * W + xm) * 3 + c]));
                float dy = std::abs(static_cast<float>(rgb[(yp * W + x) * 3 + c]) - static_cast<float>(rgb[(ym * W + x) * 3 + c]));
                float g = std::hypot(dx, dy);
                if (g > m_g) { m_g = g; m_gx = dx; m_gy = dy; }
            }
            if (m_g < 18.0f) { m_g = 0.0f; m_gx = 0.0f; m_gy = 0.0f; }
            rs_g += m_g;
            rs_gx += m_gx;
            rs_gy += m_gy;
            int idx = (y + 1) * W1 + (x + 1);
            int prev = y * W1 + (x + 1);
            int_g[idx] = int_g[prev] + rs_g;
            int_gx[idx] = int_gx[prev] + rs_gx;
            int_gy[idx] = int_gy[prev] + rs_gy;
        }
    }

    auto rect_sum = [&](const std::vector<double>& sat, int x0, int y0, int x1, int y1) -> float {
        x0 = std::clamp(x0, 0, W - 1);
        y0 = std::clamp(y0, 0, H - 1);
        x1 = std::clamp(x1, 0, W - 1);
        y1 = std::clamp(y1, 0, H - 1);
        if (x0 > x1 || y0 > y1) return 0.0f;
        double v = sat[(y1 + 1) * W1 + (x1 + 1)] - sat[y0 * W1 + (x1 + 1)]
                 - sat[(y1 + 1) * W1 + x0] + sat[y0 * W1 + x0];
        return static_cast<float>(v);
    };

    const float scales[] = {19.0f, 26.0f, 36.0f, 50.0f, 70.0f, 98.0f, 136.0f, 190.0f, 265.0f};
    const float aspects[] = {0.23f, 0.33f, 0.50f, 0.75f, 1.0f, 1.45f, 2.1f, 3.1f};

    std::vector<RawBox> cands;
    cands.reserve(6000);

    for (float s : scales) {
        for (float ar : aspects) {
            int bw = static_cast<int>(std::round(s * std::sqrt(ar)));
            int bh = static_cast<int>(std::round(s / std::sqrt(ar)));
            if (bw < 8 || bh < 10 || bw > W || bh > H) continue;
            int step_x = std::max(5, bw / 4);
            int step_y = std::max(5, bh / 4);
            int bx_pad = std::max(2, bw / 8);
            int by_pad = std::max(2, bh / 8);

            for (int y0 = 0; y0 <= H - bh; y0 += step_y) {
                int y1 = y0 + bh - 1;
                for (int x0 = 0; x0 <= W - bw; x0 += step_x) {
                    int x1 = x0 + bw - 1;
                    float inner_g = rect_sum(int_g, x0 + bx_pad, y0 + by_pad, x1 - bx_pad, y1 - by_pad);
                    float full_g = rect_sum(int_g, x0, y0, x1, y1);
                    float outer_g = rect_sum(int_g, x0 - bx_pad, y0 - by_pad, x1 + bx_pad, y1 + by_pad) - full_g;
                    float left_gx = rect_sum(int_gx, x0 - 1, y0, x0 + bx_pad, y1);
                    float right_gx = rect_sum(int_gx, x1 - bx_pad, y0, x1 + 1, y1);
                    float top_gy = rect_sum(int_gy, x0, y0 - 1, x1, y0 + by_pad);
                    float bot_gy = rect_sum(int_gy, x0, y1 - by_pad, x1, y1 + 1);

                    float perim_norm = std::pow(static_cast<float>(bw + bh), 1.35f);
                    float outer_area = static_cast<float>((std::min(W - 1, x1 + bx_pad) - std::max(0, x0 - bx_pad) + 1) *
                                                          (std::min(H - 1, y1 + by_pad) - std::max(0, y0 - by_pad) + 1) - bw * bh + 1);
                    float inner_area = static_cast<float>(bw * bh);

                    float score = (0.55f * full_g + 0.35f * inner_g + 0.8f * (left_gx + right_gx + top_gy + bot_gy)) / perim_norm
                                - 0.50f * (outer_g / std::max(1.0f, outer_area)) * std::sqrt(inner_area);
                    if (score > 10.0f) {
                        cands.push_back({x0, y0, x1, y1, -score, 1});
                    }
                }
            }
        }
    }

    if (static_cast<int>(cands.size()) > max_edge_boxes * 4) {
        std::nth_element(cands.begin(), cands.begin() + max_edge_boxes * 4, cands.end(),
                         [](const RawBox& a, const RawBox& b) { return a.priority < b.priority; });
        cands.resize(max_edge_boxes * 4);
    }
    std::sort(cands.begin(), cands.end(), [](const RawBox& a, const RawBox& b) {
        return a.priority < b.priority;
    });

    std::vector<RawBox> kept;
    kept.reserve(max_edge_boxes);
    for (const auto& cb : cands) {
        bool dup = false;
        for (const auto& kb : kept) {
            if (box_iou_int(cb.x0, cb.y0, cb.x1, cb.y1, kb.x0, kb.y0, kb.x1, kb.y1) > 0.68f) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            int rank_idx = static_cast<int>(kept.size());
            float prio = 0.22f + 0.78f * static_cast<float>(rank_idx) / static_cast<float>(std::max(1, max_edge_boxes));
            kept.push_back({cb.x0, cb.y0, cb.x1, cb.y1, prio, 1});
            if (static_cast<int>(kept.size()) >= max_edge_boxes) break;
        }
    }

    for (const auto& kb : kept) out_boxes.push_back(kb);
}

inline int area_bucket(int area) {
    // log2(area) * 2 clamped to [0, 39]
    int b = static_cast<int>(std::log2(static_cast<float>(std::max(1, area))) * 2.0f);
    return std::clamp(b, 0, 39);
}

void generate_proposals_single(
    const uint8_t* rgb, int H, int W, int max_proposals, float dedup_iou,
    std::vector<float>& out_boxes_meta)
{
    // Scale down to max_side <= 300 for fast Selective Search segmentation
    const int max_side = std::max(H, W);
    int sH = H, sW = W;
    std::vector<uint8_t> small_rgb;
    const uint8_t* ss_rgb = rgb;
    if (max_side > 260) {
        float scale = 260.0f / static_cast<float>(max_side);
        sH = std::max(16, static_cast<int>(std::round(H * scale)));
        sW = std::max(16, static_cast<int>(std::round(W * scale)));
        small_rgb.resize(sH * sW * 3);
        resize_rgb(rgb, H, W, small_rgb.data(), sH, sW);
        ss_rgb = small_rgb.data();
    }

    const int sN = sH * sW;
    std::vector<RawBox> raw_boxes;
    raw_boxes.reserve(10000);

    std::vector<float> cimg(sN * 3), tmp(sN * 3), smooth(sN * 3);
    std::vector<int> ori_bin(sN * 3, 0);
    std::vector<float> grad_mag(sN * 3, 0.0f);

    const float ks[2] = {35.0f, 100.0f};
    const int mins[2] = {15, 50};

    for (int mode = 0; mode < 3; ++mode) {
        convert_color(ss_rgb, cimg.data(), sN, mode);
        gaussian_blur3(cimg.data(), tmp.data(), smooth.data(), sH, sW);

        for (int y = 0; y < sH; ++y) {
            int ym = std::max(0, y - 1), yp = std::min(sH - 1, y + 1);
            for (int x = 0; x < sW; ++x) {
                int xm = std::max(0, x - 1), xp = std::min(sW - 1, x + 1);
                int idx = y * sW + x;
                for (int c = 0; c < 3; ++c) {
                    float dx = smooth[(y * sW + xp) * 3 + c] - smooth[(y * sW + xm) * 3 + c];
                    float dy = smooth[(yp * sW + x) * 3 + c] - smooth[(ym * sW + x) * 3 + c];
                    float mag = std::hypot(dx, dy);
                    float ang = std::atan2(dy, dx);
                    if (ang < 0.0f) ang += 3.14159265f;
                    int b = static_cast<int>(ang * (8.0f / 3.14159265f));
                    ori_bin[idx * 3 + c] = std::clamp(b, 0, 7);
                    grad_mag[idx * 3 + c] = mag;
                }
            }
        }

        for (int s = 0; s < 2; ++s) {
            std::vector<int> labels;
            int M = fh_segment(smooth.data(), sH, sW, ks[s], mins[s], labels);
            std::vector<Region> regs;
            std::vector<std::pair<int, int>> adj_pairs;
            build_regions_and_adj(cimg.data(), ori_bin.data(), grad_mag.data(), labels, M, sH, sW, regs, adj_pairs);

            float rscale = (s == 0) ? 1.0f : 0.92f;
            run_ss_hierarchy(regs, adj_pairs, sH, sW, H, W, 1.0f, 1.0f, 1.0f, 1.0f, rscale, raw_boxes);
            if (mode % 2 == 0) {
                run_ss_hierarchy(regs, adj_pairs, sH, sW, H, W, 0.0f, 1.0f, 1.0f, 1.0f, rscale * 1.08f, raw_boxes);
            } else {
                run_ss_hierarchy(regs, adj_pairs, sH, sW, H, W, 1.0f, 0.0f, 0.5f, 1.0f, rscale * 1.08f, raw_boxes);
            }
        }
    }

    raw_boxes.push_back({0, 0, W - 1, H - 1, 0.35f, 0});
    add_edge_contrast_windows(rgb, H, W, 480, raw_boxes);

    // Stage 1 fast exact/quantized coordinate dedup while counting consensus!
    struct KeyBox {
        uint64_t key;
        RawBox box;
    };
    std::vector<KeyBox> kboxes;
    kboxes.reserve(raw_boxes.size());
    for (const auto& rb : raw_boxes) {
        int bw = rb.x1 - rb.x0 + 1;
        int bh = rb.y1 - rb.y0 + 1;
        if (bw < 8 || bh < 10) continue;
        // Quantize to ~2-pixel grid
        uint64_t qx0 = static_cast<uint64_t>(rb.x0 >> 1);
        uint64_t qy0 = static_cast<uint64_t>(rb.y0 >> 1);
        uint64_t qx1 = static_cast<uint64_t>(rb.x1 >> 1);
        uint64_t qy1 = static_cast<uint64_t>(rb.y1 >> 1);
        uint64_t key = (qx0 << 48) | (qy0 << 32) | (qx1 << 16) | qy1;
        kboxes.push_back({key, rb});
    }
    std::sort(kboxes.begin(), kboxes.end(), [](const KeyBox& a, const KeyBox& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.box.priority < b.box.priority;
    });

    struct PreBox {
        int x0, y0, x1, y1;
        float prio;
        int consensus;
        int source;
    };
    std::vector<PreBox> uboxes;
    uboxes.reserve(kboxes.size());
    for (size_t i = 0; i < kboxes.size(); ) {
        size_t j = i + 1;
        while (j < kboxes.size() && kboxes[j].key == kboxes[i].key) ++j;
        int cnt = static_cast<int>(j - i);
        const RawBox& best = kboxes[i].box;
        // Boost priority slightly when multiple hierarchies agree on exact box!
        float adj_prio = best.priority / (1.0f + 0.12f * std::min(8, cnt - 1));
        uboxes.push_back({best.x0, best.y0, best.x1, best.y1, adj_prio, cnt, best.source});
        i = j;
    }

    std::sort(uboxes.begin(), uboxes.end(), [](const PreBox& a, const PreBox& b) {
        return a.prio < b.prio;
    });

    // Stage 2 log-area bucketed IoU dedup
    std::vector<PreBox> kept;
    kept.reserve(max_proposals);
    std::vector<int> buckets[40];

    for (const auto& ub : uboxes) {
        int area = (ub.x1 - ub.x0 + 1) * (ub.y1 - ub.y0 + 1);
        int b = area_bucket(area);
        int b_lo = std::max(0, b - 1), b_hi = std::min(39, b + 1);
        bool dup = false;
        for (int bi = b_lo; bi <= b_hi && !dup; ++bi) {
            for (int kidx : buckets[bi]) {
                auto& kb = kept[kidx];
                float ov = box_iou_int(ub.x0, ub.y0, ub.x1, ub.y1, kb.x0, kb.y0, kb.x1, kb.y1);
                if (ov > 0.84f) kb.consensus += ub.consensus;
                if (ov > dedup_iou) {
                    dup = true;
                    break;
                }
            }
        }
        if (!dup) {
            if (static_cast<int>(kept.size()) < max_proposals) {
                int new_idx = static_cast<int>(kept.size());
                kept.push_back(ub);
                buckets[b].push_back(new_idx);
            }
        }
    }

    out_boxes_meta.resize(kept.size() * 7);
    for (size_t i = 0; i < kept.size(); ++i) {
        out_boxes_meta[i * 7 + 0] = static_cast<float>(kept[i].x0 + 1);
        out_boxes_meta[i * 7 + 1] = static_cast<float>(kept[i].y0 + 1);
        out_boxes_meta[i * 7 + 2] = static_cast<float>(kept[i].x1 + 1);
        out_boxes_meta[i * 7 + 3] = static_cast<float>(kept[i].y1 + 1);
        out_boxes_meta[i * 7 + 4] = kept[i].prio;
        out_boxes_meta[i * 7 + 5] = std::log1p(static_cast<float>(kept[i].consensus));
        out_boxes_meta[i * 7 + 6] = static_cast<float>(kept[i].source);
    }
}

} // namespace

extern "C" {

int generate_proposals_c(
    const uint8_t* rgb, int H, int W, int max_proposals, float dedup_iou, float* out_buf)
{
    std::vector<float> res;
    generate_proposals_single(rgb, H, W, max_proposals, dedup_iou, res);
    int n = static_cast<int>(res.size() / 7);
    std::memcpy(out_buf, res.data(), res.size() * sizeof(float));
    return n;
}

}
