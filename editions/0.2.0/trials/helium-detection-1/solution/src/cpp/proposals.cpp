#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <queue>
#include <unordered_map>
#include <numeric>
#include <omp.h>

// Fast, standalone Selective Search + Edge/Geometry Objectness Proposals (C++ / OpenMP)
// Coordinates returned are 1-based inclusive [1..W, 1..H].

struct UF {
    std::vector<int> p, sz;
    std::vector<float> thr;
    UF(int n, float k) : p(n), sz(n, 1), thr(n, k) {
        std::iota(p.begin(), p.end(), 0);
    }
    inline int find(int x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    inline void unite(int a, int b, float w, float k) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (sz[a] < sz[b]) std::swap(a, b);
        p[b] = a;
        sz[a] += sz[b];
        thr[a] = w + k / (float)sz[a];
    }
};

struct Edge {
    int a, b;
    float w;
};

static inline void rgb_to_lab(const uint8_t* rgb, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float r = rgb[3 * i + 0] * (1.0f / 255.0f);
        float g = rgb[3 * i + 1] * (1.0f / 255.0f);
        float b = rgb[3 * i + 2] * (1.0f / 255.0f);
        // Fast approximate linearize
        r = r > 0.04045f ? std::pow((r + 0.055f) / 1.055f, 2.4f) : r / 12.92f;
        g = g > 0.04045f ? std::pow((g + 0.055f) / 1.055f, 2.4f) : g / 12.92f;
        b = b > 0.04045f ? std::pow((b + 0.055f) / 1.055f, 2.4f) : b / 12.92f;
        float x = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f;
        float y = (0.212671f * r + 0.715160f * g + 0.072169f * b);
        float z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f;
        auto f = [](float t) {
            return t > 0.008856f ? std::cbrtf(t) : (7.787f * t + 16.0f / 116.0f);
        };
        float fx = f(x), fy = f(y), fz = f(z);
        float L = (116.0f * fy - 16.0f) * (255.0f / 100.0f);
        float A = (500.0f * (fx - fy)) + 128.0f;
        float B = (200.0f * (fy - fz)) + 128.0f;
        out[3 * i + 0] = std::max(0.0f, std::min(255.0f, L));
        out[3 * i + 1] = std::max(0.0f, std::min(255.0f, A));
        out[3 * i + 2] = std::max(0.0f, std::min(255.0f, B));
    }
}

static inline void rgb_to_hsv(const uint8_t* rgb, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float r = rgb[3 * i + 0] * (1.0f / 255.0f);
        float g = rgb[3 * i + 1] * (1.0f / 255.0f);
        float b = rgb[3 * i + 2] * (1.0f / 255.0f);
        float mx = std::max({r, g, b});
        float mn = std::min({r, g, b});
        float d = mx - mn;
        float h = 0.0f;
        if (d > 1e-6f) {
            if (mx == r) h = (g - b) / d + (g < b ? 6.0f : 0.0f);
            else if (mx == g) h = (b - r) / d + 2.0f;
            else h = (r - g) / d + 4.0f;
            h *= (255.0f / 6.0f);
        }
        float s = mx > 1e-6f ? (d / mx) * 255.0f : 0.0f;
        float v = mx * 255.0f;
        out[3 * i + 0] = h;
        out[3 * i + 1] = s;
        out[3 * i + 2] = v;
    }
}

static inline void rgb_to_opp(const uint8_t* rgb, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float r = (float)rgb[3 * i + 0];
        float g = (float)rgb[3 * i + 1];
        float b = (float)rgb[3 * i + 2];
        float o1 = (r - g) * 0.5f + 127.5f;
        float o2 = (r + g - 2.0f * b) * 0.25f + 127.5f;
        float o3 = (r + g + b) * (1.0f / 3.0f);
        out[3 * i + 0] = std::max(0.0f, std::min(255.0f, o1));
        out[3 * i + 1] = std::max(0.0f, std::min(255.0f, o2));
        out[3 * i + 2] = std::max(0.0f, std::min(255.0f, o3));
    }
}

static inline void rgb_to_f(const uint8_t* rgb, float* out, int n) {
    for (int i = 0; i < 3 * n; ++i) out[i] = (float)rgb[i];
}

// Separable Gaussian blur sigma ~ 0.8 (5-tap kernel)
static void gaussian_blur3(const float* src, float* dst, int H, int W) {
    static const float k[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
    std::vector<float> tmp((size_t)H * W * 3);
    for (int y = 0; y < H; ++y) {
        const float* row = src + (size_t)y * W * 3;
        float* trow = tmp.data() + (size_t)y * W * 3;
        for (int x = 0; x < W; ++x) {
            float s0 = 0, s1 = 0, s2 = 0;
            for (int d = -2; d <= 2; ++d) {
                int xx = std::max(0, std::min(W - 1, x + d));
                float w = k[d + 2];
                s0 += w * row[3 * xx + 0];
                s1 += w * row[3 * xx + 1];
                s2 += w * row[3 * xx + 2];
            }
            trow[3 * x + 0] = s0;
            trow[3 * x + 1] = s1;
            trow[3 * x + 2] = s2;
        }
    }
    for (int y = 0; y < H; ++y) {
        float* drow = dst + (size_t)y * W * 3;
        for (int x = 0; x < W; ++x) {
            float s0 = 0, s1 = 0, s2 = 0;
            for (int d = -2; d <= 2; ++d) {
                int yy = std::max(0, std::min(H - 1, y + d));
                float w = k[d + 2];
                const float* p = tmp.data() + ((size_t)yy * W + x) * 3;
                s0 += w * p[0];
                s1 += w * p[1];
                s2 += w * p[2];
            }
            drow[3 * x + 0] = s0;
            drow[3 * x + 1] = s1;
            drow[3 * x + 2] = s2;
        }
    }
}

static int felzenszwalb_seg(const float* img, int H, int W, float k, int min_size, std::vector<int>& seg_out) {
    int N = H * W;
    std::vector<Edge> edges;
    edges.reserve((size_t)N * 4);
    auto diff = [&](int i, int j) {
        float d0 = img[3 * i + 0] - img[3 * j + 0];
        float d1 = img[3 * i + 1] - img[3 * j + 1];
        float d2 = img[3 * i + 2] - img[3 * j + 2];
        return std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int i = y * W + x;
            if (x + 1 < W) edges.push_back({i, i + 1, diff(i, i + 1)});
            if (y + 1 < H) edges.push_back({i, i + W, diff(i, i + W)});
            if (x + 1 < W && y + 1 < H) edges.push_back({i, i + W + 1, diff(i, i + W + 1)});
            if (x > 0 && y + 1 < H) edges.push_back({i, i + W - 1, diff(i, i + W - 1)});
        }
    }
    // Bucket sort with 4096 buckets for speed (weights typically 0..442)
    const int NB = 4096;
    const float scale = (NB - 1) / 450.0f;
    std::vector<int> cnt(NB, 0);
    for (const auto& e : edges) {
        int b = std::min(NB - 1, std::max(0, (int)(e.w * scale)));
        cnt[b]++;
    }
    std::vector<int> off(NB + 1, 0);
    for (int b = 0; b < NB; ++b) off[b + 1] = off[b] + cnt[b];
    std::vector<Edge> sorted(edges.size());
    std::vector<int> cur = off;
    for (const auto& e : edges) {
        int b = std::min(NB - 1, std::max(0, (int)(e.w * scale)));
        sorted[cur[b]++] = e;
    }

    UF uf(N, k);
    for (const auto& e : sorted) {
        int a = uf.find(e.a);
        int b = uf.find(e.b);
        if (a != b && e.w <= uf.thr[a] && e.w <= uf.thr[b]) {
            uf.unite(a, b, e.w, k);
        }
    }
    // Post-process small components
    for (const auto& e : sorted) {
        int a = uf.find(e.a);
        int b = uf.find(e.b);
        if (a != b && (uf.sz[a] < min_size || uf.sz[b] < min_size)) {
            uf.unite(a, b, e.w, k);
        }
    }
    // Relabel contiguous 0..R-1
    seg_out.resize(N);
    std::vector<int> map_id(N, -1);
    int nreg = 0;
    for (int i = 0; i < N; ++i) {
        int r = uf.find(i);
        if (map_id[r] == -1) map_id[r] = nreg++;
        seg_out[i] = map_id[r];
    }
    return nreg;
}

struct CandBox {
    float x1, y1, x2, y2; // 0-based inclusive pixel coords internally
    float score;
    int source; // 0=ss_full, 1=ss_tex, 2=ss_color, 3=ss_fill, 4=anchor/edge
    int level;
};

static constexpr int CHIST = 48; // 16 bins x 3 channels
static constexpr int THIST = 24; // 8 orient bins x 3 channels (weighted by mag)

struct Region {
    int x1, y1, x2, y2;
    int size;
    bool alive;
    int gen;
    float chist[CHIST];
    float thist[THIST];
};

static inline float hist_intersect(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += (a[i] < b[i] ? a[i] : b[i]);
    return s;
}

static inline uint64_t pair_key(int a, int b) {
    if (a > b) std::swap(a, b);
    return ((uint64_t)a << 32) | (uint32_t)b;
}

struct HeapItem {
    float sim;
    int a, b;
    int ga, gb;
    bool operator<(const HeapItem& o) const { return sim < o.sim; }
};

static void run_hierarchical_merge(
    const float* img, const std::vector<int>& seg, int nreg,
    int H, int W, int mode, int source_id,
    std::vector<CandBox>& out_boxes, uint32_t rng_seed)
{
    int img_area = H * W;
    // Precompute gradient orientations and magnitudes per channel
    std::vector<int> ori(img_area * 3, 0);
    std::vector<float> mag(img_area * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - 1), y1 = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - 1), x1 = std::min(W - 1, x + 1);
            int idx = y * W + x;
            for (int c = 0; c < 3; ++c) {
                float gx = img[(y * W + x1) * 3 + c] - img[(y * W + x0) * 3 + c];
                float gy = img[(y1 * W + x) * 3 + c] - img[(y0 * W + x) * 3 + c];
                float m = std::sqrt(gx * gx + gy * gy);
                if (m > 1.0f) {
                    float ang = std::atan2(gy, gx) + 3.14159265f; // 0..2pi
                    int b = (int)(ang * (8.0f / 6.2831853f)) & 7;
                    ori[idx * 3 + c] = b;
                    mag[idx * 3 + c] = m;
                }
            }
        }
    }

    std::vector<Region> regs(2 * nreg);
    for (int i = 0; i < nreg; ++i) {
        regs[i].x1 = W; regs[i].y1 = H; regs[i].x2 = 0; regs[i].y2 = 0;
        regs[i].size = 0; regs[i].alive = true; regs[i].gen = 0;
        std::memset(regs[i].chist, 0, sizeof(regs[i].chist));
        std::memset(regs[i].thist, 0, sizeof(regs[i].thist));
    }

    std::vector<std::vector<int>> adj(2 * nreg);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            int r = seg[idx];
            Region& rg = regs[r];
            rg.size++;
            if (x < rg.x1) rg.x1 = x;
            if (x > rg.x2) rg.x2 = x;
            if (y < rg.y1) rg.y1 = y;
            if (y > rg.y2) rg.y2 = y;
            for (int c = 0; c < 3; ++c) {
                int cb = std::min(15, std::max(0, (int)(img[idx * 3 + c] * (16.0f / 256.0f))));
                rg.chist[c * 16 + cb] += 1.0f;
                rg.thist[c * 8 + ori[idx * 3 + c]] += mag[idx * 3 + c];
            }
            if (x + 1 < W) {
                int r2 = seg[idx + 1];
                if (r != r2) { adj[r].push_back(r2); adj[r2].push_back(r); }
            }
            if (y + 1 < H) {
                int r2 = seg[idx + W];
                if (r != r2) { adj[r].push_back(r2); adj[r2].push_back(r); }
            }
        }
    }

    // Normalize histograms (L1 per channel summed => sum = 3.0, divide by 3 => sum = 1.0)
    for (int i = 0; i < nreg; ++i) {
        float inv_s = regs[i].size > 0 ? 1.0f / (3.0f * (float)regs[i].size) : 0.0f;
        for (int j = 0; j < CHIST; ++j) regs[i].chist[j] *= inv_s;
        float tsum = 0.0f;
        for (int j = 0; j < THIST; ++j) tsum += regs[i].thist[j];
        if (tsum > 1e-6f) {
            float it = 1.0f / tsum;
            for (int j = 0; j < THIST; ++j) regs[i].thist[j] *= it;
        }
        auto& nb = adj[i];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    auto calc_sim = [&](const Region& a, const Region& b) -> float {
        float sc = 0.0f, st = 0.0f;
        if (mode == 0 || mode == 2) sc = hist_intersect(a.chist, b.chist, CHIST);
        if (mode == 0 || mode == 1) st = hist_intersect(a.thist, b.thist, THIST);
        float s_size = 1.0f - (float)(a.size + b.size) / (float)img_area;
        int ux1 = std::min(a.x1, b.x1), uy1 = std::min(a.y1, b.y1);
        int ux2 = std::max(a.x2, b.x2), uy2 = std::max(a.y2, b.y2);
        int uarea = (ux2 - ux1 + 1) * (uy2 - uy1 + 1);
        float s_fill = 1.0f - (float)(uarea - a.size - b.size) / (float)img_area;
        if (mode == 0) return sc + st + s_size + s_fill;
        if (mode == 1) return st + s_size + s_fill;
        if (mode == 2) return sc + s_size + s_fill;
        return s_size + s_fill;
    };

    // Deterministic LCG
    uint32_t state = rng_seed;
    auto randf = [&]() -> float {
        state = state * 1664525u + 1013904223u;
        return (float)(state >> 8) * (1.0f / 16777216.0f);
    };

    // Emit initial regions
    for (int i = 0; i < nreg; ++i) {
        int bw = regs[i].x2 - regs[i].x1 + 1;
        int bh = regs[i].y2 - regs[i].y1 + 1;
        if (bw >= 7 && bh >= 7 && bw * bh >= 64) {
            float prio = (0.3f + 0.7f * randf()) * 0.5f;
            out_boxes.push_back({(float)regs[i].x1, (float)regs[i].y1, (float)regs[i].x2, (float)regs[i].y2, prio, source_id, 0});
        }
    }

    std::priority_queue<HeapItem> pq;
    for (int i = 0; i < nreg; ++i) {
        for (int j : adj[i]) {
            if (j > i) pq.push({calc_sim(regs[i], regs[j]), i, j, 0, 0});
        }
    }

    int cur_n = nreg;
    int max_n = 2 * nreg - 1;
    int step = 0;
    while (!pq.empty() && cur_n < max_n) {
        HeapItem it = pq.top(); pq.pop();
        if (!regs[it.a].alive || !regs[it.b].alive) continue;
        if (regs[it.a].gen != it.ga || regs[it.b].gen != it.gb) continue;
        int a = it.a, b = it.b;
        int nr = cur_n++;
        Region& ra = regs[a];
        Region& rb = regs[b];
        Region& rc = regs[nr];
        ra.alive = false; rb.alive = false;
        rc.alive = true; rc.gen = 0;
        rc.size = ra.size + rb.size;
        rc.x1 = std::min(ra.x1, rb.x1);
        rc.y1 = std::min(ra.y1, rb.y1);
        rc.x2 = std::max(ra.x2, rb.x2);
        rc.y2 = std::max(ra.y2, rb.y2);
        float wa = (float)ra.size / (float)rc.size;
        float wb = (float)rb.size / (float)rc.size;
        for (int j = 0; j < CHIST; ++j) rc.chist[j] = wa * ra.chist[j] + wb * rb.chist[j];
        for (int j = 0; j < THIST; ++j) rc.thist[j] = wa * ra.thist[j] + wb * rb.thist[j];

        step++;
        int bw = rc.x2 - rc.x1 + 1;
        int bh = rc.y2 - rc.y1 + 1;
        if (bw >= 7 && bh >= 7 && bw * bh >= 64) {
            // Higher priority for later hierarchical merges (classic Selective Search diversity)
            float lvl = (float)(nreg - step) / (float)std::max(1, nreg);
            float prio = (1.0f - lvl * 0.7f) * (0.4f + 0.6f * randf()) + (float)std::min(rc.size, img_area) / (float)img_area * 0.15f;
            out_boxes.push_back({(float)rc.x1, (float)rc.y1, (float)rc.x2, (float)rc.y2, prio, source_id, step});
        }

        // Collect unique alive neighbors of a and b
        std::vector<int>& nbs = adj[nr];
        nbs.reserve(adj[a].size() + adj[b].size());
        for (int x : adj[a]) if (x != b && regs[x].alive) nbs.push_back(x);
        for (int x : adj[b]) if (x != a && regs[x].alive) nbs.push_back(x);
        std::sort(nbs.begin(), nbs.end());
        nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
        for (int x : nbs) {
            adj[x].push_back(nr);
            pq.push({calc_sim(rc, regs[x]), nr, x, 0, regs[x].gen});
        }
    }
}

static inline float box_iou(const CandBox& a, const CandBox& b) {
    float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
    float iw = x2 - x1 + 1.0f, ih = y2 - y1 + 1.0f;
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;
    float inter = iw * ih;
    float aa = (a.x2 - a.x1 + 1.0f) * (a.y2 - a.y1 + 1.0f);
    float ab = (b.x2 - b.x1 + 1.0f) * (b.y2 - b.y1 + 1.0f);
    return inter / (aa + ab - inter);
}

// Compute fast edge/gradient magnitude & color integral features for every box
static void compute_box_geom_features(
    const float* lab, const float* gmag, const float* gx_abs, const float* gy_abs,
    int H, int W, const std::vector<CandBox>& boxes, float* feats)
{
    int stride = W + 1;
    auto build_ii = [&](const float* src, std::vector<double>& ii) {
        ii.assign((size_t)(H + 1) * (W + 1), 0.0);
        for (int y = 0; y < H; ++y) {
            double rs = 0.0;
            for (int x = 0; x < W; ++x) {
                rs += src[y * W + x];
                ii[(y + 1) * stride + (x + 1)] = ii[y * stride + (x + 1)] + rs;
            }
        }
    };
    auto rect_sum = [&](const std::vector<double>& ii, int x1, int y1, int x2, int y2) -> double {
        x1 = std::max(0, std::min(W - 1, x1));
        y1 = std::max(0, std::min(H - 1, y1));
        x2 = std::max(x1, std::min(W - 1, x2));
        y2 = std::max(y1, std::min(H - 1, y2));
        return ii[(y2 + 1) * stride + (x2 + 1)] - ii[y1 * stride + (x2 + 1)]
             - ii[(y2 + 1) * stride + x1] + ii[y1 * stride + x1];
    };

    std::vector<double> ii_g, ii_gx, ii_gy, ii_L, ii_A, ii_B;
    build_ii(gmag, ii_g);
    build_ii(gx_abs, ii_gx);
    build_ii(gy_abs, ii_gy);

    std::vector<float> L(H * W), A(H * W), B(H * W);
    for (int i = 0; i < H * W; ++i) {
        L[i] = lab[3 * i + 0];
        A[i] = lab[3 * i + 1];
        B[i] = lab[3 * i + 2];
    }
    build_ii(L.data(), ii_L);
    build_ii(A.data(), ii_A);
    build_ii(B.data(), ii_B);

    // 14 features per box:
    // 0: ss_prio, 1: edge_density_in, 2: edge_density_border, 3: edge_border_ratio (EdgeBoxes cue),
    // 4: edge_inner_ratio (vs center 0.7x), 5: color_contrast_L, 6: color_contrast_AB,
    // 7: gx_gy_border_align, 8: rel_w, 9: rel_h, 10: rel_area, 11: log_ar, 12: y_center, 13: x_center
    for (size_t i = 0; i < boxes.size(); ++i) {
        int x1 = (int)boxes[i].x1, y1 = (int)boxes[i].y1;
        int x2 = (int)boxes[i].x2, y2 = (int)boxes[i].y2;
        int bw = x2 - x1 + 1, bh = y2 - y1 + 1;
        double area = (double)(bw * bh);
        int pad = std::max(2, std::min(bw, bh) / 10);
        int ix1 = std::min(x2, x1 + pad), iy1 = std::min(y2, y1 + pad);
        int ix2 = std::max(x1, x2 - pad), iy2 = std::max(y1, y2 - pad);
        double iarea = (double)((ix2 - ix1 + 1) * (iy2 - iy1 + 1));

        double eg_all = rect_sum(ii_g, x1, y1, x2, y2);
        double eg_in = rect_sum(ii_g, ix1, iy1, ix2, iy2);
        double barea = std::max(1.0, area - iarea);
        double eg_bd = std::max(0.0, eg_all - eg_in);

        // Edge alignment along borders (vertical edges along left/right, horizontal along top/bot)
        double tb_band = std::max(1.0, (double)bw * 2.0 * pad);
        double lr_band = std::max(1.0, (double)bh * 2.0 * pad);
        double gy_top = rect_sum(ii_gy, x1, y1, x2, iy1);
        double gy_bot = rect_sum(ii_gy, x1, iy2, x2, y2);
        double gx_lft = rect_sum(ii_gx, x1, y1, ix1, y2);
        double gx_rgt = rect_sum(ii_gx, ix2, y1, x2, y2);
        double border_align = (gy_top + gy_bot) / tb_band + (gx_lft + gx_rgt) / lr_band;

        // Expanded ring 1.4x
        int ex = std::max(3, bw / 5), ey = std::max(3, bh / 5);
        int ox1 = std::max(0, x1 - ex), oy1 = std::max(0, y1 - ey);
        int ox2 = std::min(W - 1, x2 + ex), oy2 = std::min(H - 1, y2 + ey);
        double oarea = (double)((ox2 - ox1 + 1) * (oy2 - oy1 + 1));
        double rarea = std::max(1.0, oarea - area);

        double mL_in = rect_sum(ii_L, x1, y1, x2, y2) / area;
        double mA_in = rect_sum(ii_A, x1, y1, x2, y2) / area;
        double mB_in = rect_sum(ii_B, x1, y1, x2, y2) / area;
        double mL_r = (rect_sum(ii_L, ox1, oy1, ox2, oy2) - rect_sum(ii_L, x1, y1, x2, y2)) / rarea;
        double mA_r = (rect_sum(ii_A, ox1, oy1, ox2, oy2) - rect_sum(ii_A, x1, y1, x2, y2)) / rarea;
        double mB_r = (rect_sum(ii_B, ox1, oy1, ox2, oy2) - rect_sum(ii_B, x1, y1, x2, y2)) / rarea;

        double ed_all = eg_all / area;
        double ed_bd = eg_bd / barea;
        double ed_in = eg_in / std::max(1.0, iarea);

        // Inner center box (0.5x) edge ratio (objects often have salient edges inside vs background ring)
        double eg_ring = std::max(0.0, rect_sum(ii_g, ox1, oy1, ox2, oy2) - eg_all);
        double ed_ring = eg_ring / rarea;

        float* f = feats + i * 14;
        f[0] = boxes[i].score;
        f[1] = (float)(ed_all * 0.02);
        f[2] = (float)(ed_bd * 0.02);
        f[3] = (float)(ed_bd / (ed_in + 1.0));
        f[4] = (float)(ed_all / (ed_ring + 2.0));
        f[5] = (float)(std::abs(mL_in - mL_r) / 255.0);
        f[6] = (float)(std::sqrt((mA_in - mA_r) * (mA_in - mA_r) + (mB_in - mB_r) * (mB_in - mB_r)) / 180.0);
        f[7] = (float)(border_align * 0.015);
        f[8] = (float)bw / (float)W;
        f[9] = (float)bh / (float)H;
        f[10] = (float)(area / (double)(H * W));
        f[11] = std::log((float)bw / (float)bh);
        f[12] = (float)(y1 + y2) / (2.0f * (float)H);
        f[13] = (float)(x1 + x2) / (2.0f * (float)W);
    }
}


static void downsample_rgb(const uint8_t* src, int H, int W, int dH, int dW, std::vector<uint8_t>& dst) {
    dst.resize((size_t)dH * dW * 3);
    float sy = (float)H / (float)dH;
    float sx = (float)W / (float)dW;
    for (int y = 0; y < dH; ++y) {
        int y0 = (int)(y * sy);
        int y1 = std::min(H, std::max(y0 + 1, (int)((y + 1) * sy)));
        for (int x = 0; x < dW; ++x) {
            int x0 = (int)(x * sx);
            int x1 = std::min(W, std::max(x0 + 1, (int)((x + 1) * sx)));
            int r = 0, g = 0, b = 0, cnt = 0;
            for (int yy = y0; yy < y1; ++yy) {
                for (int xx = x0; xx < x1; ++xx) {
                    const uint8_t* p = src + ((size_t)yy * W + xx) * 3;
                    r += p[0]; g += p[1]; b += p[2]; cnt++;
                }
            }
            uint8_t* o = dst.data() + ((size_t)y * dW + x) * 3;
            o[0] = (uint8_t)(r / cnt);
            o[1] = (uint8_t)(g / cnt);
            o[2] = (uint8_t)(b / cnt);
        }
    }
}

extern "C" {

// Generates up to max_boxes diverse region proposals per image.
// out_boxes: float[max_boxes * 4] (1-based inclusive x1, y1, x2, y2)
// out_feats: float[max_boxes * 14]
// mode: 0 = fast (~800-1200 boxes), 1 = quality (~1500-2200 boxes)
int generate_proposals(
    const uint8_t* rgb, int H, int W, int max_boxes, int quality,
    float* out_boxes, float* out_feats)
{
    int N = H * W;
    std::vector<float> full_lab(N * 3), full_lab_b(N * 3);
    rgb_to_lab(rgb, full_lab.data(), N);
    gaussian_blur3(full_lab.data(), full_lab_b.data(), H, W);

    // Precompute full-res gradients for sharp objectness features
    std::vector<float> gmag(N, 0.0f), gx_abs(N, 0.0f), gy_abs(N, 0.0f);
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - 1), y1 = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - 1), x1 = std::min(W - 1, x + 1);
            int idx = y * W + x;
            float mg = 0, mx = 0, my = 0;
            for (int c = 0; c < 3; ++c) {
                float gx = full_lab_b[(y * W + x1) * 3 + c] - full_lab_b[(y * W + x0) * 3 + c];
                float gy = full_lab_b[(y1 * W + x) * 3 + c] - full_lab_b[(y0 * W + x) * 3 + c];
                float m = std::sqrt(gx * gx + gy * gy);
                if (m > mg) { mg = m; mx = std::abs(gx); my = std::abs(gy); }
            }
            gmag[idx] = mg; gx_abs[idx] = mx; gy_abs[idx] = my;
        }
    }

    // Run Selective Search on downsampled image for 3x-4x speedup with minimal recall loss!
    int max_dim = (quality == 0) ? 260 : 320;
    float ss_scale = std::min(1.0f, (float)max_dim / (float)std::max(H, W));
    int sH = std::max(32, (int)std::round(H * ss_scale));
    int sW = std::max(32, (int)std::round(W * ss_scale));
    std::vector<uint8_t> srgb;
    const uint8_t* sp = rgb;
    if (ss_scale < 0.99f) {
        downsample_rgb(rgb, H, W, sH, sW, srgb);
        sp = srgb.data();
    }
    int sN = sH * sW;
    float area_scale = (float)sN / (float)N;
    float inv_sx = (float)W / (float)sW;
    float inv_sy = (float)H / (float)sH;

    std::vector<float> lab(sN * 3), hsv(sN * 3), opp(sN * 3), rgb_f(sN * 3);
    std::vector<float> lab_b(sN * 3), hsv_b(sN * 3), opp_b(sN * 3), rgb_b(sN * 3);
    rgb_to_lab(sp, lab.data(), sN);
    rgb_to_hsv(sp, hsv.data(), sN);
    rgb_to_opp(sp, opp.data(), sN);
    gaussian_blur3(lab.data(), lab_b.data(), sH, sW);
    gaussian_blur3(hsv.data(), hsv_b.data(), sH, sW);
    gaussian_blur3(opp.data(), opp_b.data(), sH, sW);
    if (quality >= 1) {
        rgb_to_f(sp, rgb_f.data(), sN);
        gaussian_blur3(rgb_f.data(), rgb_b.data(), sH, sW);
    }

    std::vector<CandBox> raw;
    raw.reserve(10000);
    // Always include full image box
    raw.push_back({0.0f, 0.0f, (float)(W - 1), (float)(H - 1), 1.5f, 0, 999});

    // Multi-color-space & multi-scale Felzenszwalb + diverse similarity grouping
    struct Config { const float* img; float k; int min_sz; int merge_mode; uint32_t seed; };
    std::vector<Config> cfgs;
    if (quality == 0) {
        cfgs = {
            {lab_b.data(), 45.0f, std::max(20, (int)(50 * area_scale)), 0, 101},
            {lab_b.data(), 90.0f, std::max(30, (int)(100 * area_scale)), 1, 202},
            {hsv_b.data(), 80.0f, std::max(30, (int)(100 * area_scale)), 0, 303},
            {opp_b.data(), 120.0f, std::max(40, (int)(140 * area_scale)), 2, 404},
        };
    } else {
        cfgs = {
            {lab_b.data(), 40.0f, std::max(16, (int)(45 * area_scale)), 0, 101},
            {lab_b.data(), 80.0f, std::max(24, (int)(90 * area_scale)), 0, 103},
            {lab_b.data(), 80.0f, std::max(24, (int)(90 * area_scale)), 1, 202},
            {lab_b.data(), 150.0f, std::max(40, (int)(180 * area_scale)), 3, 205},
            {hsv_b.data(), 50.0f, std::max(16, (int)(50 * area_scale)), 0, 301},
            {hsv_b.data(), 100.0f, std::max(24, (int)(100 * area_scale)), 2, 303},
            {opp_b.data(), 80.0f, std::max(24, (int)(90 * area_scale)), 0, 404},
            {opp_b.data(), 150.0f, std::max(40, (int)(180 * area_scale)), 1, 409},
            {rgb_b.data(), 90.0f, std::max(24, (int)(100 * area_scale)), 0, 505},
        };
    }

    // Run segmentation once per unique (img, k, min_sz)
    std::vector<int> seg;
    const float* prev_img = nullptr;
    float prev_k = -1;
    int prev_m = -1;
    int prev_nreg = 0;
    size_t ss_start = raw.size();
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        if (c.img != prev_img || c.k != prev_k || c.min_sz != prev_m) {
            prev_nreg = felzenszwalb_seg(c.img, sH, sW, c.k, c.min_sz, seg);
            prev_img = c.img; prev_k = c.k; prev_m = c.min_sz;
        }
        run_hierarchical_merge(c.img, seg, prev_nreg, sH, sW, c.merge_mode, (int)ci, raw, c.seed);
    }
    // Scale SS boxes back to full-res image coords
    for (size_t i = ss_start; i < raw.size(); ++i) {
        raw[i].x1 = std::max(0.0f, std::min((float)(W - 1), raw[i].x1 * inv_sx));
        raw[i].y1 = std::max(0.0f, std::min((float)(H - 1), raw[i].y1 * inv_sy));
        raw[i].x2 = std::max(raw[i].x1, std::min((float)(W - 1), (raw[i].x2 + 1.0f) * inv_sx - 1.0f));
        raw[i].y2 = std::max(raw[i].y1, std::min((float)(H - 1), (raw[i].y2 + 1.0f) * inv_sy - 1.0f));
    }

    // Add fast coarse multi-scale grid anchors (boosts recall on very small/truncated/occluded objects like bottles, birds, cars!)
    if (quality >= 1) {
        const float scales[] = {0.10f, 0.16f, 0.24f, 0.36f, 0.52f, 0.72f};
        const float ars[] = {0.4f, 0.7f, 1.0f, 1.5f, 2.3f};
        float min_dim = (float)std::min(H, W);
        for (float sc : scales) {
            for (float ar : ars) {
                float bh = min_dim * sc / std::sqrt(ar);
                float bw = bh * ar;
                if (bw < 16 || bh < 16 || bw > W * 1.05f || bh > H * 1.05f) continue;
                int stepx = std::max(12, (int)(bw * 0.45f));
                int stepy = std::max(12, (int)(bh * 0.45f));
                if (sc <= 0.16f) { stepx = std::max(12, (int)(bw * 0.65f)); stepy = std::max(12, (int)(bh * 0.65f)); }
                for (float y = 0; y < H - bh * 0.6f; y += stepy) {
                    for (float x = 0; x < W - bw * 0.6f; x += stepx) {
                        float x2 = std::min((float)(W - 1), x + bw - 1);
                        float y2 = std::min((float)(H - 1), y + bh - 1);
                        raw.push_back({x, y, x2, y2, 0.20f, 99, 0});
                    }
                }
            }
        }
    }

    // Fast exact coordinate-quantized deduplication first
    std::sort(raw.begin(), raw.end(), [](const CandBox& a, const CandBox& b) {
        return a.score > b.score;
    });

    // Greedy IoU deduplication (separate SS vs anchors so anchors only fill gaps if space remains)
    // Wait: compute edge alignment score quickly for sorting anchors/duplicates better?
    // First keep unique near-exact boxes (IoU < 0.90)
    std::vector<CandBox> kept;
    kept.reserve(max_boxes);
    // Keep top boxes from SS first (reserve up to 80% for SS, then remaining or fill with anchors)
    int ss_cap = (quality >= 1) ? (int)(max_boxes * 0.85) : max_boxes;
    for (const auto& b : raw) {
        if ((int)kept.size() >= ss_cap && b.source != 99) continue;
        if (b.source == 99) continue;
        bool dup = false;
        for (const auto& k : kept) {
            if (box_iou(b, k) >= 0.86f) { dup = true; break; }
        }
        if (!dup) kept.push_back(b);
        if ((int)kept.size() >= max_boxes) break;
    }

    // Fill remaining slots with highest-edge-objectness grid anchors NOT well-covered by SS (IoU < 0.70)
    if (quality >= 1 && (int)kept.size() < max_boxes) {
        std::vector<CandBox> anch;
        for (const auto& b : raw) {
            if (b.source != 99) continue;
            bool covered = false;
            for (const auto& k : kept) {
                if (box_iou(b, k) >= 0.65f) { covered = true; break; }
            }
            if (!covered) anch.push_back(b);
        }
        if (!anch.empty()) {
            // Rank uncovered anchors by edge alignment + color contrast!
            std::vector<float> afeats(anch.size() * 14);
            compute_box_geom_features(full_lab_b.data(), gmag.data(), gx_abs.data(), gy_abs.data(), H, W, anch, afeats.data());
            for (size_t i = 0; i < anch.size(); ++i) {
                anch[i].score = afeats[i * 14 + 7] + 0.5f * afeats[i * 14 + 4] + 0.5f * (afeats[i * 14 + 5] + afeats[i * 14 + 6]);
            }
            std::sort(anch.begin(), anch.end(), [](const CandBox& a, const CandBox& b) { return a.score > b.score; });
            for (const auto& b : anch) {
                if ((int)kept.size() >= max_boxes) break;
                bool dup = false;
                for (const auto& k : kept) {
                    if (box_iou(b, k) >= 0.75f) { dup = true; break; }
                }
                if (!dup) kept.push_back(b);
            }
        }
    }

    int nk = (int)kept.size();
    compute_box_geom_features(full_lab_b.data(), gmag.data(), gx_abs.data(), gy_abs.data(), H, W, kept, out_feats);
    for (int i = 0; i < nk; ++i) {
        out_boxes[4 * i + 0] = kept[i].x1 + 1.0f;
        out_boxes[4 * i + 1] = kept[i].y1 + 1.0f;
        out_boxes[4 * i + 2] = kept[i].x2 + 1.0f;
        out_boxes[4 * i + 3] = kept[i].y2 + 1.0f;
    }
    return nk;
}

// Batch parallel version for Python (releases GIL via ctypes, uses OpenMP across images!)
void generate_proposals_batch(
    const uint8_t* const* rgbs, const int* Hs, const int* Ws, int n_imgs,
    int max_boxes, int quality,
    float* const* out_boxes, float* const* out_feats, int* out_counts)
{
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n_imgs; ++i) {
        out_counts[i] = generate_proposals(
            rgbs[i], Hs[i], Ws[i], max_boxes, quality, out_boxes[i], out_feats[i]);
    }
}

} // extern "C"
