#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <numeric>
#include <queue>
#include <omp.h>

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Box {
    float x1, y1, x2, y2, score;
    int meta;
};

static inline float box_iou_1b(const float* a, const float* b) {
    float x1 = std::max(a[0], b[0]);
    float y1 = std::max(a[1], b[1]);
    float x2 = std::min(a[2], b[2]);
    float y2 = std::min(a[3], b[3]);
    float iw = x2 - x1 + 1.0f;
    float ih = y2 - y1 + 1.0f;
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;
    float inter = iw * ih;
    float aa = (a[2] - a[0] + 1.0f) * (a[3] - a[1] + 1.0f);
    float ab = (b[2] - b[0] + 1.0f) * (b[3] - b[1] + 1.0f);
    float un = aa + ab - inter;
    return un > 0.0f ? inter / un : 0.0f;
}

// =========================================================================
// Gaussian Blur (separable sigma ~0.8) and Color Space Conversions
// =========================================================================
static void gaussian_blur_3ch(const float* src, float* dst, int H, int W, float sigma) {
    int rad = (int)std::ceil(2.0f * sigma);
    if (rad < 1) rad = 1;
    if (rad > 4) rad = 4;
    int ksz = 2 * rad + 1;
    float k[9];
    float sum = 0.0f;
    for (int i = -rad; i <= rad; ++i) {
        k[i + rad] = std::exp(-(float)(i * i) / (2.0f * sigma * sigma));
        sum += k[i + rad];
    }
    for (int i = 0; i < ksz; ++i) k[i] /= sum;
    std::vector<float> tmp((size_t)H * W * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r = 0, g = 0, b = 0;
            for (int i = -rad; i <= rad; ++i) {
                int xx = clampi(x + i, 0, W - 1);
                const float* p = src + ((size_t)y * W + xx) * 3;
                float wt = k[i + rad];
                r += wt * p[0]; g += wt * p[1]; b += wt * p[2];
            }
            float* d = tmp.data() + ((size_t)y * W + x) * 3;
            d[0] = r; d[1] = g; d[2] = b;
        }
    }
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r = 0, g = 0, b = 0;
            for (int i = -rad; i <= rad; ++i) {
                int yy = clampi(y + i, 0, H - 1);
                const float* p = tmp.data() + ((size_t)yy * W + x) * 3;
                float wt = k[i + rad];
                r += wt * p[0]; g += wt * p[1]; b += wt * p[2];
            }
            float* d = dst + ((size_t)y * W + x) * 3;
            d[0] = r; d[1] = g; d[2] = b;
        }
    }
}

// Convert uint8 RGB [H,W,3] to float32 [H,W,3] in chosen space:
// 0=RGB (0..255), 1=Lab (scaled ~0..255), 2=HSV (0..255), 3=Opponent (scaled ~0..255), 4=RG-I (0..255)
static void convert_color_space(const uint8_t* rgb, float* out, int H, int W, int cspace) {
    size_t N = (size_t)H * W;
    for (size_t i = 0; i < N; ++i) {
        float r = rgb[i * 3 + 0];
        float g = rgb[i * 3 + 1];
        float b = rgb[i * 3 + 2];
        if (cspace == 0) {
            out[i * 3 + 0] = r;
            out[i * 3 + 1] = g;
            out[i * 3 + 2] = b;
        } else if (cspace == 1) {
            // Fast sRGB -> Lab (approx gamma 2.2)
            float rf = r / 255.0f, gf = g / 255.0f, bf = b / 255.0f;
            rf = rf * rf; gf = gf * gf; bf = bf * bf;
            float X = (0.4124f * rf + 0.3576f * gf + 0.1805f * bf) / 0.95047f;
            float Y = (0.2126f * rf + 0.7152f * gf + 0.0722f * bf);
            float Z = (0.0193f * rf + 0.1192f * gf + 0.9505f * bf) / 1.08883f;
            auto f = [](float t) {
                return t > 0.008856f ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f);
            };
            float fx = f(X), fy = f(Y), fz = f(Z);
            float L = (116.0f * fy - 16.0f) * 2.55f;
            float A = 500.0f * (fx - fy) + 128.0f;
            float B = 200.0f * (fy - fz) + 128.0f;
            out[i * 3 + 0] = clampf(L, 0.0f, 255.0f);
            out[i * 3 + 1] = clampf(A, 0.0f, 255.0f);
            out[i * 3 + 2] = clampf(B, 0.0f, 255.0f);
        } else if (cspace == 2) {
            float rf = r / 255.0f, gf = g / 255.0f, bf = b / 255.0f;
            float mx = std::max(rf, std::max(gf, bf));
            float mn = std::min(rf, std::min(gf, bf));
            float d = mx - mn;
            float h = 0.0f;
            if (d > 1e-6f) {
                if (mx == rf) h = std::fmod((gf - bf) / d + 6.0f, 6.0f);
                else if (mx == gf) h = (bf - rf) / d + 2.0f;
                else h = (rf - gf) / d + 4.0f;
                h /= 6.0f;
            }
            float s = mx > 1e-6f ? d / mx : 0.0f;
            out[i * 3 + 0] = h * 255.0f;
            out[i * 3 + 1] = s * 255.0f;
            out[i * 3 + 2] = mx * 255.0f;
        } else if (cspace == 3) {
            // Opponent color space scaled to 0..255
            float o1 = (r - g) * 0.70710678f * 0.7071f + 127.5f;
            float o2 = (r + g - 2.0f * b) * 0.40824829f * 0.612f + 127.5f;
            float o3 = (r + g + b) * 0.33333333f;
            out[i * 3 + 0] = clampf(o1, 0.0f, 255.0f);
            out[i * 3 + 1] = clampf(o2, 0.0f, 255.0f);
            out[i * 3 + 2] = clampf(o3, 0.0f, 255.0f);
        } else {
            // Normalized rg + Intensity
            float s = r + g + b + 1e-3f;
            out[i * 3 + 0] = clampf((r / s) * 255.0f, 0.0f, 255.0f);
            out[i * 3 + 1] = clampf((g / s) * 255.0f, 0.0f, 255.0f);
            out[i * 3 + 2] = (r + g + b) * 0.33333333f;
        }
    }
}

static void resize_rgb_bilinear(const uint8_t* src, int sH, int sW, uint8_t* dst, int dH, int dW) {
    float scaleY = (float)sH / (float)dH;
    float scaleX = (float)sW / (float)dW;
    for (int y = 0; y < dH; ++y) {
        float sy = (y + 0.5f) * scaleY - 0.5f;
        int y0 = clampi((int)std::floor(sy), 0, sH - 1);
        int y1 = std::min(y0 + 1, sH - 1);
        float fy = clampf(sy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dW; ++x) {
            float sx = (x + 0.5f) * scaleX - 0.5f;
            int x0 = clampi((int)std::floor(sx), 0, sW - 1);
            int x1 = std::min(x0 + 1, sW - 1);
            float fx = clampf(sx - x0, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float v00 = src[((size_t)y0 * sW + x0) * 3 + c];
                float v01 = src[((size_t)y0 * sW + x1) * 3 + c];
                float v10 = src[((size_t)y1 * sW + x0) * 3 + c];
                float v11 = src[((size_t)y1 * sW + x1) * 3 + c];
                float v = (1 - fy) * ((1 - fx) * v00 + fx * v01) + fy * ((1 - fx) * v10 + fx * v11);
                dst[((size_t)y * dW + x) * 3 + c] = (uint8_t)clampi((int)std::lround(v), 0, 255);
            }
        }
    }
}

// =========================================================================
// Felzenszwalb-Huttenlocher Segmentation
// =========================================================================
struct Edge {
    int a, b;
    float w;
};

struct UF {
    std::vector<int> p, sz, rnk;
    std::vector<float> threshold;
    explicit UF(int n, float k) : p(n), sz(n, 1), rnk(n, 0), threshold(n, k) {
        std::iota(p.begin(), p.end(), 0);
    }
    int find(int x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    int join(int x, int y) {
        x = find(x); y = find(y);
        if (x == y) return x;
        if (rnk[x] < rnk[y]) std::swap(x, y);
        p[y] = x;
        sz[x] += sz[y];
        if (rnk[x] == rnk[y]) rnk[x]++;
        return x;
    }
};

static int felzenszwalb(const float* img, int H, int W, float k, int min_size, std::vector<int>& labels) {
    int N = H * W;
    std::vector<Edge> edges;
    edges.reserve((size_t)N * 4);
    auto add_edge = [&](int y1, int x1, int y2, int x2) {
        int a = y1 * W + x1, b = y2 * W + x2;
        const float* p1 = img + a * 3;
        const float* p2 = img + b * 3;
        float dr = p1[0] - p2[0], dg = p1[1] - p2[1], db = p1[2] - p2[2];
        edges.push_back({a, b, std::sqrt(dr * dr + dg * dg + db * db)});
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x < W - 1) add_edge(y, x, y, x + 1);
            if (y < H - 1) add_edge(y, x, y + 1, x);
            if (x < W - 1 && y < H - 1) add_edge(y, x, y + 1, x + 1);
            if (x < W - 1 && y > 0) add_edge(y, x, y - 1, x + 1);
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.w < b.w; });
    UF uf(N, k);
    for (const auto& e : edges) {
        int a = uf.find(e.a), b = uf.find(e.b);
        if (a != b && e.w <= uf.threshold[a] && e.w <= uf.threshold[b]) {
            int r = uf.join(a, b);
            uf.threshold[r] = e.w + k / (float)uf.sz[r];
        }
    }
    for (const auto& e : edges) {
        int a = uf.find(e.a), b = uf.find(e.b);
        if (a != b && (uf.sz[a] < min_size || uf.sz[b] < min_size)) {
            uf.join(a, b);
        }
    }
    std::vector<int> map_id(N, -1);
    labels.resize(N);
    int n_reg = 0;
    for (int i = 0; i < N; ++i) {
        int r = uf.find(i);
        if (map_id[r] == -1) map_id[r] = n_reg++;
        labels[i] = map_id[r];
    }
    return n_reg;
}

// =========================================================================
// Selective Search (Fast Diversified Multi-Color-Space Hierarchical Merging)
// =========================================================================
static void ss_single_run(const float* cs_img, int H, int W, float k, int min_size,
                          int sim_mode, std::vector<Box>& out_boxes, int strategy_id) {
    // Compute 3-ch smoothed gradients -> 8 orientation bins per channel (24 bins total)
    int N = H * W;
    std::vector<int> labels;
    int n_reg = felzenszwalb(cs_img, H, W, k, min_size, labels);
    if (n_reg <= 0) return;
    if (n_reg > 2500) n_reg = 2500; // safety guard

    const int CBINS = 25;
    const int TBINS = 8;
    const int CHIST = 3 * CBINS; // 75
    const int THIST = 3 * TBINS; // 24

    std::vector<int> sz(n_reg, 0), minx(n_reg, W), miny(n_reg, H), maxx(n_reg, 0), maxy(n_reg, 0);
    std::vector<float> chist((size_t)n_reg * CHIST, 0.0f);
    std::vector<float> thist((size_t)n_reg * THIST, 0.0f);
    std::vector<uint8_t> alive(n_reg, 1);

    // Precompute color and texture bins
    for (int y = 0; y < H; ++y) {
        int ym = y > 0 ? y - 1 : 0;
        int yp = y < H - 1 ? y + 1 : H - 1;
        for (int x = 0; x < W; ++x) {
            int r = labels[y * W + x];
            if (r >= n_reg) continue;
            sz[r]++;
            if (x < minx[r]) minx[r] = x;
            if (x > maxx[r]) maxx[r] = x;
            if (y < miny[r]) miny[r] = y;
            if (y > maxy[r]) maxy[r] = y;

            const float* p = cs_img + (y * W + x) * 3;
            int xm = x > 0 ? x - 1 : 0;
            int xp = x < W - 1 ? x + 1 : W - 1;
            const float* pl = cs_img + (y * W + xm) * 3;
            const float* pr = cs_img + (y * W + xp) * 3;
            const float* pu = cs_img + (ym * W + x) * 3;
            const float* pd = cs_img + (yp * W + x) * 3;
            for (int c = 0; c < 3; ++c) {
                int cb = clampi((int)(p[c] * (CBINS / 256.0f)), 0, CBINS - 1);
                chist[(size_t)r * CHIST + c * CBINS + cb] += 1.0f;
                float gx = pr[c] - pl[c];
                float gy = pd[c] - pu[c];
                float mag = std::sqrt(gx * gx + gy * gy);
                if (mag > 1.0f) {
                    float ang = std::atan2(gy, gx) + 3.14159265f;
                    int tb = clampi((int)(ang * (TBINS / 6.2831853f)), 0, TBINS - 1);
                    thist[(size_t)r * THIST + c * TBINS + tb] += mag;
                }
            }
        }
    }
    // L1 normalize histograms (keep sum=3.0 per chist and sum=3.0 per thist? No, normalize total to 1.0)
    for (int r = 0; r < n_reg; ++r) {
        if (sz[r] == 0) { alive[r] = 0; continue; }
        float* ch = chist.data() + (size_t)r * CHIST;
        float sc = 0.0f;
        for (int i = 0; i < CHIST; ++i) sc += ch[i];
        if (sc > 0.0f) { float inv = 1.0f / sc; for (int i = 0; i < CHIST; ++i) ch[i] *= inv; }
        float* th = thist.data() + (size_t)r * THIST;
        float st = 0.0f;
        for (int i = 0; i < THIST; ++i) st += th[i];
        if (st > 0.0f) { float inv = 1.0f / st; for (int i = 0; i < THIST; ++i) th[i] *= inv; }
    }

    // Build adjacency list
    std::vector<std::vector<int>> adj(n_reg);
    auto add_adj = [&](int a, int b) {
        if (a == b || a >= n_reg || b >= n_reg) return;
        if (a > b) std::swap(a, b);
        adj[a].push_back(b);
        adj[b].push_back(a);
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int a = labels[y * W + x];
            if (x < W - 1) add_adj(a, labels[y * W + x + 1]);
            if (y < H - 1) add_adj(a, labels[(y + 1) * W + x]);
        }
    }
    for (int r = 0; r < n_reg; ++r) {
        auto& v = adj[r];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    float inv_im = 1.0f / (float)N;
    auto calc_sim = [&](int a, int b) -> float {
        float sc = 0.0f, st = 0.0f;
        if (sim_mode == 0 || sim_mode == 1) {
            const float* ca = chist.data() + (size_t)a * CHIST;
            const float* cb = chist.data() + (size_t)b * CHIST;
            for (int i = 0; i < CHIST; ++i) sc += std::min(ca[i], cb[i]);
        }
        if (sim_mode == 0 || sim_mode == 2) {
            const float* ta = thist.data() + (size_t)a * THIST;
            const float* tb = thist.data() + (size_t)b * THIST;
            for (int i = 0; i < THIST; ++i) st += std::min(ta[i], tb[i]);
        }
        float ss = 1.0f - (float)(sz[a] + sz[b]) * inv_im;
        int x1 = std::min(minx[a], minx[b]), x2 = std::max(maxx[a], maxx[b]);
        int y1 = std::min(miny[a], miny[b]), y2 = std::max(maxy[a], maxy[b]);
        float bb = (float)((x2 - x1 + 1) * (y2 - y1 + 1));
        float sf = 1.0f - (bb - (float)(sz[a] + sz[b])) * inv_im;
        if (sim_mode == 0) return sc + st + ss + sf;
        if (sim_mode == 1) return sc + ss + sf; // color + size + fill
        if (sim_mode == 2) return st + ss + sf; // texture + size + fill
        return ss + sf;
    };

    // Emit initial regions
    int max_regions = n_reg * 2;
    sz.reserve(max_regions); minx.reserve(max_regions); miny.reserve(max_regions);
    maxx.reserve(max_regions); maxy.reserve(max_regions);
    chist.reserve((size_t)max_regions * CHIST); thist.reserve((size_t)max_regions * THIST);
    alive.reserve(max_regions); adj.reserve(max_regions);

    for (int r = 0; r < n_reg; ++r) {
        if (!alive[r]) continue;
        int bw = maxx[r] - minx[r] + 1, bh = maxy[r] - miny[r] + 1;
        if (bw >= 8 && bh >= 8) {
            out_boxes.push_back({(float)minx[r], (float)miny[r], (float)maxx[r], (float)maxy[r], 0.25f, strategy_id});
        }
    }

    // Max-heap with lazy deletion: O(E log E) instead of O(V*E)!
    struct PairSim {
        float s;
        int a, b;
        bool operator<(const PairSim& o) const { return s < o.s; }
    };
    std::priority_queue<PairSim> pq;
    for (int a = 0; a < n_reg; ++a) {
        if (!alive[a]) continue;
        for (int b : adj[a]) {
            if (b > a && alive[b]) pq.push({calc_sim(a, b), a, b});
        }
    }

    int cur_alive = 0;
    for (int r = 0; r < n_reg; ++r) cur_alive += alive[r];
    int step = 0;
    while (cur_alive > 1 && !pq.empty()) {
        PairSim top = pq.top();
        pq.pop();
        int a = top.a, b = top.b;
        if (!alive[a] || !alive[b]) continue;
        // Merge a and b into new region nr
        int nr = (int)alive.size();
        alive[a] = 0; alive[b] = 0;
        cur_alive--;
        int nsz = sz[a] + sz[b];
        int nx1 = std::min(minx[a], minx[b]), nx2 = std::max(maxx[a], maxx[b]);
        int ny1 = std::min(miny[a], miny[b]), ny2 = std::max(maxy[a], maxy[b]);
        sz.push_back(nsz); minx.push_back(nx1); maxx.push_back(nx2);
        miny.push_back(ny1); maxy.push_back(ny2); alive.push_back(1);

        chist.resize((size_t)(nr + 1) * CHIST);
        thist.resize((size_t)(nr + 1) * THIST);
        float wa = (float)sz[a] / (float)nsz, wb = (float)sz[b] / (float)nsz;
        for (int i = 0; i < CHIST; ++i)
            chist[(size_t)nr * CHIST + i] = wa * chist[(size_t)a * CHIST + i] + wb * chist[(size_t)b * CHIST + i];
        for (int i = 0; i < THIST; ++i)
            thist[(size_t)nr * THIST + i] = wa * thist[(size_t)a * THIST + i] + wb * thist[(size_t)b * THIST + i];

        // Gather unique alive neighbors of a and b
        std::vector<int> nb;
        for (int x : adj[a]) if (alive[x]) nb.push_back(x);
        for (int x : adj[b]) if (alive[x]) nb.push_back(x);
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        adj.push_back(nb);
        for (int x : nb) adj[x].push_back(nr);

        for (int x : nb) {
            pq.push({calc_sim(nr, x), nr, x});
        }

        step++;
        float merge_score = 0.25f + 0.75f * ((float)step / (float)(n_reg + 1));
        int bw = nx2 - nx1 + 1, bh = ny2 - ny1 + 1;
        if (bw >= 10 && bh >= 10) {
            out_boxes.push_back({(float)nx1, (float)ny1, (float)nx2, (float)ny2, merge_score, strategy_id});
        }
    }
}

extern "C" {

// Selective Search proposals.
// mode=0: fast (4 configs), mode=1: standard/rich (8 configs), mode=2: ultra (12 configs)
// out_boxes: float32 [max_out, 6] -> x1, y1, x2, y2 (1-based original coords), score, count
int selective_search(const uint8_t* rgb, int H, int W, int work_max_dim, int mode,
                     float* out_boxes, int max_out) {
    float scale = 1.0f;
    int wH = H, wW = W;
    std::vector<uint8_t> buf;
    const uint8_t* wrgb = rgb;
    if (std::max(H, W) > work_max_dim) {
        scale = (float)work_max_dim / (float)std::max(H, W);
        wH = std::max(32, (int)std::lround(H * scale));
        wW = std::max(32, (int)std::lround(W * scale));
        buf.resize((size_t)wH * wW * 3);
        resize_rgb_bilinear(rgb, H, W, buf.data(), wH, wW);
        wrgb = buf.data();
    }

    struct Config { int cspace; float k; int min_sz; int sim; };
    std::vector<Config> cfgs;
    if (mode == 0) {
        cfgs = {
            {1, 100.0f, 80, 0},   // Lab, k=100, all
            {2, 100.0f, 80, 0},   // HSV, k=100, all
            {3, 200.0f, 120, 1},  // Opponent, k=200, color+sz+fill
            {0, 150.0f, 100, 2},  // RGB, k=150, tex+sz+fill
        };
    } else if (mode == 1) {
        cfgs = {
            {1, 50.0f, 50, 0},
            {1, 150.0f, 100, 0},
            {2, 80.0f, 60, 0},
            {2, 200.0f, 120, 1},
            {3, 100.0f, 80, 0},
            {3, 250.0f, 150, 2},
            {4, 100.0f, 80, 0},
            {0, 150.0f, 100, 2},
        };
    } else {
        cfgs = {
            {1, 50.0f, 40, 0}, {1, 120.0f, 80, 1}, {1, 250.0f, 120, 2},
            {2, 50.0f, 40, 0}, {2, 150.0f, 100, 1}, {2, 250.0f, 140, 2},
            {3, 80.0f, 60, 0}, {3, 200.0f, 120, 0},
            {4, 80.0f, 60, 0}, {4, 200.0f, 120, 1},
            {0, 80.0f, 60, 0}, {0, 200.0f, 120, 2},
        };
    }

    std::vector<Box> raw;
    raw.reserve(8000);
    std::vector<float> cs((size_t)wH * wW * 3), csb((size_t)wH * wW * 3);
    int last_cs = -1;
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        if (cfgs[ci].cspace != last_cs) {
            convert_color_space(wrgb, cs.data(), wH, wW, cfgs[ci].cspace);
            gaussian_blur_3ch(cs.data(), csb.data(), wH, wW, 0.8f);
            last_cs = cfgs[ci].cspace;
        }
        ss_single_run(csb.data(), wH, wW, cfgs[ci].k, cfgs[ci].min_sz, cfgs[ci].sim, raw, (int)ci);
    }

    // Add full image box
    raw.push_back({0.0f, 0.0f, (float)(wW - 1), (float)(wH - 1), 1.0f, 99});

    // Convert to 1-based original image coords and filter tiny/degenerate boxes
    float sx = (float)W / (float)wW;
    float sy = (float)H / (float)wH;
    std::vector<Box> filt;
    filt.reserve(raw.size());
    for (auto& b : raw) {
        float x1 = clampf(b.x1 * sx + 1.0f, 1.0f, (float)W);
        float y1 = clampf(b.y1 * sy + 1.0f, 1.0f, (float)H);
        float x2 = clampf((b.x2 + 1.0f) * sx, x1, (float)W);
        float y2 = clampf((b.y2 + 1.0f) * sy, y1, (float)H);
        float bw = x2 - x1 + 1.0f, bh = y2 - y1 + 1.0f;
        if (bw < 14.0f || bh < 14.0f) continue;
        if (bw * bh < 260.0f) continue;
        float ar = bw / bh;
        if (ar > 7.0f || ar < 1.0f / 7.0f) continue;
        // Deterministic pseudo-random shuffle priority mixed with merge score for diversity
        uint32_t h = (uint32_t)(x1 * 73856093u) ^ (uint32_t)(y1 * 19349663u) ^
                     (uint32_t)(x2 * 83492791u) ^ (uint32_t)(y2 * 2654435761u);
        float pri = b.score * (0.35f + 0.65f * ((h & 0xFFFF) / 65535.0f));
        filt.push_back({x1, y1, x2, y2, pri, b.meta});
    }

    // Deduplicate near-identical boxes (quantized grid + IoU > 0.90) while tracking consensus count
    // Sort by priority desc
    std::sort(filt.begin(), filt.end(), [](const Box& a, const Box& b) { return a.score > b.score; });

    // Fast exact-quantized dedup first
    std::vector<Box> uniq;
    uniq.reserve(max_out * 2);
    std::vector<int> counts;
    counts.reserve(max_out * 2);
    // Bucket by coarse center/size to avoid scanning all uniq boxes!
    const int NBK = 1024;
    std::vector<std::vector<int>> buckets(NBK);
    for (const auto& b : filt) {
        int qx1 = (int)(b.x1 * 0.25f), qy1 = (int)(b.y1 * 0.25f);
        int qx2 = (int)(b.x2 * 0.25f), qy2 = (int)(b.y2 * 0.25f);
        bool dup = false;
        // Check against recent/similar boxes? Exact bin hash is faster, let's check via IoU against small bucket!
        float bb[4] = {b.x1, b.y1, b.x2, b.y2};
        float bcx = 0.5f * (b.x1 + b.x2), bcy = 0.5f * (b.y1 + b.y2);
        float bloga = std::log((b.x2 - b.x1 + 1.0f) * (b.y2 - b.y1 + 1.0f));
        int hx = clampi((int)(bcx / 64.0f), 0, 7);
        int hy = clampi((int)(bcy / 64.0f), 0, 7);
        int ha = clampi((int)(bloga * 1.4f) - 6, 0, 15);
        int bk = ((hx << 7) | (hy << 4) | ha) & (NBK - 1);
        for (int idx_u : buckets[bk]) {
            float ub[4] = {uniq[idx_u].x1, uniq[idx_u].y1, uniq[idx_u].x2, uniq[idx_u].y2};
            if (box_iou_1b(ub, bb) > 0.88f) {
                counts[idx_u]++;
                if (b.score > uniq[idx_u].score) uniq[idx_u].score = b.score;
                dup = true;
                break;
            }
        }
        (void)qx1; (void)qy1; (void)qx2; (void)qy2;
        if (!dup) {
            int nid = (int)uniq.size();
            uniq.push_back(b);
            counts.push_back(1);
            buckets[bk].push_back(nid);
            if ((int)uniq.size() >= max_out * 2) break;
        }
    }

    // Re-rank by consensus + score diversity (keep top max_out)
    std::vector<int> idx(uniq.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        float sa = uniq[a].score + 0.18f * std::log1p((float)counts[a]);
        float sb = uniq[b].score + 0.18f * std::log1p((float)counts[b]);
        return sa > sb;
    });
    int n_out = std::min(max_out, (int)idx.size());
    for (int i = 0; i < n_out; ++i) {
        int k = idx[i];
        out_boxes[i * 6 + 0] = uniq[k].x1;
        out_boxes[i * 6 + 1] = uniq[k].y1;
        out_boxes[i * 6 + 2] = uniq[k].x2;
        out_boxes[i * 6 + 3] = uniq[k].y2;
        out_boxes[i * 6 + 4] = uniq[k].score;
        out_boxes[i * 6 + 5] = (float)counts[k];
    }
    return n_out;
}

// =========================================================================
// Fast NMS & Soft-NMS
// =========================================================================
int nms_boxes(const float* boxes, const float* scores, int N, float iou_thresh, int max_keep, int* out_idx) {
    if (N <= 0) return 0;
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    std::vector<uint8_t> sup(N, 0);
    int keep = 0;
    for (int i = 0; i < N; ++i) {
        int a = order[i];
        if (sup[a]) continue;
        out_idx[keep++] = a;
        if (keep >= max_keep) break;
        const float* ba = boxes + a * 4;
        for (int j = i + 1; j < N; ++j) {
            int b = order[j];
            if (sup[b]) continue;
            if (box_iou_1b(ba, boxes + b * 4) > iou_thresh) sup[b] = 1;
        }
    }
    return keep;
}

int soft_nms_boxes(const float* boxes, const float* scores, int N,
                   float sigma, float score_thresh, int method, float iou_thresh,
                   int max_keep, int* out_idx, float* out_scores) {
    // method: 0=linear, 1=gaussian
    if (N <= 0) return 0;
    std::vector<float> sc(scores, scores + N);
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0);
    int keep = 0;
    while (!active.empty() && keep < max_keep) {
        int best_pos = 0;
        float best_s = sc[active[0]];
        for (size_t i = 1; i < active.size(); ++i) {
            if (sc[active[i]] > best_s) { best_s = sc[active[i]]; best_pos = (int)i; }
        }
        int a = active[best_pos];
        if (best_s < score_thresh) break;
        out_idx[keep] = a;
        out_scores[keep] = best_s;
        keep++;
        active[best_pos] = active.back();
        active.pop_back();
        const float* ba = boxes + a * 4;
        size_t w = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            int b = active[i];
            float ov = box_iou_1b(ba, boxes + b * 4);
            if (method == 1) {
                sc[b] *= std::exp(-(ov * ov) / sigma);
            } else if (ov > iou_thresh) {
                sc[b] *= (1.0f - ov);
            }
            if (sc[b] >= score_thresh) active[w++] = b;
        }
        active.resize(w);
    }
    return keep;
}

// =========================================================================
// Fast Multi-Scale Color Gradient Edge Map + EdgeBoxes
// =========================================================================
void compute_color_edge_map(const uint8_t* rgb, int H, int W, float* out_mag, float* out_ori) {
    std::vector<float> f((size_t)H * W * 3), fb((size_t)H * W * 3);
    convert_color_space(rgb, f.data(), H, W, 1); // Lab
    gaussian_blur_3ch(f.data(), fb.data(), H, W, 1.0f);
    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            const float* pl = fb.data() + ((size_t)y * W + xm) * 3;
            const float* pr = fb.data() + ((size_t)y * W + xp) * 3;
            const float* pu = fb.data() + ((size_t)ym * W + x) * 3;
            const float* pd = fb.data() + ((size_t)yp * W + x) * 3;
            float best_m2 = -1.0f, best_gx = 0.0f, best_gy = 0.0f;
            float sum_m2 = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float gx = (pr[c] - pl[c]) * 0.5f;
                float gy = (pd[c] - pu[c]) * 0.5f;
                float m2 = gx * gx + gy * gy;
                sum_m2 += m2 * (c == 0 ? 1.0f : 0.7f);
                if (m2 > best_m2) { best_m2 = m2; best_gx = gx; best_gy = gy; }
            }
            float mag = std::sqrt(sum_m2) / 50.0f;
            out_mag[(size_t)y * W + x] = clampf(mag, 0.0f, 1.0f);
            float ori = std::atan2(best_gy, best_gx); // gradient normal angle (-pi..pi)
            if (ori < 0) ori += 3.14159265f;
            out_ori[(size_t)y * W + x] = ori; // [0, pi)
        }
    }
}

// Fast EdgeBoxes using edge NMS + integral image + boundary straddling penalty
// Works on ANY edge map (color gradient or Structured Edge Forest!)
int edge_boxes(const float* mag_in, const float* ori_in, int H, int W,
               int work_max_dim, float alpha, float beta, float min_score,
               int max_out, float* out_boxes) {
    float scale = 1.0f;
    int wH = H, wW = W;
    std::vector<float> mag_b, ori_b;
    const float* mag = mag_in;
    const float* ori = ori_in;
    if (std::max(H, W) > work_max_dim) {
        scale = (float)work_max_dim / (float)std::max(H, W);
        wH = std::max(32, (int)std::lround(H * scale));
        wW = std::max(32, (int)std::lround(W * scale));
        mag_b.resize((size_t)wH * wW);
        ori_b.resize((size_t)wH * wW);
        for (int y = 0; y < wH; ++y) {
            int sy = clampi((int)std::lround(y / scale), 0, H - 1);
            for (int x = 0; x < wW; ++x) {
                int sx = clampi((int)std::lround(x / scale), 0, W - 1);
                mag_b[(size_t)y * wW + x] = mag_in[(size_t)sy * W + sx];
                ori_b[(size_t)y * wW + x] = ori_in[(size_t)sy * W + sx];
            }
        }
        mag = mag_b.data(); ori = ori_b.data();
    }

    // Edge Non-Maximum Suppression along gradient normal
    std::vector<float> e((size_t)wH * wW, 0.0f);
    for (int y = 1; y < wH - 1; ++y) {
        for (int x = 1; x < wW - 1; ++x) {
            float m = mag[y * wW + x];
            if (m < 0.04f) continue;
            float a = ori[y * wW + x];
            float dx = std::cos(a), dy = std::sin(a);
            float m1 = mag[clampi((int)std::lround(y + dy), 0, wH - 1) * wW + clampi((int)std::lround(x + dx), 0, wW - 1)];
            float m2 = mag[clampi((int)std::lround(y - dy), 0, wH - 1) * wW + clampi((int)std::lround(x - dx), 0, wW - 1)];
            if (m >= m1 && m >= m2) e[y * wW + x] = m;
        }
    }

    // Downsample edge map by stride=2 for fast integral scoring + fast straddling computation
    int gH = (wH + 1) / 2, gW = (wW + 1) / 2;
    std::vector<float> gm((size_t)gH * gW, 0.0f);
    std::vector<float> go((size_t)gH * gW, 0.0f);
    std::vector<float> gx_sum((size_t)gH * gW, 0.0f), gy_sum((size_t)gH * gW, 0.0f);
    for (int y = 0; y < wH; ++y) {
        int gy = y / 2;
        for (int x = 0; x < wW; ++x) {
            int gx = x / 2;
            float v = e[y * wW + x];
            if (v > 0.0f) {
                gm[gy * gW + gx] += v;
                float a = ori[y * wW + x] * 2.0f;
                gx_sum[gy * gW + gx] += v * std::cos(a);
                gy_sum[gy * gW + gx] += v * std::sin(a);
            }
        }
    }
    for (int i = 0; i < gH * gW; ++i) {
        if (gm[i] > 0.0f) {
            float a = 0.5f * std::atan2(gy_sum[i], gx_sum[i]);
            if (a < 0) a += 3.14159265f;
            go[i] = a; // gradient normal angle
        }
    }

    // Integral image of gm
    int IW = gW + 1;
    std::vector<float> ii((size_t)(gH + 1) * IW, 0.0f);
    for (int y = 0; y < gH; ++y) {
        float row = 0.0f;
        for (int x = 0; x < gW; ++x) {
            row += gm[y * gW + x];
            ii[(y + 1) * IW + (x + 1)] = ii[y * IW + (x + 1)] + row;
        }
    }
    // Integral images of horizontal-edge (|cos(ori)| < 0.5 -> normal vertical -> edge horizontal) and vertical-edge magnitudes
    std::vector<float> iih((size_t)(gH + 1) * IW, 0.0f), iiv((size_t)(gH + 1) * IW, 0.0f);
    for (int y = 0; y < gH; ++y) {
        float rh = 0.0f, rv = 0.0f;
        for (int x = 0; x < gW; ++x) {
            float m = gm[y * gW + x];
            float c = std::abs(std::cos(go[y * gW + x])); // 1 if vertical edge (normal horiz), 0 if horiz edge
            float s = std::abs(std::sin(go[y * gW + x])); // 1 if horiz edge (normal vert)
            rv += m * c;
            rh += m * s;
            iih[(y + 1) * IW + (x + 1)] = iih[y * IW + (x + 1)] + rh;
            iiv[(y + 1) * IW + (x + 1)] = iiv[y * IW + (x + 1)] + rv;
        }
    }
    auto rect_sum = [&](const std::vector<float>& I, int x1, int y1, int x2, int y2) -> float {
        x1 = clampi(x1, 0, gW); y1 = clampi(y1, 0, gH);
        x2 = clampi(x2, 0, gW); y2 = clampi(y2, 0, gH);
        if (x2 <= x1 || y2 <= y1) return 0.0f;
        return I[y2 * IW + x2] - I[y1 * IW + x2] - I[y2 * IW + x1] + I[y1 * IW + x1];
    };

    // Multi-scale sliding window scoring with EdgeBoxes-style border/interior-ring contrast!
    // Intuition: true object box has strong aligned contours ALONG its perimeter (horiz on top/bot, vert on left/right),
    // low crossing edges perpendicular to its border, and high edge energy inside compared to box size!
    float kappa = 1.5f;
    float step_sc = std::sqrt(1.0f / alpha);
    std::vector<Box> cands;
    cands.reserve(30000);
    float min_ar = 0.25f, max_ar = 4.0f;
    int max_dim = std::min(gH, gW);
    for (float s = 12.0f; s <= (float)std::max(gH, gW) * 1.1f; s *= step_sc) {
        for (float ar = min_ar; ar <= max_ar; ar *= step_sc) {
            int bw = (int)std::lround(s * std::sqrt(ar));
            int bh = (int)std::lround(s / std::sqrt(ar));
            if (bw < 8 || bh < 8 || bw > gW || bh > gH) continue;
            if (bw * bh < 80) continue;
            int sx_step = std::max(2, (int)std::floor(bw * (1.0f - alpha) * 0.65f));
            int sy_step = std::max(2, (int)std::floor(bh * (1.0f - alpha) * 0.65f));
            int bnd = std::max(1, std::min(3, std::min(bw, bh) / 10));
            float norm = std::pow((float)(bw + bh) * 0.5f, kappa);
            for (int y = 0; y <= gH - bh; y += sy_step) {
                for (int x = 0; x <= gW - bw; x += sx_step) {
                    int x2 = x + bw, y2 = y + bh;
                    float tot = rect_sum(ii, x, y, x2, y2);
                    if (tot < 0.5f) continue;
                    // Inner box (exclude 15% border) vs ring
                    int ix1 = x + bnd, iy1 = y + bnd, ix2 = x2 - bnd, iy2 = y2 - bnd;
                    float inner = rect_sum(ii, ix1, iy1, ix2, iy2);
                    float ring = tot - inner;
                    // Aligned contours on borders
                    float top_h = rect_sum(iih, x, y, x2, y + bnd);
                    float bot_h = rect_sum(iih, x, y2 - bnd, x2, y2);
                    float lft_v = rect_sum(iiv, x, y, x + bnd, y2);
                    float rgt_v = rect_sum(iiv, x2 - bnd, y, x2, y2);
                    float aligned = top_h + bot_h + lft_v + rgt_v;
                    // Crossing (straddling) contours on borders
                    float top_v = rect_sum(iiv, x, y, x2, y + bnd);
                    float bot_v = rect_sum(iiv, x, y2 - bnd, x2, y2);
                    float lft_h = rect_sum(iih, x, y, x + bnd, y2);
                    float rgt_h = rect_sum(iih, x2 - bnd, y, x2, y2);
                    float crossing = top_v + bot_v + lft_h + rgt_h;
                    // Also subtract small outer-ring density (penalize cutting across textured clutter)
                    float sc = (inner + 1.8f * aligned - 1.5f * crossing - 0.35f * ring) / (norm + 1.0f);
                    // Bonus when all 4 sides have nonzero aligned contour support
                    int sides = (top_h > 0.25f) + (bot_h > 0.25f) + (lft_v > 0.25f) + (rgt_v > 0.25f);
                    sc *= (0.55f + 0.12f * sides);
                    if (sc > min_score) {
                        cands.push_back({(float)(x * 2), (float)(y * 2), (float)(x2 * 2 - 1), (float)(y2 * 2 - 1), sc, sides});
                    }
                }
            }
        }
    }
    (void)max_dim;
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    if (cands.size() > 6000) cands.resize(6000);

    // NMS with threshold beta
    float sx = (float)W / (float)wW;
    float sy = (float)H / (float)wH;
    std::vector<Box> kept;
    kept.reserve(max_out);
    for (const auto& c : cands) {
        float x1 = clampf(c.x1 * sx + 1.0f, 1.0f, (float)W);
        float y1 = clampf(c.y1 * sy + 1.0f, 1.0f, (float)H);
        float x2 = clampf((c.x2 + 1.0f) * sx, x1, (float)W);
        float y2 = clampf((c.y2 + 1.0f) * sy, y1, (float)H);
        float bb[4] = {x1, y1, x2, y2};
        bool dup = false;
        for (const auto& k : kept) {
            float kb[4] = {k.x1, k.y1, k.x2, k.y2};
            if (box_iou_1b(bb, kb) > beta) { dup = true; break; }
        }
        if (!dup) {
            kept.push_back({x1, y1, x2, y2, c.score, c.meta});
            if ((int)kept.size() >= max_out) break;
        }
    }
    for (size_t i = 0; i < kept.size(); ++i) {
        out_boxes[i * 5 + 0] = kept[i].x1;
        out_boxes[i * 5 + 1] = kept[i].y1;
        out_boxes[i * 5 + 2] = kept[i].x2;
        out_boxes[i * 5 + 3] = kept[i].y2;
        out_boxes[i * 5 + 4] = kept[i].score;
    }
    return (int)kept.size();
}

// Score arbitrary list of boxes using EdgeBoxes-style contour/border features!
// out_feats: [N_boxes, 10]
void compute_edge_box_features(const float* mag, const float* ori, int H, int W,
                               const float* boxes, int N, float* out_feats) {
    int IW = W + 1;
    std::vector<float> ii((size_t)(H + 1) * IW, 0.0f);
    std::vector<float> iih((size_t)(H + 1) * IW, 0.0f);
    std::vector<float> iiv((size_t)(H + 1) * IW, 0.0f);
    for (int y = 0; y < H; ++y) {
        float rt = 0.0f, rh = 0.0f, rv = 0.0f;
        for (int x = 0; x < W; ++x) {
            float m = mag[(size_t)y * W + x];
            float c = std::abs(std::cos(ori[(size_t)y * W + x]));
            float s = std::abs(std::sin(ori[(size_t)y * W + x]));
            rt += m; rh += m * s; rv += m * c;
            ii[(y + 1) * IW + (x + 1)] = ii[y * IW + (x + 1)] + rt;
            iih[(y + 1) * IW + (x + 1)] = iih[y * IW + (x + 1)] + rh;
            iiv[(y + 1) * IW + (x + 1)] = iiv[y * IW + (x + 1)] + rv;
        }
    }
    auto rs = [&](const std::vector<float>& I, int x1, int y1, int x2, int y2) -> float {
        x1 = clampi(x1, 0, W); y1 = clampi(y1, 0, H);
        x2 = clampi(x2, 0, W); y2 = clampi(y2, 0, H);
        if (x2 <= x1 || y2 <= y1) return 0.0f;
        return I[y2 * IW + x2] - I[y1 * IW + x2] - I[y2 * IW + x1] + I[y1 * IW + x1];
    };
    float img_mean = ii[H * IW + W] / std::max(1.0f, (float)(H * W));
    for (int i = 0; i < N; ++i) {
        int x1 = clampi((int)(boxes[i * 4 + 0] - 1.0f), 0, W - 1);
        int y1 = clampi((int)(boxes[i * 4 + 1] - 1.0f), 0, H - 1);
        int x2 = clampi((int)(boxes[i * 4 + 2]), x1 + 1, W);
        int y2 = clampi((int)(boxes[i * 4 + 3]), y1 + 1, H);
        int bw = x2 - x1, bh = y2 - y1;
        float area = (float)(bw * bh);
        int bnd = std::max(2, std::min(8, std::min(bw, bh) / 10));
        int ix1 = x1 + bnd, iy1 = y1 + bnd, ix2 = x2 - bnd, iy2 = y2 - bnd;
        float tot = rs(ii, x1, y1, x2, y2);
        float inner = rs(ii, ix1, iy1, ix2, iy2);
        float iarea = (float)std::max(1, (ix2 - ix1) * (iy2 - iy1));
        float barea = std::max(1.0f, area - iarea);
        float top_h = rs(iih, x1, y1, x2, y1 + bnd) / std::max(1.0f, (float)(bw * bnd));
        float bot_h = rs(iih, x1, y2 - bnd, x2, y2) / std::max(1.0f, (float)(bw * bnd));
        float lft_v = rs(iiv, x1, y1, x1 + bnd, y2) / std::max(1.0f, (float)(bh * bnd));
        float rgt_v = rs(iiv, x2 - bnd, y1, x2, y2) / std::max(1.0f, (float)(bh * bnd));
        float top_v = rs(iiv, x1, y1, x2, y1 + bnd) / std::max(1.0f, (float)(bw * bnd));
        float bot_v = rs(iiv, x1, y2 - bnd, x2, y2) / std::max(1.0f, (float)(bw * bnd));
        float lft_h = rs(iih, x1, y1, x1 + bnd, y2) / std::max(1.0f, (float)(bh * bnd));
        float rgt_h = rs(iih, x2 - bnd, y1, x2, y2) / std::max(1.0f, (float)(bh * bnd));
        // Expanded outer ring (1.3x)
        int ex1 = clampi(x1 - (int)(bw * 0.15f), 0, W);
        int ey1 = clampi(y1 - (int)(bh * 0.15f), 0, H);
        int ex2 = clampi(x2 + (int)(bw * 0.15f), 0, W);
        int ey2 = clampi(y2 + (int)(bh * 0.15f), 0, H);
        float ext = rs(ii, ex1, ey1, ex2, ey2) - tot;
        float earea = std::max(1.0f, (float)((ex2 - ex1) * (ey2 - ey1)) - area);

        float* o = out_feats + i * 10;
        o[0] = (tot / area) / (img_mean + 1e-4f);
        o[1] = inner / iarea;
        o[2] = (tot - inner) / barea;
        o[3] = ext / earea;
        o[4] = (top_h + bot_h + lft_v + rgt_v) * 0.25f;
        o[5] = (top_v + bot_v + lft_h + rgt_h) * 0.25f;
        o[6] = o[4] - o[5]; // aligned - crossing!
        o[7] = std::min(std::min(top_h, bot_h), std::min(lft_v, rgt_v)); // weakest side!
        o[8] = (o[1] + 1e-4f) / (o[3] + 1e-4f); // interior vs outer ring ratio
        o[9] = (inner * 1.0f + (top_h + bot_h) * bw * bnd * 1.5f + (lft_v + rgt_v) * bh * bnd * 1.5f -
                (top_v + bot_v) * bw * bnd - (lft_h + rgt_h) * bh * bnd) / (std::pow((bw + bh) * 0.5f, 1.5f) + 1.0f);
    }
}

// =========================================================================
// Fast Felzenszwalb 31-channel HOG (FHOG) + ROI Bilinear Pooling
// =========================================================================
void compute_fhog(const uint8_t* rgb, int H, int W, int cell, float* out, int* out_ch, int* out_cw) {
    // 18 signed orientations + 9 unsigned + 4 texture energy = 31 channels
    static const float uu[9] = {1.0f, 0.9397f, 0.7660f, 0.5000f, 0.1736f, -0.1736f, -0.5000f, -0.7660f, -0.9397f};
    static const float vv[9] = {0.0f, 0.3420f, 0.6428f, 0.8660f, 0.9848f, 0.9848f, 0.8660f, 0.6428f, 0.3420f};
    int bh = H / cell;
    int bw = W / cell;
    if (bh < 3 || bw < 3) { *out_ch = 0; *out_cw = 0; return; }
    int ch = bh - 2;
    int cw = bw - 2;
    *out_ch = ch; *out_cw = cw;

    std::vector<float> hist((size_t)bh * bw * 18, 0.0f);
    for (int y = 1; y < H - 1; ++y) {
        int yc = y / cell;
        if (yc >= bh) continue;
        float yp = ((float)y + 0.5f) / (float)cell - 0.5f;
        int iyp = (int)std::floor(yp);
        float vy0 = yp - iyp;
        float vy1 = 1.0f - vy0;
        for (int x = 1; x < W - 1; ++x) {
            float xp = ((float)x + 0.5f) / (float)cell - 0.5f;
            int ixp = (int)std::floor(xp);
            float vx0 = xp - ixp;
            float vx1 = 1.0f - vx0;

            const uint8_t* p = rgb + ((size_t)y * W + x) * 3;
            float best_v = -1.0f, dx = 0.0f, dy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float gx = (float)p[3 + c] - (float)p[-3 + c];
                float gy = (float)p[(size_t)W * 3 + c] - (float)p[-(size_t)W * 3 + c];
                float v = gx * gx + gy * gy;
                if (v > best_v) { best_v = v; dx = gx; dy = gy; }
            }
            float best_dot = -1.0f;
            int best_o = 0;
            for (int o = 0; o < 9; ++o) {
                float dot = uu[o] * dx + vv[o] * dy;
                if (dot > best_dot) { best_dot = dot; best_o = o; }
                else if (-dot > best_dot) { best_dot = -dot; best_o = o + 9; }
            }
            float v = std::sqrt(best_v);
            if (ixp >= 0 && iyp >= 0 && ixp < bw && iyp < bh)
                hist[((size_t)iyp * bw + ixp) * 18 + best_o] += vx1 * vy1 * v;
            if (ixp + 1 >= 0 && iyp >= 0 && ixp + 1 < bw && iyp < bh)
                hist[((size_t)iyp * bw + ixp + 1) * 18 + best_o] += vx0 * vy1 * v;
            if (ixp >= 0 && iyp + 1 >= 0 && ixp < bw && iyp + 1 < bh)
                hist[((size_t)(iyp + 1) * bw + ixp) * 18 + best_o] += vx1 * vy0 * v;
            if (ixp + 1 >= 0 && iyp + 1 >= 0 && ixp + 1 < bw && iyp + 1 < bh)
                hist[((size_t)(iyp + 1) * bw + ixp + 1) * 18 + best_o] += vx0 * vy0 * v;
        }
    }

    // Cell norms over 9 unsigned orientations
    std::vector<float> norm((size_t)bh * bw, 0.0f);
    for (int i = 0; i < bh * bw; ++i) {
        float s = 0.0f;
        for (int o = 0; o < 9; ++o) {
            float t = hist[(size_t)i * 18 + o] + hist[(size_t)i * 18 + o + 9];
            s += t * t;
        }
        norm[i] = s;
    }

    const float eps = 1e-4f;
    for (int y = 0; y < ch; ++y) {
        int hy = y + 1;
        for (int x = 0; x < cw; ++x) {
            int hx = x + 1;
            float n1 = 1.0f / std::sqrt(norm[hy * bw + hx] + norm[hy * bw + hx + 1] + norm[(hy + 1) * bw + hx] + norm[(hy + 1) * bw + hx + 1] + eps);
            float n2 = 1.0f / std::sqrt(norm[hy * bw + hx] + norm[hy * bw + hx + 1] + norm[(hy - 1) * bw + hx] + norm[(hy - 1) * bw + hx + 1] + eps);
            float n3 = 1.0f / std::sqrt(norm[hy * bw + hx] + norm[hy * bw + hx - 1] + norm[(hy + 1) * bw + hx] + norm[(hy + 1) * bw + hx - 1] + eps);
            float n4 = 1.0f / std::sqrt(norm[hy * bw + hx] + norm[hy * bw + hx - 1] + norm[(hy - 1) * bw + hx] + norm[(hy - 1) * bw + hx - 1] + eps);

            float* dst = out + ((size_t)y * cw + x) * 31;
            const float* src = hist.data() + ((size_t)hy * bw + hx) * 18;
            float t1 = 0, t2 = 0, t3 = 0, t4 = 0;
            for (int o = 0; o < 18; ++o) {
                float h1 = std::min(src[o] * n1, 0.2f);
                float h2 = std::min(src[o] * n2, 0.2f);
                float h3 = std::min(src[o] * n3, 0.2f);
                float h4 = std::min(src[o] * n4, 0.2f);
                dst[o] = 0.5f * (h1 + h2 + h3 + h4);
                t1 += h1; t2 += h2; t3 += h3; t4 += h4;
            }
            for (int o = 0; o < 9; ++o) {
                float s = src[o] + src[o + 9];
                float h1 = std::min(s * n1, 0.2f);
                float h2 = std::min(s * n2, 0.2f);
                float h3 = std::min(s * n3, 0.2f);
                float h4 = std::min(s * n4, 0.2f);
                dst[18 + o] = 0.5f * (h1 + h2 + h3 + h4);
            }
            dst[27] = 0.2357f * t1;
            dst[28] = 0.2357f * t2;
            dst[29] = 0.2357f * t3;
            dst[30] = 0.2357f * t4;
        }
    }
}

// Pool FHOG map [fH, fW, 31] into [N, gh, gw, 31] for given boxes (with optional pad_frac).
// Note: maps 1-based pixel coords into FHOG cell coords (with 1-cell border stripped).
void pool_fhog_rois(const float* fhog, int fH, int fW, int cell,
                    const float* boxes, int N, int gh, int gw, float pad_frac, float* out) {
    int out_dim = gh * gw * 31;
    #pragma omp parallel for schedule(static) if(N > 64)
    for (int i = 0; i < N; ++i) {
        float x1 = boxes[i * 4 + 0] - 1.0f;
        float y1 = boxes[i * 4 + 1] - 1.0f;
        float x2 = boxes[i * 4 + 2] - 1.0f;
        float y2 = boxes[i * 4 + 3] - 1.0f;
        float bw = x2 - x1, bh = y2 - y1;
        x1 -= bw * pad_frac; x2 += bw * pad_frac;
        y1 -= bh * pad_frac; y2 += bh * pad_frac;
        // FHOG cell (0,0) corresponds to pixel center (1.5*cell, 1.5*cell)
        float fx1 = x1 / (float)cell - 1.0f;
        float fy1 = y1 / (float)cell - 1.0f;
        float fx2 = x2 / (float)cell - 1.0f;
        float fy2 = y2 / (float)cell - 1.0f;
        float fw = std::max(0.5f, fx2 - fx1);
        float fh = std::max(0.5f, fy2 - fy1);
        float* dst = out + (size_t)i * out_dim;
        for (int gy = 0; gy < gh; ++gy) {
            float cy = fy1 + ((gy + 0.5f) / (float)gh) * fh - 0.5f;
            int y0 = clampi((int)std::floor(cy), 0, fH - 1);
            int y1i = std::min(y0 + 1, fH - 1);
            float wy = clampf(cy - y0, 0.0f, 1.0f);
            for (int gx = 0; gx < gw; ++gx) {
                float cx = fx1 + ((gx + 0.5f) / (float)gw) * fw - 0.5f;
                int x0 = clampi((int)std::floor(cx), 0, fW - 1);
                int x1i = std::min(x0 + 1, fW - 1);
                float wx = clampf(cx - x0, 0.0f, 1.0f);
                const float* p00 = fhog + ((size_t)y0 * fW + x0) * 31;
                const float* p01 = fhog + ((size_t)y0 * fW + x1i) * 31;
                const float* p10 = fhog + ((size_t)y1i * fW + x0) * 31;
                const float* p11 = fhog + ((size_t)y1i * fW + x1i) * 31;
                float w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx;
                float w10 = wy * (1 - wx), w11 = wy * wx;
                float* d = dst + ((size_t)gy * gw + gx) * 31;
                for (int c = 0; c < 31; ++c) {
                    d[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                }
            }
        }
    }
}

// =========================================================================
// Fast Dense SIFT (128-d RootSIFT) + Opponent/Lab Color-Gradient+Moment (96+24=120-d)
// =========================================================================
// Computes dense SIFT descriptors at grid points (stride, bin_size).
// out_desc: [max_pts, 128], out_xy: [max_pts, 2] (center x, y in 1-based original coords)
static void build_8ori_grad(const float* ch, int H, int W, float* ori_planes) {
    // ori_planes: [8, H, W]
    std::memset(ori_planes, 0, (size_t)8 * H * W * sizeof(float));
    const float inv_step = 8.0f / 6.2831853f;
    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            float gx = (ch[(size_t)y * W + xp] - ch[(size_t)y * W + xm]) * 0.5f;
            float gy = (ch[(size_t)yp * W + x] - ch[(size_t)ym * W + x]) * 0.5f;
            float mag = std::sqrt(gx * gx + gy * gy);
            if (mag < 1e-4f) continue;
            float ang = std::atan2(gy, gx);
            if (ang < 0.0f) ang += 6.2831853f;
            float fb = ang * inv_step;
            int b0 = ((int)std::floor(fb)) & 7;
            int b1 = (b0 + 1) & 7;
            float w1 = fb - std::floor(fb);
            float w0 = 1.0f - w1;
            size_t idx = (size_t)y * W + x;
            ori_planes[(size_t)b0 * H * W + idx] = mag * w0;
            ori_planes[(size_t)b1 * H * W + idx] = mag * w1;
        }
    }
}

// Fast integral image for a single float plane [H, W] -> [H+1, W+1]
static void build_integral_plane(const float* src, int H, int W, float* ii) {
    int IW = W + 1;
    std::memset(ii, 0, (size_t)IW * sizeof(float));
    for (int y = 0; y < H; ++y) {
        float row = 0.0f;
        ii[(size_t)(y + 1) * IW] = 0.0f;
        for (int x = 0; x < W; ++x) {
            row += src[(size_t)y * W + x];
            ii[(size_t)(y + 1) * IW + x + 1] = ii[(size_t)y * IW + x + 1] + row;
        }
    }
}

int compute_dense_sift(const uint8_t* rgb, int H, int W, int bin_size, int stride,
                       int root_norm, float* out_desc, float* out_xy, int max_pts) {
    // Convert to luminance float
    size_t N = (size_t)H * W;
    std::vector<float> gray(N), gblur(N);
    for (size_t i = 0; i < N; ++i)
        gray[i] = 0.299f * rgb[i * 3] + 0.587f * rgb[i * 3 + 1] + 0.114f * rgb[i * 3 + 2];
    // Light smoothing
    float sig = std::max(0.5f, (float)bin_size * 0.16f);
    int rad = (int)std::ceil(2.0f * sig);
    if (rad > 3) rad = 3;
    float k[7], ks = 0.0f;
    for (int i = -rad; i <= rad; ++i) { k[i + rad] = std::exp(-(float)(i * i) / (2.0f * sig * sig)); ks += k[i + rad]; }
    for (int i = 0; i < 2 * rad + 1; ++i) k[i] /= ks;
    std::vector<float> tmp(N);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float s = 0;
            for (int i = -rad; i <= rad; ++i) s += k[i + rad] * gray[(size_t)y * W + clampi(x + i, 0, W - 1)];
            tmp[(size_t)y * W + x] = s;
        }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float s = 0;
            for (int i = -rad; i <= rad; ++i) s += k[i + rad] * tmp[(size_t)clampi(y + i, 0, H - 1) * W + x];
            gblur[(size_t)y * W + x] = s;
        }

    // Build 8 orientation integral images (box-smoothed SIFT cell histograms -> ultra-fast!)
    std::vector<float> ori(8 * N);
    build_8ori_grad(gblur.data(), H, W, ori.data());
    int IW = W + 1;
    std::vector<float> iis((size_t)8 * (H + 1) * IW);
    for (int o = 0; o < 8; ++o) {
        build_integral_plane(ori.data() + (size_t)o * N, H, W, iis.data() + (size_t)o * (H + 1) * IW);
    }

    int patch = 4 * bin_size;
    int cnt = 0;
    size_t plane_sz = (size_t)(H + 1) * IW;
    for (int y = 0; y + patch <= H; y += stride) {
        for (int x = 0; x + patch <= W; x += stride) {
            if (cnt >= max_pts) return cnt;
            float* d = out_desc + (size_t)cnt * 128;
            float norm2 = 0.0f;
            for (int cy = 0; cy < 4; ++cy) {
                int y0 = y + cy * bin_size, y1 = y0 + bin_size;
                for (int cx = 0; cx < 4; ++cx) {
                    int x0 = x + cx * bin_size, x1 = x0 + bin_size;
                    float* dc = d + (cy * 4 + cx) * 8;
                    for (int o = 0; o < 8; ++o) {
                        const float* I = iis.data() + (size_t)o * plane_sz;
                        float v = std::max(0.0f, I[y1 * IW + x1] - I[y0 * IW + x1] - I[y1 * IW + x0] + I[y0 * IW + x0]);
                        dc[o] = v;
                        norm2 += v * v;
                    }
                }
            }
            float n = std::sqrt(norm2);
            if (n < 1e-3f) {
                // Keep small descriptors as zeros or skip? Better to zero-fill very flat patches -> skip flat!
                continue;
            }
            float inv = 1.0f / (n + 1e-5f);
            float n2 = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float v = std::min(d[i] * inv, 0.2f);
                d[i] = v;
                n2 += v * v;
            }
            if (root_norm) {
                float l1 = 1e-6f;
                for (int i = 0; i < 128; ++i) l1 += d[i];
                float il1 = 1.0f / l1;
                for (int i = 0; i < 128; ++i) d[i] = std::sqrt(d[i] * il1);
            } else {
                float inv2 = 1.0f / (std::sqrt(n2) + 1e-5f);
                for (int i = 0; i < 128; ++i) d[i] *= inv2;
            }
            out_xy[cnt * 2 + 0] = (float)x + patch * 0.5f + 1.0f;
            out_xy[cnt * 2 + 1] = (float)y + patch * 0.5f + 1.0f;
            cnt++;
        }
    }
    return cnt;
}

// Compute Opponent/Lab local Color+Gradient descriptors (96-d: 3ch x 2x2 x 8ori + 24-d: 3ch x 2x2 mean/std = 120-d)
// Actually compact and SUPER discriminative: 120-d per point!
int compute_dense_color_desc(const uint8_t* rgb, int H, int W, int bin_size, int stride,
                             int cspace, float* out_desc, float* out_xy, int max_pts) {
    size_t N = (size_t)H * W;
    std::vector<float> cs(3 * N), csb(3 * N);
    convert_color_space(rgb, cs.data(), H, W, cspace); // e.g. 1=Lab or 3=Opponent
    gaussian_blur_3ch(cs.data(), csb.data(), H, W, std::max(0.6f, bin_size * 0.12f));

    // Separate channels + squared channels for mean/std
    int IW = W + 1;
    size_t plane_sz = (size_t)(H + 1) * IW;
    std::vector<float> ch(N), ori(8 * N);
    std::vector<float> ii_mean(3 * plane_sz), ii_sq(3 * plane_sz), ii_ori(3 * 8 * plane_sz);
    for (int c = 0; c < 3; ++c) {
        std::vector<float> chsq(N);
        for (size_t i = 0; i < N; ++i) {
            float v = (csb[i * 3 + c] - 127.5f) / 64.0f; // approx [-2, 2]
            ch[i] = v;
            chsq[i] = v * v;
        }
        build_integral_plane(ch.data(), H, W, ii_mean.data() + (size_t)c * plane_sz);
        build_integral_plane(chsq.data(), H, W, ii_sq.data() + (size_t)c * plane_sz);
        build_8ori_grad(ch.data(), H, W, ori.data());
        for (int o = 0; o < 8; ++o) {
            build_integral_plane(ori.data() + (size_t)o * N, H, W, ii_ori.data() + ((size_t)c * 8 + o) * plane_sz);
        }
    }

    int patch = 2 * bin_size; // 2x2 subcells of bin_size
    int cnt = 0;
    float inv_area = 1.0f / (float)(bin_size * bin_size);
    for (int y = 0; y + patch <= H; y += stride) {
        for (int x = 0; x + patch <= W; x += stride) {
            if (cnt >= max_pts) return cnt;
            float* d = out_desc + (size_t)cnt * 120;
            // First 96 dims: 3ch x 2x2 x 8ori (L2-normed gradient part per descriptor)
            float gn2 = 0.0f;
            for (int c = 0; c < 3; ++c) {
                for (int cy = 0; cy < 2; ++cy) {
                    int y0 = y + cy * bin_size, y1 = y0 + bin_size;
                    for (int cx = 0; cx < 2; ++cx) {
                        int x0 = x + cx * bin_size, x1 = x0 + bin_size;
                        float* dc = d + (c * 4 + cy * 2 + cx) * 8;
                        for (int o = 0; o < 8; ++o) {
                            const float* I = ii_ori.data() + ((size_t)c * 8 + o) * plane_sz;
                            float v = std::max(0.0f, I[y1 * IW + x1] - I[y0 * IW + x1] - I[y1 * IW + x0] + I[y0 * IW + x0]);
                            dc[o] = v;
                            gn2 += v * v;
                        }
                    }
                }
            }
            float ginv = 1.0f / (std::sqrt(gn2) + 1e-4f);
            float gn2b = 0.0f;
            for (int i = 0; i < 96; ++i) {
                float v = std::min(d[i] * ginv, 0.25f);
                d[i] = v;
                gn2b += v * v;
            }
            float ginv2 = 1.0f / (std::sqrt(gn2b) + 1e-4f);
            for (int i = 0; i < 96; ++i) d[i] *= ginv2;

            // Next 24 dims: 3ch x 2x2 (mean, std)
            float* dm = d + 96;
            for (int c = 0; c < 3; ++c) {
                const float* IM = ii_mean.data() + (size_t)c * plane_sz;
                const float* IS = ii_sq.data() + (size_t)c * plane_sz;
                for (int cy = 0; cy < 2; ++cy) {
                    int y0 = y + cy * bin_size, y1 = y0 + bin_size;
                    for (int cx = 0; cx < 2; ++cx) {
                        int x0 = x + cx * bin_size, x1 = x0 + bin_size;
                        float m = (IM[y1 * IW + x1] - IM[y0 * IW + x1] - IM[y1 * IW + x0] + IM[y0 * IW + x0]) * inv_area;
                        float sq = (IS[y1 * IW + x1] - IS[y0 * IW + x1] - IS[y1 * IW + x0] + IS[y0 * IW + x0]) * inv_area;
                        float v = std::max(0.0f, sq - m * m);
                        int pos = (c * 4 + cy * 2 + cx) * 2;
                        dm[pos + 0] = m * 0.35f;
                        dm[pos + 1] = std::sqrt(v) * 0.6f;
                    }
                }
            }
            out_xy[cnt * 2 + 0] = (float)x + patch * 0.5f + 1.0f;
            out_xy[cnt * 2 + 1] = (float)y + patch * 0.5f + 1.0f;
            cnt++;
        }
    }
    return cnt;
}

// =========================================================================
// Fast Integral-Image Multi-Cue ROI Features:
// Lab hist (24) + HSV hist (24) + Grad Ori (9) + LBP (16) -> 73 interior + 73 ring + 73 diff/chi2-terms = 150-d
// Plus pure Lab/RGB/HSV mean & std (18 interior + 18 ring = 36) -> Total 186-d per box!
// =========================================================================
void compute_roi_color_texture_features(const uint8_t* rgb, int H, int W,
                                        const float* boxes, int N, float* out_feats) {
    // 73 hist bins: Lab (8,8,8=24) + HSV (12,6,6=24) + GradOri (9) + simplified LBP (16) = 73
    // Wait: using integral images for 73 channels takes ~3ms/img and gives EXACT O(1) ROI histograms!
    const int NB = 73;
    const int NM = 9; // RGB(3)+Lab(3)+HSV(3) means (and std for Lab/RGB=6)
    size_t img_n = (size_t)H * W;
    std::vector<float> lab(3 * img_n), hsv(3 * img_n), gray(img_n);
    convert_color_space(rgb, lab.data(), H, W, 1);
    convert_color_space(rgb, hsv.data(), H, W, 2);
    for (size_t i = 0; i < img_n; ++i)
        gray[i] = 0.299f * rgb[i * 3] + 0.587f * rgb[i * 3 + 1] + 0.114f * rgb[i * 3 + 2];

    // Quantize bin index per pixel into 5 separate bin maps + grad mag weight
    std::vector<uint8_t> b_lab0(img_n), b_lab1(img_n), b_lab2(img_n);
    std::vector<uint8_t> b_h(img_n), b_s(img_n), b_v(img_n), b_ori(img_n), b_lbp(img_n);
    std::vector<float> gmag(img_n, 0.0f);
    for (int y = 0; y < H; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            size_t i = (size_t)y * W + x;
            b_lab0[i] = (uint8_t)clampi((int)(lab[i * 3 + 0] * (8.0f / 256.0f)), 0, 7);
            b_lab1[i] = (uint8_t)clampi((int)(lab[i * 3 + 1] * (8.0f / 256.0f)), 0, 7);
            b_lab2[i] = (uint8_t)clampi((int)(lab[i * 3 + 2] * (8.0f / 256.0f)), 0, 7);
            b_h[i] = (uint8_t)clampi((int)(hsv[i * 3 + 0] * (12.0f / 256.0f)), 0, 11);
            b_s[i] = (uint8_t)clampi((int)(hsv[i * 3 + 1] * (6.0f / 256.0f)), 0, 5);
            b_v[i] = (uint8_t)clampi((int)(hsv[i * 3 + 2] * (6.0f / 256.0f)), 0, 5);
            float gx = gray[y * W + xp] - gray[y * W + xm];
            float gy = gray[yp * W + x] - gray[ym * W + x];
            float m = std::sqrt(gx * gx + gy * gy);
            gmag[i] = m;
            float ang = std::atan2(gy, gx);
            if (ang < 0) ang += 3.14159265f;
            b_ori[i] = (uint8_t)clampi((int)(ang * (9.0f / 3.14159265f)), 0, 8);
            // 4-bit + 4-bit compact LBP (8 neighbors thresholded, sum transitions + quadrant -> 16 bins)
            float c = gray[i];
            int code = 0;
            code |= (gray[ym * W + xm] >= c) ? 1 : 0;
            code |= (gray[ym * W + x ] >= c) ? 2 : 0;
            code |= (gray[ym * W + xp] >= c) ? 4 : 0;
            code |= (gray[y  * W + xp] >= c) ? 8 : 0;
            int code2 = 0;
            code2 |= (gray[yp * W + xp] >= c) ? 1 : 0;
            code2 |= (gray[yp * W + x ] >= c) ? 2 : 0;
            code2 |= (gray[yp * W + xm] >= c) ? 4 : 0;
            code2 |= (gray[y  * W + xm] >= c) ? 8 : 0;
            b_lbp[i] = (uint8_t)((code ^ (code2 >> 1)) & 15);
        }
    }

    // Build integral images as float32 for speed (small counts: max 250k fits exact in float32!)
    int IW = W + 1;
    (void)IW;
    // Actually store [H+1, W+1, NB] contiguous -> cache-friendly ROI query!
    // Wait: 501*376*73*4 = 55 MB per image! Too big if parallel across 4 threads.
    // Instead build per-channel [H+1, W+1] ONLY or use uint16/int32 per block? Even better:
    // float32 [H+1, W+1] per NB channel = 55 MB; 4 threads = 220 MB (easily fits in 16 GB, AND we only need 73 ints!).
    // Wait: store uint32_t for integer counts -> exact, or downsample map by stride 2 (250x188*73*4 = 13.7 MB!! 4x faster!).
    int sH = (H + 1) / 2, sW = (W + 1) / 2;
    int sIW = sW + 1;
    size_t sp_sz = (size_t)(sH + 1) * sIW;
    std::vector<float> ii((size_t)NB * sp_sz, 0.0f);
    for (int y = 0; y < H; ++y) {
        int sy = y / 2 + 1;
        for (int x = 0; x < W; ++x) {
            int sx = x / 2 + 1;
            size_t i = (size_t)y * W + x;
            size_t pos = (size_t)sy * sIW + sx;
            ii[(size_t)(0 + b_lab0[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(8 + b_lab1[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(16 + b_lab2[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(24 + b_h[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(36 + b_s[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(42 + b_v[i]) * sp_sz + pos] += 1.0f;
            ii[(size_t)(48 + b_ori[i]) * sp_sz + pos] += gmag[i] * 0.02f;
            ii[(size_t)(57 + b_lbp[i]) * sp_sz + pos] += 1.0f;
        }
    }
    for (int b = 0; b < NB; ++b) {
        float* I = ii.data() + (size_t)b * sp_sz;
        for (int y = 1; y <= sH; ++y) {
            float row = 0.0f;
            for (int x = 1; x <= sW; ++x) {
                row += I[y * sIW + x];
                I[y * sIW + x] = I[(y - 1) * sIW + x] + row;
            }
        }
    }
    // Also integral images for Lab mean+std (6) + RGB mean (3) + total pixel count (already area)
    std::vector<float> im_ii((size_t)(NM + 3) * sp_sz, 0.0f);
    for (int y = 0; y < H; ++y) {
        int sy = y / 2 + 1;
        for (int x = 0; x < W; ++x) {
            int sx = x / 2 + 1;
            size_t i = (size_t)y * W + x;
            size_t pos = (size_t)sy * sIW + sx;
            for (int c = 0; c < 3; ++c) {
                float lv = lab[i * 3 + c] / 255.0f;
                float rv = rgb[i * 3 + c] / 255.0f;
                im_ii[(size_t)c * sp_sz + pos] += lv;
                im_ii[(size_t)(3 + c) * sp_sz + pos] += lv * lv;
                im_ii[(size_t)(6 + c) * sp_sz + pos] += rv;
                im_ii[(size_t)(9 + c) * sp_sz + pos] += hsv[i * 3 + c] / 255.0f;
            }
        }
    }
    for (int b = 0; b < NM + 3; ++b) {
        float* I = im_ii.data() + (size_t)b * sp_sz;
        for (int y = 1; y <= sH; ++y) {
            float row = 0.0f;
            for (int x = 1; x <= sW; ++x) {
                row += I[y * sIW + x];
                I[y * sIW + x] = I[(y - 1) * sIW + x] + row;
            }
        }
    }
    auto qrect = [&](const float* I, int x1, int y1, int x2, int y2) -> float {
        return I[y2 * sIW + x2] - I[y1 * sIW + x2] - I[y2 * sIW + x1] + I[y1 * sIW + x1];
    };
    // Total feature dim per box:
    // 73 interior hist + 73 ring hist + 5 group chi2 fg/bg contrast + 12 interior moments + 12 ring moments + 3 Lab contrast = 178
    const int FDIM = 178;
    const int grp_start[6] = {0, 24, 48, 57, 73};
    for (int i = 0; i < N; ++i) {
        int x1 = clampi((int)((boxes[i * 4 + 0] - 1.0f) * 0.5f), 0, sW - 1);
        int y1 = clampi((int)((boxes[i * 4 + 1] - 1.0f) * 0.5f), 0, sH - 1);
        int x2 = clampi((int)((boxes[i * 4 + 2]) * 0.5f), x1 + 1, sW);
        int y2 = clampi((int)((boxes[i * 4 + 3]) * 0.5f), y1 + 1, sH);
        int bw = x2 - x1, bh = y2 - y1;
        int ex1 = clampi(x1 - std::max(1, bw / 4), 0, sW);
        int ey1 = clampi(y1 - std::max(1, bh / 4), 0, sH);
        int ex2 = clampi(x2 + std::max(1, bw / 4), 0, sW);
        int ey2 = clampi(y2 + std::max(1, bh / 4), 0, sH);
        float in_area = std::max(1.0f, (float)(bw * bh) * 4.0f);
        float ring_area = std::max(1.0f, (float)((ex2 - ex1) * (ey2 - ey1)) * 4.0f - in_area);
        float* o = out_feats + (size_t)i * FDIM;
        float h_in[NB], h_rg[NB];
        for (int b = 0; b < NB; ++b) {
            const float* I = ii.data() + (size_t)b * sp_sz;
            float vin = qrect(I, x1, y1, x2, y2);
            float vtot = qrect(I, ex1, ey1, ex2, ey2);
            h_in[b] = std::max(0.0f, vin);
            h_rg[b] = std::max(0.0f, vtot - vin);
        }
        // Normalize each sub-histogram group to L1 = 1
        float chi2[4] = {0, 0, 0, 0};
        for (int g = 0; g < 4; ++g) {
            int s = grp_start[g], e = grp_start[g + 1];
            float si = 1e-6f, sr = 1e-6f;
            for (int b = s; b < e; ++b) { si += h_in[b]; sr += h_rg[b]; }
            float isi = 1.0f / si, isr = 1.0f / sr;
            float c2 = 0.0f;
            for (int b = s; b < e; ++b) {
                float a = h_in[b] * isi, r = h_rg[b] * isr;
                o[b] = a;
                o[NB + b] = r;
                float d = a - r;
                c2 += (d * d) / (a + r + 1e-5f);
            }
            chi2[g] = c2 * 0.5f;
        }
        int pos = 2 * NB;
        o[pos + 0] = chi2[0]; o[pos + 1] = chi2[1]; o[pos + 2] = chi2[2]; o[pos + 3] = chi2[3];
        o[pos + 4] = (chi2[0] + chi2[1] + chi2[2] + chi2[3]) * 0.25f;
        pos += 5;
        // Lab mean/std (6) + RGB mean (3) + HSV mean (3) for interior and ring
        float lab_in[3], lab_rg[3];
        for (int c = 0; c < 3; ++c) {
            float m_i = qrect(im_ii.data() + (size_t)c * sp_sz, x1, y1, x2, y2) / in_area;
            float s2_i = qrect(im_ii.data() + (size_t)(3 + c) * sp_sz, x1, y1, x2, y2) / in_area;
            o[pos + c] = m_i;
            o[pos + 3 + c] = std::sqrt(std::max(0.0f, s2_i - m_i * m_i));
            lab_in[c] = m_i;
            float m_r = (qrect(im_ii.data() + (size_t)c * sp_sz, ex1, ey1, ex2, ey2) - m_i * in_area) / ring_area;
            float s2_r = (qrect(im_ii.data() + (size_t)(3 + c) * sp_sz, ex1, ey1, ex2, ey2) - s2_i * in_area) / ring_area;
            o[pos + 12 + c] = m_r;
            o[pos + 12 + 3 + c] = std::sqrt(std::max(0.0f, s2_r - m_r * m_r));
            lab_rg[c] = m_r;
            o[pos + 6 + c] = qrect(im_ii.data() + (size_t)(6 + c) * sp_sz, x1, y1, x2, y2) / in_area;
            o[pos + 9 + c] = qrect(im_ii.data() + (size_t)(9 + c) * sp_sz, x1, y1, x2, y2) / in_area;
            o[pos + 12 + 6 + c] = (qrect(im_ii.data() + (size_t)(6 + c) * sp_sz, ex1, ey1, ex2, ey2) - o[pos + 6 + c] * in_area) / ring_area;
            o[pos + 12 + 9 + c] = (qrect(im_ii.data() + (size_t)(9 + c) * sp_sz, ex1, ey1, ex2, ey2) - o[pos + 9 + c] * in_area) / ring_area;
        }
        o[pos + 24] = std::abs(lab_in[0] - lab_rg[0]);
        o[pos + 25] = std::abs(lab_in[1] - lab_rg[1]);
        o[pos + 26] = std::abs(lab_in[2] - lab_rg[2]);
    }
}

// =========================================================================
// Fast O2P Integral-Image Covariance Matrices per ROI
// Returns upper triangle [N, D*(D+1)/2] (centered covariance + mean vector appended)
// D=12 local features: L,a,b, R,G,B, |dx|,|dy|, gmag, laplacian, cos2o, sin2o
// =========================================================================
void compute_roi_cov_matrices(const uint8_t* rgb, int H, int W,
                              const float* boxes, int N, float* out_cov, float* out_mean) {
    const int D = 12;
    const int TRI = D * (D + 1) / 2; // 78
    int sH = (H + 1) / 2, sW = (W + 1) / 2;
    int sIW = sW + 1;
    size_t sp_sz = (size_t)(sH + 1) * sIW;
    size_t img_n = (size_t)H * W;
    std::vector<float> lab(3 * img_n);
    convert_color_space(rgb, lab.data(), H, W, 1);
    std::vector<float> gray(img_n);
    for (size_t i = 0; i < img_n; ++i)
        gray[i] = (0.299f * rgb[i * 3] + 0.587f * rgb[i * 3 + 1] + 0.114f * rgb[i * 3 + 2]) / 255.0f;

    std::vector<float> ii_m((size_t)D * sp_sz, 0.0f);
    std::vector<float> ii_c((size_t)TRI * sp_sz, 0.0f);
    for (int y = 0; y < H; y += 2) {
        int sy = y / 2 + 1;
        int ym = std::max(0, y - 1), yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; x += 2) {
            int sx = x / 2 + 1;
            int xm = std::max(0, x - 1), xp = std::min(W - 1, x + 1);
            size_t i = (size_t)y * W + x;
            float gx = (gray[y * W + xp] - gray[y * W + xm]) * 4.0f;
            float gy = (gray[yp * W + x] - gray[ym * W + x]) * 4.0f;
            float gm = std::sqrt(gx * gx + gy * gy);
            float lap = (gray[y * W + xp] + gray[y * W + xm] + gray[yp * W + x] + gray[ym * W + x] - 4.0f * gray[i]) * 4.0f;
            float invm2 = gm > 1e-4f ? 1.0f / (gm * gm) : 0.0f;
            float f[D];
            f[0] = (lab[i * 3 + 0] - 127.5f) / 127.5f;
            f[1] = (lab[i * 3 + 1] - 127.5f) / 64.0f;
            f[2] = (lab[i * 3 + 2] - 127.5f) / 64.0f;
            f[3] = (rgb[i * 3 + 0] - 127.5f) / 127.5f;
            f[4] = (rgb[i * 3 + 1] - 127.5f) / 127.5f;
            f[5] = (rgb[i * 3 + 2] - 127.5f) / 127.5f;
            f[6] = std::abs(gx);
            f[7] = std::abs(gy);
            f[8] = gm;
            f[9] = std::abs(lap);
            f[10] = (gx * gx - gy * gy) * invm2;
            f[11] = (2.0f * gx * gy) * invm2;
            size_t pos = (size_t)sy * sIW + sx;
            int idx = 0;
            for (int a = 0; a < D; ++a) {
                ii_m[(size_t)a * sp_sz + pos] = f[a];
                for (int b = a; b < D; ++b) {
                    ii_c[(size_t)(idx++) * sp_sz + pos] = f[a] * f[b];
                }
            }
        }
    }
    for (int a = 0; a < D; ++a) {
        float* I = ii_m.data() + (size_t)a * sp_sz;
        for (int y = 1; y <= sH; ++y) {
            float r = 0.0f;
            for (int x = 1; x <= sW; ++x) { r += I[y * sIW + x]; I[y * sIW + x] = I[(y - 1) * sIW + x] + r; }
        }
    }
    for (int a = 0; a < TRI; ++a) {
        float* I = ii_c.data() + (size_t)a * sp_sz;
        for (int y = 1; y <= sH; ++y) {
            float r = 0.0f;
            for (int x = 1; x <= sW; ++x) { r += I[y * sIW + x]; I[y * sIW + x] = I[(y - 1) * sIW + x] + r; }
        }
    }
    for (int i = 0; i < N; ++i) {
        int x1 = clampi((int)((boxes[i * 4 + 0] - 1.0f) * 0.5f), 0, sW - 1);
        int y1 = clampi((int)((boxes[i * 4 + 1] - 1.0f) * 0.5f), 0, sH - 1);
        int x2 = clampi((int)((boxes[i * 4 + 2]) * 0.5f), x1 + 1, sW);
        int y2 = clampi((int)((boxes[i * 4 + 3]) * 0.5f), y1 + 1, sH);
        float inv_a = 1.0f / std::max(1.0f, (float)((x2 - x1) * (y2 - y1)));
        float m[D];
        for (int a = 0; a < D; ++a) {
            const float* I = ii_m.data() + (size_t)a * sp_sz;
            m[a] = (I[y2 * sIW + x2] - I[y1 * sIW + x2] - I[y2 * sIW + x1] + I[y1 * sIW + x1]) * inv_a;
            out_mean[(size_t)i * D + a] = m[a];
        }
        int idx = 0;
        for (int a = 0; a < D; ++a) {
            for (int b = a; b < D; ++b) {
                const float* I = ii_c.data() + (size_t)idx * sp_sz;
                float c = (I[y2 * sIW + x2] - I[y1 * sIW + x2] - I[y2 * sIW + x1] + I[y1 * sIW + x1]) * inv_a - m[a] * m[b];
                if (a == b) c = std::max(0.0f, c) + 1e-3f;
                out_cov[(size_t)i * TRI + idx] = c;
                idx++;
            }
        }
    }
}

// =========================================================================
// Fast Sparse Improved Fisher Vector ROI Pooling!
// Given per-point soft GMM assignments:
//   xy: [M, 2] (x, y in 1-based image coords)
//   kidx: [M, top_m] int32 Gaussian indices
//   q: [M, top_m] float32 posterior weights (sum ~1 per point)
//   xp: [M, D] float32 PCA-projected descriptors
// GMM params:
//   means: [K, D], inv_std: [K, D] (1 / sigma_kd), sqrt_w: [K] (sqrt(pi_k))
// Spatial pyramid layout:
//   pyr_mode: 0 -> 1x1 (1 cell)
//             1 -> 1x1 + 2x2 (5 cells)
//             2 -> 1x1 + 1x3 horizontal strips (4 cells)
//             3 -> 1x1 + 1x3 + 2x2 (8 cells)
// order_mode: 0 -> 1st order only (K*D per cell)
//             1 -> 1st + 2nd order (2*K*D per cell)
// Power-normalized (signed sqrt) + L2-normalized per cell, then L2-normalized globally!
// =========================================================================
void fv_pool_rois(const float* xy, const int32_t* kidx, const float* q, const float* xp,
                  int M, int D, int top_m,
                  const float* means, const float* inv_std, const float* sqrt_w, int K,
                  const float* boxes, int N_roi,
                  int pyr_mode, int order_mode, int include_ring, float ring_expand,
                  float* out_fv) {
    int n_cells = 1;
    if (pyr_mode == 1) n_cells = 5;       // 1x1 + 2x2
    else if (pyr_mode == 2) n_cells = 4;  // 1x1 + 1x3 (3 horizontal rows)
    else if (pyr_mode == 3) n_cells = 8;  // 1x1 + 1x3 + 2x2
    else if (pyr_mode == 4) n_cells = 2;  // 1x1 + 1x2 (top/bot) -> wait: mode 4 reserved for custom
    int total_cells = n_cells + (include_ring ? 1 : 0);
    int fv_per_cell = (order_mode ? 2 : 1) * K * D;
    int total_dim = total_cells * fv_per_cell;
    const float inv_sqrt2 = 0.70710678f;

    #pragma omp parallel for schedule(dynamic, 16) if(N_roi > 32)
    for (int ri = 0; ri < N_roi; ++ri) {
        float x1 = boxes[ri * 4 + 0];
        float y1 = boxes[ri * 4 + 1];
        float x2 = boxes[ri * 4 + 2];
        float y2 = boxes[ri * 4 + 3];
        float bw = std::max(1.0f, x2 - x1);
        float bh = std::max(1.0f, y2 - y1);
        float mx = (x1 + x2) * 0.5f;
        float my = (y1 + y2) * 0.5f;
        float rx1 = x1 - bw * ring_expand, rx2 = x2 + bw * ring_expand;
        float ry1 = y1 - bh * ring_expand, ry2 = y2 + bh * ring_expand;
        float inv_bw = 1.0f / bw, inv_bh = 1.0f / bh;

        float* fv = out_fv + (size_t)ri * total_dim;
        std::memset(fv, 0, (size_t)total_dim * sizeof(float));
        std::vector<float> csum(total_cells, 0.0f);

        for (int p = 0; p < M; ++p) {
            float px = xy[p * 2 + 0];
            float py = xy[p * 2 + 1];
            bool inside = (px >= x1 && px <= x2 && py >= y1 && py <= y2);
            if (!inside) {
                if (include_ring && px >= rx1 && px <= rx2 && py >= ry1 && py <= ry2) {
                    int rc = n_cells;
                    csum[rc] += 1.0f;
                    float* fvc = fv + (size_t)rc * fv_per_cell;
                    const float* xvec = xp + (size_t)p * D;
                    for (int m = 0; m < top_m; ++m) {
                        int k = kidx[p * top_m + m];
                        float wq = q[p * top_m + m];
                        if (wq < 1e-4f) continue;
                        const float* mk = means + (size_t)k * D;
                        const float* isk = inv_std + (size_t)k * D;
                        float* u = fvc + (size_t)k * D;
                        if (order_mode) {
                            float* v = fvc + (size_t)(K + k) * D;
                            for (int d = 0; d < D; ++d) {
                                float z = (xvec[d] - mk[d]) * isk[d];
                                u[d] += wq * z;
                                v[d] += wq * (z * z - 1.0f);
                            }
                        } else {
                            for (int d = 0; d < D; ++d) {
                                u[d] += wq * (xvec[d] - mk[d]) * isk[d];
                            }
                        }
                    }
                }
                continue;
            }
            // Determine active cells inside box
            int clist[4];
            int nc = 1;
            clist[0] = 0;
            if (pyr_mode == 1) {
                int gx = px >= mx ? 1 : 0;
                int gy = py >= my ? 1 : 0;
                clist[nc++] = 1 + gy * 2 + gx;
            } else if (pyr_mode == 2) {
                int gy = clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                clist[nc++] = 1 + gy;
            } else if (pyr_mode == 3) {
                int gy3 = clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                clist[nc++] = 1 + gy3;
                int gx = px >= mx ? 1 : 0;
                int gy = py >= my ? 1 : 0;
                clist[nc++] = 4 + gy * 2 + gx;
            } else if (pyr_mode == 4) {
                clist[nc++] = py >= my ? 1 : 1; // fallback
            }
            for (int ci = 0; ci < nc; ++ci) csum[clist[ci]] += 1.0f;
            const float* xvec = xp + (size_t)p * D;
            for (int m = 0; m < top_m; ++m) {
                int k = kidx[p * top_m + m];
                float wq = q[p * top_m + m];
                if (wq < 1e-4f) continue;
                const float* mk = means + (size_t)k * D;
                const float* isk = inv_std + (size_t)k * D;
                // Compute z once
                float zbuf[128];
                float z2buf[128];
                for (int d = 0; d < D; ++d) {
                    float z = (xvec[d] - mk[d]) * isk[d];
                    zbuf[d] = wq * z;
                    if (order_mode) z2buf[d] = wq * (z * z - 1.0f);
                }
                for (int ci = 0; ci < nc; ++ci) {
                    float* fvc = fv + (size_t)clist[ci] * fv_per_cell;
                    float* u = fvc + (size_t)k * D;
                    for (int d = 0; d < D; ++d) u[d] += zbuf[d];
                    if (order_mode) {
                        float* v = fvc + (size_t)(K + k) * D;
                        for (int d = 0; d < D; ++d) v[d] += z2buf[d];
                    }
                }
            }
            (void)inv_bw;
        }

        // Normalize each cell (GMM weight scaling + signed sqrt + L2 norm)
        float gnorm2 = 0.0f;
        for (int c = 0; c < total_cells; ++c) {
            float* fvc = fv + (size_t)c * fv_per_cell;
            if (csum[c] < 1e-4f) continue;
            float inv_t = 1.0f / csum[c];
            float cnorm2 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float scale_u = inv_t / (sqrt_w[k] + 1e-6f);
                float* u = fvc + (size_t)k * D;
                for (int d = 0; d < D; ++d) {
                    float val = u[d] * scale_u;
                    val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                    u[d] = val;
                    cnorm2 += val * val;
                }
                if (order_mode) {
                    float scale_v = scale_u * inv_sqrt2;
                    float* v = fvc + (size_t)(K + k) * D;
                    for (int d = 0; d < D; ++d) {
                        float val = v[d] * scale_v;
                        val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                        v[d] = val;
                        cnorm2 += val * val;
                    }
                }
            }
            if (cnorm2 > 1e-12f) {
                // Upweight 1x1 slightly vs subcells
                float cw = (c == 0) ? 1.0f : ((include_ring && c == n_cells) ? 0.65f : 0.7f);
                float inv_cn = cw / std::sqrt(cnorm2);
                for (int i = 0; i < fv_per_cell; ++i) {
                    fvc[i] *= inv_cn;
                    gnorm2 += fvc[i] * fvc[i];
                }
            }
        }
        if (gnorm2 > 1e-12f) {
            float inv_g = 1.0f / std::sqrt(gnorm2);
            for (int i = 0; i < total_dim; ++i) fv[i] *= inv_g;
        }
    }
}

// Fast fused Fisher Vector ROI Pooling + Linear Scoring!
// Never materializes [N_roi, total_dim] in Python -> scores 1,500 ROIs with K=64, D=64, SPM in milliseconds!
// W: [n_cls, total_dim], b: [n_cls], out_scores: [N_roi, n_cls]
void fv_score_rois(const float* xy, const int32_t* kidx, const float* q, const float* xp,
                   int M, int D, int top_m,
                   const float* means, const float* inv_std, const float* sqrt_w, int K,
                   const float* boxes, int N_roi,
                   int pyr_mode, int order_mode, int include_ring, float ring_expand,
                   const float* W, const float* b, int n_cls, float* out_scores) {
    int n_cells = 1;
    if (pyr_mode == 1) n_cells = 5;
    else if (pyr_mode == 2) n_cells = 4;
    else if (pyr_mode == 3) n_cells = 8;
    int total_cells = n_cells + (include_ring ? 1 : 0);
    int fv_per_cell = (order_mode ? 2 : 1) * K * D;
    int total_dim = total_cells * fv_per_cell;
    const float inv_sqrt2 = 0.70710678f;

    #pragma omp parallel if(N_roi > 16)
    {
        std::vector<float> fv(total_dim);
        std::vector<float> csum(total_cells);
        #pragma omp for schedule(dynamic, 16)
        for (int ri = 0; ri < N_roi; ++ri) {
            float x1 = boxes[ri * 4 + 0], y1 = boxes[ri * 4 + 1];
            float x2 = boxes[ri * 4 + 2], y2 = boxes[ri * 4 + 3];
            float bw = std::max(1.0f, x2 - x1), bh = std::max(1.0f, y2 - y1);
            float mx = (x1 + x2) * 0.5f, my = (y1 + y2) * 0.5f;
            float rx1 = x1 - bw * ring_expand, rx2 = x2 + bw * ring_expand;
            float ry1 = y1 - bh * ring_expand, ry2 = y2 + bh * ring_expand;
            float inv_bh = 1.0f / bh;
            std::fill(fv.begin(), fv.end(), 0.0f);
            std::fill(csum.begin(), csum.end(), 0.0f);

            for (int p = 0; p < M; ++p) {
                float px = xy[p * 2 + 0], py = xy[p * 2 + 1];
                bool inside = (px >= x1 && px <= x2 && py >= y1 && py <= y2);
                if (!inside) {
                    if (include_ring && px >= rx1 && px <= rx2 && py >= ry1 && py <= ry2) {
                        int rc = n_cells;
                        csum[rc] += 1.0f;
                        float* fvc = fv.data() + (size_t)rc * fv_per_cell;
                        const float* xvec = xp + (size_t)p * D;
                        for (int m = 0; m < top_m; ++m) {
                            int k = kidx[p * top_m + m];
                            float wq = q[p * top_m + m];
                            if (wq < 1e-4f) continue;
                            const float* mk = means + (size_t)k * D;
                            const float* isk = inv_std + (size_t)k * D;
                            float* u = fvc + (size_t)k * D;
                            if (order_mode) {
                                float* v = fvc + (size_t)(K + k) * D;
                                for (int d = 0; d < D; ++d) {
                                    float z = (xvec[d] - mk[d]) * isk[d];
                                    u[d] += wq * z;
                                    v[d] += wq * (z * z - 1.0f);
                                }
                            } else {
                                for (int d = 0; d < D; ++d) u[d] += wq * (xvec[d] - mk[d]) * isk[d];
                            }
                        }
                    }
                    continue;
                }
                int clist[4];
                int nc = 1;
                clist[0] = 0;
                if (pyr_mode == 1) {
                    clist[nc++] = 1 + (py >= my ? 2 : 0) + (px >= mx ? 1 : 0);
                } else if (pyr_mode == 2) {
                    clist[nc++] = 1 + clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                } else if (pyr_mode == 3) {
                    clist[nc++] = 1 + clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                    clist[nc++] = 4 + (py >= my ? 2 : 0) + (px >= mx ? 1 : 0);
                }
                for (int ci = 0; ci < nc; ++ci) csum[clist[ci]] += 1.0f;
                const float* xvec = xp + (size_t)p * D;
                for (int m = 0; m < top_m; ++m) {
                    int k = kidx[p * top_m + m];
                    float wq = q[p * top_m + m];
                    if (wq < 1e-4f) continue;
                    const float* mk = means + (size_t)k * D;
                    const float* isk = inv_std + (size_t)k * D;
                    float zbuf[128], z2buf[128];
                    for (int d = 0; d < D; ++d) {
                        float z = (xvec[d] - mk[d]) * isk[d];
                        zbuf[d] = wq * z;
                        if (order_mode) z2buf[d] = wq * (z * z - 1.0f);
                    }
                    for (int ci = 0; ci < nc; ++ci) {
                        float* fvc = fv.data() + (size_t)clist[ci] * fv_per_cell;
                        float* u = fvc + (size_t)k * D;
                        for (int d = 0; d < D; ++d) u[d] += zbuf[d];
                        if (order_mode) {
                            float* v = fvc + (size_t)(K + k) * D;
                            for (int d = 0; d < D; ++d) v[d] += z2buf[d];
                        }
                    }
                }
            }

            float gnorm2 = 0.0f;
            for (int c = 0; c < total_cells; ++c) {
                float* fvc = fv.data() + (size_t)c * fv_per_cell;
                if (csum[c] < 1e-4f) continue;
                float inv_t = 1.0f / csum[c];
                float cnorm2 = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float scale_u = inv_t / (sqrt_w[k] + 1e-6f);
                    float* u = fvc + (size_t)k * D;
                    for (int d = 0; d < D; ++d) {
                        float val = u[d] * scale_u;
                        val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                        u[d] = val; cnorm2 += val * val;
                    }
                    if (order_mode) {
                        float scale_v = scale_u * inv_sqrt2;
                        float* v = fvc + (size_t)(K + k) * D;
                        for (int d = 0; d < D; ++d) {
                            float val = v[d] * scale_v;
                            val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                            v[d] = val; cnorm2 += val * val;
                        }
                    }
                }
                if (cnorm2 > 1e-12f) {
                    float cw = (c == 0) ? 1.0f : ((include_ring && c == n_cells) ? 0.65f : 0.7f);
                    float inv_cn = cw / std::sqrt(cnorm2);
                    for (int i = 0; i < fv_per_cell; ++i) { fvc[i] *= inv_cn; gnorm2 += fvc[i] * fvc[i]; }
                }
            }
            if (gnorm2 > 1e-12f) {
                float inv_g = 1.0f / std::sqrt(gnorm2);
                for (int i = 0; i < total_dim; ++i) fv[i] *= inv_g;
            }
            float* os = out_scores + (size_t)ri * n_cls;
            for (int c = 0; c < n_cls; ++c) {
                const float* wc = W + (size_t)c * total_dim;
                float s = b[c];
                for (int i = 0; i < total_dim; ++i) s += wc[i] * fv[i];
                os[c] = s;
            }
        }
    }
}


// Ultra-fast exact sparse Fisher Vector scoring!
// Takes W_T: [total_dim, n_cls] (row-major contiguous classes!) and b: [n_cls].
// Uses y-sorted descriptor index + active-Gaussian tracking + zero-skip SIMD dot products!
void fv_score_rois_fast(const float* xy, const int32_t* kidx, const float* q, const float* xp,
                        int M, int D, int top_m,
                        const float* means, const float* inv_std, const float* sqrt_w, int K,
                        const float* boxes, int N_roi,
                        int pyr_mode, int order_mode, int include_ring, float ring_expand,
                        const float* W_T, const float* b, int n_cls, float* out_scores) {
    int n_cells = 1;
    if (pyr_mode == 1) n_cells = 5;
    else if (pyr_mode == 2) n_cells = 4;
    else if (pyr_mode == 3) n_cells = 8;
    int total_cells = n_cells + (include_ring ? 1 : 0);
    int fv_per_cell = (order_mode ? 2 : 1) * K * D;
    int total_dim = total_cells * fv_per_cell;
    const float inv_sqrt2 = 0.70710678f;

    // Sort descriptors once by y coordinate for O(log M + local) ROI scanning!
    std::vector<int> ord(M);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return xy[a * 2 + 1] < xy[b * 2 + 1]; });
    std::vector<float> s_y(M), s_x(M), s_q((size_t)M * top_m), s_xp((size_t)M * D);
    std::vector<int32_t> s_k((size_t)M * top_m);
    for (int i = 0; i < M; ++i) {
        int oi = ord[i];
        s_x[i] = xy[oi * 2 + 0];
        s_y[i] = xy[oi * 2 + 1];
        std::memcpy(&s_k[(size_t)i * top_m], &kidx[(size_t)oi * top_m], (size_t)top_m * sizeof(int32_t));
        std::memcpy(&s_q[(size_t)i * top_m], &q[(size_t)oi * top_m], (size_t)top_m * sizeof(float));
        std::memcpy(&s_xp[(size_t)i * D], &xp[(size_t)oi * D], (size_t)D * sizeof(float));
    }

    // Precompute scaled inv_std / sqrt_w and check if ring active
    #pragma omp parallel if(N_roi > 32)
    {
        std::vector<float> ubuf((size_t)total_cells * K * D);
        std::vector<float> vbuf((size_t)(order_mode ? total_cells * K * D : 1));
        std::vector<float> csum(total_cells);
        std::vector<uint8_t> kused((size_t)total_cells * K);
        std::vector<float> c_scores((size_t)total_cells * n_cls);
        std::vector<float> c_norm2(total_cells);
        std::vector<int> active_c; active_c.reserve(total_cells);
        std::vector<float> tmp_u(D), tmp_v(D);
        std::vector<float> cell_tot(n_cls);

        #pragma omp for schedule(dynamic, 16)
        for (int ri = 0; ri < N_roi; ++ri) {
            float x1 = boxes[ri * 4 + 0], y1 = boxes[ri * 4 + 1];
            float x2 = boxes[ri * 4 + 2], y2 = boxes[ri * 4 + 3];
            float bw = std::max(1.0f, x2 - x1), bh = std::max(1.0f, y2 - y1);
            float mx = (x1 + x2) * 0.5f, my = (y1 + y2) * 0.5f;
            float rx1 = include_ring ? (x1 - bw * ring_expand) : x1;
            float rx2 = include_ring ? (x2 + bw * ring_expand) : x2;
            float ry1 = include_ring ? (y1 - bh * ring_expand) : y1;
            float ry2 = include_ring ? (y2 + bh * ring_expand) : y2;
            float inv_bh = 1.0f / bh;

            // Binary search Y range
            int p_lo = (int)(std::lower_bound(s_y.begin(), s_y.end(), ry1) - s_y.begin());
            int p_hi = (int)(std::upper_bound(s_y.begin() + p_lo, s_y.end(), ry2) - s_y.begin());

            std::fill(csum.begin(), csum.end(), 0.0f);
            std::fill(kused.begin(), kused.end(), 0);
            // Only zero buffers lazily when kused[c*K+k] transitions 0 -> 1!

            for (int p = p_lo; p < p_hi; ++p) {
                float px = s_x[p];
                if (px < rx1 || px > rx2) continue;
                float py = s_y[p];
                bool inside = (px >= x1 && px <= x2 && py >= y1 && py <= y2);
                int clist[4];
                int nc = 0;
                if (!inside) {
                    if (!include_ring) continue;
                    clist[nc++] = n_cells;
                } else {
                    clist[nc++] = 0;
                    if (pyr_mode == 1) {
                        clist[nc++] = 1 + (py >= my ? 2 : 0) + (px >= mx ? 1 : 0);
                    } else if (pyr_mode == 2) {
                        clist[nc++] = 1 + clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                    } else if (pyr_mode == 3) {
                        clist[nc++] = 1 + clampi((int)((py - y1) * inv_bh * 3.0f), 0, 2);
                        clist[nc++] = 4 + (py >= my ? 2 : 0) + (px >= mx ? 1 : 0);
                    }
                }
                for (int ci = 0; ci < nc; ++ci) csum[clist[ci]] += 1.0f;
                const float* xvec = s_xp.data() + (size_t)p * D;
                for (int m = 0; m < top_m; ++m) {
                    int k = s_k[(size_t)p * top_m + m];
                    float wq = s_q[(size_t)p * top_m + m];
                    if (wq < 1e-4f) continue;
                    const float* mk = means + (size_t)k * D;
                    const float* isk = inv_std + (size_t)k * D;
                    for (int d = 0; d < D; ++d) {
                        float z = (xvec[d] - mk[d]) * isk[d];
                        tmp_u[d] = wq * z;
                        if (order_mode) tmp_v[d] = wq * (z * z - 1.0f);
                    }
                    for (int ci = 0; ci < nc; ++ci) {
                        int c = clist[ci];
                        size_t ck = (size_t)c * K + k;
                        float* u = ubuf.data() + ck * D;
                        if (!kused[ck]) {
                            kused[ck] = 1;
                            std::memcpy(u, tmp_u.data(), (size_t)D * sizeof(float));
                            if (order_mode) std::memcpy(vbuf.data() + ck * D, tmp_v.data(), (size_t)D * sizeof(float));
                        } else {
                            for (int d = 0; d < D; ++d) u[d] += tmp_u[d];
                            if (order_mode) {
                                float* v = vbuf.data() + ck * D;
                                for (int d = 0; d < D; ++d) v[d] += tmp_v[d];
                            }
                        }
                    }
                }
            }

            // Now compute cell norm & cell linear scores ONLY over active (cell, k)!
            float gnorm2 = 0.0f;
            std::fill(cell_tot.begin(), cell_tot.end(), 0.0f);
            for (int c = 0; c < total_cells; ++c) {
                if (csum[c] < 1e-4f) continue;
                float inv_t = 1.0f / csum[c];
                float cnorm2 = 0.0f;
                float* cs = c_scores.data() + (size_t)c * n_cls;
                std::memset(cs, 0, (size_t)n_cls * sizeof(float));
                size_t base_w = (size_t)c * fv_per_cell;
                for (int k = 0; k < K; ++k) {
                    size_t ck = (size_t)c * K + k;
                    if (!kused[ck]) continue;
                    float scale_u = inv_t / (sqrt_w[k] + 1e-6f);
                    const float* u = ubuf.data() + ck * D;
                    const float* wt_u = W_T + (base_w + (size_t)k * D) * n_cls;
                    for (int d = 0; d < D; ++d) {
                        float val = u[d] * scale_u;
                        val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                        cnorm2 += val * val;
                        const float* wr = wt_u + (size_t)d * n_cls;
                        for (int cl = 0; cl < n_cls; ++cl) cs[cl] += val * wr[cl];
                    }
                    if (order_mode) {
                        float scale_v = scale_u * inv_sqrt2;
                        const float* v = vbuf.data() + ck * D;
                        const float* wt_v = W_T + (base_w + (size_t)(K + k) * D) * n_cls;
                        for (int d = 0; d < D; ++d) {
                            float val = v[d] * scale_v;
                            val = val >= 0.0f ? std::sqrt(val) : -std::sqrt(-val);
                            cnorm2 += val * val;
                            const float* wr = wt_v + (size_t)d * n_cls;
                            for (int cl = 0; cl < n_cls; ++cl) cs[cl] += val * wr[cl];
                        }
                    }
                }
                if (cnorm2 > 1e-12f) {
                    float cw = (c == 0) ? 1.0f : ((include_ring && c == n_cells) ? 0.65f : 0.7f);
                    float inv_cn = cw / std::sqrt(cnorm2);
                    gnorm2 += cw * cw;
                    for (int cl = 0; cl < n_cls; ++cl) cell_tot[cl] += cs[cl] * inv_cn;
                }
            }
            float* os = out_scores + (size_t)ri * n_cls;
            if (gnorm2 > 1e-12f) {
                float inv_g = 1.0f / std::sqrt(gnorm2);
                for (int cl = 0; cl < n_cls; ++cl) os[cl] = cell_tot[cl] * inv_g + b[cl];
            } else {
                for (int cl = 0; cl < n_cls; ++cl) os[cl] = b[cl];
            }
        }
    }
    (void)total_dim;
}

// Fast top-m GMM diagonal posterior assignment on [M, D] points -> kidx [M, top_m], q [M, top_m]
void gmm_assign_topk(const float* xp, int M, int D,
                     const float* means, const float* inv_var, const float* log_const, int K,
                     int top_m, int32_t* out_k, float* out_q) {
    // log_const[k] = log(pi_k) - 0.5 * sum_d log(var_kd)
    #pragma omp parallel for schedule(static) if(M > 256)
    for (int p = 0; p < M; ++p) {
        const float* x = xp + (size_t)p * D;
        float top_s[16];
        int32_t top_k[16];
        int tm = std::min(top_m, 16);
        for (int m = 0; m < tm; ++m) { top_s[m] = -1e30f; top_k[m] = 0; }
        for (int k = 0; k < K; ++k) {
            const float* mu = means + (size_t)k * D;
            const float* iv = inv_var + (size_t)k * D;
            float dist = 0.0f;
            for (int d = 0; d < D; ++d) {
                float df = x[d] - mu[d];
                dist += df * df * iv[d];
            }
            float ll = log_const[k] - 0.5f * dist;
            if (ll > top_s[tm - 1]) {
                int pos = tm - 1;
                while (pos > 0 && ll > top_s[pos - 1]) {
                    top_s[pos] = top_s[pos - 1];
                    top_k[pos] = top_k[pos - 1];
                    pos--;
                }
                top_s[pos] = ll;
                top_k[pos] = k;
            }
        }
        float mx = top_s[0];
        float sum = 0.0f;
        for (int m = 0; m < tm; ++m) {
            float e = std::exp(top_s[m] - mx);
            out_q[p * tm + m] = e;
            out_k[p * tm + m] = top_k[m];
            sum += e;
        }
        float inv_s = 1.0f / (sum + 1e-12f);
        for (int m = 0; m < tm; ++m) out_q[p * tm + m] *= inv_s;
    }
}

// Fast exact IoU matrix [N, M]
void iou_matrix_c(const float* a, int N, const float* b, int M, float* out) {
    for (int i = 0; i < N; ++i) {
        const float* ai = a + i * 4;
        for (int j = 0; j < M; ++j) {
            out[(size_t)i * M + j] = box_iou_1b(ai, b + j * 4);
        }
    }
}

// Fast Multi-Scale FHOG Sliding-Window Convolution for WHO / LDA templates
// fhog: [fH, fW, 31], tmpl: [tH, tW, 31] -> out: [fH - tH + 1, fW - tW + 1]
void conv_fhog_template(const float* fhog, int fH, int fW,
                        const float* tmpl, int tH, int tW, float* out) {
    int oH = fH - tH + 1;
    int oW = fW - tW + 1;
    if (oH <= 0 || oW <= 0) return;
    for (int y = 0; y < oH; ++y) {
        for (int x = 0; x < oW; ++x) {
            float s = 0.0f;
            for (int ty = 0; ty < tH; ++ty) {
                const float* fp = fhog + ((size_t)(y + ty) * fW + x) * 31;
                const float* tp = tmpl + (size_t)ty * tW * 31;
                int len = tW * 31;
                for (int k = 0; k < len; ++k) s += fp[k] * tp[k];
            }
            out[(size_t)y * oW + x] = s;
        }
    }
}

} // extern "C"
