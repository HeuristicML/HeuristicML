// Window descriptors: Fisher vectors over dense RootSIFT / colour statistics with
// integral-image pooling, region (mask) pooling through merge trees, warped HOG grids.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;

namespace {
const int BLKS[3] = {16, 8, 16};  // block size (px) of the FV integral images (main, spm, colour)
const int NO = 16;           // orientation bins
const int NCH = 24;          // 16 orient + L,a,b + L2,a2,b2 + 2 pad
struct Gmm {
  int K = 0, D = 0, var = 1, C = 0;
  vector<float> At, Bt, c, mu, is, sc1, sc2;
};
struct Model {
  int d1 = 0, d2 = 0;
  vector<float> P1, m1, P2, m2;
  Gmm g[3];                  // 0: main sift, 1: spm sift, 2: colour
  int spm = 4;
  int hogn = 8;
  int useReg = 0;            // region pooling of the main vocabulary
  int fine = 0;              // fine unsigned-orientation grid (0: off)
  int useCol = 0;            // region pooling of the colour vocabulary
  float levpow = 1.f;
} M;

struct Lev { int w2, h2; float s; vector<float> I; };
struct Work {
  vector<float> bi[3];       // integral images
  vector<float> leaf0, leaf2, node0, node2, locc, nocc;
  vector<float> H2, ns, nc, raw, corner;
  vector<Lev> lev;
};

inline void grad_rows(const uint8_t* im, int W, int H, vector<float>& H2, int w2, int h2, const uint8_t* lab) {
  H2.assign((size_t)w2 * h2 * NCH, 0.f);
  vector<float> buf((size_t)3 * 3 * (W + 2));
  vector<float> dxv(W), dyv(W), mg(W), t(W);
  float* rows[3] = {&buf[0], &buf[3 * (W + 2)], &buf[6 * (W + 2)]};
  auto load = [&](int y, float* r) {
    y = max(0, min(H - 1, y));
    const uint8_t* p = im + (size_t)y * W * 3;
    for (int c = 0; c < 3; c++) { float* q = r + c * (W + 2) + 1; for (int x = 0; x < W; x++) q[x] = p[3 * x + c]; q[-1] = q[0]; q[W] = q[W - 1]; }
  };
  load(-1, rows[0]); load(0, rows[1]);
  int Y = h2 * 2, X = w2 * 2;
  for (int y = 0; y < Y; y++) {
    load(y + 1, rows[2]);
    for (int x = 0; x < X; x++) mg[x] = -1.f;
    for (int c = 0; c < 3; c++) {
      const float *u = rows[0] + c * (W + 2) + 1, *m = rows[1] + c * (W + 2) + 1, *d = rows[2] + c * (W + 2) + 1;
      for (int x = 0; x < X; x++) {
        float dx = m[x + 1] - m[x - 1], dy = d[x] - u[x], g = dx * dx + dy * dy;
        bool b = g > mg[x];
        dxv[x] = b ? dx : dxv[x]; dyv[x] = b ? dy : dyv[x]; mg[x] = b ? g : mg[x];
      }
    }
    for (int x = 0; x < X; x++) {
      float dx = dxv[x], dy = dyv[x], ax = fabsf(dx), ay = fabsf(dy);
      float mx = max(ax, ay), mn = min(ax, ay), a = mn / (mx + 1e-6f), s = a * a;
      float r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
      r = ay > ax ? 1.57079637f - r : r;
      r = dx < 0 ? 3.14159274f - r : r;
      r = dy < 0 ? 6.28318548f - r : r;
      t[x] = r * (NO / 6.28318548f);
      mg[x] = sqrtf(mg[x]);
    }
    float* o = &H2[(size_t)(y >> 1) * w2 * NCH];
    const uint8_t* L = lab + (size_t)y * W * 3;
    for (int x = 0; x < X; x++) {
      float* q = o + (x >> 1) * NCH;
      int b0 = (int)t[x]; float f = t[x] - b0; b0 &= NO - 1; int b1 = (b0 + 1) & (NO - 1);
      q[b0] += mg[x] * (1 - f); q[b1] += mg[x] * f;
      float l = L[3 * x], a = L[3 * x + 1], b = L[3 * x + 2];
      q[16] += l; q[17] += a; q[18] += b; q[19] += l * l; q[20] += a * a; q[21] += b * b;
    }
    swap(rows[0], rows[1]); swap(rows[1], rows[2]);
  }
}

// lattice nodes: 8 orientation bins and 6 colour stats with triangular spatial pooling
void nodes(const vector<float>& H2, int w2, int h2, int& nx, int& ny, vector<float>& ns, vector<float>& nc) {
  nx = (w2 - 4) / 2 + 1; ny = (h2 - 4) / 2 + 1;
  if (w2 < 4 || h2 < 4) { nx = ny = 0; return; }
  const float wt[4] = {.25f, .75f, .75f, .25f};
  vector<float> row((size_t)w2 * NCH);
  ns.resize((size_t)nx * ny * 8); nc.resize((size_t)nx * ny * 6);
  for (int j = 0; j < ny; j++) {
    for (int i = 0; i < w2 * NCH; i++) row[i] = 0;
    for (int k = 0; k < 4; k++) { const float* p = &H2[(size_t)(2 * j + k) * w2 * NCH]; float w = wt[k]; for (int i = 0; i < w2 * NCH; i++) row[i] += w * p[i]; }
    for (int i = 0; i < nx; i++) {
      float a[NCH] = {0};
      for (int k = 0; k < 4; k++) { const float* p = &row[(size_t)(2 * i + k) * NCH]; float w = wt[k]; for (int c = 0; c < NCH; c++) a[c] += w * p[c]; }
      float* o = &ns[((size_t)j * nx + i) * 8];
      for (int b = 0; b < 8; b++) o[b] = a[2 * b] + .5f * (a[(2 * b + 15) & 15] + a[2 * b + 1]);
      float* q = &nc[((size_t)j * nx + i) * 6];
      for (int c = 0; c < 3; c++) { float m = a[16 + c] / 16.f, v = a[19 + c] / 16.f - m * m; q[c] = (m - 128.f) / 64.f; q[3 + c] = sqrtf(max(v, 0.f)) / 32.f; }
    }
  }
}

inline void gather(const vector<float>& ns, const vector<float>& nc, int nx, int i0, int j0, float* sift, float* col) {
  float sum = 0;
  for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
    const float* p = &ns[((size_t)(j0 + j) * nx + i0 + i) * 8];
    float* o = sift + (j * 4 + i) * 8;
    for (int b = 0; b < 8; b++) { o[b] = p[b]; sum += p[b]; }
    const float* q = &nc[((size_t)(j0 + j) * nx + i0 + i) * 6];
    float* c = col + (j * 4 + i) * 6;
    for (int b = 0; b < 6; b++) c[b] = q[b];
  }
  float z = 1.f / (sum + 200.f);
  for (int b = 0; b < 128; b++) sift[b] = sqrtf(sift[b] * z);
}

inline void project(const float* x, const float* P, const float* m, int n, int d, float* y) {
  for (int k = 0; k < d; k++) y[k] = 0;
  for (int i = 0; i < n; i++) { float v = x[i] - m[i]; const float* p = P + (size_t)i * d; for (int k = 0; k < d; k++) y[k] += v * p[k]; }
}

struct Sel { int k; float q; };
inline int posterior(const Gmm& g, const float* y, Sel* sel) {
  float l[256]; int K = g.K, D = g.D;
  for (int k = 0; k < K; k++) l[k] = g.c[k];
  for (int d = 0; d < D; d++) {
    const float *a = &g.At[(size_t)d * K], *b = &g.Bt[(size_t)d * K]; float v = y[d], v2 = v * v;
    for (int k = 0; k < K; k++) l[k] += v * a[k] + v2 * b[k];
  }
  float mx = -1e30f; for (int k = 0; k < K; k++) mx = max(mx, l[k]);
  int n = 0; float s = 0, th = mx - 2.3f;
  for (int k = 0; k < K; k++) if (l[k] > th && n < 8) { float q = expf(l[k] - mx); sel[n++] = {k, q}; s += q; }
  s = 1 / s; for (int i = 0; i < n; i++) sel[i].q *= s;
  return n;
}
// contribution of one descriptor to component k (2D or D values)
inline void contrib(const Gmm& g, const float* y, int k, float q, float* o) {
  const float *mu = &g.mu[(size_t)k * g.D], *is = &g.is[(size_t)k * g.D];
  float a = q * g.sc1[k], b = q * g.sc2[k]; int D = g.D;
  if (g.var) for (int d = 0; d < D; d++) { float u = (y[d] - mu[d]) * is[d]; o[d] = a * u; o[D + d] = b * (u * u - 1); }
  else for (int d = 0; d < D; d++) { float u = (y[d] - mu[d]) * is[d]; o[d] = a * u; }
}
inline void add(float* a, const float* b, int n) { for (int i = 0; i < n; i++) a[i] += b[i]; }

void integral(vector<float>& I, int nw, int nh, int C) {
  // I holds block sums at node (by+1,bx+1); in-place 2D cumulative sum
  for (int y = 1; y < nh; y++) {
    float* r = &I[(size_t)y * nw * C]; const float* u = r - (size_t)nw * C;
    for (int x = 1; x < nw; x++) { float* p = r + (size_t)x * C; const float* q = p - C; for (int c = 0; c < C; c++) p[c] += q[c]; }
    (void)u;
  }
  for (int y = 2; y < nh; y++) {
    float* r = &I[(size_t)y * nw * C]; const float* u = r - (size_t)nw * C; size_t n = (size_t)nw * C;
    for (size_t i = 0; i < n; i++) r[i] += u[i];
  }
}

struct Ref { const float* p; float w; };
inline int corner(const float* I, int nw, int nh, int C, float x, float y, float s, Ref* r) {
  x = max(0.f, min(x, (float)(nw - 1))); y = max(0.f, min(y, (float)(nh - 1)));
  int ix = min((int)x, nw - 2), iy = min((int)y, nh - 2); float fx = x - ix, fy = y - iy; int n = 0;
  const float* b = I + ((size_t)iy * nw + ix) * C;
  if ((1 - fx) * (1 - fy) > 0) r[n++] = {b, s * (1 - fx) * (1 - fy)};
  if (fx * (1 - fy) > 0) r[n++] = {b + C, s * fx * (1 - fy)};
  if ((1 - fx) * fy > 0) r[n++] = {b + (size_t)nw * C, s * (1 - fx) * fy};
  if (fx * fy > 0) r[n++] = {b + (size_t)(nw + 1) * C, s * fx * fy};
  return n;
}
inline void combine(const Ref* r, int n, int C, float* o) {
  int i = 0;
  for (int c = 0; c < C; c++) o[c] = 0;
  for (; i + 3 < n; i += 4) { const float *a = r[i].p, *b = r[i + 1].p, *c_ = r[i + 2].p, *d = r[i + 3].p; float w0 = r[i].w, w1 = r[i + 1].w, w2 = r[i + 2].w, w3 = r[i + 3].w;
    for (int c = 0; c < C; c++) o[c] += w0 * a[c] + w1 * b[c] + w2 * c_[c] + w3 * d[c]; }
  for (; i < n; i++) { const float* a = r[i].p; float w = r[i].w; for (int c = 0; c < C; c++) o[c] += w * a[c]; }
}
// signed square root + L2; the last K entries (occupancies) are treated as their own small block
inline void powl2(const float* x, float* o, int n, float scale) {
  float s = 0;
  for (int i = 0; i < n; i++) s += fabsf(x[i]);
  s = scale / sqrtf(s + 1e-8f);
  for (int i = 0; i < n; i++) o[i] = copysignf(sqrtf(fabsf(x[i])), x[i]) * s;
}
inline void fvnorm(const Gmm& g, const float* x, float* o, float scale) {
  int n = g.C - g.K;
  powl2(x, o, n, scale);
  powl2(x + n, o + n, g.K, scale * 0.35f);
}
const int NGEO = 20;
}  // namespace

extern "C" {
void set_pca(int which, int n, int d, const float* P, const float* m) {
  if (which == 0) { M.d1 = d; M.P1.assign(P, P + n * d); M.m1.assign(m, m + n); }
  else { M.d2 = d; M.P2.assign(P, P + n * d); M.m2.assign(m, m + n); }
}
void set_opts(int spm, int hogn, float levpow, int useReg) { M.spm = spm; M.hogn = hogn; M.levpow = levpow; M.useReg = useReg; }
void set_gmm(int which, int K, int D, const float* w, const float* mu, const float* var, int usevar) {
  Gmm& g = M.g[which];
  g.K = K; g.D = D; g.var = usevar; g.C = K * (usevar ? 2 * D : D) + K;
  g.At.resize(K * D); g.Bt.resize(K * D); g.c.resize(K); g.mu.assign(mu, mu + K * D); g.is.resize(K * D); g.sc1.resize(K); g.sc2.resize(K);
  for (int k = 0; k < K; k++) {
    double c = log(w[k]);
    for (int d = 0; d < D; d++) {
      float v = var[k * D + d], m = mu[k * D + d];
      g.At[d * K + k] = m / v; g.Bt[d * K + k] = -.5f / v; g.is[k * D + d] = 1 / sqrtf(v);
      c += -.5 * log(v) - .5 * m * m / v;
    }
    g.c[k] = (float)c; g.sc1[k] = 1 / sqrtf(w[k]); g.sc2[k] = 1 / sqrtf(2 * w[k]);
  }
}
void feat_layout(int* o) {
  // win0, reg0, col win, col reg, spm, hog, colgrid, fine hog, geo
  int h = M.hogn + 2;
  o[0] = M.g[0].C; o[1] = M.useReg ? M.g[0].C : 0; o[2] = M.g[2].C; o[3] = M.useCol ? M.g[2].C : 0; o[4] = M.spm * M.spm * M.g[1].C; o[5] = h * h * 28; o[6] = h * h * 3; o[7] = M.fine * M.fine * 8; o[8] = NGEO;
}
// raw descriptor sampling for dictionary learning
int desc_sample(int nlev, const uint8_t** bgr, const uint8_t** lab, const int* Ws, const int* Hs, int maxn, unsigned seed, float* sift, float* col) {
  vector<float> H2, ns, nc; int n = 0;
  vector<int> cand;
  int tot = 0; vector<int> per(nlev);
  for (int l = 0; l < nlev; l++) { int nx = (Ws[l] / 2 - 4) / 2 + 1, ny = (Hs[l] / 2 - 4) / 2 + 1; per[l] = max(0, nx - 3) * max(0, ny - 3); tot += per[l] * Ws[0] / Ws[l]; }
  uint32_t r = seed * 2654435761u + 12345;
  for (int l = 0; l < nlev; l++) {
    int w2 = Ws[l] / 2, h2 = Hs[l] / 2, nx, ny;
    grad_rows(bgr[l], Ws[l], Hs[l], H2, w2, h2, lab[l]);
    nodes(H2, w2, h2, nx, ny, ns, nc);
    if (nx < 4 || ny < 4) continue;
    int want = (int)((float)maxn * per[l] * Ws[0] / Ws[l] / tot);
    for (int i = 0; i < want && n < maxn; i++) {
      r ^= r << 13; r ^= r >> 17; r ^= r << 5; int a = r % (nx - 3);
      r ^= r << 13; r ^= r >> 17; r ^= r << 5; int b = r % (ny - 3);
      gather(ns, nc, nx, a, b, sift + (size_t)n * 128, col + (size_t)n * 96); n++;
    }
  }
  return n;
}
// boxes: x0,y0,x1,y1,hier,node (int32). F: nbox x stride
void feat_run(int nlev, const uint8_t** bgr, const uint8_t** lab, const int* Ws, const int* Hs, int W, int H, int flip,
              const uint16_t* labels, int lw, int lh, int nseg, const int32_t* nleaf, const int32_t* nmerge, const uint16_t* merges,
              int nbox, const int32_t* boxes, float* F, int stride, int reuse) {
  static thread_local Work T;
  const Gmm &g0 = M.g[0], &g1 = M.g[1], &g2 = M.g[2];
  int C0 = g0.C, C1 = g1.C, C2 = g2.C, D0 = C0 - g0.K, D1 = C1 - g1.K, D2 = C2 - g2.K;
  int e0 = D0 / g0.K, e1 = D1 / g1.K, e2 = D2 / g2.K;
  int nwv[3], nhv[3]; const int CV[3] = {C0, C1, C2};
  for (int z = 0; z < 3; z++) { nwv[z] = (W + BLKS[z] - 1) / BLKS[z] + 1; nhv[z] = (H + BLKS[z] - 1) / BLKS[z] + 1; if (!reuse) T.bi[z].assign((size_t)nwv[z] * nhv[z] * CV[z], 0.f); }
  int nl = 0; vector<int> lo(nseg);
  for (int s = 0; s < nseg; s++) { lo[s] = nl; nl += nleaf[2 * s]; }
  bool ur = M.useReg, uc = M.useCol;
  if (!reuse) { if (ur) T.leaf0.assign((size_t)nl * C0, 0.f); if (uc) T.leaf2.assign((size_t)nl * C2, 0.f); T.locc.assign(nl, 0.f); T.lev.resize(nlev); }
  if (!reuse) for (int l = 0; l < nlev; l++) {
    int w2 = Ws[l] / 2, h2 = Hs[l] / 2, nx, ny; float s = (float)Ws[l] / W;
    grad_rows(bgr[l], Ws[l], Hs[l], T.H2, w2, h2, lab[l]);
    nodes(T.H2, w2, h2, nx, ny, T.ns, T.nc);
    float wl = powf(1.f / s, M.levpow);
    for (int j = 0; j + 3 < ny; j++) for (int i = 0; i + 3 < nx; i++) {
      float sift[128], col[96], y[128]; Sel sel[8]; float o[256];
      gather(T.ns, T.nc, nx, i, j, sift, col);
      float cx = (4 * i + 10) / s, cy = (4 * j + 10) / s;
      size_t ndv[3]; for (int z = 0; z < 3; z++) ndv[z] = (size_t)(min(nhv[z] - 2, (int)cy / BLKS[z]) + 1) * nwv[z] + min(nwv[z] - 2, (int)cx / BLKS[z]) + 1;
      int px = flip ? (int)(W - 1 - cx) : (int)cx; int lx = max(0, min(lw - 1, px / 4)), ly = min(lh - 1, (int)cy / 4);
      int lf[16]; for (int q = 0; q < nseg; q++) { lf[q] = lo[q] + labels[((size_t)q * lh + ly) * lw + lx]; T.locc[lf[q]] += wl; }
      project(sift, M.P1.data(), M.m1.data(), 128, M.d1, y);
      int n = posterior(g0, y, sel);
      for (int a = 0; a < n; a++) {
        int k = sel[a].k; float q = sel[a].q * wl; contrib(g0, y, k, q, o);
        float* b = &T.bi[0][ndv[0] * C0]; add(b + k * e0, o, e0); b[D0 + k] += q;
        if (ur) for (int z = 0; z < nseg; z++) { float* f = &T.leaf0[(size_t)lf[z] * C0]; add(f + k * e0, o, e0); f[D0 + k] += q; }
      }
      n = posterior(g1, y, sel);
      for (int a = 0; a < n; a++) { int k = sel[a].k; float q = sel[a].q * wl; contrib(g1, y, k, q, o); float* b = &T.bi[1][ndv[1] * C1]; add(b + k * e1, o, e1); b[D1 + k] += q; }
      project(col, M.P2.data(), M.m2.data(), 96, M.d2, y);
      n = posterior(g2, y, sel);
      for (int a = 0; a < n; a++) {
        int k = sel[a].k; float q = sel[a].q * wl; contrib(g2, y, k, q, o);
        float* b = &T.bi[2][ndv[2] * C2]; add(b + k * e2, o, e2); b[D2 + k] += q;
        if (uc) for (int z = 0; z < nseg; z++) { float* f = &T.leaf2[(size_t)lf[z] * C2]; add(f + k * e2, o, e2); f[D2 + k] += q; }
      }
    }
    // integral of 2-px cells
    Lev& L = T.lev[l]; L.w2 = w2; L.h2 = h2; L.s = s; int iw = w2 + 1;
    L.I.assign((size_t)iw * (h2 + 1) * NCH, 0.f);
    for (int y = 0; y < h2; y++) {
      float ac[NCH] = {0}; const float* p = &T.H2[(size_t)y * w2 * NCH]; const float* u = &L.I[(size_t)y * iw * NCH + NCH]; float* o = &L.I[(size_t)(y + 1) * iw * NCH + NCH];
      for (int x = 0; x < w2; x++, p += NCH, u += NCH, o += NCH) for (int c = 0; c < NCH; c++) { ac[c] += p[c]; o[c] = u[c] + ac[c]; }
    }
  }
  if (!reuse) for (int z = 0; z < 3; z++) integral(T.bi[z], nwv[z], nhv[z], CV[z]);
  int lay[9]; feat_layout(lay); int off[10]; off[0] = 0; for (int i = 0; i < 9; i++) off[i + 1] = off[i] + lay[i];
  // region features via merge trees
  int nh2 = 2 * nseg; vector<int> mo(nh2); { int a = 0; for (int h = 0; h < nh2; h++) { mo[h] = a; a += nmerge[h]; } }
  vector<vector<int>> byh(nh2);
  for (int i = 0; i < nbox; i++) if (boxes[6 * i + 4] >= 0) byh[boxes[6 * i + 4]].push_back(i);
  vector<float> regocc(nbox, 0.f);
  for (int h = 0; h < nh2; h++) {
    if (byh[h].empty()) continue;
    int m = nleaf[h], nm = nmerge[h];
    if (ur && T.node0.size() < (size_t)(m + nm) * C0) T.node0.resize((size_t)(m + nm) * C0);
    T.nocc.resize(m + nm); for (int a = 0; a < m; a++) T.nocc[a] = T.locc[lo[h / 2] + a];
    if (uc && T.node2.size() < (size_t)(m + nm) * C2) T.node2.resize((size_t)(m + nm) * C2);
    const float *l0 = T.leaf0.data() + (ur ? (size_t)lo[h / 2] * C0 : 0), *l2 = T.leaf2.data() + (uc ? (size_t)lo[h / 2] * C2 : 0);
    float *n0 = T.node0.data(), *n2 = T.node2.data();
    const uint16_t* mg = merges + 2 * (size_t)mo[h];
    for (int t = 0; t < nm; t++) {
      int a = mg[2 * t], b = mg[2 * t + 1], d = m + t;
      const float *A, *B; float* R;
      if (ur) { A = a < m ? l0 + (size_t)a * C0 : n0 + (size_t)a * C0; B = b < m ? l0 + (size_t)b * C0 : n0 + (size_t)b * C0; R = n0 + (size_t)d * C0;
        for (int c = 0; c < C0; c++) R[c] = A[c] + B[c]; }
      T.nocc[d] = T.nocc[a] + T.nocc[b];
      if (uc) { A = a < m ? l2 + (size_t)a * C2 : n2 + (size_t)a * C2; B = b < m ? l2 + (size_t)b * C2 : n2 + (size_t)b * C2; R = n2 + (size_t)d * C2;
        for (int c = 0; c < C2; c++) R[c] = A[c] + B[c]; }
    }
    for (int i : byh[h]) {
      int d = boxes[6 * i + 5]; float* f = F + (size_t)i * stride;
      const float* A;
      if (ur) { A = d < m ? l0 + (size_t)d * C0 : n0 + (size_t)d * C0; fvnorm(g0, A, f + off[1], 1.f); }
      if (uc) { A = d < m ? l2 + (size_t)d * C2 : n2 + (size_t)d * C2; fvnorm(g2, A, f + off[3], 1.f); }
      regocc[i] = T.nocc[d];
    }
  }
  int G = M.spm, gc = G + 1; T.raw.resize(max(C0, C2) + 64); T.corner.resize((size_t)gc * gc * C1);
  int hn = M.hogn, HC = hn + 2, HP = HC + 1;
  vector<float> hc((size_t)HP * HP * NCH), hh((size_t)HC * HC * NCH), en(HC * HC), hx(HP), hy(HP);
  for (int i = 0; i < nbox; i++) {
    const int32_t* b = boxes + 6 * i; float* f = F + (size_t)i * stride;
    float x0 = b[0], y0 = b[1], x1 = b[2] + 1, y1 = b[3] + 1;
    if (flip) { float t = W - x1; x1 = W - x0; x0 = t; }
    Ref r[16]; int n;
    float* raw = T.raw.data();
    auto snap = [](float a, float sz, float B, float lim) { return sz >= lim ? floorf(a / B + 0.5f) : a / B; };
    auto pool = [&](int z) {
      const float* I = T.bi[z].data(); int nw = nwv[z], nh = nhv[z], C = CV[z]; float B = BLKS[z], ww = x1 - x0, hw = y1 - y0;
      float u0 = snap(x0, ww, B, 160), u1 = snap(x1, ww, B, 160), v0 = snap(y0, hw, B, 160), v1 = snap(y1, hw, B, 160);
      n = corner(I, nw, nh, C, u1, v1, 1, r); n += corner(I, nw, nh, C, u0, v0, 1, r + n);
      n += corner(I, nw, nh, C, u0, v1, -1, r + n); n += corner(I, nw, nh, C, u1, v0, -1, r + n);
      combine(r, n, C, raw);
    };
    pool(0); for (int k = 0; k < g0.K; k++) raw[D0 + k] = max(0.f, raw[D0 + k]);
    fvnorm(g0, raw, f + off[0], 1.f);
    pool(2); for (int k = 0; k < g2.K; k++) raw[D2 + k] = max(0.f, raw[D2 + k]);
    fvnorm(g2, raw, f + off[2], 1.f);
    float wocc = 0; for (int k = 0; k < g2.K; k++) wocc += raw[D2 + k];
    if (b[4] < 0) { if (ur) memcpy(f + off[1], f + off[0], C0 * sizeof(float)); if (uc) memcpy(f + off[3], f + off[2], C2 * sizeof(float)); regocc[i] = wocc; }
    // spatial pyramid
    for (int q = 0; q < gc; q++) for (int p = 0; p < gc; p++) {
      n = corner(T.bi[1].data(), nwv[1], nhv[1], C1, snap(x0 + (x1 - x0) * p / G, x1 - x0, BLKS[1], 100.f), snap(y0 + (y1 - y0) * q / G, y1 - y0, BLKS[1], 100.f), 1, r);
      combine(r, n, C1, &T.corner[((size_t)q * gc + p) * C1]);
    }
    for (int q = 0; q < G; q++) for (int p = 0; p < G; p++) {
      const float *a = &T.corner[((size_t)q * gc + p) * C1], *c = a + C1, *d = a + (size_t)gc * C1, *e = d + C1;
      for (int k = 0; k < C1; k++) raw[k] = e[k] - d[k] - c[k] + a[k];
      for (int k = 0; k < g1.K; k++) raw[D1 + k] = max(0.f, raw[D1 + k]);
      fvnorm(g1, raw, f + off[4] + ((size_t)q * G + p) * C1, 0.5f);
    }
    // HOG grid with one ring of context
    float w = x1 - x0, h = y1 - y0, gm = sqrtf(w * h) / hn; int l = 0;
    while (l + 1 < nlev && gm * T.lev[l + 1].s >= 5.f) l++;
    const Lev& L = T.lev[l]; float sc = L.s * 0.5f;
    for (int p = 0; p < HP; p++) { hx[p] = max(0.f, min((float)L.w2, (x0 + (p - 1) * w / hn) * sc)); hy[p] = max(0.f, min((float)L.h2, (y0 + (p - 1) * h / hn) * sc)); }
    for (int q = 0; q < HP; q++) for (int p = 0; p < HP; p++) { Ref rr[4]; int m = corner(L.I.data(), L.w2 + 1, L.h2 + 1, NCH, hx[p], hy[q], 1, rr); float* o = &hc[((size_t)q * HP + p) * NCH];
      for (int c = 0; c < NCH; c++) o[c] = 0; for (int a = 0; a < m; a++) { const float* pp = rr[a].p; float ww = rr[a].w; for (int c = 0; c < NCH; c++) o[c] += ww * pp[c]; } }
    float* cg = f + off[6];
    for (int q = 0; q < HC; q++) for (int p = 0; p < HC; p++) {
      const float *a = &hc[((size_t)q * HP + p) * NCH], *c = a + NCH, *d = a + (size_t)HP * NCH, *e = d + NCH; float* o = &hh[((size_t)q * HC + p) * NCH];
      float ar = (hx[p + 1] - hx[p]) * (hy[q + 1] - hy[q]) * 4; float ia = ar > 0.5f ? 1 / ar : 0;
      for (int k = 0; k < NCH; k++) o[k] = (e[k] - d[k] - c[k] + a[k]) * ia;
      float s = 0; for (int k = 0; k < 8; k++) { float z = o[k] + o[k + 8]; s += z * z; } en[q * HC + p] = s;
      for (int k = 0; k < 3; k++) cg[(q * HC + p) * 3 + k] = ia > 0 ? (o[16 + k] - 128.f) / (k ? 200.f : 400.f) : 0.f;
    }
    float* hg = f + off[5];
    for (int q = 0; q < HC; q++) for (int p = 0; p < HC; p++) {
      const float* o = &hh[((size_t)q * HC + p) * NCH]; float* z = hg + ((size_t)q * HC + p) * 28;
      int pm = max(0, p - 1), pp = min(HC - 1, p + 1), qm = max(0, q - 1), qp = min(HC - 1, q + 1);
      auto E = [&](int a, int c) { return en[a * HC + c]; }; const float eps = 4.f;
      float N[4] = {1 / sqrtf(E(q, p) + E(q, pm) + E(qm, p) + E(qm, pm) + eps), 1 / sqrtf(E(q, p) + E(q, pp) + E(qm, p) + E(qm, pp) + eps),
                    1 / sqrtf(E(q, p) + E(q, pm) + E(qp, p) + E(qp, pm) + eps), 1 / sqrtf(E(q, p) + E(q, pp) + E(qp, p) + E(qp, pp) + eps)};
      for (int k = 0; k < 28; k++) z[k] = 0;
      for (int j = 0; j < 4; j++) { float t = 0; for (int k = 0; k < 16; k++) { float v = min(max(o[k], 0.f) * N[j], .2f); z[k] += .1f * v; t += v; }
        for (int k = 0; k < 8; k++) z[16 + k] += .1f * min(max(o[k] + o[k + 8], 0.f) * N[j], .2f); z[24 + j] = .05f * t; }
    }
    if (M.fine > 0) {
      int FN = M.fine, FP = FN + 1; float gf = sqrtf(w * h) / FN; int l2 = 0;
      while (l2 + 1 < nlev && gf * T.lev[l2 + 1].s >= 2.8f) l2++;
      const Lev& Q = T.lev[l2]; float s2 = Q.s * 0.5f; float fx[64], fy[64]; static thread_local vector<float> fc, fu, fe; fc.resize((size_t)FP * FP * NO); fu.resize((size_t)FN * FN * 8); fe.resize((size_t)FN * FN);
      for (int p = 0; p < FP; p++) { fx[p] = max(0.f, min((float)Q.w2, (x0 + p * w / FN) * s2)); fy[p] = max(0.f, min((float)Q.h2, (y0 + p * h / FN) * s2)); }
      for (int q = 0; q < FP; q++) for (int p = 0; p < FP; p++) { Ref rr[4]; int m = corner(Q.I.data(), Q.w2 + 1, Q.h2 + 1, NCH, fx[p], fy[q], 1, rr); float* o = &fc[((size_t)q * FP + p) * NO];
        for (int c = 0; c < NO; c++) o[c] = 0; for (int a = 0; a < m; a++) { const float* pp = rr[a].p; float ww = rr[a].w; for (int c = 0; c < NO; c++) o[c] += ww * pp[c]; } }
      for (int q = 0; q < FN; q++) for (int p = 0; p < FN; p++) {
        const float *a = &fc[((size_t)q * FP + p) * NO], *c = a + NO, *d = a + (size_t)FP * NO, *e = d + NO; float* o = &fu[((size_t)q * FN + p) * 8];
        float ar = (fx[p + 1] - fx[p]) * (fy[q + 1] - fy[q]) * 4, ia = ar > 0.2f ? 1 / ar : 0, z = 0; float t[NO];
        for (int k = 0; k < NO; k++) t[k] = max(0.f, (e[k] - d[k] - c[k] + a[k]) * ia);
        for (int k = 0; k < 8; k++) { o[k] = t[k] + t[k + 8]; z += o[k] * o[k]; } fe[(size_t)q * FN + p] = z;
      }
      float* hf = f + off[7];
      for (int q = 0; q < FN; q++) for (int p = 0; p < FN; p++) {
        float z = 0; int n9 = 0; for (int dq = -1; dq <= 1; dq++) for (int dp = -1; dp <= 1; dp++) { int qq = q + dq, pp = p + dp; if (qq < 0 || pp < 0 || qq >= FN || pp >= FN) continue; z += fe[(size_t)qq * FN + pp]; n9++; }
        float N = 1 / sqrtf(4 * z / n9 + 4.f); const float* o = &fu[((size_t)q * FN + p) * 8]; float* r2 = hf + ((size_t)q * FN + p) * 8;
        for (int k = 0; k < 8; k++) r2[k] = .15f * min(o[k] * N, .3f);
      }
    }
    float* g = f + off[8]; float rw = w / W, rh = h / H, cx = (x0 + x1) * .5f / W - .5f, cy = (y0 + y1) * .5f / H - .5f;
    float lwv = logf(rw), lhv = logf(rh), las = logf(w / h), lar = lwv + lhv, fil = min(1.5f, regocc[i] / (wocc + 1e-3f)), ls = log2f(w * h) - 13.f;
    float gv[NGEO] = {lwv, lhv, las, las * las, lar, lar * lar * .2f, cx * 2, cx * cx * 4, cy * 2, cy * cy * 4, fil, fil * fil, x0 < 3 ? 1.f : 0.f, y0 < 3 ? 1.f : 0.f, x1 > W - 3 ? 1.f : 0.f, y1 > H - 3 ? 1.f : 0.f, ls * .5f, ls * ls * .1f, rw * rh, 1.f};
    for (int k = 0; k < NGEO; k++) g[k] = gv[k] * 0.2f;
  }
}
}
