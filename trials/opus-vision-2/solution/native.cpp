// Small native helpers: soft-assignment statistics for GMMs and gradient-orientation maps of images.
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
extern "C" {
// accumulate zero/first/second order statistics per cell
void gmm_stats(const float* X, long N, long D, const int* cell, long ncell, const float* logc, const float* mu, const float* ivar,
               long K, double* S0, double* S1, double* S2, double* ll, int nth) {
  double tot = 0;
#pragma omp parallel num_threads(nth) reduction(+:tot)
  {
    std::vector<float> s0(ncell * K, 0.f), s1(ncell * K * D, 0.f), s2(ncell * K * D, 0.f), d(K);
#pragma omp for schedule(static)
    for (long n = 0; n < N; n++) {
      const float* x = X + n * D;
      float mx = -1e30f;
      for (long k = 0; k < K; k++) {
        const float *m = mu + k * D, *v = ivar + k * D;
        float a = 0;
        for (long j = 0; j < D; j++) { float t = x[j] - m[j]; a += t * t * v[j]; }
        d[k] = logc[k] - 0.5f * a;
      }
      for (long k = 0; k < K; k++) mx = std::max(mx, d[k]);
      float s = 0;
      for (long k = 0; k < K; k++) { float t = d[k] - mx; d[k] = t < -9.f ? 0.f : std::exp(t); s += d[k]; }
      tot += std::log(s) + mx;
      long c = cell ? cell[n] : 0;
      for (long k = 0; k < K; k++) if (d[k] > 0.f) {
        float g = d[k] / s;
        s0[c * K + k] += g;
        float *a = &s1[(c * K + k) * D], *b = &s2[(c * K + k) * D];
        for (long j = 0; j < D; j++) { float t = g * x[j]; a[j] += t; b[j] += t * x[j]; }
      }
    }
#pragma omp critical
    {
      for (long i = 0; i < ncell * K; i++) S0[i] += s0[i];
      for (long i = 0; i < ncell * K * D; i++) { S1[i] += s1[i]; S2[i] += s2[i]; }
    }
  }
  *ll = tot;
}
// 8 soft orientation maps, triangular pooling is done by the caller
void ori8(const float* I, long H, long W, float* M) {
  const float r2 = std::sqrt(2.0f);
  for (long y = 0; y < H; y++) for (long x = 0; x < W; x++) {
    long xa = x ? x - 1 : 1, xb = x < W - 1 ? x + 1 : W - 2, ya = y ? y - 1 : 1, yb = y < H - 1 ? y + 1 : H - 2;
    float gx = I[y * W + xb] - I[y * W + xa], gy = I[yb * W + x] - I[ya * W + x];
    float ax = std::fabs(gx), ay = std::fabs(gy);
    float lo = std::min(ax, ay), hi = std::max(ax, ay);
    float axis = hi - lo, diag = r2 * lo;       // decomposition on neighbouring directions
    float* m = M + (y * W + x) * 8;
    for (int k = 0; k < 8; k++) m[k] = 0;
    int ka = ax >= ay ? (gx >= 0 ? 0 : 4) : (gy >= 0 ? 2 : 6);
    int kd = gx >= 0 ? (gy >= 0 ? 1 : 7) : (gy >= 0 ? 3 : 5);
    m[ka] = axis; m[kd] = diag;
  }
}
// sample k x k offsets of C-channel maps on a lattice
void sample_grid(const float* M, long W, long C, const long* ys, long ny, const long* xs, long nx, const long* off, long k, float* out) {
  float* o = out;
  for (long a = 0; a < ny; a++) for (long b = 0; b < nx; b++)
    for (long i = 0; i < k; i++) for (long j = 0; j < k; j++) {
      const float* p = M + ((ys[a] + off[i]) * W + xs[b] + off[j]) * C;
      for (long c = 0; c < C; c++) *o++ = p[c];
    }
}
}
extern "C" {
// full Fisher vector for 5 regions built from 6 disjoint cells. out: 5 x 2KD (signed square root + L2)
void fisher5(const float* X, long N, long D, const int* cell, const float* L, const float* c0, const float* mu, const float* ivar, const float* w, long K, float* out) {
  const long nc = 6;
  static thread_local std::vector<float> s0, s1, s2, d;
  s0.assign(nc * K, 0.f); s1.assign(nc * K * D, 0.f); s2.assign(nc * K * D, 0.f); d.resize(K);
  for (long n = 0; n < N; n++) {
    const float* x = X + n * D; const float* ln = L + n * K;   // L: affine part of the component log-densities (computed with BLAS)
    float mx = -1e30f;
    for (long k = 0; k < K; k++) d[k] = ln[k] + c0[k];
    for (long k = 0; k < K; k++) mx = std::max(mx, d[k]);
    int idx[64]; float val[64]; int c = 0; float s = 0;
    for (long k = 0; k < K; k++) if (d[k] > mx - 6.f && c < 64) { idx[c] = k; val[c] = std::exp(d[k] - mx); s += val[c++]; }
    long ce = cell[n];
    for (int q = 0; q < c; q++) {
      float g = val[q] / s; long k = idx[q]; s0[ce * K + k] += g;
      const float* m = mu + k * D;
      float *a = &s1[(ce * K + k) * D], *b = &s2[(ce * K + k) * D];
      for (long j = 0; j < D; j++) { float t = x[j] - m[j]; a[j] += g * t; b[j] += g * t * t; }
    }
  }
  const int reg[5][6] = {{1,1,1,1,1,1},{1,1,0,0,0,0},{0,0,1,1,0,0},{0,0,0,0,1,1},{0,1,0,1,0,1}};
  for (int r = 0; r < 5; r++) {
    float* f = out + r * 2 * K * D; double nn = 0;
    for (long k = 0; k < K; k++) {
      float z0 = 0; for (int c = 0; c < 6; c++) if (reg[r][c]) z0 += s0[c * K + k];
      const float* v = ivar + k * D; float iw = 1.f / std::sqrt(w[k]), iw2 = iw / std::sqrt(2.f);
      float *f1 = f + k * D, *f2 = f + (K + k) * D;
      for (long j = 0; j < D; j++) { f1[j] = 0; f2[j] = 0; }
      for (int c = 0; c < 6; c++) if (reg[r][c]) { const float *a = &s1[(c * K + k) * D], *b = &s2[(c * K + k) * D]; for (long j = 0; j < D; j++) { f1[j] += a[j]; f2[j] += b[j]; } }
      for (long j = 0; j < D; j++) { f1[j] *= iw * std::sqrt(v[j]); f2[j] = (f2[j] * v[j] - z0) * iw2; }
    }
    for (long i = 0; i < 2 * K * D; i++) nn += std::fabs(f[i]);
    float s = nn > 0 ? 1.f / std::sqrt(nn) : 0.f;
    for (long i = 0; i < 2 * K * D; i++) f[i] = std::copysign(std::sqrt(std::fabs(f[i])) * s, f[i]);
  }
}
// local histograms of uniform LBP codes on 2x2 cells of size c: out  (ny*nx) x (4*59)
void lbp_local(const float* I, long H, long W, const unsigned char* map, float thr, const long* ys, long ny, const long* xs, long nx, long c, float* out) {
  std::vector<unsigned char> code(H * W, 58);
  for (long y = 1; y < H - 1; y++) for (long x = 1; x < W - 1; x++) {
    const float* p = I + y * W + x; float v = *p + thr;
    int k = (p[-W - 1] > v) | (p[-W] > v) << 1 | (p[-W + 1] > v) << 2 | (p[1] > v) << 3 | (p[W + 1] > v) << 4 | (p[W] > v) << 5 | (p[W - 1] > v) << 6 | (p[-1] > v) << 7;
    code[y * W + x] = map[k];
  }
  std::fill(out, out + ny * nx * 236, 0.f);
  for (long a = 0; a < ny; a++) for (long b = 0; b < nx; b++) {
    float* o = out + (a * nx + b) * 236;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
      long y0 = std::max(0L, ys[a] + (i - 1) * c), y1 = std::min(H, ys[a] + i * c), x0 = std::max(0L, xs[b] + (j - 1) * c), x1 = std::min(W, xs[b] + j * c);
      float* h = o + (i * 2 + j) * 59;
      for (long y = y0; y < y1; y++) for (long x = x0; x < x1; x++) h[code[y * W + x]] += 1.f;
    }
  }
}
}
