// Metropolis-Hastings sampling of the assignment captions -> pictures (every picture owns exactly q captions).
// log-probability(state) = sum_j S[j][a_j] + sum_{pairs in same group} T[j][k]   (scaled by an inverse temperature)
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>
struct Rng { uint64_t s; Rng(uint64_t x) : s(x * 0x9E3779B97F4A7C15ull + 88172645463325252ull) { for (int i = 0; i < 8; i++) next(); }
  inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s * 0x2545F4914F6CDD1Dull; }
  inline double u() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  inline uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); } };
extern "C" void joint_sample(const float* S, const float* T, long n, long m, const float* Qc /*m x n cumulative image proposal*/,
    const float* Q, const int* nb /*m x L neighbour list*/, const float* nbc /*cumulative*/, const float* R /*m x m neighbour proposal prob*/, long L,
    double beta0, long burn, long nsamp, long thin, long chains, long seed, int nth, int16_t* out /*chains*nsamp*m*/, double* energy, double* accrate) {
  const long q = m / n;
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
  for (long c = 0; c < chains; c++) {
    Rng r(seed * 1000 + c + 1);
    std::vector<int> a(m), g(n * q), slot(m);
    std::vector<int> perm(m);
    for (long j = 0; j < m; j++) perm[j] = j;
    for (long j = m - 1; j > 0; j--) std::swap(perm[j], perm[r.below(j + 1)]);
    for (long j = 0; j < m; j++) { g[j] = perm[j]; a[perm[j]] = j / q; slot[perm[j]] = j % q; }
    std::vector<float> own(m);
    auto recompute = [&]() { for (long j = 0; j < m; j++) { float s = 0; for (int k = 0; k < q; k++) { int x = g[a[j] * q + k]; if (x != j) s += T[j * m + x]; } own[j] = s; } };
    recompute();
    const double w1 = 0.45, w2 = 0.45, w3 = 0.10 / n;
    auto Qp = [&](int j, int B) { double p = w1 * Q[(long)j * n + B] + w3; const float* rj = R + (long)j * m; double t = 0; for (int k = 0; k < q; k++) t += rj[g[B * q + k]]; return p + w2 * t; };
    long total = burn + nsamp * thin, acc = 0, tries = 0; double E = 0;
    for (long sw = 0; sw < total; sw++) {
      double beta = sw < burn ? beta0 * std::pow(1.0 / beta0, (double)sw / (burn * 0.8)) : 1.0; if (beta > 1) beta = 1;
      for (long t = 0; t < m; t++) {
        int j = r.below(m), A = a[j], B; double u = r.u();
        if (u < w1) { float v = r.u(); const float* c0 = Qc + (long)j * n; B = std::lower_bound(c0, c0 + n, v) - c0; if (B >= n) B = n - 1; }
        else if (u < w1 + w2) { float v = r.u(); const float* c0 = nbc + (long)j * L; int k = std::lower_bound(c0, c0 + L, v) - c0; if (k >= L) k = L - 1; B = a[nb[(long)j * L + k]]; }
        else B = r.below(n);
        if (B == A) continue;
        int jj = g[B * q + r.below(q)];
        const float *Tj = T + (long)j * m, *Tk = T + (long)jj * m;
        float sj = -Tj[jj], sk = -Tk[j];
        for (int k = 0; k < q; k++) { sj += Tj[g[B * q + k]]; sk += Tk[g[A * q + k]]; }
        double d = S[(long)j * n + B] + S[(long)jj * n + A] - S[(long)j * n + A] - S[(long)jj * n + B] + sj + sk - own[j] - own[jj];
        tries++;
        double fw = Qp(j, B) + Qp(jj, A);
        // reverse probabilities are evaluated in the swapped state
        const float* Rj = R + (long)j * m; const float* Rk = R + (long)jj * m;
        double rj = 0, rk = 0;
        for (int k = 0; k < q; k++) { int x = g[A * q + k]; rj += (x == j) ? Rj[jj] : Rj[x]; int y = g[B * q + k]; rk += (y == jj) ? Rk[j] : Rk[y]; }
        double bw = w1 * (Q[(long)j * n + A] + Q[(long)jj * n + B]) + 2 * w3 + w2 * (rj + rk);
        double la = beta * d + std::log(bw / fw);
        if (la >= 0 || r.u() < std::exp(la)) {
          acc++;
          for (int k = 0; k < q; k++) { int x = g[A * q + k]; if (x != j) own[x] += T[(long)x * m + jj] - T[(long)x * m + j];
                                        int y = g[B * q + k]; if (y != jj) own[y] += T[(long)y * m + j] - T[(long)y * m + jj]; }
          own[j] = sj; own[jj] = sk;
          int s1 = slot[j], s2 = slot[jj];
          g[A * q + s1] = jj; g[B * q + s2] = j; slot[jj] = s1; slot[j] = s2; a[j] = B; a[jj] = A;
        }
      }
      if (sw % 200 == 199) recompute();
      if (sw >= burn && (sw - burn) % thin == thin - 1) { long i = (sw - burn) / thin; int16_t* o = out + (c * nsamp + i) * m; for (long j = 0; j < m; j++) o[j] = a[j]; }
    }
    recompute(); for (long j = 0; j < m; j++) E += S[j * n + a[j]] + 0.5 * own[j];
    energy[c] = E; accrate[c] = (double)acc / tries;
  }
}
// Greedy choice of K captions per picture maximising the number of samples in which at least one of them is owned by the picture.
extern "C" void greedy_cover(const int16_t* smp, long ns, long m, long n, long K, int nth, int* out, float* gain) {
  std::vector<std::vector<std::pair<int, int>>> per(n);   // (sample, caption)
  for (long s = 0; s < ns; s++) for (long j = 0; j < m; j++) per[smp[s * m + j]].push_back({(int)s, (int)j});
#pragma omp parallel for num_threads(nth) schedule(dynamic, 8)
  for (long i = 0; i < n; i++) {
    std::vector<char> cov(ns, 0); std::vector<int> cnt(m);
    for (long k = 0; k < K; k++) {
      std::fill(cnt.begin(), cnt.end(), 0);
      for (auto& p : per[i]) if (!cov[p.first]) cnt[p.second]++;
      int b = std::max_element(cnt.begin(), cnt.end()) - cnt.begin();
      out[i * K + k] = b; gain[i * K + k] = (float)cnt[b] / ns;
      for (auto& p : per[i]) if (p.second == b) cov[p.first] = 1;
    }
  }
}
// Rao-Blackwellised marginals: average over samples of the conditional distribution of one caption given all others.
extern "C" void rb_marginals(const float* S /*m x n*/, const float* T, const int16_t* smp, long ns, long n, long m, int nth, float* P /*m x n*/) {
  const long q = m / n;
#pragma omp parallel num_threads(nth)
  {
    std::vector<int> g(n * q), c(n); std::vector<float> F(m * n), u(n), L(m * n, 0.f);
#pragma omp for schedule(dynamic, 1)
    for (long s = 0; s < ns; s++) {
      const int16_t* a = smp + s * m; std::fill(c.begin(), c.end(), 0);
      for (long j = 0; j < m; j++) g[a[j] * q + c[a[j]]++] = j;
      for (long j = 0; j < m; j++) {
        const float* t = T + j * m; const float* sj = S + j * n; float* f = &F[j * n];
        for (long i = 0; i < n; i++) { float z = 0; for (long k = 0; k < q; k++) z += t[g[i * q + k]]; f[i] = sj[i] + z * (float)(q - 1) / q; }
        float z = 0; for (long k = 0; k < q; k++) { int x = g[a[j] * q + k]; if (x != j) z += t[x]; } f[a[j]] = sj[a[j]] + z;
        float mx = -1e30f; for (long i = 0; i < n; i++) mx = std::max(mx, f[i]);
        for (long i = 0; i < n; i++) f[i] = std::exp(f[i] - mx);
      }
      for (int it = 0; it < 6; it++) {   // iterative proportional fitting to the margins (1 per caption, q per picture)
        for (long j = 0; j < m; j++) { float z = 0; float* f = &F[j * n]; for (long i = 0; i < n; i++) z += f[i]; z = 1.f / z; for (long i = 0; i < n; i++) f[i] *= z; }
        std::fill(u.begin(), u.end(), 0.f);
        for (long j = 0; j < m; j++) { const float* f = &F[j * n]; for (long i = 0; i < n; i++) u[i] += f[i]; }
        for (long i = 0; i < n; i++) u[i] = q / u[i];
        for (long j = 0; j < m; j++) { float* f = &F[j * n]; for (long i = 0; i < n; i++) f[i] *= u[i]; }
      }
      for (long x = 0; x < m * n; x++) L[x] += F[x];
    }
#pragma omp critical
    for (long x = 0; x < m * n; x++) P[x] += L[x] / ns;
  }
}
