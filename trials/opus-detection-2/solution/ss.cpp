// Selective-search style hierarchical grouping (region proposals with region trees).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <queue>
#include <unordered_set>
using namespace std;

namespace {
const int HB = 320;           // 75 colour bins + 240 texture bins (padded)

struct Scratch {
  vector<float> pl[3], tmp;
  vector<int> par, sz, cnt, lab, remap;
  vector<float> thr;
  vector<uint32_t> ekey, eord;
  vector<float> ew;
  vector<float> hist;
};

void smooth(vector<float>& img, vector<float>& tmp, int W, int H, float sigma) {
  int r = (int)ceil(sigma * 3);
  vector<float> k(r + 1);
  float s = 0;
  for (int i = 0; i <= r; i++) { k[i] = exp(-0.5f * i * i / (sigma * sigma)); s += (i ? 2 : 1) * k[i]; }
  for (auto& v : k) v /= s;
  tmp.resize((size_t)W * H);
  // horizontal
  vector<float> row(W + 2 * r);
  for (int y = 0; y < H; y++) {
    float* p = &img[(size_t)y * W];
    for (int i = 0; i < r; i++) row[i] = p[0], row[W + r + i] = p[W - 1];
    memcpy(&row[r], p, W * sizeof(float));
    float* q = &tmp[(size_t)y * W];
    const float* c = &row[r];
    for (int x = 0; x < W; x++) q[x] = k[0] * c[x];
    for (int i = 1; i <= r; i++) { float kk = k[i]; for (int x = 0; x < W; x++) q[x] += kk * (c[x - i] + c[x + i]); }
  }
  for (int y = 0; y < H; y++) {
    float* q = &img[(size_t)y * W];
    const float* c = &tmp[(size_t)y * W];
    for (int x = 0; x < W; x++) q[x] = k[0] * c[x];
    for (int i = 1; i <= r; i++) {
      const float* a = &tmp[(size_t)max(0, y - i) * W];
      const float* b = &tmp[(size_t)min(H - 1, y + i) * W];
      float kk = k[i];
      for (int x = 0; x < W; x++) q[x] += kk * (a[x] + b[x]);
    }
  }
}

inline int findr(int* p, int x) {
  while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
  return x;
}

// Felzenszwalb-Huttenlocher segmentation at two scales sharing sorted edges.
int segment(Scratch& S, int W, int H, float k, int minsz, vector<int>& lab) {
  int n = W * H;
  int ne = (int)S.eord.size();
  S.par.resize(n); S.sz.assign(n, 1); S.thr.assign(n, k);
  int* p = S.par.data();
  for (int i = 0; i < n; i++) p[i] = i;
  const int off[4] = {1, W, W + 1, -W + 1};
  for (int e = 0; e < ne; e++) {
    uint32_t id = S.eord[e];
    int a = id >> 2, b = a + off[id & 3];
    int ra = findr(p, a), rb = findr(p, b);
    if (ra == rb) continue;
    float w = S.ew[id];
    if (w <= S.thr[ra] && w <= S.thr[rb]) {
      if (S.sz[ra] < S.sz[rb]) swap(ra, rb);
      p[rb] = ra; S.sz[ra] += S.sz[rb];
      S.thr[ra] = w + k / S.sz[ra];
    }
  }
  for (int e = 0; e < ne; e++) {
    uint32_t id = S.eord[e];
    int a = id >> 2, b = a + off[id & 3];
    int ra = findr(p, a), rb = findr(p, b);
    if (ra == rb) continue;
    if (S.sz[ra] < minsz || S.sz[rb] < minsz) {
      if (S.sz[ra] < S.sz[rb]) swap(ra, rb);
      p[rb] = ra; S.sz[ra] += S.sz[rb];
    }
  }
  S.remap.assign(n, -1);
  lab.resize(n);
  int m = 0;
  for (int i = 0; i < n; i++) {
    int r = findr(p, i);
    if (S.remap[r] < 0) S.remap[r] = m++;
    lab[i] = S.remap[r];
  }
  return m;
}

struct Reg { int sz, x0, y0, x1, y1; };
struct PairS { float s; int a, b; bool operator<(const PairS& o) const { return s < o.s; } };
}  // namespace

extern "C" {
// imgs: nc planar-interleaved uint8 3-channel images (one per colour space), W x H.
// ks: nk segmentation scales. Each (colour,k) segmentation is grouped with 2 strategies.
// boxes out: x0,y0,x1,y1 (inclusive px), hier, node  (int32 x6)
// merges out: per hierarchy list of (a,b) pairs, nleaf[h], nmerge[h]
// labels: per segmentation label sampled on lattice positions (4*i+2) -> uint16
int ss_run(const uint8_t* imgs, int nc, int W, int H, const float* ks, int nk, float sigma, int minside,
           int32_t* boxes, int maxbox, int32_t* merges, int maxmerge, int32_t* nleaf, int32_t* nmerge,
           uint16_t* labels, int lw, int lh) {
  static thread_local Scratch S;
  size_t n = (size_t)W * H;
  int nb = 0, mpos = 0;
  unordered_set<uint64_t> seen;
  seen.reserve(8192);
  float imsz = (float)n;
  for (int c = 0; c < nc; c++) {
    const uint8_t* im = imgs + c * n * 3;
    for (int ch = 0; ch < 3; ch++) {
      S.pl[ch].resize(n);
      float* p = S.pl[ch].data();
      for (size_t i = 0; i < n; i++) p[i] = im[3 * i + ch];
      smooth(S.pl[ch], S.tmp, W, H, sigma);
    }
    const float *A = S.pl[0].data(), *B = S.pl[1].data(), *C = S.pl[2].data();
    // edges
    S.ew.assign(4 * n, -1.f);
    const int NB = 1 << 13;
    const float QS = 20.f;
    {
      vector<float> row(W);
      const int dx[4] = {1, 0, 1, 1}, dy[4] = {0, 1, 1, -1};
      for (int d = 0; d < 4; d++)
        for (int y = 0; y < H; y++) {
          int y2 = y + dy[d];
          if (y2 < 0 || y2 >= H) continue;
          const float *a0 = A + (size_t)y * W, *a1 = A + (size_t)y2 * W + dx[d];
          const float *b0 = B + (size_t)y * W, *b1 = B + (size_t)y2 * W + dx[d];
          const float *c0 = C + (size_t)y * W, *c1 = C + (size_t)y2 * W + dx[d];
          int m = W - dx[d];
          for (int x = 0; x < m; x++) {
            float u = a0[x] - a1[x], v = b0[x] - b1[x], w = c0[x] - c1[x];
            row[x] = sqrtf(u * u + v * v + w * w);
          }
          float* o = &S.ew[(size_t)y * W * 4 + d];
          for (int x = 0; x < m; x++) o[4 * x] = row[x];
        }
      S.cnt.assign(NB + 1, 0);
      S.ekey.resize(4 * n);
      for (size_t i = 0; i < 4 * n; i++) {
        int q = (int)(S.ew[i] * QS);
        S.ekey[i] = q >= NB ? NB - 1 : q;
      }
      size_t tot = 0;
      for (size_t i = 0; i < 4 * n; i++) if (S.ew[i] >= 0) { S.cnt[S.ekey[i] + 1]++; tot++; }
      for (int i = 0; i < NB; i++) S.cnt[i + 1] += S.cnt[i];
      S.eord.resize(tot);
      for (size_t i = 0; i < 4 * n; i++) if (S.ew[i] >= 0) S.eord[S.cnt[S.ekey[i]]++] = (uint32_t)i;
    }
    // texture quantisation (subsampled pixels)
    int sw = (W - 2) / 2, sh = (H - 2) / 2;
    vector<uint8_t> tq((size_t)sw * sh * 24);
    for (int ch = 0; ch < 3; ch++) {
      const float* P = S.pl[ch].data();
      for (int y = 0; y < sh; y++)
        for (int x = 0; x < sw; x++) {
          int px = 2 * x + 1 + (y & 1), py = 2 * y + 1;
          if (px > W - 2) px = W - 2;
          const float* q = P + (size_t)py * W + px;
          float gx = (q[1] - q[-1]) * 0.5f, gy = (q[W] - q[-W]) * 0.5f;
          float g1 = (gx + gy) * 0.7071f, g2 = (gx - gy) * 0.7071f;
          float v[8] = {gx, -gx, gy, -gy, g1, -g1, g2, -g2};
          uint8_t* t = &tq[((size_t)y * sw + x) * 24 + ch * 8];
          for (int j = 0; j < 8; j++) { float z = v[j] > 0 ? v[j] * 0.45f : 0.f; int b = (int)z; t[j] = b > 9 ? 9 : b; }
        }
    }
    for (int kk = 0; kk < nk; kk++) {
      int seg = c * nk + kk;
      vector<int> lab;
      int m = segment(S, W, H, ks[kk], (int)ks[kk], lab);
      for (int y = 0; y < lh; y++) for (int x = 0; x < lw; x++) {
        int px = min(W - 1, 4 * x + 2), py = min(H - 1, 4 * y + 2);
        labels[(size_t)seg * lw * lh + (size_t)y * lw + x] = (uint16_t)lab[(size_t)py * W + px];
      }
      vector<Reg> R0(m, Reg{0, W, H, -1, -1});
      vector<float> h0((size_t)2 * m * HB, 0.f);
      for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        size_t i = (size_t)y * W + x;
        int l = lab[i];
        Reg& r = R0[l];
        r.sz++;
        r.x0 = min(r.x0, x); r.x1 = max(r.x1, x); r.y0 = min(r.y0, y); r.y1 = max(r.y1, y);
        float* h = &h0[(size_t)l * HB];
        h[(im[3 * i] * 25) >> 8] += 1.f;
        h[25 + ((im[3 * i + 1] * 25) >> 8)] += 1.f;
        h[50 + ((im[3 * i + 2] * 25) >> 8)] += 1.f;
      }
      for (int y = 0; y < sh; y++) for (int x = 0; x < sw; x++) {
        int px = 2 * x + 1 + (y & 1), py = 2 * y + 1;
        if (px > W - 2) px = W - 2;
        float* h = &h0[(size_t)lab[(size_t)py * W + px] * HB + 75];
        const uint8_t* t = &tq[((size_t)y * sw + x) * 24];
        for (int j = 0; j < 24; j++) h[j * 10 + t[j]] += 1.f;
      }
      for (int i = 0; i < m; i++) {
        float* h = &h0[(size_t)i * HB];
        float s = 0; for (int j = 0; j < 75; j++) s += h[j];
        s = s > 0 ? 1 / s : 0; for (int j = 0; j < 75; j++) h[j] *= s;
        s = 0; for (int j = 75; j < 315; j++) s += h[j];
        s = s > 0 ? 1 / s : 0; for (int j = 75; j < 315; j++) h[j] *= s;
      }
      // adjacency
      vector<vector<int>> adj0(m);
      {
        vector<uint64_t> prs;
        prs.reserve(65536);
        uint64_t last = 0;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
          size_t i = (size_t)y * W + x;
          int a = lab[i];
          if (x + 1 < W) { int b = lab[i + 1]; if (a != b) { uint64_t q = ((uint64_t)min(a, b) << 32) | (uint32_t)max(a, b); if (q != last) prs.push_back(q), last = q; } }
          if (y + 1 < H) { int b = lab[i + W]; if (a != b) { uint64_t q = ((uint64_t)min(a, b) << 32) | (uint32_t)max(a, b); if (q != last) prs.push_back(q), last = q; } }
        }
        sort(prs.begin(), prs.end());
        prs.erase(unique(prs.begin(), prs.end()), prs.end());
        for (auto q : prs) { int a = q >> 32, b = (int)(q & 0xffffffff); adj0[a].push_back(b); adj0[b].push_back(a); }
      }
      for (int strat = 0; strat < 2; strat++) {
        int h = seg * 2 + strat;
        vector<Reg> R = R0; R.resize(2 * m);
        vector<float>& Hh = S.hist;
        Hh.resize((size_t)2 * m * HB);
        memcpy(Hh.data(), h0.data(), (size_t)m * HB * sizeof(float));
        vector<vector<int>> adj = adj0; adj.resize(2 * m);
        vector<char> alive(2 * m, 0);
        for (int i = 0; i < m; i++) alive[i] = 1;
        auto sim = [&](int a, int b) {
          const float *u = &Hh[(size_t)a * HB], *v = &Hh[(size_t)b * HB];
          float sc = 0, st = 0;
          if (strat == 0) for (int j = 0; j < 75; j++) sc += min(u[j], v[j]);
          for (int j = 75; j < 315; j++) st += min(u[j], v[j]);
          const Reg &p = R[a], &q = R[b];
          float bb = (float)(max(p.x1, q.x1) - min(p.x0, q.x0) + 1) * (max(p.y1, q.y1) - min(p.y0, q.y0) + 1);
          float ss = (float)(p.sz + q.sz);
          return sc + st + (1 - ss / imsz) + (1 - (bb - ss) / imsz);
        };
        priority_queue<PairS> pq;
        for (int i = 0; i < m; i++) for (int j : adj[i]) if (j > i) pq.push({sim(i, j), i, j});
        int cur = m, nm = 0;
        nleaf[h] = m;
        while (!pq.empty() && cur < 2 * m) {
          PairS t = pq.top(); pq.pop();
          if (!alive[t.a] || !alive[t.b]) continue;
          int a = t.a, b = t.b, d = cur++;
          if (mpos + 1 <= maxmerge) { merges[2 * mpos] = a; merges[2 * mpos + 1] = b; mpos++; nm++; }
          alive[a] = alive[b] = 0; alive[d] = 1;
          Reg &p = R[a], &q = R[b], &r = R[d];
          r.sz = p.sz + q.sz; r.x0 = min(p.x0, q.x0); r.y0 = min(p.y0, q.y0); r.x1 = max(p.x1, q.x1); r.y1 = max(p.y1, q.y1);
          float wa = (float)p.sz / r.sz, wb = 1 - wa;
          float *u = &Hh[(size_t)a * HB], *v = &Hh[(size_t)b * HB], *w = &Hh[(size_t)d * HB];
          for (int j = 0; j < 315; j++) w[j] = wa * u[j] + wb * v[j];
          vector<int> nn;
          for (int x : adj[a]) if (alive[x]) nn.push_back(x);
          for (int x : adj[b]) if (alive[x]) nn.push_back(x);
          sort(nn.begin(), nn.end()); nn.erase(unique(nn.begin(), nn.end()), nn.end());
          for (int x : nn) { adj[x].push_back(d); pq.push({sim(x, d), x, d}); }
          adj[d] = nn;
          vector<int>().swap(adj[a]); vector<int>().swap(adj[b]);
        }
        nmerge[h] = nm;
        for (int i = cur - 1; i >= 0; i--) {
          Reg& r = R[i];
          int w = r.x1 - r.x0 + 1, hh = r.y1 - r.y0 + 1;
          if (w < minside || hh < minside) continue;
          // near-duplicate suppression on a size-relative lattice
          int gx = max(2, w / 24), gy = max(2, hh / 24);
          int bw = w >= 48 ? 31 - __builtin_clz(w / 24) : 1, bh = hh >= 48 ? 31 - __builtin_clz(hh / 24) : 1;
          gx = 1 << bw; gy = 1 << bh;
          uint64_t key = ((uint64_t)((r.x0 + gx / 2) / gx) << 48) | ((uint64_t)((r.y0 + gy / 2) / gy) << 36) |
                         ((uint64_t)((r.x1 + gx / 2) / gx) << 24) | ((uint64_t)((r.y1 + gy / 2) / gy) << 12) | (bw << 6) | bh;
          if (!seen.insert(key).second) continue;
          if (nb >= maxbox) continue;
          int32_t* o = boxes + 6 * nb++;
          o[0] = r.x0; o[1] = r.y0; o[2] = r.x1; o[3] = r.y1; o[4] = h; o[5] = i;
        }
      }
    }
  }
  return nb;
}
}
