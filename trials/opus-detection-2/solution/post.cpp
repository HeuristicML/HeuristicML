#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
extern "C" {
// boxes n x 4 float (inclusive px), scores: S[i*stride]; keeps up to maxk after considering top maxin
int nms_c(int n, const float* b, const float* s, int stride, float thr, int maxin, int maxk, int32_t* keep) {
  vector<int> o(n); for (int i = 0; i < n; i++) o[i] = i;
  int m = min(n, maxin);
  partial_sort(o.begin(), o.begin() + m, o.end(), [&](int a, int c) { float x = s[(size_t)a * stride], y = s[(size_t)c * stride]; return x > y || (x == y && a < c); });
  int k = 0;
  for (int i = 0; i < m && k < maxk; i++) {
    const float* p = b + 4 * (size_t)o[i]; float ap = (p[2] - p[0] + 1) * (p[3] - p[1] + 1); bool ok = true;
    for (int j = 0; j < k; j++) {
      const float* q = b + 4 * (size_t)keep[j];
      float iw = min(p[2], q[2]) - max(p[0], q[0]) + 1, ih = min(p[3], q[3]) - max(p[1], q[1]) + 1;
      if (iw <= 0 || ih <= 0) continue;
      float I = iw * ih, aq = (q[2] - q[0] + 1) * (q[3] - q[1] + 1);
      if (I > thr * (ap + aq - I)) { ok = false; break; }
    }
    if (ok) keep[k++] = o[i];
  }
  return k;
}
}
extern "C" {
// local score context. b: n x 4, S: C x n (class-major), out: n x C x 6
void ctx_feats(int n, int C, const float* b, const float* S, float* out) {
  vector<float> iou(n), in(n), ct(n), a(n), m5(n), mi(n), mc(n), m3(n);
  for (int i = 0; i < n; i++) a[i] = (b[4 * i + 2] - b[4 * i] + 1) * (b[4 * i + 3] - b[4 * i + 1] + 1);
  for (int i = 0; i < n; i++) {
    const float x0 = b[4 * i], y0 = b[4 * i + 1], x1 = b[4 * i + 2], y1 = b[4 * i + 3];
    float cnt = 0;
    for (int j = 0; j < n; j++) {
      float iw = max(0.f, min(x1, b[4 * j + 2]) - max(x0, b[4 * j]) + 1), ih = max(0.f, min(y1, b[4 * j + 3]) - max(y0, b[4 * j + 1]) + 1);
      float I = iw * ih, u = I / (a[i] + a[j] - I);
      m5[j] = (u >= .5f && j != i) ? 1.f : 0.f; m3[j] = u < .3f ? 1.f : 0.f;
      mi[j] = (u < .5f && I > .8f * a[j]) ? 1.f : 0.f; mc[j] = (u < .5f && I > .8f * a[i]) ? 1.f : 0.f;
      cnt += m5[j];
    }
    for (int c = 0; c < C; c++) {
      const float* s = S + (size_t)c * n; float v = s[i], f0 = -1, f1 = -1, f2 = -1, f3 = 0, f4 = 0, f5 = -1;
      for (int j = 0; j < n; j++) {
        float d = s[j] - v;
        f0 = max(f0, m5[j] > 0 ? d : -1.f); f1 = max(f1, mi[j] > 0 ? d : -1.f); f2 = max(f2, mc[j] > 0 ? d : -1.f);
        f3 += m5[j] * d; f4 += (d > 0 ? 1.f : 0.f) * m3[j]; f5 = max(f5, m3[j] > 0 ? d : -1.f);
      }
      float* o = out + ((size_t)i * C + c) * 6;
      o[0] = f0; o[1] = f1; o[2] = f2; o[3] = f3 / (cnt + 1); o[4] = log1pf(f4); o[5] = f5;
    }
  }
}
}
