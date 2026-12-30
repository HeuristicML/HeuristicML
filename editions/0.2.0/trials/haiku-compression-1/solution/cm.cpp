// cm.cpp - bitwise context-mixing compressor (v3).
// Counters: count-based adaptive probabilities, calibrated by count-bin x logit-bin maps.
// Mixing: closed-form probit Bayesian regression (assumed-density filtering moment matching).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <string>
#include <cctype>
#include <sys/mman.h>

typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;

static const int TN = 4097;
static const double TLO = -16.0;
static double gPhiT[TN], gVT[TN], gWT[TN];
static float gStretch[4096];
static float gStretch16[65536];
static int gStq16 = 0;
static int gRate[256];
static u8 gNB[256];
static double gRecip[256], gRecipC[256];

enum {
  P_RD, P_LIMD, P_LIMH, P_LIMM, P_ADFQ, P_ADFS0, P_ADFM0, P_ADF2Q, P_ADF2S0, P_ADF2M0,
  P_APMLIM, P_APMW, P_MMIN, P_MBITS, P_MMIN2, P_CALMODE, P_NMIX, P_CALLIM, P_IND, P_SP3, P_SEL3, P_MM2, P_HB, P_DROP, P_XML, P_APM2, P_MBCTX, P_HBSH, P_STQ16, P_WAYS, P_SEL1W, P_DROPD, P_X15, P_DCAL, P_FINC, P_CLS, P_FIN2, P_CLSN, P_CLS2, P_RP5, P_RP8, P_FIN3, P_NP
};
static const char* PNAME[P_NP] = {"rd","limd","limh","limm","adfq","adfs0","adfm0","adf2q","adf2s0","adf2m0",
  "apmlim","apmw","mmin","mbits","mmin2","calmode","nmix","calim","ind","sp3","sel3","mm2","hb","drop","xml","apm2","mbctx","hbsh","stq16","ways","sel1w","dropd","x15","dcal","finc","cls","fin2","clsn","cls2","rp5","rp8","fin3"};
static double PRM[64];

static void setDefaults() {
  PRM[P_RD] = 1.2; PRM[P_LIMD] = 127; PRM[P_LIMH] = 127; PRM[P_LIMM] = 255;
  PRM[P_ADFQ] = 1e-7; PRM[P_ADFS0] = 0.3; PRM[P_ADFM0] = 0.0;
  PRM[P_ADF2Q] = 1e-6; PRM[P_ADF2S0] = 0.5; PRM[P_ADF2M0] = 0.33;
  PRM[P_APMLIM] = 127; PRM[P_APMW] = 0.6; PRM[P_MMIN] = 6; PRM[P_MBITS] = 24; PRM[P_MMIN2] = 12;
  PRM[P_CALMODE] = 1; PRM[P_NMIX] = 4; PRM[P_CALLIM] = 255;
  PRM[P_IND] = 1; PRM[P_SP3] = 1; PRM[P_SEL3] = 0; PRM[P_MM2] = 1; PRM[P_HB] = 6; PRM[P_DROP] = -1; PRM[P_XML] = 1; PRM[P_APM2] = 1; PRM[P_MBCTX] = 1; PRM[P_HBSH] = 0; PRM[P_STQ16] = 0; PRM[P_WAYS] = 4; PRM[P_SEL1W] = 1; PRM[P_DROPD] = -1; PRM[P_X15] = 2; PRM[P_DCAL] = 0; PRM[P_FINC] = 1; PRM[P_CLS] = 1; PRM[P_FIN2] = 1; PRM[P_CLSN] = 6; PRM[P_CLS2] = 1; PRM[P_RP5] = 0; PRM[P_RP8] = 0; PRM[P_FIN3] = 1;
}

static inline double interpT(const double* tab, double t) {
  if (t <= TLO) return tab[0];
  if (t >= -TLO) return tab[TN - 1];
  double f = (t - TLO) * 128.0;
  int i = (int)f; double fr = f - (double)i;
  return tab[i] + (tab[i + 1] - tab[i]) * fr;
}

static void initTables() {
  for (int i = 0; i < TN; i++) {
    double t = TLO + i / 128.0;
    double Phi = 0.5 * erfc(-t / sqrt(2.0));
    double phi = exp(-0.5 * t * t) / sqrt(2.0 * M_PI);
    gPhiT[i] = Phi;
    double v = phi / Phi;
    gVT[i] = v;
    gWT[i] = v * (v + t);
  }
  for (int i = 0; i < 4096; i++) {
    double p = (i + 0.5) / 4096.0;
    gStretch[i] = (float)log(p / (1.0 - p));
  }
  for (int i = 0; i < 65536; i++) {
    double p = (i + 0.5) / 65536.0;
    gStretch16[i] = (float)log(p / (1.0 - p));
  }
  for (int n = 0; n < 256; n++) {
    int b;
    if (n <= 3) b = n;
    else if (n <= 5) b = 4;
    else if (n <= 8) b = 5;
    else if (n <= 13) b = 6;
    else if (n <= 20) b = 7;
    else if (n <= 35) b = 8;
    else if (n <= 60) b = 9;
    else b = 10;
    gNB[n] = (u8)b;
  }
}

static void setRecip(double lim, double limc) {
  for (int n = 0; n < 256; n++) {
    double r = 1.0 / (n + 1.5);
    if (r < 1.0 / lim) r = 1.0 / lim;
    gRecip[n] = r;
    double rc = 1.0 / (n + 1.5);
    if (rc < 1.0 / limc) rc = 1.0 / limc;
    gRecipC[n] = rc;
  }
}
static inline void setRates() {
  for (int n = 0; n < 256; n++) {
    double r = 65536.0 / (n + PRM[P_RD]);
    if (r > 65535) r = 65535;
    gRate[n] = (int)r;
  }
}

// counter: q stores p xor 0x8000 so zero-initialised memory means p = 0.5
static inline int getP(u16 q) { return (int)(q ^ 0x8000); }
static inline void ctrUpd(u16& q, u8& n, int y, int limit) {
  int p = getP(q);
  int target = y ? 65535 : 0;
  p += (int)(((i64)(target - p) * gRate[n]) >> 16);
  q = (u16)(p ^ 0x8000);
  if (n < limit) n++;
}
static inline float stq(u16 q) { return gStq16 ? gStretch16[getP(q)] : gStretch[getP(q) >> 4]; }
// hashed-slot counter: n = (last3bits << 5) | count (count <= 31)
static inline void ctrUpdH(u16& q, u16& n, int y, int limit, u32 hmask) {
  int p = getP(q);
  int cnt = n & 255;
  int target = y ? 65535 : 0;
  p += (int)(((i64)(target - p) * gRate[cnt]) >> 16);
  q = (u16)(p ^ 0x8000);
  if (cnt < limit) cnt++;
  u32 h = (((u32)(n >> 8) << 1) | (u32)y) & hmask;
  n = (u16)((h << 8) | (u32)cnt);
}

static inline u64 hmix(u64 x) {
  x ^= x >> 31; x *= 0x9E3779B97F4A7C15ULL; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 32; return x;
}
static inline u64 hctx(u64 a, u64 b) { return hmix(a * 0xD6E8FEB86659FD93ULL + b * 0xA0761D6478BD642FULL + 0x2545F4914F6CDD1DULL); }

// ---------------- hashed bucket table (64-byte buckets, one per nibble) -------------
struct Bucket { u16 chk; u16 q[15]; u16 n[15]; u8 pad[2]; };
static_assert(sizeof(Bucket) == 64, "bucket size");

struct HT {
  Bucket* t = nullptr; int shift = 0;
  void init(int bits) {
    size_t nb = (size_t)1 << bits;
    size_t bytes = nb * sizeof(Bucket);
    size_t al = (size_t)1 << 21;
    size_t rounded = (bytes + al - 1) / al * al;
    t = (Bucket*)aligned_alloc(al, rounded);
#ifdef MADV_HUGEPAGE
    madvise(t, rounded, MADV_HUGEPAGE);
#endif
    memset(t, 0, bytes);
    shift = 64 - bits;
  }
  inline void prefetch(u64 key) {
    u64 h = hmix(key);
    __builtin_prefetch(&t[(size_t)(h >> shift)]);
  }
  inline Bucket* find(u64 key) {
    u64 h = hmix(key);
    size_t idx = (size_t)(h >> shift);
    u16 chk = (u16)h;
    Bucket* a = &t[idx];
    Bucket* b = &t[idx ^ 1];
    if (a->chk == chk) return a;
    if (b->chk == chk) return b;
    Bucket* r = ((a->n[0] & 255) <= (b->n[0] & 255)) ? a : b;
    memset(r, 0, sizeof(Bucket));
    r->chk = chk;
    return r;
  }
};

// ---------------- ADF probit mixer (closed-form Bayesian update) -------------------
typedef float v4f __attribute__((vector_size(16)));
template <int D>
struct ADF {
  static_assert(D % 4 == 0, "D must be a multiple of 4");
  static const int V = D / 4;
  int ns = 0; float q = 1e-5f;
  std::vector<v4f> S;          // ns * D rows, each row V vectors
  std::vector<float> m;        // ns * D
  v4f Sx[V];
  double var = 0, tc = 0;
  int cur = 0;
  void init(int nsets, double m0, double s0, double qq) {
    ns = nsets; q = (float)qq;
    m.assign((size_t)ns * D, (float)m0);
    S.assign((size_t)ns * D * V, (v4f){0, 0, 0, 0});
    float* f = (float*)S.data();
    for (int s = 0; s < ns; s++)
      for (int i = 0; i < D; i++) f[((size_t)s * D + i) * D + i] = (float)s0;
  }
  inline double predict(int s, const float* x) {
    cur = s;
    const float* mm = &m[(size_t)s * D];
    const v4f* SS = &S[(size_t)s * D * V];
    float mu = 0;
    for (int i = 0; i < D; i++) mu += mm[i] * x[i];
    v4f acc[V];
    for (int k = 0; k < V; k++) acc[k] = (v4f){0, 0, 0, 0};
    for (int j = 0; j < D; j++) {          // S symmetric: row j == column j
      v4f xj = {x[j], x[j], x[j], x[j]};
      const v4f* row = SS + j * V;
      for (int k = 0; k < V; k++) acc[k] += row[k] * xj;
    }
    const float* sxf = (const float*)acc;
    float v = 0;
    for (int i = 0; i < D; i++) { Sx[i / 4][i % 4] = sxf[i]; v += sxf[i] * x[i]; }
    var = v;
    double t = mu / sqrt(1.0 + v);
    if (t > 15.9) t = 15.9;
    if (t < -15.9) t = -15.9;
    tc = t;
    return t;
  }
  inline void update(int y) {
    double sg = y ? 1.0 : -1.0;
    double tt = sg * tc;
    double vv = interpT(gVT, tt), ww = interpT(gWT, tt);
    double s2 = 1.0 + var;
    float g = (float)(sg * vv / sqrt(s2));
    float* mm = &m[(size_t)cur * D];
    v4f* SS = &S[(size_t)cur * D * V];
    const float* sxf = (const float*)Sx;
    for (int i = 0; i < D; i++) mm[i] += g * sxf[i];
    float c = (float)(ww / s2);
    for (int i = 0; i < D; i++) {
      v4f ci = {c * sxf[i], c * sxf[i], c * sxf[i], c * sxf[i]};
      v4f* row = SS + i * V;
      for (int k = 0; k < V; k++) row[k] -= ci * Sx[k];
    }
    float* f = (float*)SS;
    for (int i = 0; i < D; i++) f[i * D + i] += q;
  }
};

// ---------------- APM (count-based interpolated map over probit domain) ------------
struct APM {
  std::vector<double> p; std::vector<u8> cnt; int idx = 0; double fr = 0; double lim = 127;
  void init(int nctx, double limit) {
    lim = limit;
    p.resize((size_t)nctx * 33); cnt.assign((size_t)nctx * 33, 0);
    for (int c = 0; c < nctx; c++)
      for (int k = 0; k < 33; k++) p[(size_t)c * 33 + k] = 0.5 * erfc(-((k - 16) * 0.5) / sqrt(2.0));
  }
  inline double pr(int ctx, double t) {
    double f = (t + 8.0) * 2.0;
    if (f < 0) f = 0;
    if (f > 31.999) f = 31.999;
    int k = (int)f; fr = f - k;
    idx = ctx * 33 + k;
    return p[idx] * (1.0 - fr) + p[idx + 1] * fr;
  }
  inline void update(int y) {
    for (int j = 0; j < 2; j++) {
      int id = idx + j;
      double w = j ? fr : (1.0 - fr);
      double r = gRecip[cnt[id]];
      p[id] += (y - p[id]) * r * w;
      if (w > 0.25 && cnt[id] < 255) cnt[id]++;
    }
  }
};

// ---------------- calibration map: (count bin, logit bin) -> probability -----------
struct CAL {
  std::vector<double> p; std::vector<u8> cnt; int idx = 0; double fr = 0; double lim = 255;
  void init(int nctx, double limit) {
    lim = limit;
    p.resize((size_t)nctx * 33); cnt.assign((size_t)nctx * 33, 0);
    for (int c = 0; c < nctx; c++)
      for (int k = 0; k < 33; k++) p[(size_t)c * 33 + k] = 1.0 / (1.0 + exp(-((k - 16) * 0.5)));
  }
  inline double pr(int ctx, double st) {
    double f = (st + 8.0) * 2.0;
    if (f < 0) f = 0;
    if (f > 31.999) f = 31.999;
    int k = (int)f; fr = f - k;
    idx = ctx * 33 + k;
    return p[idx] * (1.0 - fr) + p[idx + 1] * fr;
  }
  inline void update(int y) {
    for (int j = 0; j < 2; j++) {
      int id = idx + j;
      double w = j ? fr : (1.0 - fr);
      double r = gRecipC[cnt[id]];
      p[id] += (y - p[id]) * r * w;
      if (w > 0.25 && cnt[id] < 255) cnt[id]++;
    }
  }
};

// ---------------- match model ---------------------------------------------------------
struct MMS {
  int minlen = 6, bits = 22, ways = 1; std::vector<u32> tab; u32 ptr = 0, len = 0;
  u16 q[64]; u8 n[64]; int lb = 0, eb = 0; bool act = false;
  void init(int minl, int b, int w) {
    minlen = minl; bits = b; ways = w; tab.assign(((size_t)1 << bits) * ways, 0);
    memset(q, 0, sizeof(q)); memset(n, 0, sizeof(n));
  }
  static inline int lenBucket(u32 l) {
    if (l < 16) return (int)l;
    if (l < 48) return 16 + (int)((l - 16) >> 2);
    int b = 24 + (int)((l - 48) >> 4);
    return b > 31 ? 31 : b;
  }
  // called after byte at pos-1 is known
  inline void byteUpdate(const u8* hist, u32 pos, u8 c) {
    if (len > 0) {
      if (hist[ptr] == c) { if (len < 65535) len++; ptr++; }
      else len = 0;
    }
    if (pos >= (u32)minlen) {
      u64 hh = 0;
      for (u32 k = pos - minlen; k < pos; k++) hh = (hh + hist[k] + 1) * 0x9E3779B97F4A7C15ULL;
      u32 idx = (u32)(hmix(hh) >> (64 - bits));
      u32* slots = &tab[(size_t)idx * ways];
      if (len == 0) {
        u32 best = 0, bestp = 0;
        for (int w = 0; w < ways; w++) {
          u32 cand = slots[w];
          if (cand == 0) continue;
          u32 l = 0;
          while (l < 1000 && l < cand && hist[cand - 1 - l] == hist[pos - 1 - l]) l++;
          if (l > best) { best = l; bestp = cand; }
        }
        if ((int)best >= minlen) { len = best; ptr = bestp; }
      }
      for (int w = ways - 1; w > 0; w--) slots[w] = slots[w - 1];
      slots[0] = pos;
    }
  }
  // returns input (logit units) for next bit; sets act/eb/lb
  inline float input(const u8* hist, u32 c0, u32 bp) {
    act = false;
    if (len == 0) return 0.0f;
    u32 pb = hist[ptr];
    if (((pb | 256u) >> (8 - bp)) != c0) return 0.0f;
    act = true;
    eb = (pb >> (7 - bp)) & 1;
    lb = lenBucket(len);
    float mx = stq(q[lb]);
    return eb ? mx : -mx;
  }
  inline void update(int y) {
    if (act) ctrUpd(q[lb], n[lb], (y == eb) ? 1 : 0, 255);
  }
};

// ---------------- the predictor ----------------------------------------------------
static const int ND = 2;      // direct models: o1, o2
static const int NH = 15;     // hashed models
static const int NMM = 2;     // match models
static const int NIN = 20;   // ND + NH + NMM + bias, padded to a multiple of 4

struct CM {
  u8* hist = nullptr; u32 pos = 0;
  u32 c0 = 1, bp = 0; u64 c8 = 0, c16 = 0; u64 wh = 0, pw = 0;
  std::vector<u16> dq[ND]; std::vector<u16> dn[ND]; u32 didx[ND]; CAL dcal[ND]; int dcalMode = 1;
  HT ht[NH]; u64 cx[NH]; Bucket* cb[NH];
  std::vector<u16> ind1, ind2, ind3;
  int x15 = 0;
  u64 xmlCur = 0, xmlLast = 0; int xmlState = 0; u64 ppw = 0; u32 lastSep = 0;
  int dropK = -1, useXml = 1, useApm2 = 1, useMbctx = 1, sel1w = 0, dropD = -1, finc = 0, useCls = 0, useFin2 = 0, clsn = 6, useCls2 = 0, useRp5 = 0, useRp8 = 0;
  ADF<8> fin2, fin3; u64 chist = 0; int useFin3 = 0;
  APM a2;
  MMS mm[NMM];
  int limD, limH, limM;
  ADF<NIN> m1, m2, m3, m4; ADF<8> fin; APM a1;
  CAL cal[NH];
  int calMode = 1, nmix = 3, sel3 = 0, useInd = 1, useSp3 = 1, useMM2 = 1; u32 hmaskH = 7;
  float x[NIN]; double z[8];
  double wA;

  void init(u32 n) {
    hist = (u8*)malloc(n + 8);
    pos = 0;
    const int dbits[ND] = {16, 24};
    for (int i = 0; i < ND; i++) { dq[i].assign((size_t)1 << dbits[i], 0); dn[i].assign((size_t)1 << dbits[i], 0); }
    dcalMode = (int)PRM[P_DCAL];
    const int hb[NH] = {21, 23, 23, 23, 22, 23, 23, 22, 22, 20, 19, 21, 21, 20, 22};
    const int hbsh = (int)PRM[P_HBSH];
    for (int k = 0; k < NH; k++) { ht[k].init(hb[k] + hbsh); cb[k] = &ht[k].t[0]; cx[k] = 0; }
    ind1.assign(256, 0); ind2.assign(65536, 0); ind3.assign((size_t)1 << 24, 0);
    x15 = (int)PRM[P_X15];
    limD = (int)PRM[P_LIMD]; limH = (int)PRM[P_LIMH]; limM = (int)PRM[P_LIMM];
    mm[0].init((int)PRM[P_MMIN], (int)PRM[P_MBITS], (int)PRM[P_WAYS]);
    mm[1].init((int)PRM[P_MMIN2], (int)PRM[P_MBITS], 1);
    gStq16 = (int)PRM[P_STQ16];
    m2.init(256, PRM[P_ADFM0], PRM[P_ADFS0], PRM[P_ADFQ]);
    m3.init(512, PRM[P_ADFM0], PRM[P_ADFS0], PRM[P_ADFQ]);
    fin.init(256, PRM[P_ADF2M0] * 0.75, PRM[P_ADF2S0], PRM[P_ADF2Q]);
    finc = (int)PRM[P_FINC]; useCls = (int)PRM[P_CLS]; useFin2 = (int)PRM[P_FIN2]; clsn = (int)PRM[P_CLSN]; useCls2 = (int)PRM[P_CLS2]; useRp5 = (int)PRM[P_RP5]; useRp8 = (int)PRM[P_RP8];
    fin2.init(32, PRM[P_ADF2M0] * 0.75, PRM[P_ADF2S0], PRM[P_ADF2Q]);
    useFin3 = (int)PRM[P_FIN3];
    fin3.init(256, PRM[P_ADF2M0] * 0.75, PRM[P_ADF2S0], PRM[P_ADF2Q]);
    a1.init(65536, PRM[P_APMLIM]);
    hmaskH = (1u << (int)PRM[P_HB]) - 1;
    for (int i = 0; i < ND; i++) dcal[i].init(11 * (hmaskH + 1), PRM[P_CALLIM]);
    for (int k = 0; k < NH; k++) cal[k].init(11 * (hmaskH + 1), PRM[P_CALLIM]);
    calMode = (int)PRM[P_CALMODE]; nmix = (int)PRM[P_NMIX];
    sel3 = (int)PRM[P_SEL3]; useInd = (int)PRM[P_IND]; useSp3 = (int)PRM[P_SP3]; useMM2 = (int)PRM[P_MM2];
    wA = PRM[P_APMW];
    sel1w = (int)PRM[P_SEL1W]; dropD = (int)PRM[P_DROPD];
    m1.init(512, PRM[P_ADFM0], PRM[P_ADFS0], PRM[P_ADFQ]);
    dropK = (int)PRM[P_DROP]; useXml = (int)PRM[P_XML]; useApm2 = (int)PRM[P_APM2]; useMbctx = (int)PRM[P_MBCTX];
    a2.init(65536, PRM[P_APMLIM]);
    c0 = 1; bp = 0; c8 = 0; c16 = 0; wh = 0; pw = 0;
    for (int i = 0; i < 8; i++) z[i] = 0;
    m4.init(16 * 8, PRM[P_ADFM0], PRM[P_ADFS0], PRM[P_ADFQ]);
  }

  inline u32 predict() {
    u32 nb = bp & 3;
    if (nb == 0) {
      for (int k = 0; k < NH; k++) cb[k] = ht[k].find(bp == 0 ? cx[k] : (cx[k] ^ hmix(c0 + 0x51ED27ULL)));
    }
    u32 pn = (1u << nb) | (c0 & ((1u << nb) - 1));
    int node = (int)pn - 1;
    int xi = 0;
    didx[0] = ((c8 & 0xff) << 8) | c0;
    didx[1] = ((c8 & 0xffff) << 8) | c0;
    for (int i = 0; i < ND; i++) {
      u16 q = dq[i][didx[i]];
      u16 n = dn[i][didx[i]];
      if (dcalMode == 0) x[xi++] = stq(q);
      else x[xi++] = gStretch[(int)(dcal[i].pr(gNB[n & 255] * (hmaskH + 1) + (n >> 8), (double)stq(q)) * 4095.0)];
      if (i == dropD) x[xi - 1] = 0.0f;
    }
    int nconf = 0;
    for (int k = 0; k < NH; k++) {
      u16 q = cb[k]->q[node];
      u16 n = cb[k]->n[node];
      if (n & 255) nconf++;
      if (calMode == 0) x[xi++] = stq(q);
      else {
        double pc = cal[k].pr(gNB[n & 255] * (hmaskH + 1) + (n >> 8), (double)stq(q));
        x[xi++] = gStretch[(int)(pc * 4095.0)];
      }
      if (k == dropK) x[xi - 1] = 0.0f;
    }
    x[xi++] = mm[0].input(hist, c0, bp);
    x[xi++] = useMM2 ? mm[1].input(hist, c0, bp) : 0.0f;
    x[xi++] = 1.0f;
    while (xi < NIN) x[xi++] = 0.0f;
    u32 c1 = (u32)(c8 & 0xff);
    int ms = mm[0].act ? mm[0].lb : 0;
    double t1 = m1.predict((int)c0 + (sel1w && wh ? 256 : 0), x);
    double t2 = nmix >= 2 ? m2.predict(ms * 8 + (int)bp, x) : 0.0;
    int s3 = sel3 ? (nconf * 8 + (int)bp) : ((int)c1 * 2 + (bp == 0 ? 0 : 1));
    double t3 = nmix >= 3 ? m3.predict(s3 & 511, x) : 0.0;
    double t4 = nmix >= 4 ? m4.predict(nconf * 8 + (int)bp, x) : 0.0;
    z[0] = t1; z[1] = t2; z[2] = t3; z[3] = 1.0; z[4] = t4; z[5] = z[6] = z[7] = 0.0;
    double tF = fin.predict(finc ? (int)c0 : (int)bp, x_dummy_fin());
    if (useFin2) {
      double tF2 = fin2.predict(mm[0].act ? mm[0].lb : 0, x_dummy_fin());
      if (useFin3) { double tF3 = fin3.predict((int)c1, x_dummy_fin()); tF = (tF + tF2 + tF3) / 3.0; }
      else tF = 0.5 * (tF + tF2);
    }
    double pa = a1.pr((int)(c0 | (c1 << 8)), tF);
    if (useApm2) {
      u32 h2 = (u32)(hmix((c8 & 0xffff) + 0x3131) & 255);
      double pb = a2.pr((int)(c0 | (h2 << 8)), tF);
      pa = 0.5 * (pa + pb);
    }
    double pF = interpT(gPhiT, tF);
    double pm = pF * (1.0 - wA) + pa * wA;
    int p16 = (int)(pm * 65536.0);
    if (p16 < 1) p16 = 1;
    if (p16 > 65535) p16 = 65535;
    return (u32)p16;
  }
  float zf[8];
  inline const float* x_dummy_fin() { for (int i = 0; i < 8; i++) zf[i] = (float)z[i]; return zf; }

  inline void update(int y) {
    u32 nb = bp & 3;
    u32 pn = (1u << nb) | (c0 & ((1u << nb) - 1));
    int node = (int)pn - 1;
    for (int i = 0; i < ND; i++) {
      ctrUpdH(dq[i][didx[i]], dn[i][didx[i]], y, limD, hmaskH);
      if (dcalMode != 0) dcal[i].update(y);
    }
    for (int k = 0; k < NH; k++) {
      ctrUpdH(cb[k]->q[node], cb[k]->n[node], y, limH, hmaskH);
      if (calMode != 0) cal[k].update(y);
    }
    mm[0].update(y); if (useMM2) mm[1].update(y);
    m1.update(y); if (nmix >= 2) m2.update(y); if (nmix >= 3) m3.update(y); if (nmix >= 4) m4.update(y);
    fin.update(y); if (useFin2) fin2.update(y); if (useFin2 && useFin3) fin3.update(y); a1.update(y); if (useApm2) a2.update(y);
    c0 = (c0 << 1) | (u32)y;
    bp++;
    if (bp == 8) {
      u8 c = (u8)(c0 & 0xff);
      hist[pos++] = c;
      c0 = 1; bp = 0;
      byteUpdate(c);
    }
  }

  void byteUpdate(u8 c) {
    u8 out = (u8)(c8 >> 56);
    u32 c1p = (u32)(c8 & 0xff);
    u32 c2p = (u32)(c8 & 0xffff);
    u32 c3p = (u32)(c8 & 0xffffff);
    if (useInd) {
      ind1[c1p] = (u16)((ind1[c1p] << 8) | c);
      ind2[c2p] = (u16)((ind2[c2p] << 8) | c);
      ind3[c3p] = (u16)((ind3[c3p] << 8) | c);
    }
    c8 = (c8 << 8) | c;
    c16 = (c16 << 8) | out;
    if (isalpha(c)) wh = (wh + (u64)tolower(c) + 1) * 0x100000001B3ULL;
    else { lastSep = c; if (wh) { ppw = pw; pw = wh; wh = 0; } }
    cx[0] = hctx(c8 & 0xffffffULL, 3);
    cx[1] = hctx(c8 & 0xffffffffULL, 4);
    cx[2] = hctx(c8 & 0xffffffffffULL, 5);
    cx[3] = hctx(c8 & 0xffffffffffffULL, 6);
    cx[4] = hctx(c8, 8);
    cx[5] = hctx(wh, 101);
    cx[6] = hctx(wh, hmix(pw) + 102);
    cx[7] = hctx(wh, (lastSep << 8) + 103);
    cx[8] = hctx(wh, hmix(pw) + hmix(ppw) * 3 + 104);
    {
      u64 cl = (isalpha(c) ? (islower(c) ? 1 : 2) : isdigit(c) ? 3 : c == ' ' ? 4 : c == '\n' ? 5 : 6 + (c & 0x3f));
      chist = (chist << 8) | cl;
    }
    u64 chmask = clsn >= 8 ? ~0ULL : ((1ULL << (8 * clsn)) - 1);
    if (useCls) cx[9] = hctx((chist & chmask) ^ 0x5A5A, (c8 & 0xff) + 501);
    else cx[9] = hctx((c8 >> 8) & 0xffffULL, 103);
    if (useCls2) cx[3] = hctx(chist, 601);
    if (useRp5) cx[2] = hctx(wh, (chist & 0xffffffffULL) + 602);
    if (useRp8) cx[4] = hctx(chist & 0xffffffffffffULL, (c8 & 0xffff) + 603);
    cx[10] = hctx((u64)c | ((u64)ind1[c] << 8), 201);
    cx[11] = hctx((c8 & 0xffff) | ((u64)ind2[c8 & 0xffff] << 16), 202);
    // XML-ish tag state: 0 outside tag, 1 inside tag name, 2 inside tag attributes
    if (c == '<') { xmlState = 1; xmlCur = 0; }
    else if (xmlState == 1) {
      if (isalnum(c) || c == ':' || c == '_' || c == '-') xmlCur = (xmlCur + c + 1) * 0x100000001B3ULL;
      else { xmlLast = xmlCur; xmlState = (c == '>') ? 0 : 2; }
    } else if (xmlState == 2) { if (c == '>') xmlState = 0; }
    cx[12] = useXml ? hctx(xmlLast ^ ((u64)xmlState << 60), (c8 & 0xffff) + 301) : hctx(c8 & 0xff, 302);
    if (!useSp3) cx[10] = hctx(0, 0);
    mm[0].byteUpdate(hist, pos, c);
    if (useMM2) mm[1].byteUpdate(hist, pos, c);
    if (useMbctx && mm[0].len > 0) cx[13] = hctx(hist[mm[0].ptr], (mm[0].len < 15 ? mm[0].len : 15) + 1000);
    else cx[13] = hctx(0, 999);
    if (x15 == 0) cx[14] = hctx((c8 >> 16) & 0xffULL | (c8 & 0xffULL) << 8, 401);
    else if (x15 == 1) cx[14] = hctx((c8 & 0xffffff) | ((u64)ind3[c8 & 0xffffff] << 24), 402);
    else cx[14] = hctx(0, 403);
    for (int k = 0; k < NH; k++) ht[k].prefetch(cx[k]);
  }
};

// ---------------- arithmetic coder (32-bit, carryless) ------------------------------
struct Encoder {
  u32 x1 = 0, x2 = 0xffffffffu; std::vector<u8>* out;
  void encode(int bit, u32 p16) {
    u32 xmid = x1 + (u32)(((u64)(x2 - x1) * p16) >> 16);
    if (bit) x2 = xmid; else x1 = xmid + 1;
    while (((x1 ^ x2) & 0xff000000u) == 0) {
      out->push_back((u8)(x2 >> 24));
      x1 <<= 8; x2 = (x2 << 8) | 255;
    }
  }
  void flush() {
    out->push_back((u8)(x1 >> 24)); out->push_back((u8)(x1 >> 16));
    out->push_back((u8)(x1 >> 8)); out->push_back((u8)x1);
  }
};
struct Decoder {
  u32 x1 = 0, x2 = 0xffffffffu, x = 0; const u8* in; size_t n; size_t pos = 0;
  inline u32 nextb() { return pos < n ? in[pos++] : 0; }
  void start(const u8* ip, size_t len) {
    in = ip; n = len; pos = 0; x = 0;
    for (int i = 0; i < 4; i++) x = (x << 8) | nextb();
  }
  int decode(u32 p16) {
    u32 xmid = x1 + (u32)(((u64)(x2 - x1) * p16) >> 16);
    int bit = x <= xmid;
    if (bit) x2 = xmid; else x1 = xmid + 1;
    while (((x1 ^ x2) & 0xff000000u) == 0) {
      x1 <<= 8; x2 = (x2 << 8) | 255; x = (x << 8) | nextb();
    }
    return bit;
  }
};

static bool readFile(const char* path, std::vector<u8>& v) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  v.clear();
  static u8 buf[1 << 16];
  size_t r;
  while ((r = fread(buf, 1, sizeof(buf), f)) > 0) v.insert(v.end(), buf, buf + r);
  fclose(f);
  return true;
}

static bool writeFile(const char* path, const u8* p, size_t n) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  size_t w = fwrite(p, 1, n, f);
  fclose(f);
  return w == n;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: cm c|d in out [name=value...]\n"); return 1; }
  setDefaults();
  for (int i = 4; i < argc; i++) {
    const char* eq = strchr(argv[i], '=');
    if (!eq) continue;
    std::string name(argv[i], eq - argv[i]);
    double v = atof(eq + 1);
    for (int k = 0; k < P_NP; k++) if (name == PNAME[k]) PRM[k] = v;
  }
  initTables();
  setRates();
  setRecip(PRM[P_APMLIM], PRM[P_CALLIM]);
  char mode = argv[1][0];
  auto t0 = std::chrono::steady_clock::now();
  if (mode == 'c') {
    std::vector<u8> in;
    if (!readFile(argv[2], in)) { fprintf(stderr, "cannot read input\n"); return 1; }
    u64 n = in.size();
    std::vector<u8> out;
    for (int i = 0; i < 8; i++) out.push_back((u8)(n >> (8 * i)));
    CM* cm = new CM();
    cm->init((u32)n);
    Encoder enc; enc.out = &out;
    for (u64 i = 0; i < n; i++) {
      u8 c = in[i];
      for (int b = 7; b >= 0; b--) {
        int y = (c >> b) & 1;
        u32 p = cm->predict();
        enc.encode(y, p);
        cm->update(y);
      }
    }
    enc.flush();
    if (!writeFile(argv[3], out.data(), out.size())) { fprintf(stderr, "cannot write\n"); return 1; }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "in=%llu out=%zu bpc=%.5f time=%.1fs\n", (unsigned long long)n, out.size(),
            8.0 * out.size() / (double)(n ? n : 1), secs);
  } else if (mode == 'd') {
    std::vector<u8> arc;
    if (!readFile(argv[2], arc) || arc.size() < 8) { fprintf(stderr, "bad archive\n"); return 1; }
    u64 n = 0;
    for (int i = 0; i < 8; i++) n |= (u64)arc[i] << (8 * i);
    CM* cm = new CM();
    cm->init((u32)n);
    Decoder dec; dec.start(arc.data() + 8, arc.size() - 8);
    for (u64 i = 0; i < n; i++) {
      for (int b = 0; b < 8; b++) {
        u32 p = cm->predict();
        int y = dec.decode(p);
        cm->update(y);
      }
    }
    if (!writeFile(argv[3], cm->hist, (size_t)n)) { fprintf(stderr, "cannot write\n"); return 1; }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "decoded=%llu time=%.1fs\n", (unsigned long long)n, secs);
  } else {
    fprintf(stderr, "bad mode\n"); return 1;
  }
  return 0;
}
