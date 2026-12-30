// wikicomp: lossless compressor for enwik8-like text.
// Count-based context modelling (PPM with exclusion + adaptive escape
// estimation), word contexts, a hash-chain match model, a linear-pool
// mixture with EM-updated weights, and a 64-bit carryless range coder.
// No neural networks, no gradient descent.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
static double P_DENSELIM = 128;
static int P_SMALLLIM = 255;
#define DENSE_LIM ((u32)P_DENSELIM)

static std::vector<u8> read_file(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  std::vector<u8> v; u8 buf[1 << 16]; size_t k;
  while ((k = fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + k);
  fclose(f); return v;
}
static inline u32 mix32(u64 x) { x *= 0x9E3779B97F4A7C15ULL; return (u32)(x >> 32); }

// ---------------- range coder ----------------
// 32-bit window range coder with 16-bit cumulative frequencies (LZMA style).
// Interval [low, low+range); the sub-interval for (cum, freq) is
// [low + r*cum, low + r*(cum+freq)) with r = range >> 16, so the intervals of
// all symbols tile the range exactly and encoder/decoder agree exactly.
// Bytes leave the window from the top; a carry out of bit 32 is propagated
// back into the in-memory output buffer.
struct REnc {
  u64 low = 0; u32 range = 0xFFFFFFFFu; std::vector<u8> out; const char* path;
  REnc(const char* p) : path(p) {}
  inline void add_carry() { size_t i = out.size(); while (i > 0) { --i; if (out[i] == 0xFF) out[i] = 0; else { out[i]++; return; } } }
  inline void shift() { if (low >> 32) add_carry(); out.push_back((u8)(low >> 24)); low = (low & 0xFFFFFF) << 8; range <<= 8; }
  inline void encode(u32 cum, u32 freq) { u32 r = range >> 16; low += (u64)r * cum; range = r * freq; while (range < (1u << 24)) shift(); }
  void finish() { for (int i = 0; i < 5; i++) shift(); FILE* f = fopen(path, "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f); }
};
struct RDec {
  u64 low = 0; u32 range = 0xFFFFFFFFu, code = 0; const u8* p; const u8* end;
  RDec(const u8* d, size_t n) : p(d), end(d + n) { for (int i = 0; i < 4; i++) code = (code << 8) | next(); }
  inline u32 next() { return p < end ? *p++ : 0; }
  inline u32 target() { return (code - (u32)low) / (range >> 16); }
  inline void decode(u32 cum, u32 freq) { u32 r = range >> 16; low += (u64)r * cum; range = r * freq; while (range < (1u << 24)) { code = (code << 8) | next(); low = (low & 0xFFFFFF) << 8; range <<= 8; } }
};

// ---------------- context tables ----------------
struct Slot { u32 key, val; };
struct SmallNode { u8 n; u8 sym[5]; u8 cnt[5]; u16 total; u16 pad; };
struct DenseNode { u16 c[256]; u32 total; };

struct Ctx {
  Slot* slots = nullptr; u32 nbits = 0, mask = 0, nused = 0, maxbits = 26;
  std::vector<SmallNode> small; std::vector<DenseNode> dense;
  void init(int bits, int mb) { nbits = bits; maxbits = mb; mask = (1u << bits) - 1; slots = (Slot*)calloc((size_t)1 << bits, sizeof(Slot)); }
  void grow() {
    Slot* old = slots; u32 on = mask + 1; nbits++; mask = (mask << 1) | 1;
    slots = (Slot*)calloc((size_t)1 << nbits, sizeof(Slot));
    for (u32 i = 0; i < on; i++) if (old[i].key) {
      u32 j = old[i].key >> (32 - nbits);
      while (slots[j].key) j = (j + 1) & mask;
      slots[j] = old[i];
    }
    free(old);
  }
  inline Slot* find(u32 key) {
    for (;;) {
      u32 i = key >> (32 - nbits);
      for (;;) { Slot* s = &slots[i]; if (s->key == key) return s; if (!s->key) break; i = (i + 1) & mask; }
      if (nused * 4 >= (mask + 1) * 3 && nbits < maxbits) { grow(); continue; }
      Slot* s = &slots[i]; s->key = key; s->val = 0; nused++; return s;
    }
  }
  inline void reserve() { while (nused * 4 + 64 >= (mask + 1) * 3 && nbits < maxbits) grow(); }
  // update counts after observing symbol c in this context
  void update(Slot* s, u8 c) {
    u32 val = s->val;
    if (!val) { s->val = 1u | ((u32)c << 8); return; }
    if ((val & 3) == 1) {
      u8 sym = val >> 8; SmallNode n; memset(&n, 0, sizeof n);
      n.n = 1; n.sym[0] = sym; n.cnt[0] = (sym == c) ? 2 : 1;
      if (sym != c) { n.n = 2; n.sym[1] = c; n.cnt[1] = 1; }
      n.total = n.n == 1 ? 2 : 2;
      s->val = 2u | ((u32)small.size() << 2); small.push_back(n); return;
    }
    if ((val & 3) == 2) {
      SmallNode& n = small[val >> 2];
      for (int j = 0; j < n.n; j++) if (n.sym[j] == c) {
        if (n.cnt[j] >= P_SMALLLIM) { u32 tot = 0; for (int k = 0; k < n.n; k++) { n.cnt[k] = (n.cnt[k] + 1) >> 1; tot += n.cnt[k]; } n.total = (u16)tot; }
        n.cnt[j]++; n.total++; return;
      }
      if (n.n < 5) { n.sym[n.n] = c; n.cnt[n.n] = 1; n.n++; n.total++; return; }
      DenseNode d; memset(&d, 0, sizeof d);
      for (int k = 0; k < n.n; k++) d.c[n.sym[k]] = n.cnt[k];
      d.total = n.total; d.c[c]++; d.total++;
      s->val = 3u | ((u32)dense.size() << 2); dense.push_back(d); return;
    }
    DenseNode& d = dense[val >> 2];
    if (d.c[c] == 65535 || d.total >= DENSE_LIM) {
      u32 tot = 0; for (int k = 0; k < 256; k++) { d.c[k] = (d.c[k] + 1) >> 1; tot += d.c[k]; } d.total = tot;
    }
    d.c[c]++; d.total++;
  }
};

// ---------------- adaptive escape estimation (count based) ----------------
struct See { float esc, tot; };
static See seeTab[16][8][4];
static inline int nbk(u32 n) { return n <= 1 ? 0 : n == 2 ? 1 : n <= 4 ? 2 : n <= 8 ? 3 : n <= 16 ? 4 : n <= 32 ? 5 : n <= 64 ? 6 : 7; }
static inline int mbk(int m) { return m <= 1 ? 0 : m == 2 ? 1 : m <= 4 ? 2 : 3; }

// ---------------- levels / experts ----------------
enum { K_BYTE, K_W1, K_W2, K_W4, K_W5, K_M1, K_M2 };
struct Level {
  int kind, order; Ctx* ctx; u32 key = 0; Slot* slot = nullptr;
  int n = 0; u8 sing = 0; u32 total = 0; const u8* sym = nullptr; const u8* cnt8 = nullptr; const u16* cnt16 = nullptr;
  See* see = nullptr; bool used = false; bool noupd = false;
};
static const u8 ONE8 = 1;
static u64* dbglev = nullptr;

struct Expert {
  std::vector<Level> lv;
  u16 c0[256]; u32 tot0 = 0;
  double P[256]; int toplevel = 0;
  void init0() { memset(c0, 0, sizeof c0); for (int i = 0; i < 256; i++) c0[i] = 1; tot0 = 256; }
  void add(int kind, int order, Ctx* c, bool noupd = false) { Level L; memset(&L, 0, sizeof L); L.kind = kind; L.order = order; L.ctx = c; L.noupd = noupd; lv.push_back(L); }
  void predict() {
    u8 excl[256]; memset(excl, 0, sizeof excl);
    double rem = 1.0; toplevel = 0;
    for (size_t q = 0; q < lv.size(); q++) lv[q].used = false;
    for (size_t q = 0; q < lv.size(); q++) {
      Level& L = lv[q];
      u32 val = L.slot ? L.slot->val : 0; if (!val) continue;
      if ((val & 3) == 1) { L.sing = val >> 8; L.sym = &L.sing; L.cnt8 = &ONE8; L.n = 1; L.total = 1; L.cnt16 = nullptr; }
      else if ((val & 3) == 2) { SmallNode& s = L.ctx->small[val >> 2]; L.sym = s.sym; L.cnt8 = s.cnt; L.n = s.n; L.total = s.total; L.cnt16 = nullptr; }
      else { DenseNode& d = L.ctx->dense[val >> 2]; L.cnt16 = d.c; L.n = 256; L.total = d.total; L.sym = nullptr; }
      L.used = true; if (!toplevel) toplevel = L.order;
      See& se = seeTab[L.order][nbk(L.total)][mbk(L.n)]; L.see = &se;
      double e = se.esc / se.tot;
      double k = rem * (1.0 - e) / L.total;
      if (L.sym) { for (int j = 0; j < L.n; j++) { u8 s = L.sym[j]; if (!excl[s]) { P[s] = k * L.cnt8[j]; excl[s] = 1; } } }
      else { for (int s = 0; s < 256; s++) if (L.cnt16[s] && !excl[s]) { P[s] = k * L.cnt16[s]; excl[s] = 1; } }
      rem *= e;
      if (rem < 1e-9) break;
    }
    u32 sum = 0; for (int s = 0; s < 256; s++) if (!excl[s]) sum += c0[s];
    if (sum == 0) { double k = rem / tot0; for (int s = 0; s < 256; s++) P[s] += k * c0[s]; }
    else { double k = rem / sum; for (int s = 0; s < 256; s++) if (!excl[s]) P[s] = k * c0[s]; else if (P[s] == 0) P[s] = 1e-12; }
  }
  void update(u8 c) {
    for (size_t q = 0; q < lv.size(); q++) {
      Level& L = lv[q];
      if (L.used) {
        bool has = false;
        if (L.sym) { for (int j = 0; j < L.n; j++) if (L.sym[j] == c) { has = true; break; } }
        else has = L.cnt16[c] != 0;
        See& se = *L.see;
        if (has) { se.tot += 1.0f; if (se.tot > 512) { se.esc *= 0.5f; se.tot *= 0.5f; } if (dbglev) dbglev[q]++; break; }
        se.esc += 1.0f; se.tot += 1.0f;
        if (se.tot > 512) { se.esc *= 0.5f; se.tot *= 0.5f; }
      }
    }
    for (size_t q = 0; q < lv.size(); q++) if (lv[q].slot && !lv[q].noupd) lv[q].ctx->update(lv[q].slot, c);
    if (c0[c] == 65535 || tot0 >= 65535) { u32 t = 0; for (int s = 0; s < 256; s++) { c0[s] = (c0[s] + 1) >> 1; t += c0[s]; } tot0 = t; }
    c0[c]++; tot0++;
  }
};

// ---------------- secondary symbol estimation ----------------
// Count-based calibration of the final distribution: for every symbol whose
// predicted probability lies in a log-spaced bin, the empirical frequency of
// that bin (hits / predictions) versus the mean predicted probability gives a
// gain that is applied to the whole distribution before coding.
enum { SSE_BINS = 97, SSE_CTX = 16 };
struct SseCell { float hits, n, sump, g; };
static SseCell sseT[SSE_CTX][SSE_BINS];
static int P_SSE = 1;
static inline int sse_bin(double p) {
  if (p < 1.0 / 4096.0) return 0;
  u64 bits; memcpy(&bits, &p, 8);
  int e = (int)((bits >> 52) & 0x7FF) - 1023; int m = (int)((bits >> 49) & 7);
  int b = (e + 12) * 8 + m + 1; if (b < 1) b = 1; if (b > SSE_BINS - 1) b = SSE_BINS - 1; return b;
}

// ---------------- match model ----------------
static const int MHASHB = 22, MWINB = 27, MMINL = 6;
static int MCAND = 24, MMAXEXT = 48;
struct Match {
  u32* head; u32* prev; i64 mp = -1; int len = 0; bool active = false;
  float hit[8], tot[8]; u64 stat[8][2];
  static inline int bucket(int l) { return l < 8 ? 0 : l < 10 ? 1 : l < 13 ? 2 : l < 17 ? 3 : l < 25 ? 4 : l < 41 ? 5 : l < 100 ? 6 : 7; }
  void init() { head = (u32*)calloc((size_t)1 << MHASHB, 4); prev = (u32*)calloc((size_t)1 << MWINB, 4);
    for (int b = 0; b < 8; b++) { hit[b] = 0.75f; tot[b] = 1.0f; stat[b][0] = stat[b][1] = 0; } }
  inline double weight(int l) { int b = bucket(l); return hit[b] / tot[b]; }
  inline void learn(int l, bool ok) { int b = bucket(l); stat[b][0]++; stat[b][1] += ok; hit[b] += ok ? 1.0f : 0.0f; tot[b] += 1.0f; if (tot[b] > 2048) { hit[b] *= 0.5f; tot[b] *= 0.5f; } }
  inline u32 h6(const u8* p) { u64 v = 0; for (int k = 0; k < 6; k++) v = (v << 8) | p[k]; return mix32(v) >> (32 - MHASHB); }
  void search(const u8* t, u64 i) {
    active = false; len = 0;
    if (i < MMINL) return;
    u32 h = h6(t + i - 6);
    u64 cand = head[h]; int best = 0; i64 bestp = -1;
    for (int k = 0; k < MCAND && cand; k++) {
      u64 p = cand - 1;
      if (p >= i || p < 6) break;
      if (i - p > ((u64)1 << MWINB) - 2) break;
      if (memcmp(t + p - 6, t + i - 6, 6)) { cand = prev[p & (((u64)1 << MWINB) - 1)]; continue; }
      int l = 6; u64 m = (p < i - 6 ? p : i - 6); if (m > (u64)MMAXEXT) m = MMAXEXT;
      while ((u64)l < m && t[p - 1 - l] == t[i - 1 - l]) l++;
      if (l > best) { best = l; bestp = p; if (l >= MMAXEXT) break; }
      cand = prev[p & (((u64)1 << MWINB) - 1)];
    }
    if (bestp >= 0) { mp = bestp; len = best; active = true; }
  }
  // called before coding byte i (t[i-1] known)
  void predict_step(const u8* t, u64 i) { if (active && (u64)mp >= i) active = false; }
  void update(const u8* t, u64 i, u8 c, u64 n) {
    if (i >= 5) { u32 h = h6(t + i - 5); prev[i & (((u64)1 << MWINB) - 1)] = head[h]; head[h] = (u32)(i + 1); }
    if (active && t[mp] == c) { mp++; len++; }
    else if (i + 1 < n) search(t, i + 1);
  }
};

// ---------------- parameters ----------------
static int P_MAXORD = 7;
static int P_USEW = 0, P_USEMATCH = 1, P_ML = 3, P_MIX = 1;
static double P_KAPPA = 2.0;
static double envd(const char* k, double d) { const char* v = getenv(k); return v ? atof(v) : d; }
static int envi(const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: wikicomp c|d in out\n"); return 1; }
  bool enc = argv[1][0] == 'c';
  P_MAXORD = envi("WKO", P_MAXORD); P_USEW = envi("WKW", P_USEW); P_USEMATCH = envi("WKM", P_USEMATCH); P_ML = envi("WKML", P_ML); P_MIX = envi("WKMIX", P_MIX); P_KAPPA = envd("WKK", P_KAPPA); MCAND = envi("WKMC", MCAND); P_SMALLLIM = envi("WKSL", P_SMALLLIM); P_SSE = envi("WKSSE", P_SSE); MMAXEXT = envi("WKME", MMAXEXT);
  if (enc) { P_DENSELIM = envd("WKDL", P_DENSELIM);
    P_DENSELIM = (double)(((int)P_DENSELIM >> 6) << 6); if (P_DENSELIM > 4032) P_DENSELIM = 4032; }
  std::vector<u8> data; u64 n = 0;
  REnc* re = nullptr; RDec* rd = nullptr; u32 cfg = 0; std::vector<u8> ar;
  if (enc) {
    data = read_file(argv[2]); n = data.size();
    re = new REnc(argv[3]);
    u8 hdr[16] = {'W', 'K', 'C', '1'}; u64 be = n; memcpy(hdr + 8, &be, 8);
    cfg = (u32)P_MAXORD | ((u32)P_USEW << 8) | ((u32)P_USEMATCH << 9) | ((u32)P_ML << 10) | ((u32)P_MIX << 12) | ((u32)P_SSE << 13) | (((u32)P_DENSELIM >> 6) << 26);
    memcpy(hdr + 4, &cfg, 4);
    for (int i = 0; i < 16; i++) re->out.push_back(hdr[i]);
  } else {
    ar = read_file(argv[2]);
    if (ar.size() < 16 || memcmp(ar.data(), "WKC1", 4)) { fprintf(stderr, "bad archive\n"); return 1; }
    memcpy(&n, ar.data() + 8, 8); data.resize(n);
    memcpy(&cfg, ar.data() + 4, 4);
    P_MAXORD = cfg & 255; P_USEW = (cfg >> 8) & 1; P_USEMATCH = (cfg >> 9) & 1; P_ML = (cfg >> 10) & 3; P_MIX = (cfg >> 12) & 1; P_SSE = (cfg >> 13) & 1;
    P_DENSELIM = (cfg >> 26) << 6;
    rd = new RDec(ar.data() + 16, ar.size() - 16);
  }
  u8* t = data.data();

  // tables
  Ctx bc[9];
  for (int o = 1; o <= 8; o++) { int b = o == 1 ? 10 : o == 2 ? 17 : o == 3 ? 21 : o == 4 ? 23 : o == 5 ? 24 : 25; bc[o].init(b, 26); }
  Ctx wc[5];
  for (int k = 1; k <= 4; k++) wc[k].init(22, 26);
  Ctx mc[3];
  mc[1].init(12, 16); mc[2].init(20, 24);
  Expert ex[2]; ex[0].init0(); ex[1].init0();
  if (P_USEW) { ex[0].add(K_W2, 9, &wc[2]); ex[0].add(K_W1, 10, &wc[1]); }
  if (P_ML & 2) ex[0].add(K_M2, 12, &mc[2]);
  if (P_ML & 1) ex[0].add(K_M1, 11, &mc[1]);
  for (int o = P_MAXORD; o >= 1; o--) ex[0].add(K_BYTE, o, &bc[o]);
  if (P_USEW == 2) { ex[1].add(K_W2, 9, &wc[2]); ex[1].add(K_W1, 10, &wc[1]); ex[1].add(K_BYTE, 13, &bc[2], true); ex[1].add(K_BYTE, 14, &bc[1], true); }
  for (int o = 0; o < 16; o++) for (int a = 0; a < 8; a++) for (int b = 0; b < 4; b++) { seeTab[o][a][b].esc = 1; seeTab[o][a][b].tot = 3; }
  for (int c = 0; c < SSE_CTX; c++) for (int b = 0; b < SSE_BINS; b++) { sseT[c][b].hits = 0; sseT[c][b].n = 0; sseT[c][b].sump = 0; sseT[c][b].g = 1.0f; }
  if (getenv("WKLEV")) { dbglev = (u64*)calloc(ex[0].lv.size() + 1, 8); dbglev[ex[0].lv.size()] = 0; }
  Match mm; if (P_USEMATCH) mm.init();

  u64 H = 0; u64 wp8 = 0; int wlen = 0; bool inword = false; u32 wh = 0, prev1 = 0, prev2 = 0;
  double P[256]; u32 cum[257]; u64 cost = 0; (void)cost;
  const double SCALE = 65536.0 - 256.0;
  for (u64 i = 0; i < n; i++) {
    u8 prev = i ? t[i - 1] : 0;
    H = (H << 8) | prev;
    if (P_USEMATCH) mm.predict_step(t, i);
    bool mact = P_USEMATCH && mm.active; int mlb = mact ? Match::bucket(mm.len) : 0; u8 mpred = mact ? t[mm.mp] : 0;
    if (P_USEW == 2) { bc[1].reserve(); bc[2].reserve(); }
    for (int e = 0; e < 2; e++) for (size_t q = 0; q < ex[e].lv.size(); q++) {
      Level& L = ex[e].lv[q]; u32 key;
      if (L.kind == K_M1 || L.kind == K_M2) {
        if (!mact) { L.slot = nullptr; continue; }
        if (L.kind == K_M1) key = 1 + (u32)mpred + 256u * (u32)mlb;
        else key = mix32((u64)mpred | ((u64)prev << 8) | ((u64)mlb << 16));
        if (!key) key = 1;
        L.slot = L.ctx->find(key); continue;
      }
      if (L.kind == K_BYTE) key = mix32(L.order >= 8 ? H : (H & ((1ULL << (8 * L.order)) - 1)));
      else {
        int wl = wlen < 8 ? wlen : 8;
        u64 v = wp8 + ((u64)wl << 58) + (u64)prev1 * 0x9E3779B97F4A7C15ULL;
        if (L.kind == K_W2) v += (u64)prev2 * 0xC2B2AE3D27D4EB4FULL + 0x1234567ULL;
        key = mix32(v);
      }
      if (!key) key = 1;
      L.slot = L.ctx->find(key);
    }
    ex[0].predict();
    if (P_USEW == 2) {
      ex[1].predict(); u32 n = 0;
      for (size_t q = 0; q < ex[1].lv.size(); q++) if (ex[1].lv[q].used) { n = ex[1].lv[q].total; break; }
      double w = n / (n + P_KAPPA);
      for (int s = 0; s < 256; s++) P[s] = (1.0 - w) * ex[0].P[s] + w * ex[1].P[s];
    } else memcpy(P, ex[0].P, sizeof P);
    double wm = 0; u8 pred = 0;
    if (mact && (P_MIX & 1)) { wm = mm.weight(mm.len); pred = mpred; }
    if (wm > 0) { for (int s = 0; s < 256; s++) P[s] = P[s] * (1.0 - wm); P[pred] += wm; }
    // cumulative
    u8 sbin[256]; int sctx = 0;
    if (P_SSE) {
      sctx = ex[0].toplevel; if (sctx > 12) sctx = 12; if (sctx < 0) sctx = 0;
      const SseCell* row = sseT[sctx];
      for (int s = 0; s < 256; s++) { int b = sse_bin(P[s]); sbin[s] = (u8)b; if (b) P[s] *= row[b].g; }
    }
    double tot = 0;
    for (int s = 0; s < 256; s++) tot += P[s];
    double sc = SCALE / tot; u32 acc = 0;
    for (int s = 0; s < 256; s++) { u32 f = (u32)(P[s] * sc); if (f < 1) f = 1; cum[s] = acc; acc += f; }
    cum[256] = acc + (65536u - acc);
    u8 c;
    if (enc) { c = t[i]; u32 f = cum[c + 1] - cum[c]; re->encode(cum[c], f); cost += f; }
    else { u32 x = rd->target(); int lo = 0, hi = 255; while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cum[mid] <= x) lo = mid; else hi = mid - 1; } c = lo; rd->decode(cum[c], cum[c + 1] - cum[c]); t[i] = c; }
    // update word state
    bool isw = ((c | 32) >= 'a' && (c | 32) <= 'z') || (c >= '0' && c <= '9');
    if (isw) { if (!inword) { inword = true; wlen = 0; wp8 = 0; wh = 0; } wp8 = (wp8 << 8) | c; wlen++; wh = (wh * 16777619u) ^ c; }
    else if (inword) { inword = false; prev2 = prev1; prev1 = wh ? wh : 1; }
    if (P_SSE) {
      SseCell* row = sseT[sctx];
      for (int s = 0; s < 256; s++) { int b = sbin[s]; if (!b) continue; SseCell& cl = row[b]; cl.n += 1.0f; cl.sump += (float)ex[0].P[s]; if (s == c) cl.hits += 1.0f;
        if (cl.n > 4096.0f) { cl.n *= 0.5f; cl.sump *= 0.5f; cl.hits *= 0.5f; }
        float pbar = cl.sump / cl.n; float a = 8.0f; cl.g = (cl.hits + a * pbar) / (cl.sump + a * pbar);
        if (cl.g < 0.25f) cl.g = 0.25f; if (cl.g > 4.0f) cl.g = 4.0f; }
    }
    ex[0].update(c);
    if (P_USEW == 2) ex[1].update(c);
    if (P_USEMATCH) { if (mact) mm.learn(mm.len, c == mpred); mm.update(t, i, c, n); }
  }
  if (getenv("WKMM")) { for (int b = 0; b < 8; b++) fprintf(stderr, "match bucket %d: used %llu hit %llu rate %.3f\n", b, (unsigned long long)mm.stat[b][0], (unsigned long long)mm.stat[b][1], mm.stat[b][0] ? (double)mm.stat[b][1] / mm.stat[b][0] : 0.0); }
  if (enc && dbglev) for (size_t q = 0; q < ex[0].lv.size(); q++) fprintf(stderr, "level %zu kind %d order %d coded %llu\n", q, ex[0].lv[q].kind, ex[0].lv[q].order, (unsigned long long)dbglev[q]);
  if (enc && getenv("WKSEE")) for (int o = 0; o < 13; o++) { fprintf(stderr, "ord %2d:", o); for (int a = 0; a < 8; a++) fprintf(stderr, " %.3f/%.3f", seeTab[o][a][0].esc / seeTab[o][a][0].tot, seeTab[o][a][1].esc / seeTab[o][a][1].tot); fprintf(stderr, "\n"); }
  if (enc) { re->finish(); fprintf(stderr, "in %llu out %zu  bpb %.4f\n", (unsigned long long)n, re->out.size(), re->out.size() * 8.0 / n); }
  else { FILE* fo = fopen(argv[3], "wb"); fwrite(t, 1, n, fo); fclose(fo); }
  return 0;
}
