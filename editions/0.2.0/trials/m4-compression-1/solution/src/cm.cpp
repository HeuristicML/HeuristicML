// cm.cpp -- lossless text compressor.
// Context-mixing predictor with:
//   * binary context models using plain empirical counts (KT-style estimate,
//     counts halved when they exceed a limit),
//   * a static logistic pool of the model estimates (fixed weights, no learning),
//   * count-based secondary symbol estimation (SSE) stages,
//   * a binary arithmetic coder.
// No neural networks, no gradient descent: all adaptation is by counting.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <thread>
#include <string>
#include <algorithm>
#include <chrono>
#include "weights.h"

typedef uint8_t U8; typedef uint16_t U16; typedef uint32_t U32; typedef uint64_t U64;

enum { M_O0, M_O1, M_O2, M_O3, M_O4, M_O5, M_O6, M_O7, M_O8, M_S13, M_S14, M_S23, M_S135, M_S146, M_S15,
       M_W1, M_W2, M_W3, M_COL, M_RUN, M_MATCH, NM };
static const char* MN[NM] = {"o0","o1","o2","o3","o4","o5","o6","o7","o8","s13","s14","s23","s135","s146","s15",
                             "w1","w2","w3","col","run","match"};
static const int NB = 33;           // SSE probability buckets
static const int NCLS = 16;         // pool weight classes: bit position x (last byte is a letter)
static const U32 NONE = 0xffffffffu;

static int16_t ST[4097];            // probability (12 bit) -> stretch
static U16 SQ[8192];                // stretch + 4096 -> probability (12 bit)
static U8 ISALPHA[256];

static void init_tables() {
  for (int p = 0; p <= 4096; p++) {
    double x = (p + 0.5) / 4096.0;
    double s = 256.0 * std::log(x / (1.0 - x));
    if (s > 2047) s = 2047; if (s < -2047) s = -2047;
    ST[p] = (int16_t)s;
  }
  for (int s = -4096; s < 4096; s++) {
    double x = 1.0 / (1.0 + std::exp(-s / 256.0));
    int p = (int)(x * 4096.0);
    if (p < 1) p = 1; if (p > 4095) p = 4095;
    SQ[s + 4096] = (U16)p;
  }
  for (int i = 0; i < 256; i++) ISALPHA[i] = ((i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z')) ? 1 : 0;
}

static inline U64 mix64(U64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
static inline U32 kt(U32 n0, U32 n1) {   // KT-style estimate, 12 bit
  return ((2 * n1 + 1) << 12) / (2 * (n0 + n1) + 2);
}

struct Cfg {
  int tb[NM]; U16 lim[NM]; U16 thr[NM];
  int lo[NM], hi[NM], off[NM];
  float w[NM][NCLS];
  int apm_alpha, apm_lim, aw[3], a2bits;
  int htbits, mmin, mmax, mk; U32 pmax;
  int tbits;           // >=0: force all hashed tables to this many bits
  int noapm;           // debugging: bypass the SSE stages
  int awmode;          // 0: average SSE outputs linearly, 1: in the stretch domain
  int nseg;            // 0 = auto
  size_t primer;
  size_t nbytes, offs; // dev convenience: offset / truncation of the input
};

static Cfg default_cfg() {
  Cfg c;
  static const int lo[NM]  = {0, 20, 18, 19, 20, 20, 20, 20, 20, 18, 18, 18, 19, 19, 18, 20, 18, 20, 16, 16, 0};
  static const int hi[NM]  = {0, 20, 22, 24, 24, 24, 24, 24, 24, 22, 22, 22, 23, 23, 22, 24, 22, 24, 18, 18, 0};
  static const int off[NM] = {0,  0, -2, -1,  0,  0,  0,  0,  0, -2, -2, -2, -2, -2, -2,  0, -2,  0, -6, -6, 0};
  static const U16 lim[NM] = {2047, 2047, 1023, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 63, 63, 63, 255, 255, 0};
  static const U16 thr[NM] = {0, 1, 1, 1, 1, 3, 3, 5, 5, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 0};
  for (int m = 0; m < NM; m++) {
    c.lo[m] = lo[m]; c.hi[m] = hi[m]; c.off[m] = off[m]; c.lim[m] = lim[m]; c.thr[m] = thr[m];
    for (int b = 0; b < NCLS; b++) c.w[m][b] = CM_W[m][b];
  }
  c.apm_alpha = 2; c.apm_lim = 255; c.aw[0] = 1; c.aw[1] = 1; c.aw[2] = 1; c.a2bits = 15;
  c.htbits = 23; c.mmin = 6; c.mmax = 32; c.mk = 128; c.pmax = 4090;
  c.tbits = -1; c.noapm = 0; c.awmode = 1; c.nseg = 0; c.primer = 32768; c.nbytes = 0; c.offs = 0;
  return c;
}

static void set_table_bits(Cfg& c, size_t L) {
  int lb = 0; while (((size_t)1 << lb) < L) lb++;
  for (int m = M_O1; m <= M_RUN; m++) {
    int b = lb + c.off[m];
    if (c.tbits >= 0) b = c.tbits;
    if (b < c.lo[m]) b = c.lo[m];
    if (b > c.hi[m]) b = c.hi[m];
    c.tb[m] = b;
  }
  if (c.tbits >= 0) c.htbits = c.tbits; else { c.htbits = lb; if (c.htbits < 20) c.htbits = 20; if (c.htbits > 24) c.htbits = 24; }
}

static inline U32 p16of(U32 p) {
  U32 q = (p << 4) | (p >> 8);
  if (q < 64) q = 64; if (q > 65472) q = 65472;
  return q;
}

static double dbg[8], dbg_n[8], dbg_f[8][NM], dbg_p[8], dbg_hi[8];
static int dbg_on = 0;
struct Slot { U16 n0, n1; U32 chk; };
struct AEntry { uint32_t n0, n1; };

struct Model {
  Cfg cfg;
  Slot* tab[NM]; U16* t0;
  AEntry *a0, *a1, *a2;
  U32* ht; U8* buf; size_t pos;
  int bitpos; U32 c0; U64 cb, cbk; U32 c1;
  U64 base[NM]; U32 cur[NM];
  U64 wh, lwh, lwh2; int wlen; int wl;
  int col, run;
  U32 ptr; int mlen; U8 pbyte; bool mdrop;
  U32 a2ctx, ai0, ai1, ai2;
  U32 mixp;
  long nmatch;
  int last_st[NM];

  Model(const Cfg& c, size_t nbytes) : cfg(c) {
    for (int m = M_O1; m <= M_RUN; m++) tab[m] = (Slot*)calloc((size_t)1 << cfg.tb[m], sizeof(Slot));
    t0 = (U16*)calloc(2048 * 2, sizeof(U16));
    a0 = (AEntry*)calloc(2048 * NB, sizeof(AEntry));
    a1 = (AEntry*)calloc(2048 * NB, sizeof(AEntry));
    a2 = (AEntry*)calloc(((size_t)1 << cfg.a2bits) * 8 * NB, sizeof(AEntry));
    ht = (U32*)malloc(((size_t)1 << cfg.htbits) * sizeof(U32));
    memset(ht, 0xff, ((size_t)1 << cfg.htbits) * sizeof(U32));
    buf = (U8*)malloc(nbytes + 32);
    pos = 0; bitpos = 0; c0 = 0; cb = 0; cbk = 0; c1 = 0;
    wh = 0; lwh = 0; lwh2 = 0; wlen = 0; col = 0; run = 1;
    ptr = 0; mlen = 0; pbyte = 0; mdrop = false; a2ctx = 0; nmatch = 0;
    for (int m = 0; m < NM; m++) cur[m] = NONE;
    bases();
  }
  ~Model() {
    for (int m = M_O1; m <= M_RUN; m++) free(tab[m]);
    free(t0); free(a0); free(a1); free(a2); free(ht); free(buf);
  }
  Model(const Model&) = delete; Model& operator=(const Model&) = delete;

  void bases() {
    U64 v = 0; size_t k = pos < 8 ? pos : 8;
    for (size_t i = 0; i < k; i++) v |= (U64)buf[pos - 1 - i] << (8 * i);
    c1 = (U32)(v & 0xff);
    wl = ISALPHA[c1] ? 1 : 0;
    base[M_O1] = mix64(v & 0xffULL);
    base[M_O2] = mix64(v & 0xffffULL);
    base[M_O3] = mix64(v & 0xffffffULL);
    base[M_O4] = mix64(v & 0xffffffffULL);
    base[M_O5] = mix64(v & 0xffffffffffULL);
    base[M_O6] = mix64(v & 0xffffffffffffULL);
    base[M_O7] = mix64(v & 0xffffffffffffffULL);
    base[M_O8] = mix64(v);
    base[M_S13] = mix64((v & 0xffULL) | ((v >> 16) & 0xff00ULL));
    base[M_S14] = mix64((v & 0xffULL) | ((v >> 24) & 0xff00ULL));
    base[M_S23] = mix64(((v >> 8) & 0xffULL) | ((v >> 16) & 0xff00ULL));
    base[M_S135] = mix64((v & 0xffULL) | ((v >> 16) & 0xff00ULL) | ((v >> 32) & 0xff0000ULL));
    base[M_S146] = mix64((v & 0xffULL) | ((v >> 24) & 0xff00ULL) | ((v >> 40) & 0xff0000ULL));
    base[M_S15] = mix64((v & 0xffULL) | ((v >> 32) & 0xff00ULL));
    base[M_W1] = mix64((wh + 1) * 0x9E3779B97F4A7C15ULL + (lwh + 2) * 0xC2B2AE3D27D4EB4FULL);
    base[M_W2] = mix64(wh + 1);
    base[M_W3] = mix64((wh + 1) * 0x9E3779B97F4A7C15ULL + (lwh + 2) * 0xC2B2AE3D27D4EB4FULL + (lwh2 + 3) * 0x165667B19E3779F9ULL);
    base[M_COL] = mix64((U64)col * 256 + c1);
    base[M_RUN] = mix64((U64)run * 256 + c1);
    a2ctx = (U32)(base[M_O4] >> 8) & ((1u << cfg.a2bits) - 1);
  }

  void start_byte() {
    if (pos >= 7) {   // index the previous 6-gram with a one-byte delay so a lookup never returns itself
      U64 v; memcpy(&v, buf + pos - 7, 6); v &= 0xffffffffffffULL;
      ht[mix64(v) >> (64 - cfg.htbits)] = (U32)(pos - 7);
    }
    if (mlen == 0 && pos >= 7) {
      U64 v; memcpy(&v, buf + pos - 6, 6); v &= 0xffffffffffffULL;
      U32 p = ht[mix64(v) >> (64 - cfg.htbits)];
      if (p != NONE && p + 6 < pos && memcmp(buf + p, buf + pos - 6, 6) == 0) {
        mlen = 6; ptr = p + 6; pbyte = buf[ptr]; nmatch++;
      }
    }
  }

  inline void model_st(int* st) {
    st[M_O0] = ST[kt(t0[cb * 2], t0[cb * 2 + 1])];
    for (int m = M_O1; m <= M_RUN; m++) {
      U64 h = mix64(base[m] ^ cbk);
      U32 i = (U32)(h >> (64 - cfg.tb[m]));
      U32 ck = (U32)(h >> 8);
      Slot& sl = tab[m][i];
      if (sl.chk != ck) {
        if ((U32)sl.n0 + sl.n1 > cfg.thr[m]) { cur[m] = NONE; st[m] = 0; continue; }
        sl.chk = ck; sl.n0 = 0; sl.n1 = 0;
      }
      cur[m] = i;
      st[m] = ST[kt(sl.n0, sl.n1)];
    }
    if (mlen > 0 && !mdrop) {
      int pb = (pbyte >> (7 - bitpos)) & 1;
      int L = mlen - cfg.mmin;
      if (L > cfg.mmax - cfg.mmin) L = cfg.mmax - cfg.mmin;
      U32 p = 2048 + cfg.mk * (U32)(L + 1);
      if (p > cfg.pmax) p = cfg.pmax;
      int sv = ST[p];
      st[M_MATCH] = pb ? sv : -sv;
    } else st[M_MATCH] = 0;
  }

  // empirical frequency of the bit in this (context, bucket), shrunk toward the input p (16 bit)
  inline U32 est16(const AEntry* e, U32 p16) const {
    return (U32)(((U64)e->n1 * 65536 + (U64)cfg.apm_alpha * p16) / (e->n0 + e->n1 + (U32)cfg.apm_alpha));
  }

  // returns 12-bit probability of the next bit being 1
  inline U32 predict() {
    int st[NM];
    model_st(st);
    for (int m = 0; m < NM; m++) last_st[m] = st[m];
    float s = 0;
    for (int m = 0; m < NM; m++) s += cfg.w[m][bitpos * 2 + wl] * st[m];
    int si = (int)s;
    if (si > 2047) si = 2047; if (si < -2047) si = -2047;
    U32 pp = SQ[si + 4096];
    mixp = p16of(pp);
    if (cfg.noapm) return pp;
    U32 p16 = mixp;
    int sin_ = ST[pp];
    int b = (sin_ + 2048) >> 7, fr = (sin_ + 2048) & 127;
    U32 bp = (U32)bitpos;
    U32 i0 = (U32)cb * NB + b, i1 = (c1 * 8 + bp) * NB + b, i2 = (a2ctx * 8 + bp) * NB + b;
    U32 f0 = ((128 - fr) * est16(a0 + i0, p16) + fr * est16(a0 + i0 + 1, p16)) >> 7;
    U32 f1 = ((128 - fr) * est16(a1 + i1, p16) + fr * est16(a1 + i1 + 1, p16)) >> 7;
    U32 f2 = ((128 - fr) * est16(a2 + i2, p16) + fr * est16(a2 + i2 + 1, p16)) >> 7;
    int nb = fr >= 64 ? 1 : 0;
    ai0 = i0 + nb; ai1 = i1 + nb; ai2 = i2 + nb;
    U32 pf;
    if (cfg.awmode == 0) pf = (cfg.aw[0] * f0 + cfg.aw[1] * f1 + cfg.aw[2] * f2) / (U32)(cfg.aw[0] + cfg.aw[1] + cfg.aw[2]);
    else {
      int sf = (cfg.aw[0] * ST[f0 >> 4] + cfg.aw[1] * ST[f1 >> 4] + cfg.aw[2] * ST[f2 >> 4]) / (cfg.aw[0] + cfg.aw[1] + cfg.aw[2]);
      if (sf > 2047) sf = 2047; if (sf < -2047) sf = -2047;
      pf = (U32)SQ[sf + 4096] << 4;
    }
    U32 r = pf >> 4;
    if (r < 1) r = 1; if (r > 4095) r = 4095;
    return r;
  }

  inline void aadd(AEntry* e, int bit) {
    if (bit) e->n1++; else e->n0++;
    if (e->n0 + e->n1 > (uint32_t)cfg.apm_lim) { e->n0 = (e->n0 + 1) >> 1; e->n1 = (e->n1 + 1) >> 1; }
  }

  inline void update(int bit) {
    for (int m = M_O1; m <= M_RUN; m++) {
      if (cur[m] == NONE) continue;
      Slot& sl = tab[m][cur[m]];
      if (bit) sl.n1++; else sl.n0++;
      if ((U32)sl.n0 + sl.n1 > cfg.lim[m]) { sl.n0 = (sl.n0 + 1) >> 1; sl.n1 = (sl.n1 + 1) >> 1; }
    }
    { U16* e = t0 + cb * 2; e[bit]++;
      if ((U32)e[0] + e[1] > cfg.lim[M_O0]) { e[0] = (e[0] + 1) >> 1; e[1] = (e[1] + 1) >> 1; } }
    if (mlen > 0 && !mdrop) { int pb = (pbyte >> (7 - bitpos)) & 1; if (pb != bit) mdrop = true; }
    if (!cfg.noapm) { aadd(a0 + ai0, bit); aadd(a1 + ai1, bit); aadd(a2 + ai2, bit); }
    c0 = (c0 << 1) | (U32)bit; bitpos++;
    cb = c0 | ((U64)bitpos << 8);
    cbk = cb * 0x9E3779B97F4A7C15ULL;
  }

  void end_byte(U8 byte) {
    U8 prev = pos ? buf[pos - 1] : 0;
    buf[pos++] = byte;
    if (mlen > 0 && !mdrop && byte == buf[ptr]) { mlen++; ptr++; } else mlen = 0;
    if (ISALPHA[byte]) { if (wlen < 24) { wh = wh * 0x100000001B3ULL + byte; wlen++; } }
    else if (wlen) { lwh2 = lwh; lwh = wh; wh = 0; wlen = 0; }
    if (byte == '\n') col = 0; else if (col < 255) col++;
    if (byte == prev) { if (run < 255) run++; } else run = 1;
    mdrop = false; bitpos = 0; c0 = 0; cb = 0; cbk = 0;
    bases();
  }
};

struct Coder {
  bool enc; U32 lo, hi, x;
  std::vector<U8>* out; const U8* in; size_t ipos, ilen;
  Coder() : enc(true), lo(0), hi(0xffffffffu), x(0), out(0), in(0), ipos(0), ilen(0) {}
  inline void put(U8 b) { out->push_back(b); }
  inline U32 get() { return ipos < ilen ? in[ipos++] : 0; }
  inline U32 mid(U32 p) const { return lo + (U32)(((U64)(hi - lo) * p) >> 16); }
  inline void norm() {
    while (((lo ^ hi) & 0xff000000u) == 0) {
      U8 b = lo >> 24; lo <<= 8; hi = (hi << 8) | 255;
      if (enc) put(b); else x = (x << 8) | get();
    }
  }
  inline void encode(int bit, U32 p) { U32 m = mid(p);
    if (bit) hi = m; else lo = m + 1; norm(); }
  inline int decode(U32 p) { U32 m = mid(p); int bit = x <= m;
    if (bit) hi = m; else lo = m + 1; norm(); return bit; }
  void flush() { for (int i = 0; i < 4; i++) { put((U8)(lo >> 24)); lo <<= 8; } }
  void init_dec(const U8* i, size_t n, std::vector<U8>* o) {
    enc = false; in = i; ilen = n; ipos = 0; out = o; lo = 0; hi = 0xffffffffu; x = 0;
    for (int k = 0; k < 4; k++) x = (x << 8) | get();
  }
  void init_enc(std::vector<U8>* o) { enc = true; out = o; lo = 0; hi = 0xffffffffu; }
};

static float LOSS[65536];
static void init_loss() {
  for (int p = 0; p < 65536; p++) { double x = p / 65536.0; LOSS[p] = (float)(-std::log2(x)); }
}
static inline U8 step(Model& m, Coder& c, U8 b, bool emit) {
  m.start_byte();
  U8 inb = b;
  for (int k = 0; k < 8; k++) {
    U32 p = p16of(m.predict());
    int bit;

    if (!emit) bit = (inb >> 7) & 1;
    else if (c.enc) { bit = (inb >> 7) & 1; c.encode(bit, p); }
    else { bit = c.decode(p); b = (U8)((b << 1) | bit); }
    if (dbg_on) { U32 mp = m.mixp; dbg[k] += bit ? LOSS[mp] : LOSS[65536 - mp]; dbg_n[k]++;
      for (int j = 0; j < NM; j++) dbg_f[k][j] += m.last_st[j];
      dbg_p[k] += mp; if (mp > 32768) dbg_hi[k]++; }
    m.update(bit);
    inb = (U8)(inb << 1);
  }
  m.end_byte(b);
  return b;
}

// Encodes (enc=true) or decodes one segment. `data` is the input for encoding,
// `outdata` receives the decoded bytes for decoding.
static void run_segment(const Cfg& cfg, const U8* data, size_t n, const U8* primer, size_t plen,
                        bool enc, const U8* in, size_t inlen, std::vector<U8>& out, U8* outdata) {
  Model m(cfg, plen + n + 16);
  Coder c;
  if (enc) c.init_enc(&out); else c.init_dec(in, inlen, &out);
  for (size_t i = 0; i < plen; i++) step(m, c, primer[i], false);
  for (size_t i = 0; i < n; i++) {
    U8 b = enc ? step(m, c, data[i], true) : step(m, c, 0, true);
    if (!enc) outdata[i] = b;
  }
  if (enc) c.flush();
  if (dbg_on) fprintf(stderr, "  matches found: %ld of %zu bytes\n", m.nmatch, plen + n);
}

static std::vector<U8> read_file(const char* path, size_t off, size_t n) {
  std::vector<U8> d;
  FILE* f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  if (off) fseek(f, (long)off, SEEK_SET);
  size_t cap = n;
  if (!n) { fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, (long)off, SEEK_SET); cap = (size_t)sz - off; }
  d.resize(cap);
  size_t got = 0;
  while (got < cap) {
    size_t r = fread(&d[got], 1, cap - got, f);
    if (r == 0) break;
    got += r;
  }
  d.resize(got);
  fclose(f);
  return d;
}
static void write_file(const char* path, const U8* d, size_t n) {
  FILE* f = fopen(path, "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
  if (n) fwrite(d, 1, n, f);
  fclose(f);
}
static void put32(std::vector<U8>& v, U32 x) { for (int i = 0; i < 4; i++) v.push_back((U8)(x >> (8 * i))); }
static void put64(std::vector<U8>& v, U64 x) { for (int i = 0; i < 8; i++) v.push_back((U8)(x >> (8 * i))); }
static U32 get32(const U8* p) { return (U32)p[0] | ((U32)p[1] << 8) | ((U32)p[2] << 16) | ((U32)p[3] << 24); }
static U64 get64(const U8* p) { return (U64)get32(p) | ((U64)get32(p + 4) << 32); }

static void dbg_report() {
  if (!dbg_on) return;
  double t = 0, n = 0;
  for (int k = 0; k < 8; k++) { fprintf(stderr, "  class %d: %.4f bits/bit\n", k, dbg[k] / (dbg_n[k] + 1e-9)); t += dbg[k]; n += dbg_n[k]; }
  for (int k = 0; k < 8; k++) fprintf(stderr, "  class %d: mean p16 %.0f, frac(p>0.5) %.4f\n", k, dbg_p[k] / (dbg_n[k] + 1e-9), dbg_hi[k] / (dbg_n[k] + 1e-9));
  for (int k = 0; k < 8; k += 7) { fprintf(stderr, "  class %d mean features:", k); for (int m = 0; m < NM; m++) fprintf(stderr, " %.0f", dbg_f[k][m] / (dbg_n[k] + 1e-9)); fprintf(stderr, "\n"); }
  fprintf(stderr, "  mixer loss: %.4f bits/byte over %.0f bits\n", 8.0 * t / n, n);
}
static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int do_encode(const char* inpath, const char* outpath, const Cfg& cfg0) {
  std::vector<U8> data = read_file(inpath, cfg0.offs, cfg0.nbytes);
  size_t n = data.size();
  int nseg = cfg0.nseg;
  // one segment for ordinary inputs; two parallel segments for large inputs, where the single
  // boundary costs about 0.3% but keeps the wall time far inside the time budget
  if (nseg <= 0) nseg = (n >= ((size_t)48 << 20)) ? 2 : 1;
  if ((size_t)nseg > n) nseg = (int)n; if (nseg < 1) nseg = 1;
  std::vector<size_t> st(nseg + 1);
  for (int i = 0; i <= nseg; i++) st[i] = (size_t)((U64)n * i / nseg);
  std::vector<std::vector<U8> > so(nseg), po(nseg);
  std::vector<size_t> pl(nseg, 0);
  size_t primer = cfg0.primer;
  double t0 = now_s();
  std::vector<std::thread> th;
  for (int i = 0; i < nseg; i++) {
    th.push_back(std::thread([&, i]() {
      size_t s = st[i], e = st[i + 1], L = e - s;
      if (i > 0) {
        size_t w = primer; if (w > s) w = s;
        pl[i] = w;
        Cfg c = cfg0; set_table_bits(c, w);
        run_segment(c, data.data() + s - w, w, 0, 0, true, 0, 0, po[i], 0);
      }
      Cfg c = cfg0; set_table_bits(c, L ? L : 1);
      run_segment(c, data.data() + s, L, i > 0 ? data.data() + s - pl[i] : 0, pl[i], true, 0, 0, so[i], 0);
    }));
  }
  for (size_t i = 0; i < th.size(); i++) th[i].join();
  std::vector<U8> hdr;
  hdr.push_back('C'); hdr.push_back('M'); hdr.push_back('1'); hdr.push_back('1');
  put64(hdr, (U64)n);
  put32(hdr, (U32)nseg);
  put32(hdr, (U32)(cfg0.primer < n ? cfg0.primer : n));
  for (int i = 0; i < nseg; i++) put32(hdr, (U32)so[i].size());
  for (int i = 1; i < nseg; i++) put32(hdr, (U32)po[i].size());
  FILE* f = fopen(outpath, "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", outpath); return 1; }
  fwrite(hdr.data(), 1, hdr.size(), f);
  for (int i = 1; i < nseg; i++) if (!po[i].empty()) fwrite(po[i].data(), 1, po[i].size(), f);
  for (int i = 0; i < nseg; i++) if (!so[i].empty()) fwrite(so[i].data(), 1, so[i].size(), f);
  fclose(f);
  size_t total = hdr.size();
  for (int i = 0; i < nseg; i++) total += so[i].size() + po[i].size();
  dbg_report();
  if (dbg_on) { fprintf(stderr, "  weights class0:"); for (int m = 0; m < NM; m++) fprintf(stderr, " %.4f", cfg0.w[m][0]); fprintf(stderr, "\n"); }
  fprintf(stderr, "encoded %zu bytes -> %zu bytes (%.4f bpc), nseg=%d, %.1f s\n", n, total,
          n ? 8.0 * total / n : 0.0, nseg, now_s() - t0);
  return 0;
}

static int do_decode(const char* inpath, const char* outpath, const Cfg& cfg0) {
  std::vector<U8> ar = read_file(inpath, 0, 0);
  if (ar.size() < 20 || ar[0] != 'C' || ar[1] != 'M' || ar[2] != '1' || ar[3] != '1') { fprintf(stderr, "bad archive\n"); return 1; }
  size_t n = (size_t)get64(&ar[4]);
  int nseg = (int)get32(&ar[12]);
  if (nseg < 1 || nseg > 64) { fprintf(stderr, "bad archive\n"); return 1; }
  size_t hp = 16;
  size_t primer = get32(&ar[hp]); hp += 4;
  if (primer > n) { fprintf(stderr, "bad archive\n"); return 1; }
  std::vector<size_t> sl(nseg), pl(nseg, 0);
  for (int i = 0; i < nseg; i++) { sl[i] = get32(&ar[hp]); hp += 4; }
  for (int i = 1; i < nseg; i++) { pl[i] = get32(&ar[hp]); hp += 4; }
  size_t p = hp;
  std::vector<size_t> st(nseg + 1);
  for (int i = 0; i <= nseg; i++) st[i] = (size_t)((U64)n * i / nseg);
  std::vector<std::vector<U8> > prim(nseg);
  for (int i = 1; i < nseg; i++) {
    size_t w = primer; if (w > st[i]) w = st[i];
    Cfg c = cfg0; set_table_bits(c, w);
    prim[i].resize(w);
    std::vector<U8> dummy;
    run_segment(c, 0, w, 0, 0, false, &ar[p], pl[i], dummy, prim[i].data());
    p += pl[i];
  }
  std::vector<U8> out(n);
  double t0 = now_s();
  std::vector<std::thread> th;
  for (int i = 0; i < nseg; i++) {
    const U8* seg_in = &ar[p];
    size_t seg_len = sl[i];
    th.push_back(std::thread([&, i, seg_in, seg_len]() {
      size_t s = st[i], e = st[i + 1], L = e - s;
      Cfg c = cfg0; set_table_bits(c, L ? L : 1);
      std::vector<U8> dummy;
      run_segment(c, 0, L, i > 0 ? prim[i].data() : 0, i > 0 ? prim[i].size() : 0, false, seg_in, seg_len, dummy, out.data() + s);
    }));
    p += sl[i];
  }
  for (size_t i = 0; i < th.size(); i++) th[i].join();
  write_file(outpath, out.data(), n);
  fprintf(stderr, "decoded %zu bytes, %.1f s\n", n, now_s() - t0);
  return 0;
}

// ---- development tools: dump per-model stretches, tune pool weights by pattern search
static int do_dump(const char* inpath, const char* dumppath, const Cfg& cfg0) {
  std::vector<U8> data = read_file(inpath, cfg0.offs, cfg0.nbytes);
  size_t n = data.size();
  Cfg cfg = cfg0; set_table_bits(cfg, n);
  cfg.noapm = 1;   // the dump only needs the per-model estimates
  Model m(cfg, n + 16);
  std::vector<std::vector<int16_t> > rec(NCLS);
  int st[NM];
  for (size_t i = 0; i < n; i++) {
    m.start_byte();
    for (int k = 0; k < 8; k++) {
      m.model_st(st);
      int bit = (data[i] >> (7 - k)) & 1;
      std::vector<int16_t>& r = rec[k * 2 + m.wl];
      for (int j = 0; j < NM; j++) r.push_back((int16_t)st[j]);
      r.push_back((int16_t)bit);
      m.update(bit);
    }
    m.end_byte(data[i]);
  }
  FILE* f = fopen(dumppath, "wb");
  fwrite("DMP1", 1, 4, f);
  for (int k = 0; k < NCLS; k++) {
    U64 cnt = rec[k].size() / (NM + 1);
    fwrite(&cnt, 8, 1, f);
    fwrite(rec[k].data(), 2, rec[k].size(), f);
  }
  fclose(f);
  fprintf(stderr, "dumped %zu bytes\n", n);
  return 0;
}

static double class_loss(const int16_t* v, size_t n, const float* w) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) {
    const int16_t* r = v + i * (NM + 1);
    float s = 0;
    for (int m = 0; m < NM; m++) s += w[m] * r[m];
    int si = (int)s;
    if (si > 2047) si = 2047; if (si < -2047) si = -2047;
    U32 p16 = p16of(SQ[si + 4096]);
    sum += r[NM] ? LOSS[p16] : LOSS[65536 - p16];
  }
  return sum;
}

static int do_tune(const char* dumppath, const char* outpath, int sweeps) {
  init_loss();
  std::vector<U8> d = read_file(dumppath, 0, 0);
  size_t p = 4;
  std::vector<size_t> cnt(NCLS); std::vector<const int16_t*> ptr(NCLS);
  std::vector<std::vector<int16_t> > store(NCLS);
  for (int k = 0; k < NCLS; k++) {
    U64 c; memcpy(&c, &d[p], 8); p += 8; cnt[k] = (size_t)c;
    size_t need = (size_t)c * (NM + 1);
    if (p + need * 2 > d.size()) { fprintf(stderr, "truncated dump\n"); return 1; }
    store[k].resize(need);
    memcpy(store[k].data(), &d[p], need * 2);
    ptr[k] = store[k].data(); p += need * 2;
  }
  float W[NM][NCLS];
  for (int m = 0; m < NM; m++) for (int b = 0; b < NCLS; b++) W[m][b] = CM_W[m][b];
  double before[NCLS], after[NCLS];
  std::vector<std::thread> th;
  for (int k = 0; k < NCLS; k++) {
    th.push_back(std::thread([&, k]() {
      float w[NM]; for (int m = 0; m < NM; m++) w[m] = W[m][k];
      double best = class_loss(ptr[k], cnt[k], w);
      before[k] = best;
      static const float deltas[] = {0.08f, 0.04f, 0.02f, 0.01f, 0.005f, 0.0025f, 0.00125f};
      for (int rep = 0; rep < sweeps; rep++) {
        bool any = false;
        for (int di = 0; di < 7; di++) {
          float dl = deltas[di];
          bool improved = true; int guard = 0;
          while (improved && guard++ < 4) {
            improved = false;
            for (int m = 0; m < NM; m++) {
              for (int sg = -1; sg <= 1; sg += 2) {
                float old = w[m]; w[m] = old + sg * dl;
                double l = class_loss(ptr[k], cnt[k], w);
                if (l < best - 1e-7) { best = l; improved = true; any = true; }
                else w[m] = old;
              }
            }
          }
        }
        if (!any) break;
      }
      after[k] = best;
      for (int m = 0; m < NM; m++) W[m][k] = w[m];
    }));
  }
  for (size_t i = 0; i < th.size(); i++) th[i].join();
  double tb = 0, ta = 0, nb = 0;
  for (int k = 0; k < NCLS; k++) { tb += before[k]; ta += after[k]; nb += cnt[k]; }
  fprintf(stderr, "pool loss: %.4f -> %.4f bpc (%.0f bits)\n", tb / nb, ta / nb, nb);
  FILE* f = fopen(outpath, "w");
  fprintf(f, "// Mixing weights for the static logistic pool: W[model][bit position].\n");
  fprintf(f, "// Generated by `cm tune` (derivative-free pattern search on development data).\n");
  fprintf(f, "#ifndef CM_WEIGHTS_H\n#define CM_WEIGHTS_H\n");
  fprintf(f, "static const int CM_NM = %d;\nstatic const float CM_W[%d][%d] = {\n", NM, NM, NCLS);
  for (int m = 0; m < NM; m++) {
    fprintf(f, " {");
    for (int b = 0; b < NCLS; b++) fprintf(f, "%.4ff%s", W[m][b], b < NCLS - 1 ? "," : "");
    fprintf(f, "}%s // %s\n", m < NM - 1 ? "," : "", MN[m]);
  }
  fprintf(f, "};\n#endif\n");
  fclose(f);
  return 0;
}

static void usage() {
  fprintf(stderr, "usage: cm enc in out [key=value ...] | cm dec in out | cm dump in dump n=... | cm tune dump out.h\n");
}

int main(int argc, char** argv) {
  init_tables();
  init_loss();
  dbg_on = getenv("CM_DEBUG") ? 1 : 0;
  if (argc < 2) { usage(); return 1; }
  std::string mode = argv[1];
  Cfg cfg = default_cfg();
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i]; size_t eq = a.find('=');
    if (eq == std::string::npos) continue;
    std::string k = a.substr(0, eq); long v = atol(a.c_str() + eq + 1);
    int m = -1; size_t colon = k.find(':');
    std::string kk = k;
    if (colon != std::string::npos) {
      kk = k.substr(0, colon); std::string mn = k.substr(colon + 1);
      for (int j = 0; j < NM; j++) if (mn == MN[j]) m = j;
    }
    if (kk == "lim" && m >= 0) cfg.lim[m] = (U16)v;
    else if (kk == "thr" && m >= 0) cfg.thr[m] = (U16)v;
    else if (kk == "bits" && m >= 0) { cfg.lo[m] = cfg.hi[m] = (int)v; cfg.off[m] = 0; }
    else if (kk == "tbits") cfg.tbits = (int)v;
    else if (kk == "noapm") cfg.noapm = (int)v;
    else if (kk == "awmode") cfg.awmode = (int)v;
    else if (kk == "alpha") cfg.apm_alpha = (int)v;
    else if (kk == "aplim") cfg.apm_lim = (int)v;
    else if (kk == "aw0") cfg.aw[0] = (int)v;
    else if (kk == "aw1") cfg.aw[1] = (int)v;
    else if (kk == "aw2") cfg.aw[2] = (int)v;
    else if (kk == "a2bits") cfg.a2bits = (int)v;
    else if (kk == "ht") cfg.htbits = (int)v;
    else if (kk == "mk") cfg.mk = (int)v;
    else if (kk == "mmax") cfg.mmax = (int)v;
    else if (kk == "pmax") cfg.pmax = (U32)v;
    else if (kk == "nseg") cfg.nseg = (int)v;
    else if (kk == "primer") cfg.primer = (size_t)v;
    else if (kk == "n") cfg.nbytes = (size_t)v;
    else if (kk == "off") cfg.offs = (size_t)v;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  if (mode == "enc") { if (argc < 4) { usage(); return 1; } return do_encode(argv[2], argv[3], cfg); }
  if (mode == "dec") { if (argc < 4) { usage(); return 1; } return do_decode(argv[2], argv[3], cfg); }
  if (mode == "dump") { if (argc < 4) { usage(); return 1; } return do_dump(argv[2], argv[3], cfg); }
  if (mode == "tune") { if (argc < 4) { usage(); return 1; } return do_tune(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 3); }
  usage();
  return 1;
}
