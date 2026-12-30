// decoder.cpp: phrase-based stack decoder with an interpolated modified-Kneser-Ney 5-gram LM
// (built from target text at start-up), future-cost estimates, recombination, n-best output.
// usage: decoder --table F --lm TXT[,TXT2] --input F --weights w0,...,w8 --beam B --nbest N
//                --out F [--nbest_out F] [--threads T] [--dist D] [--maxlen L] [--topk K]
#include <bits/stdc++.h>
#include <thread>
#include <atomic>
using namespace std;
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

static const int NF = 9;
static const u32 BOS = 1, EOS = 2;
static const float NEG = -1e30f;

static inline u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
  return x;
}
static inline u64 hashSeq(const u32* a, int n) {
  u64 h = 0x243F6A8885A308D3ULL ^ ((u64)n * 0x9E3779B97F4A7C15ULL);
  for (int i = 0; i < n; ++i) h = mix64(h ^ ((u64)a[i] + 0x7F4A7C15ULL * (u64)(i + 1)));
  return h ? h : 1;
}

struct Vocab {
  unordered_map<string, u32> idx;
  vector<string> str;
  u32 add(const string& s) {
    auto it = idx.find(s);
    if (it != idx.end()) return it->second;
    u32 id = (u32)str.size();
    idx.emplace(s, id);
    str.push_back(s);
    return id;
  }
};
static Vocab V;

// ---------------- LM ----------------
struct LMTable {
  vector<u64> keys;
  vector<float> lp, bow;
  u64 mask = 0;
  void init(size_t n) {
    size_t cap = 1024;
    while (cap < 2 * n + 16) cap <<= 1;
    keys.assign(cap, 0); lp.assign(cap, NEG); bow.assign(cap, 0.f); mask = cap - 1;
  }
  inline size_t slot(u64 key) const {
    size_t i = key & mask;
    while (keys[i] && keys[i] != key) i = (i + 1) & mask;
    return i;
  }
  size_t size_bytes() const { return keys.size() * 16; }
};
static LMTable LM;
static float UNK_LP = -13.8f;
static vector<float> UNI;  // unigram log prob by vocab id

struct NG { u32 w[5]; };
struct NGHash { size_t operator()(const NG& g) const { u64 h = 0; for (int i = 0; i < 5; ++i) h = mix64(h ^ (g.w[i] + 0x9E37ULL * (i + 1))); return h; } };
struct NGEq { bool operator()(const NG& a, const NG& b) const { return memcmp(a.w, b.w, sizeof(a.w)) == 0; } };
typedef unordered_map<NG, u32, NGHash, NGEq> NGMap;
struct CStat { double total = 0, n1 = 0, n2 = 0, n3 = 0; };
typedef unordered_map<NG, CStat, NGHash, NGEq> CMap;

static void buildLM(const vector<string>& files, double unkLogp) {
  vector<vector<u32>> sents;
  vector<string> toks;
  for (auto& f : files) {
    ifstream in(f);
    if (!in) { fprintf(stderr, "cannot open LM file %s\n", f.c_str()); exit(1); }
    string line;
    while (getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      vector<u32> ids;
      size_t i = 0, n = line.size();
      while (i < n) {
        while (i < n && line[i] == ' ') ++i;
        size_t j = i;
        while (j < n && line[j] != ' ') ++j;
        if (j > i) ids.push_back(V.add(line.substr(i, j - i)));
        i = j;
      }
      if (!ids.empty()) sents.push_back(move(ids));
    }
  }
  fprintf(stderr, "LM sentences %zu, vocab %zu\n", sents.size(), V.str.size());
  NGMap raw[6];
  for (auto& s : sents) {
    vector<u32> seq(4, BOS);
    seq.insert(seq.end(), s.begin(), s.end());
    seq.push_back(EOS);
    for (size_t p = 4; p < seq.size(); ++p)
      for (int n = 1; n <= 5; ++n) {
        NG g; memset(&g, 0, sizeof g);
        for (int t = 0; t < n; ++t) g.w[t] = seq[p - n + 1 + t];
        raw[n][g]++;
      }
  }
  sents.clear(); sents.shrink_to_fit();
  NGMap adj[6];
  for (auto& kv : raw[5]) adj[5][kv.first] = kv.second;
  for (int n = 4; n >= 1; --n)
    for (auto& kv : raw[n + 1]) {
      NG s; memset(&s, 0, sizeof s);
      for (int t = 0; t < n; ++t) s.w[t] = kv.first.w[t + 1];
      adj[n][s]++;
    }
  for (int n = 1; n <= 5; ++n) raw[n].clear();
  // discounts
  double D[6][4];
  for (int n = 1; n <= 5; ++n) {
    double cc[5] = {0, 0, 0, 0, 0};
    for (auto& kv : adj[n]) if (kv.second >= 1 && kv.second <= 4) cc[kv.second]++;
    double Y = cc[1] / (cc[1] + 2 * cc[2]);
    double d1 = 1 - 2 * Y * cc[2] / max(cc[1], 1.0);
    double d2 = 2 - 3 * Y * cc[3] / max(cc[2], 1.0);
    double d3 = 3 - 4 * Y * cc[4] / max(cc[3], 1.0);
    if (!(d1 > 0 && d1 < 1)) d1 = 0.5;
    if (!(d2 > 0 && d2 < 2)) d2 = 1.0;
    if (!(d3 > 0 && d3 < 3)) d3 = 1.5;
    D[n][1] = d1; D[n][2] = d2; D[n][3] = d3;
    fprintf(stderr, "order %d: ngrams %zu D %.3f %.3f %.3f\n", n, adj[n].size(), d1, d2, d3);
  }
  // context statistics: cs[m] = contexts of length m
  CMap cs[5];
  for (int n = 1; n <= 5; ++n)
    for (auto& kv : adj[n]) {
      NG c; memset(&c, 0, sizeof c);
      for (int t = 0; t < n - 1; ++t) c.w[t] = kv.first.w[t];
      CStat& st = cs[n - 1][c];
      double v = kv.second;
      st.total += v;
      if (v <= 1) st.n1++; else if (v <= 2) st.n2++; else st.n3++;
    }
  auto gammaOf = [&](const CStat& st, int m) {
    return (D[m + 1][1] * st.n1 + D[m + 1][2] * st.n2 + D[m + 1][3] * st.n3) / st.total;
  };
  size_t nk = 0;
  for (int n = 1; n <= 5; ++n) nk += adj[n].size();
  for (int m = 0; m < 5; ++m) nk += cs[m].size();
  LM.init(nk);
  // probabilities, ascending order
  for (int n = 1; n <= 5; ++n) {
    for (auto& kv : adj[n]) {
      NG c; memset(&c, 0, sizeof c);
      for (int t = 0; t < n - 1; ++t) c.w[t] = kv.first.w[t];
      const CStat& st = cs[n - 1].find(c)->second;
      double v = kv.second;
      int dc = v <= 1 ? 1 : (v <= 2 ? 2 : 3);
      double Dv = D[n][dc];
      double gam = gammaOf(st, n - 1);
      double P;
      if (n == 1) {
        double V1 = (double)adj[1].size() + 1.0;
        P = (v - Dv) / st.total + gam / V1;
      } else {
        u32 suf[5] = {0, 0, 0, 0, 0};
        for (int t = 0; t < n - 1; ++t) suf[t] = kv.first.w[t + 1];
        u64 sk = hashSeq(suf, n - 1);
        size_t si = LM.slot(sk);
        double ps = LM.keys[si] == sk && LM.lp[si] > NEG / 2 ? exp((double)LM.lp[si]) : 1e-7;
        P = (v - Dv) / st.total + gam * ps;
      }
      u64 key = hashSeq(kv.first.w, n);
      size_t i = LM.slot(key);
      LM.keys[i] = key;
      LM.lp[i] = (float)log(max(P, 1e-30));
    }
  }
  for (int m = 1; m <= 4; ++m)
    for (auto& kv : cs[m]) {
      double gam = gammaOf(kv.second, m);
      u64 key = hashSeq(kv.first.w, m);
      size_t i = LM.slot(key);
      LM.keys[i] = key;
      LM.bow[i] = (float)log(max(gam, 1e-30));
    }
  // unigram table for all vocabulary ids
  UNI.assign(V.str.size(), (float)unkLogp);
  for (size_t id = 0; id < V.str.size(); ++id) {
    u32 w = (u32)id;
    u64 key = hashSeq(&w, 1);
    size_t i = LM.slot(key);
    if (LM.keys[i] == key && LM.lp[i] > NEG / 2) UNI[id] = LM.lp[i];
  }
  fprintf(stderr, "LM table entries ~%zu capacity %zu\n", nk, LM.keys.size());
}

// log10-free natural log LM query; hist = last 4 ids, hist[3] most recent
static inline float lmQuery(const u32* h, u32 w) {
  float bw = 0.f;
  u32 tmp[5];
  for (int k = 4; k >= 0; --k) {
    for (int t = 0; t < k; ++t) tmp[t] = h[4 - k + t];
    tmp[k] = w;
    u64 key = hashSeq(tmp, k + 1);
    size_t i = LM.slot(key);
    if (LM.keys[i] == key && LM.lp[i] > NEG / 2) return bw + LM.lp[i];
    if (k > 0) {
      u64 ck = hashSeq(tmp, k);
      size_t j = LM.slot(ck);
      if (LM.keys[j] == ck) bw += LM.bow[j];
    }
  }
  return bw + UNK_LP;
}

// ---------------- phrase table ----------------
struct Opt { u32 tgtOff; u16 tgtLen; u8 oov; float f[4]; };
static vector<Opt> OPTS;
static vector<u32> TPOOL;
static vector<float> OPTEST;
static unordered_map<string, pair<u32, u32>> SRCMAP;  // src phrase -> (first option, count)

static void loadTable(const string& path, int topk) {
  ifstream in(path);
  if (!in) { fprintf(stderr, "cannot open table %s\n", path.c_str()); exit(1); }
  string line;
  size_t nlines = 0;
  vector<string> tw;
  while (getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t p1 = line.find(" ||| ");
    if (p1 == string::npos) continue;
    size_t p2 = line.find(" ||| ", p1 + 5);
    if (p2 == string::npos) continue;
    string src = line.substr(0, p1);
    string tgt = line.substr(p1 + 5, p2 - (p1 + 5));
    float f[4] = {0, 0, 0, 0};
    sscanf(line.c_str() + p2 + 5, "%f %f %f %f", &f[0], &f[1], &f[2], &f[3]);
    Opt o;
    o.tgtOff = (u32)TPOOL.size();
    o.oov = 0;
    size_t i = 0, n = tgt.size(), cnt = 0;
    while (i < n) {
      while (i < n && tgt[i] == ' ') ++i;
      size_t j = i;
      while (j < n && tgt[j] != ' ') ++j;
      if (j > i) { TPOOL.push_back(V.add(tgt.substr(i, j - i))); cnt++; }
      i = j;
    }
    if (cnt == 0 || cnt > 60) continue;
    o.tgtLen = (u16)cnt;
    for (int q = 0; q < 4; ++q) o.f[q] = f[q];
    auto it = SRCMAP.find(src);
    if (it == SRCMAP.end()) {
      SRCMAP.emplace(src, make_pair((u32)OPTS.size(), 1u));
    } else {
      if ((int)it->second.second >= topk) { TPOOL.resize(o.tgtOff); continue; }
      it->second.second++;
    }
    OPTS.push_back(o);
    nlines++;
  }
  fprintf(stderr, "phrase options %zu, source phrases %zu\n", OPTS.size(), SRCMAP.size());
}

// ---------------- search ----------------
static float W[NF] = {0.5f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, -0.5f, -0.3f, -2.0f};
static int DIST = 6, MAXLEN = 7, BEAM = 50, NBEST = 100;
static int WINDOW_MODE = 1;
static double THRESH = 1e9;

static inline float dotW(const float* f) {
  float s = 0;
  for (int k = 0; k < NF; ++k) s += W[k] * f[k];
  return s;
}

struct Hyp {
  u64 cov[4];
  u32 hist[4];
  int lastEnd, ncov, node;
  float score, fc;
  float f[NF];
};

struct Worker {
  vector<vector<Hyp>> stk;
  vector<unordered_map<u64, int>> rmap;
  vector<pair<int, int>> nodes;
  vector<int> spB, spC;
  vector<float> FC;
};

static inline bool cvr(const u64* cov, int i) { return (cov[i >> 6] >> (i & 63)) & 1ULL; }

static float futureCost(const u64* cov, int n, const Worker& Wk) {
  float fc = 0;
  int i = 0;
  while (i < n) {
    if (cvr(cov, i)) { ++i; continue; }
    int j = i;
    while (j < n && !cvr(cov, j)) ++j;
    fc += Wk.FC[(size_t)i * (n + 1) + j];
    i = j;
  }
  return fc;
}

static bool decodeOnce(const vector<string>& words, Worker& Wk, int dl, vector<string>& outTop, vector<pair<array<float, NF>, string>>& nbest) {
  const int n = (int)words.size();
  nbest.clear();
  const int ML = MAXLEN + 1;
  Wk.spB.assign((size_t)n * ML, -1);
  Wk.spC.assign((size_t)n * ML, 0);
  string key;
  for (int i = 0; i < n; ++i) {
    key.clear();
    for (int l = 1; l <= MAXLEN && i + l <= n; ++l) {
      if (l > 1) key += ' ';
      key += words[i + l - 1];
      auto it = SRCMAP.find(key);
      if (it != SRCMAP.end()) {
        Wk.spB[(size_t)i * ML + l] = (int)it->second.first;
        Wk.spC[(size_t)i * ML + l] = (int)it->second.second;
      }
    }
  }
  Wk.FC.assign((size_t)(n + 1) * (n + 1), -1e30f);
  for (int len = 1; len <= n; ++len)
    for (int i = 0; i + len <= n; ++i) {
      int j = i + len;
      float best = -1e30f;
      if (len <= MAXLEN) {
        int b = Wk.spB[(size_t)i * ML + len], c = Wk.spC[(size_t)i * ML + len];
        for (int o = b; b >= 0 && o < b + c; ++o) best = max(best, OPTEST[o]);
      }
      for (int k = i + 1; k < j; ++k) best = max(best, Wk.FC[(size_t)i * (n + 1) + k] + Wk.FC[(size_t)k * (n + 1) + j]);
      Wk.FC[(size_t)i * (n + 1) + j] = best;
    }
  Wk.stk.assign(n + 1, {});
  Wk.rmap.assign(n + 1, {});
  Wk.nodes.clear();
  Wk.nodes.push_back({-1, -1});
  Hyp h0;
  memset(&h0, 0, sizeof h0);
  for (int q = 0; q < 4; ++q) h0.hist[q] = BOS;
  h0.lastEnd = 0; h0.ncov = 0; h0.node = 0; h0.score = 0;
  h0.fc = futureCost(h0.cov, n, Wk);
  Wk.stk[0].push_back(h0);
  for (int k = 0; k < n; ++k) {
    auto& S = Wk.stk[k];
    if (S.empty()) continue;
    if (S.size() > (size_t)BEAM) {
      nth_element(S.begin(), S.begin() + BEAM, S.end(), [](const Hyp& a, const Hyp& b) { return a.score + a.fc > b.score + b.fc; });
      S.resize(BEAM);
    }
    if (THRESH < 1e8) {
      float bestT = -1e30f;
      for (auto& h : S) bestT = max(bestT, h.score + h.fc);
      S.erase(remove_if(S.begin(), S.end(), [&](const Hyp& h) { return h.score + h.fc < bestT - THRESH; }), S.end());
    }
    for (size_t hi = 0; hi < S.size(); ++hi) {
      const Hyp h = S[hi];
      int smin = max(0, h.lastEnd - dl), smax = min(n - 1, h.lastEnd + dl);
      if (WINDOW_MODE) {
        int L0 = 0;
        while (L0 < n && cvr(h.cov, L0)) ++L0;
        smin = L0; smax = min(n - 1, L0 + dl);
      }
      for (int s = smin; s <= smax; ++s) {
        if (cvr(h.cov, s)) continue;
        for (int t = s + 1; t <= min(n, s + MAXLEN); ++t) {
          if (cvr(h.cov, t - 1)) break;
          int beg = Wk.spB[(size_t)s * ML + (t - s)];
          if (beg < 0) continue;
          int cnt = Wk.spC[(size_t)s * ML + (t - s)];
          int dist = abs(s - h.lastEnd);
          for (int oi = beg; oi < beg + cnt; ++oi) {
            const Opt& o = OPTS[oi];
            u32 hist[4] = {h.hist[0], h.hist[1], h.hist[2], h.hist[3]};
            float lm = 0;
            for (int q = 0; q < o.tgtLen; ++q) {
              u32 w = TPOOL[o.tgtOff + q];
              lm += lmQuery(hist, w);
              hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = hist[3]; hist[3] = w;
            }
            Hyp nh;
            memcpy(nh.cov, h.cov, sizeof nh.cov);
            for (int c = s; c < t; ++c) nh.cov[c >> 6] |= 1ULL << (c & 63);
            memcpy(nh.hist, hist, sizeof hist);
            nh.lastEnd = t;
            nh.ncov = h.ncov + (t - s);
            // dead-state check: some uncovered word must lie within reach of the new end
            if (nh.ncov < n && !WINDOW_MODE) {
              bool alive = false;
              int lo = max(0, nh.lastEnd - dl), hi2 = min(n - 1, nh.lastEnd + dl);
              for (int u = lo; u <= hi2 && !alive; ++u) if (!cvr(nh.cov, u)) alive = true;
              if (!alive) continue;
            }
            for (int q = 0; q < NF; ++q) nh.f[q] = h.f[q];
            nh.f[0] += lm;
            nh.f[1] += o.f[0];
            nh.f[2] += o.f[1];
            nh.f[3] += o.f[2];
            nh.f[4] += o.f[3];
            nh.f[5] += 1;
            nh.f[6] += o.tgtLen;
            nh.f[7] += dist;
            nh.f[8] += o.oov;
            nh.score = dotW(nh.f);
            nh.fc = futureCost(nh.cov, n, Wk);
            Wk.nodes.push_back({h.node, oi});
            nh.node = (int)Wk.nodes.size() - 1;
            int k2 = nh.ncov;
            u64 rk = hashSeq((const u32*)nh.cov, 8) ^ mix64(hashSeq(nh.hist, 4) + 77);
            auto& rm = Wk.rmap[k2];
            auto it = rm.find(rk);
            if (it == rm.end()) {
              rm.emplace(rk, (int)Wk.stk[k2].size());
              Wk.stk[k2].push_back(nh);
            } else if (nh.score > Wk.stk[k2][it->second].score) {
              Wk.stk[k2][it->second] = nh;
            }
          }
        }
      }
    }
    S.clear();
    S.shrink_to_fit();
  }
  auto& F = Wk.stk[n];
  if (F.empty()) return false;
  vector<pair<float, int>> rank;
  for (size_t hi = 0; hi < F.size(); ++hi) {
    Hyp& h = F[hi];
    float e = lmQuery(h.hist, EOS);
    h.f[0] += e;
    h.score = dotW(h.f);
    rank.push_back({h.score, (int)hi});
  }
  sort(rank.begin(), rank.end(), [](const pair<float, int>& a, const pair<float, int>& b) { return a.first > b.first; });
  int take = min((int)rank.size(), NBEST);
  outTop.clear();
  for (int r = 0; r < take; ++r) {
    const Hyp& h = F[rank[r].second];
    vector<int> opts;
    int nd = h.node;
    while (nd > 0) { opts.push_back(Wk.nodes[nd].second); nd = Wk.nodes[nd].first; }
    string out;
    for (int q = (int)opts.size() - 1; q >= 0; --q) {
      const Opt& o = OPTS[opts[q]];
      for (int z = 0; z < o.tgtLen; ++z) { if (!out.empty()) out += ' '; out += V.str[TPOOL[o.tgtOff + z]]; }
    }
    if (out.empty()) out = ".";
    array<float, NF> fa;
    for (int q = 0; q < NF; ++q) fa[q] = h.f[q];
    nbest.push_back({fa, out});
    outTop.push_back(out);
  }
  return true;
}

static int FAIL_COUNT = 0;
static int RETRY_COUNT = 0;
static void decodeChunk(const vector<string>& words, Worker& Wk, vector<string>& outTop, vector<pair<array<float, NF>, string>>& nbest) {
  const int n = (int)words.size();
  nbest.clear();
  if (n == 0 || n > 250) { outTop.assign(1, "."); return; }
  if (decodeOnce(words, Wk, DIST, outTop, nbest)) return;
  if (WINDOW_MODE) { __sync_fetch_and_add(&FAIL_COUNT, 1); }
  __sync_fetch_and_add(&RETRY_COUNT, 1);
  if (decodeOnce(words, Wk, n + 1, outTop, nbest)) return;
  __sync_fetch_and_add(&FAIL_COUNT, 1);
  // last resort: monotone greedy by option estimate (tables were filled by decodeOnce)
  const int ML = MAXLEN + 1;
  string out;
  int i = 0;
  while (i < n) {
    int l = 1;
    int bi = -1; float bv = -1e30f;
    int ll = min(MAXLEN, n - i);
    for (int L = 1; L <= ll; ++L) {
      int beg = Wk.spB[(size_t)i * ML + L], cnt = Wk.spC[(size_t)i * ML + L];
      for (int o = beg; beg >= 0 && o < beg + cnt; ++o)
        if (OPTEST[o] / L > bv) { bv = OPTEST[o] / L; bi = o; l = L; }
    }
    if (bi < 0) { out += (out.empty() ? "" : " ") + words[i]; i += 1; continue; }
    for (int q = 0; q < OPTS[bi].tgtLen; ++q) { if (!out.empty()) out += ' '; out += V.str[TPOOL[OPTS[bi].tgtOff + q]]; }
    i += l;
  }
  outTop.assign(1, out.empty() ? "." : out);
}

static vector<string> splitWords(const string& s) {
  vector<string> w;
  size_t i = 0, n = s.size();
  while (i < n) {
    while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
    size_t j = i;
    while (j < n && s[j] != ' ' && s[j] != '\t') ++j;
    if (j > i) w.push_back(s.substr(i, j - i));
    i = j;
  }
  return w;
}


static void setWeights(const string& weightsStr) {
  if (weightsStr.empty()) return;
  stringstream ss(weightsStr); string t; int q = 0;
  while (getline(ss, t, ',') && q < NF) W[q++] = (float)atof(t.c_str());
}

static void runJob(const string& inputPath, const string& outPath, const string& nbestPath, int threads) {
  vector<string> lines;
  {
    ifstream in(inputPath);
    if (!in) { fprintf(stderr, "cannot open input %s\n", inputPath.c_str()); exit(1); }
    string line;
    while (getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      lines.push_back(line);
    }
  }
  vector<vector<string>> sents(lines.size());
  for (size_t i = 0; i < lines.size(); ++i) {
    sents[i] = splitWords(lines[i]);
    for (auto& w : sents[i]) {
      if (SRCMAP.find(w) == SRCMAP.end()) {
        Opt o;
        o.tgtOff = (u32)TPOOL.size();
        TPOOL.push_back(V.add(w));
        o.tgtLen = 1; o.oov = 1;
        for (int q = 0; q < 4; ++q) o.f[q] = 0;
        SRCMAP.emplace(w, make_pair((u32)OPTS.size(), 1u));
        OPTS.push_back(o);
      }
    }
  }
  OPTEST.assign(OPTS.size(), 0.f);
  for (size_t oi = 0; oi < OPTS.size(); ++oi) {
    const Opt& o = OPTS[oi];
    float e = W[1] * o.f[0] + W[2] * o.f[1] + W[3] * o.f[2] + W[4] * o.f[3] + W[5] + W[6] * o.tgtLen + W[8] * o.oov;
    for (int q = 0; q < o.tgtLen; ++q) {
      u32 id = TPOOL[o.tgtOff + q];
      e += W[0] * (id < UNI.size() ? UNI[id] : UNK_LP);
    }
    OPTEST[oi] = e;
  }
  vector<string> outBest(lines.size());
  vector<string> outNbest(lines.size());
  atomic<size_t> nextIdx(0);
  auto t0 = chrono::steady_clock::now();
  auto work = [&]() {
    Worker Wk;
    vector<string> top;
    vector<pair<array<float, NF>, string>> nb;
    while (true) {
      size_t i = nextIdx.fetch_add(1);
      if (i >= sents.size()) break;
      const auto& ws = sents[i];
      if (ws.empty()) { outBest[i] = "."; continue; }
      string best, nbs;
      if ((int)ws.size() <= 150) {
        decodeChunk(ws, Wk, top, nb);
        best = top.empty() ? "." : top[0];
        for (size_t r = 0; r < nb.size(); ++r) {
          nbs += to_string(i) + " ||| " + nb[r].second + " |||";
          for (int q = 0; q < NF; ++q) { char buf[32]; snprintf(buf, sizeof buf, " %.5f", nb[r].first[q]); nbs += buf; }
          nbs += "\n";
        }
      } else {
        int nch = ((int)ws.size() + 149) / 150;
        int csz = ((int)ws.size() + nch - 1) / nch;
        for (int c0 = 0; c0 < (int)ws.size(); c0 += csz) {
          vector<string> part(ws.begin() + c0, ws.begin() + min((int)ws.size(), c0 + csz));
          decodeChunk(part, Wk, top, nb);
          if (!best.empty()) best += ' ';
          best += top.empty() ? "." : top[0];
        }
      }
      outBest[i] = best;
      outNbest[i] = nbs;
    }
  };
  vector<thread> th;
  for (int t = 0; t < threads; ++t) th.emplace_back(work);
  for (auto& t : th) t.join();
  fprintf(stderr, "decoded %zu sentences in %.1fs (fallback sentences %d, retries %d)\n", sents.size(), chrono::duration<double>(chrono::steady_clock::now() - t0).count(), FAIL_COUNT, RETRY_COUNT);
  {
    FILE* fo = fopen(outPath.c_str(), "w");
    for (auto& s : outBest) fprintf(fo, "%s\n", s.c_str());
    fclose(fo);
  }
  if (!nbestPath.empty() && nbestPath != "-") {
    FILE* fo = fopen(nbestPath.c_str(), "w");
    for (auto& s : outNbest) fputs(s.c_str(), fo);
    fclose(fo);
  }
}

int main(int argc, char** argv) {
  string tablePath, lmList, inputPath, outPath, nbestPath, weightsStr;
  int threads = 4;
  double unk = -13.8;
  int topk = 20;
  bool serve = false;
  for (int a = 1; a + 1 < argc; a += 2) {
    string k = argv[a], v = argv[a + 1];
    if (k == "--table") tablePath = v;
    else if (k == "--lm") lmList = v;
    else if (k == "--input") inputPath = v;
    else if (k == "--out") outPath = v;
    else if (k == "--nbest_out") nbestPath = v;
    else if (k == "--weights") weightsStr = v;
    else if (k == "--beam") BEAM = atoi(v.c_str());
    else if (k == "--nbest") NBEST = atoi(v.c_str());
    else if (k == "--threads") threads = atoi(v.c_str());
    else if (k == "--dist") DIST = atoi(v.c_str());
    else if (k == "--maxlen") MAXLEN = atoi(v.c_str());
    else if (k == "--topk") topk = atoi(v.c_str());
    else if (k == "--unk") unk = atof(v.c_str());
    else if (k == "--thresh") THRESH = atof(v.c_str());
    else if (k == "--window") WINDOW_MODE = atoi(v.c_str());
    else if (k == "--serve") serve = atoi(v.c_str()) != 0;
  }
  setWeights(weightsStr);
  UNK_LP = (float)unk;
  V.add("<unk>"); V.add("<s>"); V.add("</s>");
  auto t0 = chrono::steady_clock::now();
  loadTable(tablePath, topk);
  {
    vector<string> files;
    stringstream ss(lmList); string f;
    while (getline(ss, f, ',')) if (!f.empty()) files.push_back(f);
    buildLM(files, unk);
  }
  fprintf(stderr, "model ready %.1fs\n", chrono::duration<double>(chrono::steady_clock::now() - t0).count());
  if (!serve) {
    runJob(inputPath, outPath, nbestPath, threads);
    return 0;
  }
  // serve mode: each stdin line = weights \t input \t out \t nbest(or -) \t beam \t nbest_size
  string line;
  while (getline(cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    vector<string> parts;
    { stringstream ss(line); string p; while (getline(ss, p, '\t')) parts.push_back(p); }
    if (parts.size() < 4) { printf("ERR\n"); fflush(stdout); continue; }
    setWeights(parts[0]);
    if (parts.size() >= 5 && atoi(parts[4].c_str()) > 0) BEAM = atoi(parts[4].c_str());
    if (parts.size() >= 6 && atoi(parts[5].c_str()) > 0) NBEST = atoi(parts[5].c_str());
    if (parts.size() >= 7 && atoi(parts[6].c_str()) > 0) DIST = atoi(parts[6].c_str());
    runJob(parts[1], parts[2], parts[3], threads);
    printf("DONE\n");
    fflush(stdout);
  }
  return 0;
}
