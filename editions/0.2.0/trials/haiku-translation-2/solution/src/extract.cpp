// extract.cpp: grow-diag-final-and symmetrisation, consistent phrase pair extraction
// restricted to n-grams occurring in the given input files, relative-frequency and
// lexical scores, top-K pruning per source phrase. Output: "src ||| tgt ||| 4 log scores".
// usage: extract src tgt fwd rev out maxlen K input1[,input2,...]
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;

static void readLines(const string& path, vector<string>& out) {
  out.clear();
  ifstream in(path);
  if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  string line;
  while (getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    out.push_back(line);
  }
}
static void tokenize(const string& s, vector<string>& toks) {
  toks.clear();
  size_t i = 0, n = s.size();
  while (i < n) {
    while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
    size_t j = i;
    while (j < n && s[j] != ' ' && s[j] != '\t') ++j;
    if (j > i) toks.push_back(s.substr(i, j - i));
    i = j;
  }
}
static inline u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
  return x;
}
static inline u64 seqHash(const int* a, int n) {
  u64 h = 1469598103934665603ULL ^ ((u64)n * 0x9E3779B97F4A7C15ULL);
  for (int i = 0; i < n; ++i) h = (h ^ (u64)(u32)(a[i] + 1)) * 1099511628211ULL;
  h = mix64(h);
  return h ? h : 1;
}
struct PKey { u64 a, b; bool operator==(const PKey& o) const { return a == o.a && b == o.b; } };
struct PKeyHash { size_t operator()(const PKey& k) const { return (size_t)mix64(k.a * 0x9E3779B97F4A7C15ULL + k.b); } };
struct Ent { u32 cnt; float lef, lfe; u32 k; u16 i1, i2, j1, j2; };
struct Rec { u64 hf, he; u32 cnt; float lef, lfe, pef; u32 k; u16 i1, i2, j1, j2; };

static vector<int> svocIdOf;  // unused placeholder

int main(int argc, char** argv) {
  if (argc < 9) { fprintf(stderr, "usage: extract src tgt fwd rev out maxlen K inputs\n"); return 1; }
  const string srcPath = argv[1], tgtPath = argv[2], fwdPath = argv[3], revPath = argv[4], outPath = argv[5];
  const int maxlen = atoi(argv[6]);
  const int K = atoi(argv[7]);
  const string inputs = argv[8];

  vector<string> S, T, toks;
  readLines(srcPath, S);
  readLines(tgtPath, T);
  const int N = (int)S.size();
  if ((int)T.size() != N) { fprintf(stderr, "mismatch\n"); return 1; }
  unordered_map<string, int> svoc, tvoc;
  vector<string> sstr{"<NULL>"}, tstr;
  svoc["<NULL>"] = 0;
  vector<u32> soff(N + 1, 0), toff(N + 1, 0);
  vector<int> sw, tw;
  for (int k = 0; k < N; ++k) {
    tokenize(S[k], toks);
    for (auto& t : toks) {
      auto it = svoc.find(t); int id;
      if (it == svoc.end()) { id = (int)sstr.size(); svoc.emplace(t, id); sstr.push_back(t); } else id = it->second;
      sw.push_back(id);
    }
    soff[k + 1] = (u32)sw.size();
    tokenize(T[k], toks);
    for (auto& t : toks) {
      auto it = tvoc.find(t); int id;
      if (it == tvoc.end()) { id = (int)tstr.size(); tvoc.emplace(t, id); tstr.push_back(t); } else id = it->second;
      tw.push_back(id);
    }
    toff[k + 1] = (u32)tw.size();
  }
  S.clear(); S.shrink_to_fit(); T.clear(); T.shrink_to_fit();
  const int NS = (int)sstr.size(), NT = (int)tstr.size();
  fprintf(stderr, "read corpus: %d sents, src vocab %d, tgt vocab %d\n", N, NS, NT);

  // alignments (fwd: i=src,j=tgt ; rev: i=tgt,j=src)
  auto readAlign = [&](const string& path, bool swapped, vector<vector<pair<int,int>>>& out) {
    out.assign(N, {});
    vector<string> L; readLines(path, L);
    if ((int)L.size() != N) { fprintf(stderr, "align line mismatch %s\n", path.c_str()); exit(1); }
    for (int k = 0; k < N; ++k) {
      const char* p = L[k].c_str();
      while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        int a = 0, b = 0;
        int n1 = sscanf(p, "%d-%d", &a, &b);
        if (n1 != 2) { while (*p && *p != ' ') ++p; continue; }
        while (*p && *p != ' ') ++p;
        if (swapped) out[k].push_back({b, a}); else out[k].push_back({a, b});
      }
    }
  };
  vector<vector<pair<int,int>>> FA, RA;
  readAlign(fwdPath, false, FA);
  readAlign(revPath, true, RA);

  // symmetrisation: grow-diag-final-and
  vector<vector<pair<u16,u16>>> links(N);
  unsigned long long nlinks = 0;
  for (int k = 0; k < N; ++k) {
    int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
    if (I == 0 || J == 0) continue;
    vector<char> Fm((size_t)I * J, 0), Rm((size_t)I * J, 0), A((size_t)I * J, 0);
    for (auto& p : FA[k]) if (p.first < I && p.second < J) Fm[(size_t)p.first * J + p.second] = 1;
    for (auto& p : RA[k]) if (p.first < I && p.second < J) Rm[(size_t)p.first * J + p.second] = 1;
    vector<char> asS(I, 0), asT(J, 0);
    for (size_t p = 0; p < A.size(); ++p) {
      A[p] = Fm[p] && Rm[p];
      if (A[p]) { asS[p / J] = 1; asT[p % J] = 1; }
    }
    static const int di[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, dj[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    bool added = true;
    while (added) {
      added = false;
      for (int i = 0; i < I; ++i) for (int j = 0; j < J; ++j) {
        if (!A[(size_t)i * J + j]) continue;
        for (int d = 0; d < 8; ++d) {
          int ni = i + di[d], nj = j + dj[d];
          if (ni < 0 || nj < 0 || ni >= I || nj >= J) continue;
          size_t p = (size_t)ni * J + nj;
          if (!(Fm[p] || Rm[p]) || A[p]) continue;
          if (!asS[ni] || !asT[nj]) { A[p] = 1; asS[ni] = 1; asT[nj] = 1; added = true; }
        }
      }
    }
    for (size_t p = 0; p < A.size(); ++p) {
      if (Fm[p] && !A[p]) { int i = p / J, j = p % J; if (!asS[i] || !asT[j]) { A[p] = 1; asS[i] = 1; asT[j] = 1; } }
    }
    for (size_t p = 0; p < A.size(); ++p) {
      if (Rm[p] && !A[p]) { int i = p / J, j = p % J; if (!asS[i] || !asT[j]) { A[p] = 1; asS[i] = 1; asT[j] = 1; } }
    }
    for (size_t p = 0; p < A.size(); ++p) if (A[p]) links[k].push_back({(u16)(p / J), (u16)(p % J)});
    nlinks += links[k].size();
  }
  FA.clear(); FA.shrink_to_fit(); RA.clear(); RA.shrink_to_fit();
  fprintf(stderr, "links %llu\n", nlinks);

  // word-level statistics
  vector<double> occS(NS, 0), occT(NT, 0), unalS(NS, 0), unalT(NT, 0);
  unordered_map<u64, u32> cntLink;
  cntLink.reserve(1 << 22);
  for (int k = 0; k < N; ++k) {
    int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
    vector<char> as(I, 0), at(J, 0);
    for (auto& p : links[k]) {
      as[p.first] = 1; at[p.second] = 1;
      u64 key = ((u64)sw[soff[k] + p.first] << 32) | (u32)tw[toff[k] + p.second];
      cntLink[key]++;
    }
    for (int i = 0; i < I; ++i) { occS[sw[soff[k] + i]]++; if (!as[i]) unalS[sw[soff[k] + i]]++; }
    for (int j = 0; j < J; ++j) { occT[tw[toff[k] + j]]++; if (!at[j]) unalT[tw[toff[k] + j]]++; }
  }
  vector<double> wUnalS(NS), wUnalT(NT);
  for (int s = 0; s < NS; ++s) wUnalS[s] = occS[s] > 0 ? max(unalS[s], 0.5) / occS[s] : 1e-3;
  for (int t = 0; t < NT; ++t) wUnalT[t] = occT[t] > 0 ? max(unalT[t], 0.5) / occT[t] : 1e-3;

  // input n-gram set
  unordered_set<u64> H;
  H.reserve(1 << 21);
  {
    stringstream ss(inputs);
    string f;
    while (getline(ss, f, ',')) {
      if (f.empty()) continue;
      vector<string> L; readLines(f, L);
      vector<int> ids;
      for (auto& line : L) {
        tokenize(line, toks);
        ids.assign(toks.size(), -1);
        for (size_t i = 0; i < toks.size(); ++i) { auto it = svoc.find(toks[i]); ids[i] = it == svoc.end() ? -1 : it->second; }
        for (size_t i = 0; i < ids.size(); ++i) {
          for (size_t len = 1; len <= (size_t)maxlen && i + len <= ids.size(); ++len) {
            if (ids[i + len - 1] < 0) break;
            H.insert(seqHash(&ids[i], (int)len));
          }
        }
      }
    }
  }
  fprintf(stderr, "input n-grams %zu\n", H.size());

  // per-sentence link structures and enumeration of consistent (src span, tgt span) pairs
  vector<vector<pair<int,float>>> tgtL, srcL;
  vector<char> hasT;
  auto buildLinks = [&](int k, int I, int J) {
    tgtL.assign(J, {});
    srcL.assign(I, {});
    hasT.assign(J, 0);
    for (auto& p : links[k]) {
      int i = p.first, j = p.second;
      int s = sw[soff[k] + i], t = tw[toff[k] + j];
      u64 key = ((u64)s << 32) | (u32)t;
      double c = cntLink[key];
      tgtL[j].push_back({i, (float)(c / occS[s])});
      srcL[i].push_back({j, (float)(c / occT[t])});
      hasT[j] = 1;
    }
  };
  auto enumerate = [&](int I, int J, auto srcOk, auto emit) {
    for (int i1 = 0; i1 < I; ++i1) {
      for (int i2 = i1; i2 < I && i2 - i1 < maxlen; ++i2) {
        if (!srcOk(i1, i2)) continue;
        int tmin = J, tmax = -1;
        for (int i = i1; i <= i2; ++i) for (auto& p : srcL[i]) { tmin = min(tmin, p.first); tmax = max(tmax, p.first); }
        if (tmax < 0) continue;
        bool ok = true;
        for (int j = tmin; j <= tmax && ok; ++j) for (auto& p : tgtL[j]) if (p.first < i1 || p.first > i2) { ok = false; break; }
        if (!ok) continue;
        for (int j1 = tmin; j1 >= 0; --j1) {
          if (j1 < tmin && hasT[j1]) break;
          if (tmax - j1 + 1 > maxlen) break;
          for (int j2 = tmax; j2 < J; ++j2) {
            if (j2 > tmax && hasT[j2]) break;
            if (j2 - j1 + 1 > maxlen) break;
            emit(i1, i2, j1, j2);
          }
        }
      }
    }
  };

  // pass 1: pairs whose source side is an input n-gram
  unordered_map<PKey, Ent, PKeyHash> M;
  M.reserve(1 << 23);
  {
    for (int k = 0; k < N; ++k) {
      int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
      if (I == 0 || J == 0 || links[k].empty()) continue;
      buildLinks(k, I, J);
      const int* src = &sw[soff[k]];
      const int* tgt = &tw[toff[k]];
      u64 hfCur = 0;
      enumerate(I, J,
        [&](int i1, int i2) { hfCur = seqHash(src + i1, i2 - i1 + 1); return H.count(hfCur) > 0; },
        [&](int i1, int i2, int j1, int j2) {
          u64 he = seqHash(tgt + j1, j2 - j1 + 1);
          double lef = 1.0, lfe = 1.0;
          for (int j = j1; j <= j2; ++j) {
            if (tgtL[j].empty()) lef *= wUnalT[tgt[j]];
            else { double s = 0; for (auto& p : tgtL[j]) s += p.second; lef *= s / tgtL[j].size(); }
          }
          for (int i = i1; i <= i2; ++i) {
            if (srcL[i].empty()) lfe *= wUnalS[src[i]];
            else { double s = 0; for (auto& p : srcL[i]) s += p.second; lfe *= s / srcL[i].size(); }
          }
          auto it = M.find(PKey{hfCur, he});
          if (it == M.end()) {
            Ent e; e.cnt = 1; e.lef = (float)lef; e.lfe = (float)lfe; e.k = k;
            e.i1 = i1; e.i2 = i2; e.j1 = j1; e.j2 = j2;
            M.emplace(PKey{hfCur, he}, e);
          } else {
            it->second.cnt++;
            if (lef > it->second.lef) it->second.lef = (float)lef;
            if (lfe > it->second.lfe) it->second.lfe = (float)lfe;
          }
        });
    }
  }
  fprintf(stderr, "restricted pairs %zu\n", M.size());

  // pass 2: total target-phrase counts over all consistent extractions
  unordered_set<u64> TS;
  TS.reserve(M.size() * 2);
  for (auto& kv : M) TS.insert(kv.first.b);
  unordered_map<u64, u32> ce;
  ce.reserve(TS.size() * 2);
  for (int k = 0; k < N; ++k) {
    int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
    if (I == 0 || J == 0 || links[k].empty()) continue;
    buildLinks(k, I, J);
    const int* tgt = &tw[toff[k]];
    enumerate(I, J,
      [&](int, int) { return true; },
      [&](int, int, int j1, int j2) {
        u64 he = seqHash(tgt + j1, j2 - j1 + 1);
        if (TS.count(he)) ce[he]++;
      });
  }
  fprintf(stderr, "pass2 done\n");

  // source totals
  unordered_map<u64, u64> cf;
  cf.reserve(M.size());
  for (auto& kv : M) cf[kv.first.a] += kv.second.cnt;

  vector<Rec> recs;
  recs.reserve(M.size());
  for (auto& kv : M) {
    Rec r;
    r.hf = kv.first.a; r.he = kv.first.b;
    r.cnt = kv.second.cnt; r.lef = kv.second.lef; r.lfe = kv.second.lfe;
    r.k = kv.second.k; r.i1 = kv.second.i1; r.i2 = kv.second.i2; r.j1 = kv.second.j1; r.j2 = kv.second.j2;
    r.pef = (float)((double)r.cnt / (double)cf[r.hf]);
    r.lfe = r.lfe;  // keep
    recs.push_back(r);
  }
  M.clear();
  unordered_map<u64, u32>& cEsum = ce;
  sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
    if (a.hf != b.hf) return a.hf < b.hf;
    if (a.pef != b.pef) return a.pef > b.pef;
    return a.cnt > b.cnt;
  });
  FILE* fo = fopen(outPath.c_str(), "w");
  if (!fo) { fprintf(stderr, "cannot write %s\n", outPath.c_str()); return 1; }
  size_t kept = 0;
  u64 curHf = 0; int inGroup = 0;
  for (auto& r : recs) {
    if (r.hf != curHf || inGroup == 0) { curHf = r.hf; inGroup = 0; }
    if (inGroup >= K) continue;
    inGroup++;
    double cE = (double)cEsum[r.he];
    double pfe = (double)r.cnt / cE;
    const int* src = &sw[soff[r.k]];
    const int* tgt = &tw[toff[r.k]];
    string ss, ts;
    for (int i = r.i1; i <= r.i2; ++i) { if (i > r.i1) ss += ' '; ss += sstr[src[i]]; }
    for (int j = r.j1; j <= r.j2; ++j) { if (j > r.j1) ts += ' '; ts += tstr[tgt[j]]; }
    auto lg = [](double x) { return log(max(x, 1e-12)); };
    fprintf(fo, "%s ||| %s ||| %.6f %.6f %.6f %.6f\n", ss.c_str(), ts.c_str(),
            lg(r.pef), lg(r.lef), lg(pfe), lg(r.lfe));
    kept++;
  }
  fclose(fo);
  fprintf(stderr, "kept %zu entries\n", kept);
  return 0;
}
