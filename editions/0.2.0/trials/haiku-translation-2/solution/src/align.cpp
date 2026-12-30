// align.cpp: IBM-model-2-style word alignment with a fixed diagonal prior.
// EM (expected counts + normalisation, no gradients), Viterbi output.
// usage: align src_file tgt_file out_file iters lambda pnull
#include <bits/stdc++.h>
using namespace std;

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

int main(int argc, char** argv) {
  if (argc < 7) { fprintf(stderr, "usage: align src tgt out iters lambda pnull\n"); return 1; }
  const string srcPath = argv[1], tgtPath = argv[2], outPath = argv[3];
  const int iters = atoi(argv[4]);
  const double lambda = atof(argv[5]);
  const double pnull = atof(argv[6]);

  vector<string> S, T;
  readLines(srcPath, S);
  readLines(tgtPath, T);
  if (S.size() != T.size()) { fprintf(stderr, "line count mismatch\n"); return 1; }
  const int N = (int)S.size();

  unordered_map<string, int> svoc, tvoc;
  vector<string> toks;
  svoc["<NULL>"] = 0;
  vector<uint32_t> soff(N + 1, 0), toff(N + 1, 0);
  vector<int> sw, tw;
  sw.reserve((size_t)N * 20); tw.reserve((size_t)N * 20);
  for (int k = 0; k < N; ++k) {
    tokenize(S[k], toks);
    for (auto& t : toks) {
      auto it = svoc.find(t);
      int id;
      if (it == svoc.end()) { id = (int)svoc.size(); svoc.emplace(t, id); }
      else id = it->second;
      sw.push_back(id);
    }
    soff[k + 1] = (uint32_t)sw.size();
    tokenize(T[k], toks);
    for (auto& t : toks) {
      auto it = tvoc.find(t);
      int id;
      if (it == tvoc.end()) { id = (int)tvoc.size(); tvoc.emplace(t, id); }
      else id = it->second;
      tw.push_back(id);
    }
    toff[k + 1] = (uint32_t)tw.size();
  }
  const int NS = (int)svoc.size(), NT = (int)tvoc.size();
  fprintf(stderr, "sentences %d srcvocab %d tgtvocab %d\n", N, NS, NT);
  S.clear(); S.shrink_to_fit(); T.clear(); T.shrink_to_fit();

  vector<uint64_t> base(N + 1, 0);
  uint64_t total = 0;
  for (int k = 0; k < N; ++k) {
    uint64_t I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
    base[k] = total;
    total += (I + 1) * J;
  }
  vector<int32_t> tokIdx(total);
  vector<uint32_t> keySrc;
  {
    unordered_map<uint64_t, int32_t> pmap;
    pmap.reserve(1 << 23);
    for (int k = 0; k < N; ++k) {
      int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
      for (int r = 0; r <= I; ++r) {
        uint32_t sid = r == 0 ? 0u : (uint32_t)sw[soff[k] + r - 1];
        for (int j = 0; j < J; ++j) {
          uint32_t tid = (uint32_t)tw[toff[k] + j];
          uint64_t key = ((uint64_t)sid << 32) | tid;
          auto it = pmap.find(key);
          int32_t idx;
          if (it == pmap.end()) {
            idx = (int32_t)keySrc.size();
            pmap.emplace(key, idx);
            keySrc.push_back(sid);
          } else idx = it->second;
          tokIdx[base[k] + (uint64_t)r * J + j] = idx;
        }
      }
    }
  }
  const size_t NK = keySrc.size();
  fprintf(stderr, "token pairs %llu distinct %zu\n", (unsigned long long)total, NK);

  vector<uint32_t> nsrc(NS, 0);
  for (size_t idx = 0; idx < NK; ++idx) nsrc[keySrc[idx]]++;
  vector<float> Tp(NK), Cp(NK, 0.f);
  for (size_t idx = 0; idx < NK; ++idx) Tp[idx] = 1.0f / nsrc[keySrc[idx]];

  vector<double> Z(NS);
  for (int it = 0; it < iters; ++it) {
    fill(Cp.begin(), Cp.end(), 0.f);
    for (int k = 0; k < N; ++k) {
      int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
      if (I == 0 || J == 0) continue;
      const uint64_t b = base[k];
      vector<double> pri((size_t)I * J);
      for (int j = 0; j < J; ++j) {
        double zs = 0;
        for (int i = 0; i < I; ++i) {
          double diff = fabs((i + 1.0) / I - (j + 1.0) / J);
          double g = exp(-lambda * diff);
          pri[(size_t)i * J + j] = g;
          zs += g;
        }
        for (int i = 0; i < I; ++i) pri[(size_t)i * J + j] /= zs;
      }
      vector<double> wv(I + 1);
      for (int j = 0; j < J; ++j) {
        double z = pnull * Tp[tokIdx[b + j]];
        wv[0] = z;
        for (int i = 0; i < I; ++i) {
          double w = (1.0 - pnull) * pri[(size_t)i * J + j] * Tp[tokIdx[b + (uint64_t)(i + 1) * J + j]];
          wv[i + 1] = w;
          z += w;
        }
        if (z <= 0) continue;
        for (int r = 0; r <= I; ++r) Cp[tokIdx[b + (uint64_t)r * J + j]] += (float)(wv[r] / z);
      }
    }
    fill(Z.begin(), Z.end(), 0.0);
    for (size_t idx = 0; idx < NK; ++idx) Z[keySrc[idx]] += Cp[idx];
    for (size_t idx = 0; idx < NK; ++idx) {
      double z = Z[keySrc[idx]];
      Tp[idx] = z > 0 ? (float)(Cp[idx] / z) : 0.f;
    }
    fprintf(stderr, "iter %d done\n", it + 1);
  }

  FILE* fo = fopen(outPath.c_str(), "w");
  if (!fo) { fprintf(stderr, "cannot write\n"); return 1; }
  for (int k = 0; k < N; ++k) {
    int I = soff[k + 1] - soff[k], J = toff[k + 1] - toff[k];
    const uint64_t b = base[k];
    vector<double> pri((size_t)I * J);
    for (int j = 0; j < J; ++j) {
      double zs = 0;
      for (int i = 0; i < I; ++i) {
        double diff = fabs((i + 1.0) / I - (j + 1.0) / J);
        double g = exp(-lambda * diff);
        pri[(size_t)i * J + j] = g;
        zs += g;
      }
      for (int i = 0; i < I; ++i) pri[(size_t)i * J + j] /= zs;
    }
    bool first = true;
    for (int j = 0; j < J; ++j) {
      int bestr = 0;
      double bestv = pnull * Tp[tokIdx[b + j]];
      for (int i = 0; i < I; ++i) {
        double v = (1.0 - pnull) * pri[(size_t)i * J + j] * Tp[tokIdx[b + (uint64_t)(i + 1) * J + j]];
        if (v > bestv) { bestv = v; bestr = i + 1; }
      }
      if (bestr > 0) {
        fprintf(fo, first ? "%d-%d" : " %d-%d", bestr - 1, j);
        first = false;
      }
    }
    fprintf(fo, "\n");
  }
  fclose(fo);
  fprintf(stderr, "wrote %s\n", outPath.c_str());
  return 0;
}
