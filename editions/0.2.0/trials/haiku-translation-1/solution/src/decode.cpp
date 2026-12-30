// Phrase-based stack decoder with modified Kneser-Ney n-gram LM, derivative-free weight search.
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef unsigned int u32;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static const u64 BASE = 0x100000001b3ULL * 2654435761ULL + 12345ULL;
static inline u64 gtok(int id) { return mix64((u64)id + 7); }
static inline u64 hashSeq(const int* a, int n) {
    u64 h = 0;
    for (int i = 0; i < n; i++) h = h * BASE + gtok(a[i]);
    return h;
}
static const int BOS = 0, EOS = 1, UNK = 2;

struct Vocab {
    unordered_map<string, int> m;
    vector<string> w;
    Vocab() { get("<s>"); get("</s>"); get("<unk>"); }
    int get(const string& s) {
        auto it = m.find(s);
        if (it != m.end()) return it->second;
        int id = (int)w.size();
        m.emplace(s, id);
        w.push_back(s);
        return id;
    }
};
static Vocab TV;

static vector<string> splitws(const string& line) {
    vector<string> out;
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t')) i++;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t') j++;
        out.push_back(line.substr(i, j - i));
        i = j;
    }
    return out;
}
static vector<vector<string>> readLines(const string& path) {
    vector<vector<string>> out;
    ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    string line;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(splitws(line));
    }
    return out;
}

// ---------------- Flat open-addressing map for LM tables ----------------
template <class V>
struct FlatMap {
    vector<u64> keys;
    vector<V> vals;
    u64 mask = 0;
    void build(const unordered_map<u64, V>& m) {
        size_t cap = 1;
        while (cap < 2 * m.size() + 16) cap <<= 1;
        keys.assign(cap, 0);
        vals.assign(cap, V());
        mask = cap - 1;
        for (auto& kv : m) {
            u64 k = kv.first ? kv.first : 1;
            u64 i = mix64(k) & mask;
            while (keys[i]) i = (i + 1) & mask;
            keys[i] = k;
            vals[i] = kv.second;
        }
    }
    inline const V* find(u64 k) const {
        if (!k) k = 1;
        u64 i = mix64(k) & mask;
        while (true) {
            u64 kk = keys[i];
            if (kk == k) return &vals[i];
            if (kk == 0) return nullptr;
            i = (i + 1) & mask;
        }
    }
};

// ---------------- Language model: interpolated modified Kneser-Ney ----------------
struct Ent { u32 raw = 0, cont = 0; u64 prefH = 0; bool bos = false; };
struct CtxSt { u32 sumA = 0, n1 = 0, n2 = 0, n3 = 0; };

struct LM {
    int N = 5;
    vector<unordered_map<u64, u32>> G;    // G[n]: adjusted counts of n-grams (build only)
    vector<unordered_map<u64, CtxSt>> C;  // C[k]: stats of contexts of length k (build only)
    vector<FlatMap<u32>> Gf;
    vector<FlatMap<CtxSt>> Cf;
    double Dd[8][3];
    double Vsize = 1;

    double disc(int n, u32 c) const { return c == 1 ? Dd[n][0] : (c == 2 ? Dd[n][1] : Dd[n][2]); }

    void build(const vector<vector<int>>& sents, int order) {
        N = order;
        vector<unordered_map<u64, Ent>> E(N + 1);
        vector<int> s;
        for (auto& s0 : sents) {
            s.clear();
            s.push_back(BOS);
            s.insert(s.end(), s0.begin(), s0.end());
            s.push_back(EOS);
            int L = (int)s.size();
            for (int n = 1; n <= N; n++) {
                for (int p = 0; p + n <= L; p++) {
                    const int* g = &s[p];
                    u64 h = hashSeq(g, n);
                    auto it = E[n].find(h);
                    if (it == E[n].end()) {
                        Ent e;
                        e.prefH = hashSeq(g, n - 1);
                        e.bos = (g[0] == BOS);
                        it = E[n].emplace(h, e).first;
                        if (n >= 2) {
                            u64 sh = hashSeq(g + 1, n - 1);
                            auto jt = E[n - 1].find(sh);
                            if (jt == E[n - 1].end()) {
                                Ent e2;
                                e2.prefH = hashSeq(g + 1, n - 2);
                                e2.bos = (g[1] == BOS);
                                jt = E[n - 1].emplace(sh, e2).first;
                            }
                            jt->second.cont++;
                        }
                    }
                    it->second.raw++;
                }
            }
        }
        Vsize = (double)E[1].size() + 1.0;
        G.assign(N + 1, {});
        C.assign(N, {});
        for (int n = 1; n <= N; n++) {
            u32 cc[5] = {0, 0, 0, 0, 0};
            for (auto& kv : E[n]) {
                const Ent& e = kv.second;
                u32 a = (n == N || e.bos) ? e.raw : e.cont;
                if (a == 0) continue;
                G[n][kv.first] = a;
                if (a <= 4) cc[a]++;
            }
            double n1 = cc[1], n2 = cc[2], n3 = cc[3], n4 = cc[4];
            double Y = (n1 + 2 * n2) > 0 ? n1 / (n1 + 2 * n2) : 0.5;
            double D1 = n1 > 0 && n2 > 0 ? 1 - 2 * Y * n2 / n1 : 0.5;
            double D2 = n2 > 0 && n3 > 0 ? 2 - 3 * Y * n3 / n2 : 1.0;
            double D3 = n3 > 0 && n4 > 0 ? 3 - 4 * Y * n4 / n3 : 1.5;
            D1 = min(max(D1, 0.05), 0.95);
            D2 = min(max(D2, 0.05), 1.95);
            D3 = min(max(D3, 0.05), 2.95);
            Dd[n][0] = D1;
            Dd[n][1] = D2;
            Dd[n][2] = D3;
            for (auto& kv : E[n]) {
                const Ent& e = kv.second;
                u32 a = (n == N || e.bos) ? e.raw : e.cont;
                if (a == 0) continue;
                CtxSt& cs = C[n - 1][e.prefH];
                cs.sumA += a;
                if (a == 1) cs.n1++;
                else if (a == 2) cs.n2++;
                else cs.n3++;
            }
        }
        Gf.assign(N + 1, {});
        Cf.assign(N, {});
        for (int n = 1; n <= N; n++) Gf[n].build(G[n]);
        for (int k = 0; k < N; k++) Cf[k].build(C[k]);
        G.clear();
        C.clear();
        G.shrink_to_fit();
        C.shrink_to_fit();
    }

    // probability of token w after history h[0..hl)
    double prob(const int* h, int hl, int w) const {
        double p;
        {
            const CtxSt* cp0 = Cf[0].find(0);
            u32 c = 0;
            const u32* g = Gf[1].find(gtok(w));
            if (g) c = *g;
            if (!cp0) {
                p = 1.0 / Vsize;
            } else {
                const CtxSt& cs = *cp0;
                double D = c ? disc(1, c) : 0.0;
                double gam = (Dd[1][0] * cs.n1 + Dd[1][1] * cs.n2 + Dd[1][2] * cs.n3) / cs.sumA;
                p = (c ? (c - D) / cs.sumA : 0.0) + gam / Vsize;
            }
        }
        int maxk = min(hl, N - 1);
        u64 ch = 0, pk = 1;  // ch = hash of suffix of length k, pk = BASE^k
        for (int k = 1; k <= maxk; k++) {
            int tok = h[hl - k];
            ch += gtok(tok) * pk;
            pk *= BASE;
            const CtxSt* cit = Cf[k].find(ch);
            if (!cit) break;
            const CtxSt& cs = *cit;
            u64 gh = ch * BASE + gtok(w);
            u32 c = 0;
            const u32* g = Gf[k + 1].find(gh);
            if (g) c = *g;
            double D = c ? disc(k + 1, c) : 0.0;
            double gam = (Dd[k + 1][0] * cs.n1 + Dd[k + 1][1] * cs.n2 + Dd[k + 1][2] * cs.n3) / cs.sumA;
            p = (c ? (c - D) / cs.sumA : 0.0) + gam * p;
        }
        return p;
    }
};

// ---------------- Phrase table ----------------
struct Opt {
    int tOff, tLen;
    float f[4];
    float lo[3];
    float lc;
    float uni;  // unigram LM log prob sum
    bool unk;
};

struct Model {
    vector<Opt> opts;
    vector<int> tpool;
    unordered_map<string, vector<int>> srcIndex;
    LM lm;
    vector<double> optBase;
};

static void loadPhrases(const string& path, Model& M) {
    ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    string line;
    long nl = 0;
    while (getline(in, line)) {
        nl++;
        size_t p1 = line.find(" ||| ");
        if (p1 == string::npos) continue;
        size_t p2 = line.find(" ||| ", p1 + 5);
        if (p2 == string::npos) continue;
        string src = line.substr(0, p1);
        string tgt = line.substr(p1 + 5, p2 - (p1 + 5));
        const char* fs = line.c_str() + p2 + 5;
        Opt o;
        o.f[0] = (float)strtod(fs, (char**)&fs);
        o.f[1] = (float)strtod(fs, (char**)&fs);
        o.f[2] = (float)strtod(fs, (char**)&fs);
        o.f[3] = (float)strtod(fs, (char**)&fs);
        o.lo[0] = o.lo[1] = o.lo[2] = (float)log(1.0 / 3.0);
        for (int q = 0; q < 3; q++) {
            char* endp = nullptr;
            double v = strtod(fs, &endp);
            if (endp == fs) break;
            o.lo[q] = (float)v;
            fs = endp;
        }
        o.lc = 0;
        {
            char* endp = nullptr;
            double v = strtod(fs, &endp);
            if (endp != fs) { o.lc = (float)v; fs = endp; }
        }
        o.unk = false;
        o.tOff = (int)M.tpool.size();
        for (auto& t : splitws(tgt)) M.tpool.push_back(TV.get(t));
        o.tLen = (int)M.tpool.size() - o.tOff;
        if (o.tLen == 0) continue;
        M.opts.push_back(o);
        M.srcIndex[src].push_back((int)M.opts.size() - 1);
    }
    fprintf(stderr, "phrase table: %ld lines, %zu options, %zu source keys\n", nl, M.opts.size(), M.srcIndex.size());
}

static void addUnknown(Model& M, const vector<vector<string>>& inputs) {
    long nu = 0;
    for (auto& sent : inputs)
        for (auto& w : sent) {
            if (M.srcIndex.count(w)) continue;
            Opt o;
            o.f[0] = o.f[1] = o.f[2] = o.f[3] = 0;
            o.lo[0] = o.lo[1] = o.lo[2] = (float)log(1.0 / 3.0);
            o.lc = 0;
            o.unk = true;
            o.tOff = (int)M.tpool.size();
            M.tpool.push_back(TV.get(w));
            o.tLen = 1;
            M.opts.push_back(o);
            M.srcIndex[w].push_back((int)M.opts.size() - 1);
            nu++;
        }
    fprintf(stderr, "unknown-copy options added: %ld\n", nu);
}

static void finalizeUni(Model& M) {
    for (auto& o : M.opts) {
        double s = 0;
        for (int k = 0; k < o.tLen; k++) s += log(max(1e-30, M.lm.prob(nullptr, 0, M.tpool[o.tOff + k])));
        o.uni = (float)s;
    }
}

// ---------------- Decoder ----------------
struct Params {
    int beam = 50;
    int dist = 6;
    int maxSpan = 7;
    int topM = 10;
    double thr = 1e9;
};

struct Hyp {
    u64 cov[8];
    float score, fut;
    int st[6];
    int nst;
    int lastEnd;
    int prevStart;
    int nCov;
    int prev;
    int opt;
};

struct CacheVal { u64 key; float score; int st[6]; int nst; };
static const int CACHE_BITS = 20;

static inline bool covered(const u64* cov, int i) { return (cov[i >> 6] >> (i & 63)) & 1ULL; }

class Decoder {
public:
    const Model& M;
    const vector<double>& W;
    Params P;
    vector<CacheVal> cache;
    vector<Hyp> arena;
    vector<vector<Hyp>> pend;
    vector<unordered_map<u64, int>> pendMap;

    Decoder(const Model& m, const vector<double>& w, const Params& p) : M(m), W(w), P(p) {
        cache.assign((size_t)1 << CACHE_BITS, CacheVal());
    }

    void lmExtend(const int* st, int nst, int oi, float& score, int* outSt, int& outN) {
        u64 key = hashSeq(st, nst) * 1000003ULL + (u64)oi * 0x9E3779B97F4A7C15ULL;
        if (!key) key = 1;
        size_t cidx = (size_t)(mix64(key) >> (64 - CACHE_BITS));
        CacheVal& ce = cache[cidx];
        if (ce.key == key) {
            score = ce.score;
            outN = ce.nst;
            memcpy(outSt, ce.st, sizeof(int) * 6);
            return;
        }
        const Opt& o = M.opts[oi];
        int hist[64];
        int hl = nst;
        for (int i = 0; i < nst; i++) hist[i] = st[i];
        double lp = 0;
        for (int k = 0; k < o.tLen; k++) {
            int t = M.tpool[o.tOff + k];
            lp += log(max(1e-30, M.lm.prob(hist, hl, t)));
            hist[hl++] = t;
        }
        int keep = min(hl, M.lm.N - 1);
        int ns[6];
        for (int i = 0; i < keep; i++) ns[i] = hist[hl - keep + i];
        ce.key = key;
        ce.score = (float)lp;
        ce.nst = keep;
        memcpy(ce.st, ns, sizeof(int) * 6);
        score = ce.score;
        outN = keep;
        memcpy(outSt, ns, sizeof(int) * 6);
    }

    string run(const vector<string>& toks) {
        int J = (int)toks.size();
        if (J == 0) return "";
        if (J > 500) {
            string s;
            for (int i = 0; i < J; i++) { if (i) s += ' '; s += toks[i]; }
            return s;
        }
        int S = J + 1;
        vector<vector<int>> spanOpts((size_t)S * S);
        for (int a = 0; a < J; a++) {
            string key;
            for (int b = a + 1; b <= J && b <= a + P.maxSpan; b++) {
                if (b - 1 > a) key += ' ';
                key += toks[b - 1];
                auto it = M.srcIndex.find(key);
                if (it == M.srcIndex.end()) continue;
                vector<int> lst = it->second;
                if ((int)lst.size() > P.topM) {
                    partial_sort(lst.begin(), lst.begin() + P.topM, lst.end(),
                                 [&](int x, int y) { return M.optBase[x] > M.optBase[y]; });
                    lst.resize(P.topM);
                }
                spanOpts[(size_t)a * S + b] = lst;
            }
        }
        // future cost table
        vector<double> F((size_t)S * S, -1e30);
        for (int len = 1; len <= J; len++)
            for (int a = 0; a + len <= J; a++) {
                int b = a + len;
                double best = -1e30;
                for (int oi : spanOpts[(size_t)a * S + b]) best = max(best, M.optBase[oi] + W[6] * M.opts[oi].uni);
                for (int m = a + 1; m < b; m++) best = max(best, F[(size_t)a * S + m] + F[(size_t)m * S + b]);
                F[(size_t)a * S + b] = best;
            }
        auto futureOf = [&](const u64* cov) {
            double s = 0;
            int i = 0;
            while (i < J) {
                if (covered(cov, i)) { i++; continue; }
                int e = i;
                while (e < J && !covered(cov, e)) e++;
                s += F[(size_t)i * S + e];
                i = e;
            }
            return s;
        };
        pend.assign(J + 1, {});
        pendMap.assign(J + 1, {});
        arena.clear();
        Hyp h0;
        memset(&h0, 0, sizeof(h0));
        h0.score = 0;
        h0.st[0] = BOS;
        h0.nst = 1;
        h0.lastEnd = 0;
        h0.prevStart = 0;
        h0.nCov = 0;
        h0.prev = -1;
        h0.opt = -1;
        h0.fut = (float)F[0 * S + J];
        arena.push_back(h0);
        vector<int> kept = {0};
        for (int k = 0; k < J; k++) {
            if (k > 0) {
                kept.clear();
                auto& Pd = pend[k];
                if (Pd.empty()) continue;
                sort(Pd.begin(), Pd.end(), [](const Hyp& a, const Hyp& b) { return a.score + a.fut > b.score + b.fut; });
                double top = Pd[0].score + Pd[0].fut;
                int lim = min((int)Pd.size(), P.beam);
                for (int i = 0; i < lim; i++) {
                    if (Pd[i].score + Pd[i].fut < top - P.thr) break;
                    arena.push_back(Pd[i]);
                    kept.push_back((int)arena.size() - 1);
                }
                vector<Hyp>().swap(Pd);
                pendMap[k].clear();
            }
            for (int hi : kept) {
                Hyp H = arena[hi];
                int u = 0;
                while (u < J && covered(H.cov, u)) u++;
                for (int a = u; a < J && a <= u + P.dist; a++) {
                    if (covered(H.cov, a)) continue;
                    for (int b = a + 1; b <= J && b <= a + P.maxSpan; b++) {
                        if (covered(H.cov, b - 1)) break;
                        const vector<int>& lst = spanOpts[(size_t)a * S + b];
                        if (lst.empty()) continue;
                        float dist = (float)fabs((double)a - H.lastEnd);
                        int ori = (a == H.lastEnd) ? 0 : (b == H.prevStart ? 1 : 2);
                        for (int oi : lst) {
                            float lmv;
                            int nst_arr[6];
                            int nn;
                            lmExtend(H.st, H.nst, oi, lmv, nst_arr, nn);
                            Hyp nh;
                            memcpy(nh.cov, H.cov, sizeof(nh.cov));
                            for (int x = a; x < b; x++) nh.cov[x >> 6] |= 1ULL << (x & 63);
                            nh.score = (float)(H.score + M.optBase[oi] + W[6] * lmv + W[7] * dist + W[9] * M.opts[oi].lo[ori]);
                            nh.fut = (float)futureOf(nh.cov);
                            memcpy(nh.st, nst_arr, sizeof(nst_arr));
                            nh.nst = nn;
                            nh.lastEnd = b;
                            nh.prevStart = a;
                            nh.nCov = H.nCov + (b - a);
                            nh.prev = hi;
                            nh.opt = oi;
                            int stk = nh.nCov;
                            u64 key = 0;
                            for (int c = 0; c < 8; c++) key = key * 1000003ULL + mix64(nh.cov[c] + c);
                            key = key * 1000003ULL + mix64(hashSeq(nh.st, nh.nst));
                            key = key * 1000003ULL + (u64)b;
                            key = key * 1000003ULL + (u64)a;
                            auto& mp = pendMap[stk];
                            auto it = mp.find(key);
                            if (it != mp.end()) {
                                Hyp& old = pend[stk][it->second];
                                if (nh.score > old.score) { old = nh; }
                            } else {
                                pend[stk].push_back(nh);
                                mp.emplace(key, (int)pend[stk].size() - 1);
                            }
                        }
                    }
                }
            }
        }
        // final stack
        double bestv = -1e300;
        int bestIdx = -1;
        Hyp bestH;
        for (auto& c : pend[J]) {
            double lp = log(max(1e-30, M.lm.prob(c.st, c.nst, EOS)));
            double v = c.score + W[6] * lp;
            if (v > bestv) { bestv = v; bestH = c; bestIdx = 1; }
        }
        if (bestIdx < 0) {
            string s;
            for (int i = 0; i < J; i++) { if (i) s += ' '; s += toks[i]; }
            return s;
        }
        // backtrack
        vector<int> optsSeq;
        int cur = -1;
        arena.push_back(bestH);
        cur = (int)arena.size() - 1;
        while (arena[cur].opt >= 0) {
            optsSeq.push_back(arena[cur].opt);
            cur = arena[cur].prev;
        }
        reverse(optsSeq.begin(), optsSeq.end());
        string out;
        for (int oi : optsSeq) {
            const Opt& o = M.opts[oi];
            for (int k = 0; k < o.tLen; k++) {
                if (!out.empty()) out += ' ';
                out += TV.w[M.tpool[o.tOff + k]];
            }
        }
        return out;
    }
};

static void computeBase(Model& M, const vector<double>& W) {
    M.optBase.resize(M.opts.size());
    for (size_t i = 0; i < M.opts.size(); i++) {
        const Opt& o = M.opts[i];
        double b = W[0] * o.f[0] + W[1] * o.f[1] + W[2] * o.f[2] + W[3] * o.f[3] + W[4] + W[5] * o.tLen + W[10] * o.lc;
        if (o.unk) b += W[8];
        M.optBase[i] = b;
    }
}

static vector<string> translateAll(const Model& M, const vector<double>& W, const vector<vector<string>>& inputs,
                                   const Params& P, int threads) {
    vector<string> out(inputs.size());
    atomic<size_t> next(0);
    auto worker = [&]() {
        Decoder dec(M, W, P);
        size_t i;
        while ((i = next++) < inputs.size()) out[i] = dec.run(inputs[i]);
    };
    vector<thread> th;
    for (int t = 0; t < max(1, threads); t++) th.emplace_back(worker);
    for (auto& x : th) x.join();
    for (size_t i = 0; i < inputs.size(); i++) {
        if (out[i].empty()) {
            string s;
            for (auto& w : inputs[i]) { if (!s.empty()) s += ' '; s += w; }
            out[i] = s.empty() ? string(".") : s;
        }
    }
    return out;
}

// corpus BLEU (lowercased inputs assumed), sacrebleu-style without smoothing
static double corpusBleu(const vector<string>& hyp, const vector<vector<string>>& ref) {
    double match[5] = {0, 0, 0, 0, 0}, total[5] = {0, 0, 0, 0, 0};
    double hl = 0, rl = 0;
    for (size_t i = 0; i < hyp.size() && i < ref.size(); i++) {
        vector<string> h = splitws(hyp[i]);
        const vector<string>& r = ref[i];
        hl += h.size();
        rl += r.size();
        for (int n = 1; n <= 4; n++) {
            if ((int)h.size() < n) continue;
            map<vector<string>, int> rc;
            for (int j = 0; j + n <= (int)r.size(); j++) rc[vector<string>(r.begin() + j, r.begin() + j + n)]++;
            map<vector<string>, int> hc;
            for (int j = 0; j + n <= (int)h.size(); j++) hc[vector<string>(h.begin() + j, h.begin() + j + n)]++;
            for (auto& kv : hc) {
                auto it = rc.find(kv.first);
                if (it != rc.end()) match[n] += min(kv.second, it->second);
            }
            total[n] += (double)h.size() - n + 1;
        }
    }
    if (hl == 0) return 0;
    double logp = 0;
    for (int n = 1; n <= 4; n++) {
        if (match[n] <= 0 || total[n] <= 0) return 0;
        logp += log(match[n] / total[n]) / 4.0;
    }
    double bp = hl >= rl ? 1.0 : exp(1.0 - rl / hl);
    return 100.0 * bp * exp(logp);
}

static vector<double> parseW(const string& s) {
    vector<double> w;
    stringstream ss(s);
    string tok;
    while (getline(ss, tok, ',')) w.push_back(atof(tok.c_str()));
    while (w.size() < 11) w.push_back(0.0);
    return w;
}
static string fmtW(const vector<double>& w) {
    string s;
    char buf[64];
    for (size_t i = 0; i < w.size(); i++) {
        snprintf(buf, sizeof(buf), "%s%.4f", i ? "," : "", w[i]);
        s += buf;
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: decode translate|tune --phrase P --lm L ...\n"); return 1; }
    string mode = argv[1];
    map<string, string> A;
    for (int i = 2; i + 1 < argc; i += 2) A[argv[i] + 2] = argv[i + 1];
    auto get = [&](const string& k, const string& d) { return A.count(k) ? A[k] : d; };
    Params P;
    P.beam = atoi(get("beam", "200").c_str());
    P.dist = atoi(get("dist", "4").c_str());
    P.maxSpan = atoi(get("span", "7").c_str());
    P.topM = atoi(get("topm", "10").c_str());
    P.thr = atof(get("thr", "1e9").c_str());
    int threads = atoi(get("threads", "4").c_str());
    int order = atoi(get("order", "5").c_str());
    vector<double> W = parseW(get("weights", "0.25,0.35,0.35,0.15,0,0.9,0.5,-0.2,-1,0.3,0"));

    Model M;
    auto lmSents = [&]() {
        vector<vector<int>> sents;
        string lmPath = get("lm", "");
        ifstream in(lmPath);
        string line;
        while (getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            vector<int> ids;
            for (auto& t : splitws(line)) ids.push_back(TV.get(t));
            sents.push_back(ids);
        }
        return sents;
    };
    vector<vector<string>> inputs;
    if (mode == "tune") inputs = readLines(get("tune_in", ""));
    else inputs = readLines(get("in", ""));
    loadPhrases(get("phrase", ""), M);
    addUnknown(M, inputs);
    {
        auto sents = lmSents();
        M.lm.build(sents, order);
        fprintf(stderr, "LM built: %zu sentences, order %d\n", sents.size(), order);
    }
    finalizeUni(M);

    if (mode == "translate") {
        computeBase(M, W);
        auto out = translateAll(M, W, inputs, P, threads);
        FILE* fo = fopen(get("out", "/dev/stdout").c_str(), "w");
        for (auto& s : out) fprintf(fo, "%s\n", s.c_str());
        fclose(fo);
        return 0;
    }
    if (mode == "tune") {
        auto refs = readLines(get("tune_ref", ""));
        int iters = atoi(get("iters", "3").c_str());
        int maxEvals = atoi(get("evals", "80").c_str());
        vector<double> step = parseW(get("steps", "0.1,0.1,0.1,0.1,0.2,0.2,0.1,0.1,0.5,0.1,0.1"));
        int evals = 0;
        auto evalW = [&](const vector<double>& w) {
            computeBase(M, w);
            vector<double> wcopy = w;
            auto out = translateAll(M, wcopy, inputs, P, threads);
            evals++;
            double b = corpusBleu(out, refs);
            fprintf(stderr, "eval %d bleu %.3f w=%s\n", evals, b, fmtW(w).c_str());
            return b;
        };
        double best = evalW(W);
        for (int it = 0; it < iters && evals < maxEvals; it++) {
            bool improved = false;
            for (int d = 0; d < 11 && evals < maxEvals; d++) {
                if (step[d] == 0) continue;
                for (int dir = -1; dir <= 1; dir += 2) {
                    for (int mv = 0; mv < 3 && evals < maxEvals; mv++) {
                        vector<double> cand = W;
                        cand[d] += dir * step[d];
                        double v = evalW(cand);
                        if (v > best + 1e-9) { best = v; W = cand; improved = true; }
                        else break;
                    }
                }
            }
            if (!improved) for (auto& s : step) s *= 0.5;
            fprintf(stderr, "iter %d best %.3f w=%s\n", it, best, fmtW(W).c_str());
        }
        printf("%s\n", fmtW(W).c_str());
        fprintf(stderr, "final bleu %.3f\n", best);
        return 0;
    }
    if (mode == "bleu") {
        auto hyps = readLines(get("hyp", ""));
        vector<string> hs;
        for (auto& h : hyps) { string s; for (auto& t : h) { if (!s.empty()) s += ' '; s += t; } hs.push_back(s); }
        auto refs = readLines(get("tune_ref", ""));
        printf("%.3f\n", corpusBleu(hs, refs));
        return 0;
    }
    return 1;
}
