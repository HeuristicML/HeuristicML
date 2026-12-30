// Consistent phrase-pair extraction restricted to source n-grams that occur in the
// inputs to be translated. Produces Moses-style features:
// log p(f|e), log lex(f|e), log p(e|f), log lex(e|f).
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static const u64 BASE = 0x100000001b3ULL * 2654435761ULL + 12345ULL;
static inline u64 gtok(int id) { return mix64((u64)id + 7); }

struct Vocab {
    unordered_map<string, int> m;
    vector<string> w;
    int get(const string& s) {
        auto it = m.find(s);
        if (it != m.end()) return it->second;
        int id = (int)w.size();
        m.emplace(s, id);
        w.push_back(s);
        return id;
    }
    int find(const string& s) const {
        auto it = m.find(s);
        return it == m.end() ? -1 : it->second;
    }
};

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

static void readTok(const string& path, Vocab& V, vector<vector<int>>& out) {
    ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    string line;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vector<int> ids;
        for (auto& t : splitws(line)) ids.push_back(V.get(t));
        out.push_back(ids);
    }
}

struct PairAgg { uint32_t cnt; double sumFE; double sumEF; uint32_t oc[3]; };

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: extract src tgt align filter out [maxS maxT topK]\n"); return 1; }
    string srcP = argv[1], tgtP = argv[2], alP = argv[3], filtP = argv[4], outP = argv[5];
    int maxS = argc > 6 ? atoi(argv[6]) : 7;
    int maxT = argc > 7 ? atoi(argv[7]) : 7;
    int topK = argc > 8 ? atoi(argv[8]) : 20;
    double alpha = argc > 9 ? atof(argv[9]) : 0.0;

    Vocab SV, TV;
    vector<vector<int>> S, T;
    readTok(srcP, SV, S);
    readTok(tgtP, TV, T);
    size_t N = min(S.size(), T.size());
    S.resize(N);
    T.resize(N);

    // alignments: "s-t s-t ..."
    vector<vector<pair<int, int>>> AL(N);
    {
        ifstream in(alP);
        string line;
        size_t k = 0;
        while (k < N && getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            for (auto& tok : splitws(line)) {
                size_t dash = tok.find('-');
                if (dash == string::npos) continue;
                int s = atoi(tok.substr(0, dash).c_str());
                int t = atoi(tok.substr(dash + 1).c_str());
                AL[k].push_back({s, t});
            }
            k++;
        }
    }
    fprintf(stderr, "read %zu sentences\n", N);

    // corpus-level statistics for lexical weights
    unordered_map<u64, int> alignCnt;
    alignCnt.reserve(1 << 22);
    vector<double> occS(SV.w.size(), 0), occT(TV.w.size(), 0), unalS(SV.w.size(), 0), unalT(TV.w.size(), 0);
    double totUnalS = 0, totUnalT = 0;
    for (size_t k = 0; k < N; k++) {
        int J = (int)S[k].size(), I = (int)T[k].size();
        vector<int> dS(J, 0), dT(I, 0);
        for (int s : S[k]) occS[s]++;
        for (int t : T[k]) occT[t]++;
        for (auto& pr : AL[k]) {
            if (pr.first < 0 || pr.first >= J || pr.second < 0 || pr.second >= I) continue;
            dS[pr.first]++;
            dT[pr.second]++;
            alignCnt[((u64)S[k][pr.first] << 32) | (u64)T[k][pr.second]]++;
        }
        for (int j = 0; j < J; j++) if (!dS[j]) { unalS[S[k][j]]++; totUnalS++; }
        for (int i = 0; i < I; i++) if (!dT[i]) { unalT[T[k][i]]++; totUnalT++; }
    }
    fprintf(stderr, "align types %zu\n", alignCnt.size());

    // filter: source n-grams of the inputs
    unordered_set<u64> filt;
    {
        ifstream in(filtP);
        string line;
        long nl = 0;
        vector<u64> pw(maxS + 2, 1);
        for (int i = 1; i < (int)pw.size(); i++) pw[i] = pw[i - 1] * BASE;
        while (getline(in, line)) {
            nl++;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            vector<int> ids;
            for (auto& tkn : splitws(line)) ids.push_back(SV.find(tkn));
            int L = (int)ids.size();
            for (int a = 0; a < L; a++) {
                u64 h = 0;
                bool bad = false;
                for (int b = a; b < L && b < a + maxS; b++) {
                    if (ids[b] < 0) { bad = true; }
                    if (bad) break;
                    h = h * BASE + gtok(ids[b]);
                    filt.insert(h);
                }
            }
        }
        fprintf(stderr, "filter lines %ld ngrams %zu\n", nl, filt.size());
    }

    // phrase enumeration
    unordered_map<string, int> dummy;
    vector<string> srcStr, tgtStr;
    vector<u64> tgtHash;
    unordered_map<u64, int> srcIdOf, tgtIdOf;
    unordered_map<u64, PairAgg> pairs;
    pairs.reserve(1 << 22);
    vector<u64> allT;
    allT.reserve(size_t(N) * 60);

    vector<u64> pw(max(maxS, maxT) + 2, 1);
    for (size_t i = 1; i < pw.size(); i++) pw[i] = pw[i - 1] * BASE;

    vector<vector<int>> alignS, alignT;
    vector<u64> Ps, Pt;
    vector<int> L1, R1;
    u64 nfilt = 0;
    for (size_t k = 0; k < N; k++) {
        int J = (int)S[k].size(), I = (int)T[k].size();
        if (J == 0 || I == 0 || AL[k].empty()) continue;
        alignS.assign(J, {});
        alignT.assign(I, {});
        for (auto& pr : AL[k]) {
            if (pr.first < 0 || pr.first >= J || pr.second < 0 || pr.second >= I) continue;
            alignS[pr.first].push_back(pr.second);
            alignT[pr.second].push_back(pr.first);
        }
        Ps.assign(J + 1, 0);
        for (int j = 0; j < J; j++) Ps[j + 1] = Ps[j] * BASE + gtok(S[k][j]);
        Pt.assign(I + 1, 0);
        for (int i = 0; i < I; i++) Pt[i + 1] = Pt[i] * BASE + gtok(T[k][i]);

        for (int j1 = 0; j1 < J; j1++) {
            for (int j2 = j1 + 1; j2 <= J && j2 <= j1 + maxS; j2++) {
                int i1 = INT_MAX, i2 = -1;
                for (int j = j1; j < j2; j++)
                    for (int t : alignS[j]) { i1 = min(i1, t); i2 = max(i2, t); }
                if (i2 < 0) continue;
                bool ok = true;
                for (int t = i1; t <= i2 && ok; t++)
                    for (int s : alignT[t])
                        if (s < j1 || s >= j2) { ok = false; break; }
                if (!ok) continue;
                if (i2 - i1 + 1 > maxT) continue;
                u64 srcH = Ps[j2] - Ps[j1] * pw[j2 - j1];
                bool isF = filt.count(srcH) > 0;
                L1.clear();
                R1.clear();
                L1.push_back(i1);
                for (int a = i1; a - 1 >= 0 && alignT[a - 1].empty() && (i2 - (a - 1) + 1) <= maxT; a--) L1.push_back(a - 1);
                R1.push_back(i2);
                for (int b = i2; b + 1 < I && alignT[b + 1].empty() && ((b + 1) - i1 + 1) <= maxT; b++) R1.push_back(b + 1);
                int srcId = -1;
                for (int k1 : L1)
                    for (int k2 : R1) {
                        if (k2 - k1 + 1 > maxT) continue;
                        u64 tgtH = Pt[k2 + 1] - Pt[k1] * pw[k2 + 1 - k1];
                        allT.push_back(tgtH);
                        if (!isF) continue;
                        if (srcId < 0) {
                            auto it = srcIdOf.find(srcH);
                            if (it == srcIdOf.end()) {
                                string s;
                                for (int j = j1; j < j2; j++) {
                                    if (j > j1) s += ' ';
                                    s += SV.w[S[k][j]];
                                }
                                srcId = (int)srcStr.size();
                                srcStr.push_back(s);
                                srcIdOf.emplace(srcH, srcId);
                            } else srcId = it->second;
                        }
                        int tgtId;
                        auto itT = tgtIdOf.find(tgtH);
                        if (itT == tgtIdOf.end()) {
                            string s;
                            for (int i = k1; i <= k2; i++) {
                                if (i > k1) s += ' ';
                                s += TV.w[T[k][i]];
                            }
                            tgtId = (int)tgtStr.size();
                            tgtStr.push_back(s);
                            tgtHash.push_back(tgtH);
                            tgtIdOf.emplace(tgtH, tgtId);
                        } else tgtId = itT->second;
                        // lexical weights for this occurrence
                        double lfe = 0, lef = 0;
                        for (int j = j1; j < j2; j++) {
                            double sum = 0;
                            int c = 0;
                            for (int i : alignS[j]) {
                                if (i < k1 || i > k2) continue;
                                auto ac = alignCnt.find(((u64)S[k][j] << 32) | (u64)T[k][i]);
                                double cnt = ac == alignCnt.end() ? 0.0 : ac->second;
                                sum += cnt / max(1.0, occT[T[k][i]]);
                                c++;
                            }
                            double v = c ? sum / c : (unalS[S[k][j]] + 0.5) / (totUnalS + 1.0);
                            lfe += log(max(v, 1e-12));
                        }
                        for (int i = k1; i <= k2; i++) {
                            double sum = 0;
                            int c = 0;
                            for (int j : alignT[i]) {
                                if (j < j1 || j >= j2) continue;
                                auto ac = alignCnt.find(((u64)S[k][j] << 32) | (u64)T[k][i]);
                                double cnt = ac == alignCnt.end() ? 0.0 : ac->second;
                                sum += cnt / max(1.0, occS[S[k][j]]);
                                c++;
                            }
                            double v = c ? sum / c : (unalT[T[k][i]] + 0.5) / (totUnalT + 1.0);
                            lef += log(max(v, 1e-12));
                        }
                        u64 key = ((u64)srcId << 32) | (u64)tgtId;
                        PairAgg& pa = pairs[key];
                        if (pa.cnt == 0) { pa.sumFE = 0; pa.sumEF = 0; pa.oc[0] = pa.oc[1] = pa.oc[2] = 0; }
                        {
                            auto has = [&](int jj, int ii) {
                                if (jj < 0 || jj >= J || ii < 0 || ii >= I) return false;
                                for (int x : alignS[jj]) if (x == ii) return true;
                                return false;
                            };
                            int o;
                            if (has(j1 - 1, k1 - 1)) o = 0;
                            else if (has(j2, k1 - 1)) o = 1;
                            else o = 2;
                            pa.oc[o]++;
                        }
                        pa.cnt++;
                        pa.sumFE += lfe;
                        pa.sumEF += lef;
                        nfilt++;
                    }
            }
        }
    }
    fprintf(stderr, "all consistent pairs %zu, filtered occurrences %llu, phrase pairs %zu, src phrases %zu\n",
            allT.size(), nfilt, pairs.size(), srcStr.size());

    // target counts over all consistent pairs
    sort(allT.begin(), allT.end());
    vector<u64> uh;
    vector<uint32_t> uc;
    for (size_t i = 0; i < allT.size();) {
        size_t j = i;
        while (j < allT.size() && allT[j] == allT[i]) j++;
        uh.push_back(allT[i]);
        uc.push_back((uint32_t)(j - i));
        i = j;
    }
    { vector<u64>().swap(allT); }
    auto ctCount = [&](u64 h) -> double {
        auto it = lower_bound(uh.begin(), uh.end(), h);
        if (it == uh.end() || *it != h) return 1.0;
        return (double)uc[it - uh.begin()];
    };

    vector<vector<tuple<double, u64, PairAgg>>> ent(srcStr.size());
    for (auto& kv : pairs) {
        int sid = (int)(kv.first >> 32);
        int tid = (int)(kv.first & 0xffffffffULL);
        ent[sid].push_back(make_tuple(0.0, (u64)tid, kv.second));
    }
    auto pairs_cnt_of = [&](size_t sid, int tid) -> double {
        for (auto& e : ent[sid])
            if ((int)get<1>(e) == tid) return (double)get<2>(e).cnt;
        return 1.0;
    };
    FILE* fo = fopen(outP.c_str(), "w");
    if (!fo) { fprintf(stderr, "cannot write\n"); return 1; }
    u64 nlines = 0;
    for (size_t sid = 0; sid < srcStr.size(); sid++) {
        auto& E = ent[sid];
        if (E.empty()) continue;
        double csrc = 0;
        for (auto& e : E) csrc += get<2>(e).cnt;
        vector<tuple<double, int, double, double, double, double, array<double, 3>>> rows;
        for (auto& e : E) {
            int tid = (int)get<1>(e);
            const PairAgg& pa = get<2>(e);
            double ct = ctCount(tgtHash[tid]);
            double pef = log(pa.cnt / (csrc + alpha));
            double pfe = log(min(1.0, (double)pa.cnt / (ct + alpha)));
            double lef = pa.sumEF / pa.cnt;
            double lfe = pa.sumFE / pa.cnt;
            array<double, 3> lo;
            for (int o = 0; o < 3; o++) lo[o] = log((pa.oc[o] + 0.5) / (pa.cnt + 1.5));
            rows.push_back(make_tuple(pef, tid, pfe, lfe, pef, lef, lo));
        }
        sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return get<0>(a) > get<0>(b); });
        int kept = 0;
        for (auto& r : rows) {
            if (kept >= topK) break;
            int tid = get<1>(r);
            double lcnt = log((double)pairs_cnt_of(sid, tid));
            fprintf(fo, "%s ||| %s ||| %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n", srcStr[sid].c_str(), tgtStr[tid].c_str(),
                    get<2>(r), get<3>(r), get<4>(r), get<5>(r), get<6>(r)[0], get<6>(r)[1], get<6>(r)[2], lcnt);
            kept++;
            nlines++;
        }
    }
    fclose(fo);
    fprintf(stderr, "wrote %llu phrase table lines\n", nlines);
    return 0;
}
