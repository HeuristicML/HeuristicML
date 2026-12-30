// Diagonal-prior IBM-1 (fast_align style) trained by EM in both directions,
// Viterbi alignments, grow-diag-final-and symmetrization. No gradients.
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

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
};

static void readTok(const string& path, Vocab& V, vector<vector<int>>& out) {
    ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    string line;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vector<int> ids;
        size_t i = 0, n = line.size();
        while (i < n) {
            while (i < n && (line[i] == ' ' || line[i] == '\t')) i++;
            if (i >= n) break;
            size_t j = i;
            while (j < n && line[j] != ' ' && line[j] != '\t') j++;
            ids.push_back(V.get(line.substr(i, j - i)));
            i = j;
        }
        out.push_back(ids);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: align src tgt out [lambda iters threads]\n"); return 1; }
    string srcP = argv[1], tgtP = argv[2], outP = argv[3];
    double lambda = argc > 4 ? atof(argv[4]) : 8.0;
    int iters = argc > 5 ? atoi(argv[5]) : 5;
    int nth = argc > 6 ? atoi(argv[6]) : 4;

    Vocab SV, TV;
    vector<vector<int>> S, T;
    readTok(srcP, SV, S);
    readTok(tgtP, TV, T);
    if (S.size() != T.size()) fprintf(stderr, "warning: size mismatch %zu %zu\n", S.size(), T.size());
    size_t N = min(S.size(), T.size());
    S.resize(N);
    T.resize(N);
    fprintf(stderr, "read %zu sentences, vocab src %zu tgt %zu\n", N, SV.w.size(), TV.w.size());

    vector<u64> off(N + 1, 0);
    for (size_t k = 0; k < N; k++) off[k + 1] = off[k] + (u64)S[k].size() * T[k].size();
    u64 total = off[N];
    int capBits = 1;
    while ((1ULL << capBits) < (u64)(total + total / 3 + 16)) capBits++;
    u64 cap = 1ULL << capBits, mask = cap - 1;
    const u64 EMPTY = ~0ULL;
    vector<u64> keys(cap, EMPTY);
    vector<unsigned> vals(cap);
    vector<int> pairS, pairT;
    vector<int> M(total);
    unsigned nUnique = 0;
    for (size_t k = 0; k < N; k++) {
        size_t In = T[k].size();
        for (size_t p = 0; p < S[k].size(); p++)
            for (size_t q = 0; q < In; q++) {
                u64 key = ((u64)S[k][p] << 32) | (u64)T[k][q];
                u64 slot = mix64(key) & mask;
                while (keys[slot] != EMPTY && keys[slot] != key) slot = (slot + 1) & mask;
                if (keys[slot] == EMPTY) {
                    keys[slot] = key;
                    vals[slot] = nUnique;
                    pairS.push_back(S[k][p]);
                    pairT.push_back(T[k][q]);
                    nUnique++;
                }
                M[off[k] + p * In + q] = (int)vals[slot];
            }
    }
    { vector<u64>().swap(keys); vector<unsigned>().swap(vals); }
    fprintf(stderr, "occurrences %llu unique pairs %u\n", total, nUnique);

    // d=0: emitted = src (de), conditioned on tgt (en). d=1: reversed.
    int Vsz[2] = {(int)SV.w.size(), (int)TV.w.size()};  // Vsz[d] = size of emitted vocab for d... computed below
    int Vemit[2] = {(int)SV.w.size(), (int)TV.w.size()};
    int Vcond[2] = {(int)TV.w.size(), (int)SV.w.size()};
    (void)Vsz;
    vector<float> tab[2];
    vector<float> tN[2];
    double p0[2] = {0.1, 0.1};
    for (int d = 0; d < 2; d++) {
        tab[d].assign(nUnique, 1.0f / Vemit[d]);
        tN[d].assign(Vemit[d], 1.0f / Vemit[d]);
    }
    auto condOf = [&](int d, int idx) { return d == 0 ? pairT[idx] : pairS[idx]; };

    for (int it = 0; it < iters; it++) {
        for (int d = 0; d < 2; d++) {
            int nt = max(1, nth);
            vector<vector<float>> cntT(nt, vector<float>(nUnique, 0.0f));
            vector<vector<double>> cntN(nt, vector<double>(Vemit[d], 0.0));
            vector<double> loglik(nt, 0.0), nullMass(nt, 0.0), tokMass(nt, 0.0);
            auto work = [&](int tid, size_t k0, size_t k1) {
                vector<double> h, wq;
                vector<int> idxs;
                for (size_t k = k0; k < k1; k++) {
                    int Jn = (int)S[k].size(), In = (int)T[k].size();
                    int n = d == 0 ? Jn : In;
                    int m = d == 0 ? In : Jn;
                    if (n == 0) continue;
                    h.assign(max(m, 1), 0.0);
                    wq.assign(max(m, 1), 0.0);
                    idxs.assign(max(m, 1), 0);
                    for (int p = 0; p < n; p++) {
                        int ew = d == 0 ? S[k][p] : T[k][p];
                        double sumh = 0;
                        for (int q = 0; q < m; q++) {
                            h[q] = exp(-lambda * fabs((p + 0.5) / n - (q + 0.5) / m));
                            sumh += h[q];
                            idxs[q] = d == 0 ? M[off[k] + (u64)p * In + q] : M[off[k] + (u64)q * In + p];
                        }
                        double pn = p0[d] * tN[d][ew];
                        double den = pn;
                        double pr = 1.0 - p0[d];
                        for (int q = 0; q < m; q++) {
                            wq[q] = pr * (h[q] / sumh) * tab[d][idxs[q]];
                            den += wq[q];
                        }
                        if (den <= 0) den = 1e-300;
                        loglik[tid] += log(den);
                        double inv = 1.0 / den;
                        for (int q = 0; q < m; q++) cntT[tid][idxs[q]] += (float)(wq[q] * inv);
                        cntN[tid][ew] += pn * inv;
                        nullMass[tid] += pn * inv;
                        tokMass[tid] += 1.0;
                    }
                }
            };
            vector<thread> th;
            size_t chunk = (N + nt - 1) / nt;
            for (int t = 0; t < nt; t++) {
                size_t a = min(N, (size_t)t * chunk), b = min(N, (size_t)(t + 1) * chunk);
                th.emplace_back(work, t, a, b);
            }
            for (auto& x : th) x.join();
            // reduce
            vector<double> denC(Vcond[d], 0.0);
            vector<float> summed(nUnique, 0.0f);
            for (int t = 0; t < nt; t++)
                for (unsigned i = 0; i < nUnique; i++) summed[i] += cntT[t][i];
            for (unsigned i = 0; i < nUnique; i++) denC[condOf(d, i)] += summed[i];
            for (unsigned i = 0; i < nUnique; i++) {
                double dn = denC[condOf(d, i)];
                tab[d][i] = dn > 0 ? (float)(summed[i] / dn) : 1e-12f;
            }
            vector<double> cN(Vemit[d], 0.0);
            double ssum = 0;
            for (int t = 0; t < nt; t++)
                for (int w = 0; w < Vemit[d]; w++) cN[w] += cntN[t][w];
            for (int w = 0; w < Vemit[d]; w++) ssum += cN[w];
            for (int w = 0; w < Vemit[d]; w++) tN[d][w] = ssum > 0 ? (float)(cN[w] / ssum) : 1e-12f;
            double ll = 0, nm = 0, tm = 0;
            for (int t = 0; t < nt; t++) { ll += loglik[t]; nm += nullMass[t]; tm += tokMass[t]; }
            p0[d] = tm > 0 ? min(0.5, max(0.01, nm / tm)) : 0.1;
            fprintf(stderr, "iter %d dir %d loglik %.1f null %.4f\n", it, d, ll, p0[d]);
        }
    }

    // ---- HMM refinement (Vogel-style jumps with NULL state), warm-started from diagonal model ----
    int hiters = argc > 7 ? atoi(argv[7]) : 0;
    const int MAXJ = 30;
    vector<double> jc[2];
    for (int d = 0; d < 2; d++) {
        jc[d].assign(2 * MAXJ + 1, 0.0);
        double z = 0;
        for (int x = -MAXJ; x <= MAXJ; x++) { double v = exp(-0.5 * fabs(x - 1)); jc[d][x + MAXJ] = v; z += v; }
        for (auto& v : jc[d]) v /= z;
    }
    auto clipd = [&](int x) { return max(-MAXJ, min(MAXJ, x)); };
    // forward-backward for one sentence and direction; outputs posteriors
    // gam[p*m+q] posterior of real link (p emitted, q conditioning); nul[p] posterior of NULL;
    // xiAcc callback gets (p, A, q, value) via arrays kept in caller
    struct FB {
        int n = 0, m = 0;
        vector<double> tq, Pm, Bh, Rh, Bb, sc, gam, nul;
    };
    auto runFB = [&](int d, size_t k, FB& F) {
        int Jn = (int)S[k].size(), In = (int)T[k].size();
        int n = d == 0 ? Jn : In, m = d == 0 ? In : Jn;
        F.n = n; F.m = m;
        F.tq.assign((size_t)n * m, 0.0);
        for (int p = 0; p < n; p++)
            for (int q = 0; q < m; q++) {
                int idx = d == 0 ? M[off[k] + (u64)p * In + q] : M[off[k] + (u64)q * In + p];
                F.tq[(size_t)p * m + q] = tab[d][idx];
            }
        F.Pm.assign((size_t)(m + 1) * m, 0.0);
        for (int A = 0; A <= m; A++) {
            double z = 0;
            for (int q = 0; q < m; q++) {
                double v = jc[d][clipd(q - (A - 1)) + MAXJ];
                F.Pm[(size_t)A * m + q] = v;
                z += v;
            }
            for (int q = 0; q < m; q++) F.Pm[(size_t)A * m + q] /= z;
        }
        F.Bh.assign((size_t)n * (m + 1), 0.0);
        F.Rh.assign((size_t)n * m, 0.0);
        F.Bb.assign((size_t)n * (m + 1), 1.0);
        F.sc.assign(n, 1.0);
        vector<double> prevB(m + 1, 0.0), curB(m + 1, 0.0);
        prevB[0] = 1.0;
        double pr = 1.0 - p0[d];
        for (int p = 0; p < n; p++) {
            int ew = d == 0 ? S[k][p] : T[k][p];
            double pn = p0[d] * tN[d][ew];
            for (int q = 0; q < m; q++) {
                double acc = 0;
                for (int A = 0; A <= m; A++) acc += prevB[A] * F.Pm[(size_t)A * m + q];
                F.Rh[(size_t)p * m + q] = pr * acc * F.tq[(size_t)p * m + q];
            }
            double sum = 0;
            for (int A = 0; A <= m; A++) {
                curB[A] = pn * prevB[A] + (A >= 1 ? F.Rh[(size_t)p * m + A - 1] : 0.0);
                sum += curB[A];
            }
            if (sum <= 0) sum = 1e-300;
            F.sc[p] = sum;
            for (int A = 0; A <= m; A++) { curB[A] /= sum; F.Bh[(size_t)p * (m + 1) + A] = curB[A]; }
            for (int q = 0; q < m; q++) F.Rh[(size_t)p * m + q] /= sum;
            swap(prevB, curB);
        }
        for (int p = n - 2; p >= 0; p--) {
            int ew1 = d == 0 ? S[k][p + 1] : T[k][p + 1];
            double pn1 = p0[d] * tN[d][ew1];
            for (int A = 0; A <= m; A++) {
                double acc = pn1 * F.Bb[(size_t)(p + 1) * (m + 1) + A];
                for (int q = 0; q < m; q++)
                    acc += pr * F.Pm[(size_t)A * m + q] * F.tq[(size_t)(p + 1) * m + q] * F.Bb[(size_t)(p + 1) * (m + 1) + q + 1];
                F.Bb[(size_t)p * (m + 1) + A] = acc / F.sc[p + 1];
            }
        }
        F.gam.assign((size_t)n * m, 0.0);
        F.nul.assign(n, 0.0);
        for (int p = 0; p < n; p++) {
            int ew = d == 0 ? S[k][p] : T[k][p];
            double pn = p0[d] * tN[d][ew];
            for (int q = 0; q < m; q++) F.gam[(size_t)p * m + q] = F.Rh[(size_t)p * m + q] * F.Bb[(size_t)p * (m + 1) + q + 1];
            // null posterior: pn * prevBhat[A] / sc[p] * Bb[p][A]
            double nv = 0;
            for (int A = 0; A <= m; A++) {
                double pb = p == 0 ? (A == 0 ? 1.0 : 0.0) : F.Bh[(size_t)(p - 1) * (m + 1) + A];
                nv += pn * pb / F.sc[p] * F.Bb[(size_t)p * (m + 1) + A];
            }
            F.nul[p] = nv;
        }
    };
    for (int it = 0; it < hiters; it++) {
        for (int d = 0; d < 2; d++) {
            int nt = max(1, nth);
            vector<vector<float>> cntT(nt, vector<float>(nUnique, 0.0f));
            vector<vector<double>> cntN(nt, vector<double>(Vemit[d], 0.0));
            vector<vector<double>> cntJ(nt, vector<double>(2 * MAXJ + 1, 0.0));
            vector<double> nullMass(nt, 0.0), tokMass(nt, 0.0), sumErr(nt, 0.0);
            auto work = [&](int tid, size_t k0, size_t k1) {
                FB F;
                for (size_t k = k0; k < k1; k++) {
                    int n = d == 0 ? (int)S[k].size() : (int)T[k].size();
                    int m = d == 0 ? (int)T[k].size() : (int)S[k].size();
                    if (n == 0) continue;
                    runFB(d, k, F);
                    double pr = 1.0 - p0[d];
                    for (int p = 0; p < n; p++) {
                        int ew = d == 0 ? S[k][p] : T[k][p];
                        double pn = p0[d] * tN[d][ew];
                        double tot = F.nul[p];
                        for (int q = 0; q < m; q++) {
                            double g = F.gam[(size_t)p * m + q];
                            tot += g;
                            int idx = d == 0 ? M[off[k] + (u64)p * (T[k].size()) + q] : M[off[k] + (u64)q * (T[k].size()) + p];
                            cntT[tid][idx] += (float)g;
                        }
                        sumErr[tid] += fabs(tot - 1.0);
                        cntN[tid][ew] += F.nul[p];
                        nullMass[tid] += F.nul[p];
                        tokMass[tid] += 1.0;
                        // expected jumps
                        for (int A = 0; A <= m; A++) {
                            double pb = p == 0 ? (A == 0 ? 1.0 : 0.0) : F.Bh[(size_t)(p - 1) * (m + 1) + A];
                            if (pb == 0) continue;
                            for (int q = 0; q < m; q++) {
                                double xi = pb * pr * F.Pm[(size_t)A * m + q] * F.tq[(size_t)p * m + q] *
                                            F.Bb[(size_t)p * (m + 1) + q + 1] / F.sc[p];
                                cntJ[tid][clipd(q - (A - 1)) + MAXJ] += xi;
                            }
                        }
                        (void)pn;
                    }
                }
            };
            vector<thread> th;
            size_t chunk = (N + nt - 1) / nt;
            for (int t = 0; t < nt; t++) {
                size_t a = min(N, (size_t)t * chunk), b = min(N, (size_t)(t + 1) * chunk);
                th.emplace_back(work, t, a, b);
            }
            for (auto& x : th) x.join();
            vector<double> denC(Vcond[d], 0.0);
            vector<float> summed(nUnique, 0.0f);
            for (int t = 0; t < nt; t++)
                for (unsigned i = 0; i < nUnique; i++) summed[i] += cntT[t][i];
            for (unsigned i = 0; i < nUnique; i++) denC[condOf(d, i)] += summed[i];
            for (unsigned i = 0; i < nUnique; i++) {
                double dn = denC[condOf(d, i)];
                tab[d][i] = dn > 0 ? (float)(summed[i] / dn) : 1e-12f;
            }
            vector<double> cN(Vemit[d], 0.0);
            double ssum = 0;
            for (int t = 0; t < nt; t++)
                for (int w = 0; w < Vemit[d]; w++) cN[w] += cntN[t][w];
            for (int w = 0; w < Vemit[d]; w++) ssum += cN[w];
            for (int w = 0; w < Vemit[d]; w++) tN[d][w] = ssum > 0 ? (float)(cN[w] / ssum) : 1e-12f;
            vector<double> cJ(2 * MAXJ + 1, 0.0);
            double jsum = 0;
            for (int t = 0; t < nt; t++)
                for (int x = 0; x <= 2 * MAXJ; x++) cJ[x] += cntJ[t][x];
            for (int x = 0; x <= 2 * MAXJ; x++) jsum += cJ[x];
            for (int x = 0; x <= 2 * MAXJ; x++) jc[d][x] = jsum > 0 ? cJ[x] / jsum : jc[d][x];
            double nm = 0, tm = 0, se = 0;
            for (int t = 0; t < nt; t++) { nm += nullMass[t]; tm += tokMass[t]; se += sumErr[t]; }
            p0[d] = tm > 0 ? min(0.5, max(0.01, nm / tm)) : 0.1;
            fprintf(stderr, "hmm iter %d dir %d null %.4f posterior-sum-err %.6f\n", it, d, p0[d], tm > 0 ? se / tm : 0.0);
        }
    }

    // Viterbi alignments per direction
    vector<vector<pair<int, int>>> A(N), B(N);
    auto viterbi = [&](int d, size_t k, vector<pair<int, int>>& out) {
        int Jn = (int)S[k].size(), In = (int)T[k].size();
        int n = d == 0 ? Jn : In;
        int m = d == 0 ? In : Jn;
        for (int p = 0; p < n; p++) {
            int ew = d == 0 ? S[k][p] : T[k][p];
            double sumh = 0;
            vector<double> h(m);
            for (int q = 0; q < m; q++) { h[q] = exp(-lambda * fabs((p + 0.5) / n - (q + 0.5) / m)); sumh += h[q]; }
            double best = p0[d] * tN[d][ew];
            int bq = -1;
            for (int q = 0; q < m; q++) {
                int idx = d == 0 ? M[off[k] + (u64)p * In + q] : M[off[k] + (u64)q * In + p];
                double sc = (1.0 - p0[d]) * (h[q] / sumh) * tab[d][idx];
                if (sc > best) { best = sc; bq = q; }
            }
            if (bq >= 0) out.push_back(d == 0 ? make_pair(p, bq) : make_pair(bq, p));
        }
    };
    if (hiters > 0) {
        // posterior decoding with HMM
        auto postDecode = [&](int d, size_t k, vector<pair<int, int>>& out) {
            FB F;
            int n = d == 0 ? (int)S[k].size() : (int)T[k].size();
            int m = d == 0 ? (int)T[k].size() : (int)S[k].size();
            if (n == 0) return;
            runFB(d, k, F);
            for (int p = 0; p < n; p++) {
                int bq = -1;
                double best = F.nul[p];
                for (int q = 0; q < m; q++)
                    if (F.gam[(size_t)p * m + q] > best) { best = F.gam[(size_t)p * m + q]; bq = q; }
                if (bq >= 0) out.push_back(d == 0 ? make_pair(p, bq) : make_pair(bq, p));
            }
        };
        vector<thread> th2;
        int nt2 = max(1, nth);
        size_t chunk2 = (N + nt2 - 1) / nt2;
        for (int t = 0; t < nt2; t++) {
            th2.emplace_back([&, t]() {
                size_t a = min(N, (size_t)t * chunk2), b = min(N, (size_t)(t + 1) * chunk2);
                for (size_t k = a; k < b; k++) { postDecode(0, k, A[k]); postDecode(1, k, B[k]); }
            });
        }
        for (auto& x : th2) x.join();
    } else {
        for (size_t k = 0; k < N; k++) { viterbi(0, k, A[k]); viterbi(1, k, B[k]); }
    }

    // grow-diag-final-and
    FILE* fo = fopen(outP.c_str(), "w");
    if (!fo) { fprintf(stderr, "cannot write %s\n", outP.c_str()); return 1; }
    u64 npts = 0;
    for (size_t k = 0; k < N; k++) {
        int J = (int)S[k].size(), I = (int)T[k].size();
        vector<char> a((size_t)J * I, 0), b((size_t)J * I, 0), al((size_t)J * I, 0);
        vector<int> rc(J, 0), cc(I, 0);
        for (auto& pr : A[k]) a[(size_t)pr.first * I + pr.second] = 1;
        for (auto& pr : B[k]) b[(size_t)pr.first * I + pr.second] = 1;
        for (int s = 0; s < J; s++)
            for (int t = 0; t < I; t++)
                if (a[(size_t)s * I + t] && b[(size_t)s * I + t]) { al[(size_t)s * I + t] = 1; rc[s]++; cc[t]++; }
        bool added = true;
        while (added) {
            added = false;
            for (int s = 0; s < J; s++)
                for (int t = 0; t < I; t++) {
                    if (!al[(size_t)s * I + t]) continue;
                    for (int ds = -1; ds <= 1; ds++)
                        for (int dt = -1; dt <= 1; dt++) {
                            if (!ds && !dt) continue;
                            int ns = s + ds, nt = t + dt;
                            if (ns < 0 || nt < 0 || ns >= J || nt >= I) continue;
                            size_t ix = (size_t)ns * I + nt;
                            if (!(a[ix] || b[ix]) || al[ix]) continue;
                            if (rc[ns] == 0 || cc[nt] == 0) {
                                al[ix] = 1; rc[ns]++; cc[nt]++; added = true;
                            }
                        }
                }
        }
        for (int pass = 0; pass < 2; pass++) {
            vector<char>& src = pass == 0 ? a : b;
            for (int s = 0; s < J; s++)
                for (int t = 0; t < I; t++) {
                    size_t ix = (size_t)s * I + t;
                    if (src[ix] && !al[ix] && rc[s] == 0 && cc[t] == 0) { al[ix] = 1; rc[s]++; cc[t]++; }
                }
        }
        bool first = true;
        for (int s = 0; s < J; s++)
            for (int t = 0; t < I; t++)
                if (al[(size_t)s * I + t]) {
                    fprintf(fo, first ? "%d-%d" : " %d-%d", s, t);
                    first = false;
                    npts++;
                }
        fprintf(fo, "\n");
    }
    fclose(fo);
    fprintf(stderr, "wrote %zu alignments, %llu points\n", N, npts);
    return 0;
}
