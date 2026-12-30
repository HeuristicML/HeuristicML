"""Corpus preparation: data-driven German compound splitting, stems for word alignment."""
import sys, os, collections, math, re
from nltk.stem.snowball import SnowballStemmer
from nltk.stem.cistem import Cistem

def rd(p):
    with open(p, encoding='utf-8', errors='replace', newline='\n') as f:
        L = f.read().split('\n')
    if L and L[-1] == '': L.pop()
    return [l.split() for l in L]

class Splitter:
    """Frequency based splitting (geometric mean of part counts) with learned linking elements."""
    def __init__(self, cnt, minlen=4, minpart=3, minsplit=8, maxcount=10**9, bias=1.0, fillers=None):
        self.cnt, self.minlen, self.minpart, self.minsplit, self.maxcount, self.bias = cnt, minlen, minpart, minsplit, maxcount, bias
        self.alpha = re.compile(r'^[^\W\d_]+$')
        self.known = {w: c for w, c in cnt.items() if c >= minpart and len(w) >= minlen and self.alpha.match(w)}
        self.fillers = fillers if fillers is not None else self.learn()
        self.cache = {}
    def learn(self):
        # linking strings (<=2 letters) that join two known words markedly often, relative to the empty string
        c = collections.Counter()
        for w in self.cnt:
            if len(w) < 2 * self.minlen + 1 or not self.alpha.match(w): continue
            for i in range(self.minlen, len(w) - self.minlen + 1):
                if w[:i] in self.known:
                    for k in range(0, 3):
                        if len(w) - i - k >= self.minlen and w[i + k:] in self.known: c[w[i:i + k]] += 1
        tot = c['']
        f = [x for x, n in c.most_common(12) if n > 0.04 * tot]
        sys.stderr.write('linking elements: %d learned\n' % (len(f) - 1))
        return f
    def split(self, w):
        if w in self.cache: return self.cache[w]
        r = [w]
        c0 = self.cnt.get(w, 0)
        if len(w) >= self.minsplit and c0 <= self.maxcount and self.alpha.match(w):
            n = len(w)
            # best[i][k]: best sum of log counts for the prefix of length i using k parts
            best = [dict() for _ in range(n + 1)]
            best[0][0] = (0.0, None)
            for i in range(0, n - self.minlen + 1):
                if not best[i]: continue
                for j in range(i + self.minlen, n + 1):
                    p = w[i:j]
                    c = self.known.get(p, 0)
                    if j == n and i == 0: continue
                    if not c: continue
                    for f in self.fillers:
                        e = j + len(f)
                        if e > n or w[j:e] != f or (f and e == n): continue
                        for k, (s, _) in best[i].items():
                            if k >= 4: continue
                            v = s + math.log(c)
                            if k + 1 not in best[e] or best[e][k + 1][0] < v: best[e][k + 1] = (v, (i, k, p))
            top, tk = math.log(c0) if c0 else -1e-9, None
            for k, (s, _) in best[n].items():
                if k >= 2 and s / k > top * self.bias: top, tk = s / k / self.bias, k
            if tk:
                r = []; i, k = n, tk
                while k: _, (pi, pk, p) = best[i][k]; r.append(p); i, k = pi, pk
                r.reverse()
        self.cache[w] = r
        return r

def main():
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--train', default='/data/train'); a.add_argument('--dev', default='/data/dev'); a.add_argument('--test', default='')
    a.add_argument('--out', default='/work/w'); a.add_argument('--holdout', default=''); a.add_argument('--adddev', type=int, default=0)
    a.add_argument('--split', type=int, default=1); a.add_argument('--minlen', type=int, default=4); a.add_argument('--minpart', type=int, default=3); a.add_argument('--bias', type=float, default=1.0)
    o = a.parse_args()
    S, T = rd(o.train + '/source.de'), rd(o.train + '/reference.en')
    D, DR = rd(o.dev + '/source.de'), rd(o.dev + '/reference.en')
    X = rd(o.test + '/source.de') if o.test else []
    os.makedirs(o.out, exist_ok=True)
    sets = {}
    if o.holdout:
        drop = set()
        for h in o.holdout.split(','):
            nm, b, e = h.split(':'); b, e = int(b), int(e); drop.update(range(b, e)); sets[nm] = (S[b:e], T[b:e])
        S = [s for i, s in enumerate(S) if i not in drop]; T = [s for i, s in enumerate(T) if i not in drop]
    if o.adddev: S, T = S + D, T + DR
    sets['dev'] = (D, DR)
    if X: sets['test'] = (X, None)
    keep = [i for i in range(len(S)) if S[i] and T[i]]
    S = [S[i] for i in keep]; T = [T[i] for i in keep]
    cnt = collections.Counter(w for s in S for w in s)
    sp = Splitter(cnt, o.minlen, o.minpart, bias=o.bias)
    f = sp.split if o.split else (lambda w: [w])
    cis = Cistem(); en = SnowballStemmer('english'); cd, ce = {}, {}
    def sd(w):
        if w not in cd: cd[w] = cis.stem(w) if w.isalpha() else w
        return cd[w] or w
    def se(w):
        if w not in ce: ce[w] = en.stem(w) if w.isalpha() else w
        return ce[w] or w
    def wr(n, d):
        with open(o.out + '/' + n, 'w', encoding='utf-8') as g:
            for s in d: g.write(' '.join(s) + '\n')
    S2 = [[p for w in s for p in f(w)] for s in S]
    wr('tr.de', S2); wr('tr.en', T); wr('tr.de.st', [[sd(w) for w in s] for s in S2]); wr('tr.en.st', [[se(w) for w in s] for s in T])
    c2 = collections.Counter(w for s in S2 for w in s)
    sys.stderr.write('train %d  types %d -> %d stems %d tokens %d -> %d\n' % (len(S), len(cnt), len(c2), len(set(cd.values())), sum(cnt.values()), sum(c2.values())))
    for n, (d, r) in sets.items():
        d2 = [[p for w in s for p in f(w)] for s in d]; wr(n + '.de', d2)
        if r is not None: wr(n + '.en', r)
        k = [w for s in d2 for w in s]; k0 = [w for s in d for w in s]
        sys.stderr.write('%s lines %d oov %.4f -> %.4f\n' % (n, len(d), sum(w not in cnt for w in k0) / max(1, len(k0)), sum(w not in c2 for w in k) / max(1, len(k))))
    # surface -> stem map for backing off
    with open(o.out + '/de.stem', 'w', encoding='utf-8') as g:
        for w in set(c2) | set(w for n, (d, r) in sets.items() for s in d for x in s for w in f(x)): g.write(w + '\t' + sd(w) + '\n')
if __name__ == '__main__': main()
