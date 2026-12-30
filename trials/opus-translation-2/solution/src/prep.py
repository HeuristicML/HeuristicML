# Data preparation: compound splitting (corpus frequencies only), stems for alignment, OOV back-off.
import sys, collections, math
from nltk.stem.cistem import Cistem
from nltk.stem.snowball import SnowballStemmer
def rd(p): return [l.rstrip('\n').split() for l in open(p, encoding='utf-8', errors='replace', newline='\n')]
def wr(p, c):
    with open(p, 'w', encoding='utf-8') as f:
        for s in c: f.write(' '.join(s) + '\n')
out, tr_de, tr_en = sys.argv[1:4]
inputs = [a.split('=') for a in sys.argv[4:]]
MINLEN = 4; MINF = 3
de, en = rd(tr_de), rd(tr_en)
fr = collections.Counter(w for s in de for w in s)
FILL = ['s', 'es', 'n', 'en', 'er', 'e']
def pf(x):
    if len(x) < MINLEN or not x.isalpha(): return 0
    f = fr.get(x, 0)
    return f if f >= MINF else 0
memo = {}
def parts(x, depth):
    """best (sum log freq, n, parts) covering x fully"""
    key = (x, depth)
    if key in memo: return memo[key]
    best = None
    f = pf(x)
    if f: best = (math.log(f), 1, (x,))
    if depth > 0:
        for i in range(MINLEN, len(x) - MINLEN + 1):
            h, t = x[:i], x[i:]
            c = []
            f = pf(h)
            if f: c.append((math.log(f), h))
            f = pf(h + 'e')
            if f: c.append((math.log(f), h + 'e'))
            for fl in FILL:
                if h.endswith(fl):
                    f = pf(h[:-len(fl)])
                    if f: c.append((math.log(f), h[:-len(fl)]))
            if not c: continue
            r = parts(t, depth - 1)
            if r is None: continue
            b = max(c)
            cand = (b[0] + r[0], 1 + r[1], (b[1],) + r[2])
            if best is None or cand[0] / cand[1] > best[0] / best[1]: best = cand
    memo[key] = best
    return best
cache = {}
def split(w):
    if w in cache: return cache[w]
    r = [w]; own = fr.get(w, 0)
    if '-' in w and len(w) > 3 and w[0].isalnum() and w[-1].isalnum():
        ps = [p for p in w.split('-') if p]
        g = [fr.get(p, 0) for p in ps]
        if len(ps) > 1 and min(g) > 0 and math.exp(sum(map(math.log, g)) / len(g)) > own * 2: r = [q for p in ps for q in split(p)]
        elif own == 0 and len(ps) > 1: r = [q for p in ps for q in split(p)]
    elif len(w) >= 2 * MINLEN and w.isalpha():
        b = parts(w, 3)
        if b and b[1] > 1 and math.exp(b[0] / b[1]) > own: r = list(b[2])
    cache[w] = r
    return r
de2 = [[q for w in s for q in split(w)] for s in de]
fr2 = collections.Counter(w for s in de2 for w in s)
cs = Cistem(case_insensitive=True); es = SnowballStemmer('english')
sm = {}
def dstem(w):
    if w not in sm: sm[w] = cs.stem(w) if w.isalpha() and len(w) > 3 else w
    return sm[w]
em = {}
def estem(w):
    if w not in em: em[w] = es.stem(w) if w.isalpha() and len(w) > 3 else w
    return em[w]
bystem = {}
for w, c in fr2.items():
    if w.isalpha() and len(w) > 4:
        k = dstem(w)
        if k not in bystem or c > fr2[bystem[k]]: bystem[k] = w
n = [0, 0, 0]
def head(h):
    c = [(f, h) for f in [fr.get(h, 0)] if f >= (100 if len(h) == 3 else 3)]
    if len(h) >= 4:
        c += [(fr[x], x) for x in [h + 'e'] + [h[:-len(k)] for k in FILL if h.endswith(k) and len(h) - len(k) >= 4] if fr.get(x, 0) >= 3]
    if c:
        f, x = max(c); return math.log(f), 1, (x,)
    return parts(h, 2) if len(h) >= 8 else None
def split2(w):  # looser compound analysis for unknown words: inflected last part may be matched through its stem
    if not w.isalpha() or len(w) < 8: return None
    best = None
    for i in range(3, len(w) - 3):
        t = w[i:]
        if fr.get(t, 0) >= 3: tw = t
        elif len(t) >= 5: tw = bystem.get(dstem(t))
        else: tw = None
        if not tw: continue
        h = head(w[:i])
        if h is None: continue
        g = (h[0] + math.log(max(fr2[tw], 1))) / (h[1] + 1)
        if best is None or g > best[0]: best = (g, [q for p in h[2] + (tw,) for q in split(p)])
    return [q for q in best[1]] if best else None
def fix(w):
    if w in fr2: return [w]
    n[0] += 1
    if w.isalpha() and len(w) > 4:
        k = dstem(w)
        if k in bystem: n[1] += 1; return [bystem[k]]
    r = split2(w)
    if r: n[1] += 1; return r
    n[2] += 1
    return [w]
sfr = collections.Counter(dstem(w) for s in de2 for w in s)
ustem = {}
for w, c in fr.items():
    if w.isalpha() and len(w) > 4:
        k = dstem(w)
        if k not in ustem or c > fr[ustem[k]]: ustem[k] = w
def fixu(w):  # unsplit variant: stem back-off, then compound parts
    if w in fr: return [w]
    if w.isalpha() and len(w) > 4 and dstem(w) in ustem: return [ustem[dstem(w)]]
    p = split(w)
    if len(p) == 1 and '-' not in w: p = split2(w) or p
    return [ustem.get(dstem(q), q) if q not in fr else q for q in p]
wr(out + '/train.b.de', de2); wr(out + '/train.en', en); wr(out + '/train.u.de', de)
wr(out + '/train.s.de', [[dstem(w) for w in s] for s in de2]); wr(out + '/train.us.de', [[dstem(w) for w in s] for s in de]); wr(out + '/train.s.en', [[estem(w) for w in s] for s in en])
wr(out + '/train.v.de', [s[::-1] for s in de2]); wr(out + '/train.v.en', [s[::-1] for s in en])
vd = dict.fromkeys(w for s in de2 for w in s)
for s in de:
    for w in s: vd.setdefault(w)
for w in sfr: vd.setdefault(w)
for name, p in inputs:
    raw = rd(p)
    c = [[x for w in s for q in split(w) for x in fix(q)] for s in raw]
    cu = [[q for w in s for q in fixu(w)] for s in raw]
    cst = [[dstem(w) if dstem(w) in sfr else w for w in s] for s in c]
    wr(out + '/map.' + name, [['%d:%d' % (sum(len(fix(q)) for q in split(w)), len(fixu(w))) for w in s] for s in raw])
    for v, x in (('b', c), ('u', cu), ('s', cst), ('v', [s[::-1] for s in c])):
        wr(out + '/' + name + '.' + v + '.de', x)
        for s in x:
            for w in s: vd.setdefault(w)
open(out + '/vocab.de', 'w', encoding='utf-8').write('\n'.join(vd) + '\n')
open(out + '/vocab.en', 'w', encoding='utf-8').write('\n'.join(dict.fromkeys(w for s in en for w in s)) + '\n')
print('de tokens', sum(map(len, de)), '->', sum(map(len, de2)), 'types', len(fr), '->', len(fr2), 'oov', n[0], 'stem-mapped', n[1], 'left', n[2])
