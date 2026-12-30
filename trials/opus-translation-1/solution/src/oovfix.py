"""Rewrites unseen source tokens: same-stem known form, learned decimal-mark conversion. Uses training counts only."""
import sys, os, collections, re
d, sets, suf = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
usestem = len(sys.argv) < 5 or sys.argv[4] != '0'
rd = lambda p: [l.split() for l in open(p, encoding='utf-8').read().split('\n')[:-1]]
S, T = rd(d + '/tr.de'), rd(d + '/tr.en'); c = collections.Counter(w for s in S for w in s)
stem = dict(l.rstrip('\n').split('\t') for l in open(d + '/de.stem', encoding='utf-8'))
best = {}
for w, n in c.items():
    s = stem.get(w, w)
    if w.isalpha() and (s not in best or n > c[best[s]]): best[s] = w
num = re.compile(r'^\d+([.,]\d+)+$'); tr = str.maketrans('.,', ',.')
sw = st = 0
for s, t in zip(S, T):
    ts = set(t)
    for w in s:
        if num.match(w): a, b = w in ts, w.translate(tr) in ts; st += a and not b; sw += b and not a
for n in sets:
    k = tot = nn = 0
    with open(d + '/' + n + suf + '.de', 'w', encoding='utf-8') as g:
        for s in rd(d + '/' + n + '.de'):
            o = []
            for w in s:
                if w not in c:
                    tot += 1
                    if num.match(w) and sw > st: w = w.translate(tr); nn += 1
                    elif usestem and w.isalpha() and len(stem.get(w, w)) >= 4 and stem.get(w, w) in best: w = best[stem.get(w, w)]; k += 1
                o.append(w)
            g.write(' '.join(o) + '\n')
    if os.path.exists(d + '/' + n + '.en'):
        with open(d + '/' + n + suf + '.en', 'w', encoding='utf-8') as g: g.write(open(d + '/' + n + '.en', encoding='utf-8').read())
    sys.stderr.write('%s: unseen %d, same-stem %d, numbers %d (swap %d vs same %d)\n' % (n, tot, k, nn, sw, st))
