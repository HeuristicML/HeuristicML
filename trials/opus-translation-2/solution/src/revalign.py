# Alignment of the right-to-left corpora
import sys
al, de, en, out = sys.argv[1:5]
with open(out, 'w') as o:
    for a, d, e in zip(open(al), open(de, encoding='utf-8'), open(en, encoding='utf-8')):
        J = len(d.split()); I = len(e.split()); p = sorted(tuple(map(int, x.split('-'))) for x in a.split())[::-1]
        o.write(' '.join('%d-%d' % (J - 1 - j, I - 1 - i) for j, i in p) + '\n')
