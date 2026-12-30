#!/usr/bin/env python3
"""Frequency-based German compound splitting (Koehn & Knight style, counts from training text only).
usage: split.py COUNT_SRC_FILE IN1 OUT1 [IN2 OUT2 ...]"""
import sys, math
from collections import Counter

FILLERS = ['', 's', 'es', 'n', 'en', 'e']

class Splitter:
    def __init__(self, counts, rare=3, minpart=5, minlen=3):
        self.c = counts
        self.rare = rare
        self.minpart = minpart
        self.minlen = minlen
        self.cache = {}

    def split(self, w):
        if w in self.cache:
            return self.cache[w]
        res = [w]
        cw = self.c.get(w, 0)
        if cw <= self.rare and len(w) >= 2 * self.minlen:
            best, bscore = None, 0.0
            for k in range(self.minlen, len(w) - self.minlen + 1):
                a = w[:k]
                ca = self.c.get(a, 0)
                if ca < self.minpart:
                    continue
                rest = w[k:]
                for f in FILLERS:
                    if f and not rest.startswith(f):
                        continue
                    b = rest[len(f):]
                    if len(b) < self.minlen:
                        continue
                    cb = self.c.get(b, 0)
                    if cb < self.minpart:
                        continue
                    score = min(ca, cb)
                    if score > bscore:
                        bscore, best = score, (a, f, b)
            if best is not None:
                a, f, b = best
                res = [a] + ([f] if f else []) + [b]
                # filler strings are not words by themselves; keep only the real parts
                res = [a, b]
        self.cache[w] = res
        return res

def main():
    count_file = sys.argv[1]
    cnt = Counter()
    with open(count_file, encoding='utf-8') as fh:
        for line in fh:
            cnt.update(line.split())
    sp = Splitter(cnt)
    args = sys.argv[2:]
    tot = nsplit = ntok = 0
    for i in range(0, len(args), 2):
        with open(args[i], encoding='utf-8') as fin, open(args[i + 1], 'w', encoding='utf-8') as fout:
            for line in fin:
                out = []
                for w in line.split():
                    ntok += 1
                    parts = sp.split(w)
                    if len(parts) > 1:
                        nsplit += 1
                    out.extend(parts)
                fout.write(' '.join(out) + '\n')
    sys.stderr.write('split: tokens %d, split tokens %d (%.2f%%)\n' % (ntok, nsplit, 100.0 * nsplit / max(1, ntok)))

if __name__ == '__main__':
    main()
