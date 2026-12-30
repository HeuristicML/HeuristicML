import numpy as np
from collections import Counter

UNK, BOS, EOS = 0, 1, 2

def read_lines(path):
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return lines

class Vocab:
    def __init__(self, sents, min_count=1, max_size=None, special=True):
        c = Counter()
        for s in sents:
            c.update(s)
        items = [(w, n) for w, n in c.items() if n >= min_count]
        items.sort(key=lambda x: (-x[1], x[0]))
        if max_size is not None:
            items = items[:max_size]
        if special:
            self.toks = ['<unk>', '<s>', '</s>'] + [w for w, _ in items]
        else:
            self.toks = ['<unk>'] + [w for w, _ in items]
        self.index = {w: i for i, w in enumerate(self.toks)}

    def __len__(self):
        return len(self.toks)

    def encode_flat(self, sents):
        ids = []
        lens = np.empty(len(sents), np.int64)
        for i, s in enumerate(sents):
            ids.extend(self.index.get(w, 0) for w in s)
            lens[i] = len(s)
        flat = np.array(ids, np.int32)
        off = np.zeros(len(sents) + 1, np.int64)
        off[1:] = np.cumsum(lens)
        return flat, off

def toks_of(sents):
    return [s.split() for s in sents]
