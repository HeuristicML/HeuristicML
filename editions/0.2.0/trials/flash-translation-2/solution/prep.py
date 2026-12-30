#!/usr/bin/env python3
import sys, os, struct, collections

def read_lines(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.split() for line in f]

def build_vocab(sents):
    cnt = collections.Counter()
    for s in sents:
        cnt.update(s)
    return [w for w,_ in sorted(cnt.items(), key=lambda x:(-x[1], x[0]))]

def write_vocab(path, vocab):
    with open(path, 'w', encoding='utf-8') as f:
        for w in vocab:
            f.write(w+'\n')

def write_ids(path, sents, w2i):
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', len(sents)))
        buf = bytearray()
        for s in sents:
            buf += struct.pack('<I', len(s))
            if s:
                buf += struct.pack('<%dI'%len(s), *[w2i[w] for w in s])
            if len(buf) > 1<<20:
                f.write(buf); buf = bytearray()
        f.write(buf)

def main():
    if len(sys.argv) < 2:
        print('usage: prep.py outdir [--include-dev]', file=sys.stderr); sys.exit(1)
    out = sys.argv[1]
    include_dev = ('--include-dev' in sys.argv[2:])
    os.makedirs(out, exist_ok=True)
    tr_src = read_lines('/data/train/source.de')
    tr_tgt = read_lines('/data/train/reference.en')
    if include_dev and os.path.exists('/data/dev/source.de') and os.path.exists('/data/dev/reference.en'):
        tr_src = tr_src + read_lines('/data/dev/source.de')
        tr_tgt = tr_tgt + read_lines('/data/dev/reference.en')
    svocab = build_vocab(tr_src)
    tvocab = build_vocab(tr_tgt)
    s2i = {w:i for i,w in enumerate(svocab)}
    t2i = {w:i for i,w in enumerate(tvocab)}
    write_vocab(os.path.join(out,'src_vocab.txt'), svocab)
    write_vocab(os.path.join(out,'tgt_vocab.txt'), tvocab)
    write_ids(os.path.join(out,'train.src.ids'), tr_src, s2i)
    write_ids(os.path.join(out,'train.tgt.ids'), tr_tgt, t2i)
    print('[prep] sents=%d src_vocab=%d tgt_vocab=%d include_dev=%d'%(len(tr_src),len(svocab),len(tvocab),1 if include_dev else 0), file=sys.stderr)

if __name__=='__main__':
    main()
