#!/usr/bin/env python3
# Creates tuning / evaluation / full-dev / test source files in the work directory.
import argparse, os, random, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--train'); ap.add_argument('--dev'); ap.add_argument('--test'); ap.add_argument('--out')
ap.add_argument('--tune_n', type=int, default=2000); ap.add_argument('--eval_n', type=int, default=1000)
ap.add_argument('--dev_eval', type=int, default=0)
a = ap.parse_args()
def rd(p):
    with open(p, encoding='utf-8') as f:
        return [l.rstrip('\n') for l in f]
def wr(p, lines):
    with open(p, 'w', encoding='utf-8') as f:
        for l in lines:
            f.write(l + '\n')
have_dev = a.dev and os.path.exists(os.path.join(a.dev, 'source.de')) and os.path.exists(os.path.join(a.dev, 'reference.en'))
if have_dev:
    ds, dr = rd(os.path.join(a.dev, 'source.de')), rd(os.path.join(a.dev, 'reference.en'))
    assert len(ds) == len(dr)
    idx = list(range(len(ds)))
    random.Random(12345).shuffle(idx)
    tune_idx = sorted(idx[:a.tune_n])
    eval_idx = sorted(idx[a.tune_n:a.tune_n + a.eval_n]) if a.dev_eval else []
    wr(os.path.join(a.out, 'tune.de'), [ds[i] for i in tune_idx])
    wr(os.path.join(a.out, 'tune.en'), [dr[i] for i in tune_idx])
    if a.dev_eval:
        wr(os.path.join(a.out, 'eval.de'), [ds[i] for i in eval_idx])
        wr(os.path.join(a.out, 'eval.en'), [dr[i] for i in eval_idx])
    wr(os.path.join(a.out, 'devall.de'), ds)
    wr(os.path.join(a.out, 'devall.en'), dr)
print('dev available:', bool(have_dev))
ts = rd(os.path.join(a.test, 'source.de'))
wr(os.path.join(a.out, 'test.de'), ts)
print('test lines:', len(ts))
