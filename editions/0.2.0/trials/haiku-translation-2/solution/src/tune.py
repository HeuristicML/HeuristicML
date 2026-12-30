#!/usr/bin/env python3
"""MERT-style tuning of log-linear weights with derivative-free discrete search.
Drives a persistent decoder (serve mode), pools n-best lists across iterations and
maximises corpus BLEU over the pooled candidates by coordinate grid search."""
import sys, os, math, subprocess, time, argparse
from collections import Counter
import numpy as np

NF = 9

def log(msg):
    sys.stderr.write(time.strftime('%H:%M:%S ') + msg + '\n')
    sys.stderr.flush()

class Pool:
    def __init__(self, refs):
        self.refs = refs
        self.refcnt = []
        for r in refs:
            self.refcnt.append([Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1)) for n in range(1, 5)])
        self.reflen = np.array([len(r) for r in refs], dtype=np.float64)
        self.keys = [set() for _ in refs]
        self.feats = [[] for _ in refs]
        self.stats = [[] for _ in refs]

    def stats_of(self, toks, s):
        hl = len(toks)
        m, t = [], []
        for n in range(1, 5):
            c = Counter(tuple(toks[i:i + n]) for i in range(hl - n + 1))
            rc = self.refcnt[s][n - 1]
            m.append(sum(min(v, rc.get(g, 0)) for g, v in c.items()))
            t.append(max(hl - n + 1, 0))
        return [hl] + m + t

    def add_nbest(self, path):
        added = 0
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                parts = line.rstrip('\n').split(' ||| ')
                if len(parts) < 3:
                    continue
                s = int(parts[0])
                text = parts[1]
                f = [float(x) for x in parts[2].split()]
                if len(f) != NF:
                    continue
                if text in self.keys[s]:
                    continue
                self.keys[s].add(text)
                self.feats[s].append(f)
                self.stats[s].append(self.stats_of(text.split(' '), s))
                added += 1
        return added

    def arrays(self):
        S = len(self.refs)
        C = max(len(x) for x in self.feats)
        F = np.zeros((S, C, NF))
        T = np.zeros((S, C, 9))
        M = np.zeros((S, C), dtype=bool)
        for s in range(S):
            n = len(self.feats[s])
            if n == 0:
                continue
            F[s, :n] = np.array(self.feats[s])
            T[s, :n] = np.array(self.stats[s], dtype=np.float64)
            M[s, :n] = True
        return F, T, M

def bleu_from_tot(tot, reflen):
    hl = tot[0]
    m = tot[1:5]
    t = tot[5:9]
    if hl <= 0 or min(m) <= 0:
        return 0.0
    logp = sum(math.log(m[k] / t[k]) for k in range(4)) / 4.0
    bp = 1.0 if hl > reflen else math.exp(1.0 - reflen / hl)
    return 100.0 * bp * math.exp(logp)

def select(F, T, M, w):
    sc = F @ w
    sc = np.where(M, sc, -np.inf)
    idx = np.argmax(sc, axis=1)
    rows = np.arange(F.shape[0])
    return T[rows, idx]

def optimize(F, T, M, reflen, w0, rng, rounds=10, log_every=True):
    reflen_tot = reflen.sum()
    def score(w):
        tot = select(F, T, M, w).sum(axis=0)
        return bleu_from_tot(tot, reflen_tot)
    w = np.array(w0, dtype=np.float64)
    best = score(w)
    steps = np.full(NF, 0.3)
    for r in range(rounds):
        improved = False
        for d in rng.permutation(NF):
            base = w[d]
            cands = base + steps[d] * np.linspace(-1, 1, 25)
            bv, bval = best, base
            for v in cands:
                w2 = w.copy(); w2[d] = v
                sc = score(w2)
                if sc > bv + 1e-9:
                    bv, bval = sc, v
            if bval != base:
                w[d] = bval
                best = bv
                improved = True
        if not improved:
            steps *= 0.5
        if steps.max() < 2e-3:
            break
    return w, best

def read_lines(p):
    with open(p, encoding='utf-8') as fh:
        return [l.rstrip('\n') for l in fh]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoder', required=True)
    ap.add_argument('--table', required=True)
    ap.add_argument('--lm', required=True)
    ap.add_argument('--tune_src', required=True)
    ap.add_argument('--tune_ref', required=True)
    ap.add_argument('--eval_src')
    ap.add_argument('--eval_ref')
    ap.add_argument('--test_src')
    ap.add_argument('--test_out')
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--beam', type=int, default=50)
    ap.add_argument('--nbest', type=int, default=100)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--dist', type=int, default=4)
    ap.add_argument('--maxlen', type=int, default=7)
    ap.add_argument('--topk', type=int, default=20)
    ap.add_argument('--init', default='0.5,0.2,0.2,0.2,0.2,0.2,-0.5,-0.3,-2.0')
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--weights_out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--fixed_weights', default='')
    ap.add_argument('--deadline', type=float, default=0.0)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    refs = [l.split() for l in read_lines(args.tune_ref)]
    tune_src = read_lines(args.tune_src)
    assert len(refs) == len(tune_src), (len(refs), len(tune_src))
    pool = Pool(refs)
    cmd = [args.decoder, '--table', args.table, '--lm', args.lm, '--serve', '1',
           '--threads', str(args.threads), '--dist', str(args.dist), '--maxlen', str(args.maxlen),
           '--topk', str(args.topk)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                            text=True, bufsize=1)

    def job(w, inp, out, nb, beam, nbest):
        wstr = ','.join('%.6f' % x for x in w)
        proc.stdin.write('%s\t%s\t%s\t%s\t%d\t%d\t%d\n' % (wstr, inp, out, nb, beam, nbest, args.dist))
        proc.stdin.flush()
        resp = proc.stdout.readline().strip()
        if resp != 'DONE':
            raise RuntimeError('decoder failed: ' + resp)

    def bleu_file(hyp_path, ref_list):
        hyps = [l.split() for l in read_lines(hyp_path)]
        tot = np.zeros(9)
        pool_tmp = Pool(ref_list)
        for s, h in enumerate(hyps):
            tot += np.array(pool_tmp.stats_of(h, s), dtype=np.float64)
        return bleu_from_tot(tot, float(sum(len(r) for r in ref_list)))

    if args.fixed_weights:
        w = np.array([float(x) for x in args.fixed_weights.split(',')])
    else:
        w = np.array([float(x) for x in args.init.split(',')])
    log('init weights ' + ','.join('%.3f' % x for x in w))
    for it in range(args.iters):
        if args.deadline and time.time() > args.deadline and it > 0:
            log('tuning deadline reached, stopping after %d iterations' % it)
            break
        t0 = time.time()
        out = os.path.join(args.workdir, 'tune_%d.out' % it)
        nb = os.path.join(args.workdir, 'tune_%d.nbest' % it)
        job(w, args.tune_src, out, nb, args.beam, args.nbest)
        t1 = time.time()
        added = pool.add_nbest(nb)
        b1 = bleu_file(out, refs)
        F, T, M = pool.arrays()
        w, bpool = optimize(F, T, M, pool.reflen, w, rng)
        log('iter %d: decode %.1fs, 1best BLEU(tune) %.2f, new cands %d, pool %d, pooled-opt BLEU %.2f, weights %s, t_opt %.1fs'
            % (it, t1 - t0, b1, added, int(M.sum()), bpool, ','.join('%.3f' % x for x in w), time.time() - t1))
    with open(args.weights_out, 'w') as fh:
        fh.write(','.join('%.6f' % x for x in w) + '\n')
    if args.eval_src and args.eval_ref:
        erefs = read_lines(args.eval_ref)
        out = os.path.join(args.workdir, 'eval.out')
        job(w, args.eval_src, out, '-', args.beam, 1)
        eb = bleu_file(out, [l.split() for l in erefs])
        log('EVAL BLEU %.2f' % eb)
    if args.test_src and args.test_out:
        job(w, args.test_src, args.test_out, '-', args.beam, 1)
        log('test output written to ' + args.test_out)
    proc.stdin.close()
    proc.wait()

if __name__ == '__main__':
    main()
