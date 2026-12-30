import sys, pickle, numpy as np, time
import smt, __main__
from sacrebleu.metrics import BLEU
__main__.Vocab = smt.Vocab
bleu = BLEU(tokenize='none', lowercase=True, smooth_method='none', effective_order=False)
model = pickle.load(open(sys.argv[1] + '.pkl', 'rb'))
n = int(sys.argv[2]); iters = int(sys.argv[3]); beam = int(sys.argv[4]) if len(sys.argv) > 4 else 24
src = smt.read_lines('/data/dev/source.de')[:n]
ref = [' '.join(x) for x in smt.read_lines('/data/dev/reference.en')[:n]]
best = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else '1.0,0.2,0.2,0.2,0.2,0.0,2.0,0.3,-4.0,-6.0,0.0').split(',')]
def ev(W):
    out = smt.translate(model, src, W, beam=beam)
    return bleu.corpus_score(out, [ref]).score, np.mean([len(o.split()) for o in out])
t0 = time.time()
bb, bl = ev(best)
print('start BLEU %.2f len %.1f' % (bb, bl), flush=True)
rng = np.random.default_rng(12345)
sig = np.array([0.15, 0.08, 0.08, 0.08, 0.08, 0.05, 0.5, 0.15, 1.0, 1.0, 0.3])
for it in range(iters):
    W = list(np.array(best) + rng.normal(0, sig))
    W[0] = max(W[0], 0.3); W[6] = min(max(W[6], 0.0), 6.0)
    for j in (1, 2, 3, 4): W[j] = max(W[j], 0.0)
    W[8] = min(W[8], -0.5); W[9] = min(W[9], -1.0)
    b, l = ev(W)
    if b > bb:
        bb, bl, best = b, l, W
        print('it %d BLEU %.2f len %.1f W=%s (%.0fs)' % (it, b, l, ','.join('%.3f' % x for x in W), time.time() - t0), flush=True)
    if (it + 1) % 10 == 0:
        sig *= 0.8
        print('  [it %d best %.2f sig %.3f]' % (it + 1, bb, sig[0]), flush=True)
print('FINAL BLEU %.2f len %.1f W=%s' % (bb, bl, ','.join('%.4f' % x for x in best)))
