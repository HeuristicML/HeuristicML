import sys, os, time, pickle, numpy as np
import smt, __main__
__main__.Vocab = smt.Vocab
from sacrebleu.metrics import BLEU
bleu = BLEU(tokenize='none', lowercase=True, smooth_method='none', effective_order=False)
def ev(model, src, ref, W, **kw):
    t = time.time()
    out = smt.translate(model, src, W, **kw)
    b = bleu.corpus_score(out, [ref]).score
    hl = np.mean([len(o.split()) for o in out])
    return b, hl, time.time() - t
if __name__ == '__main__':
    model = pickle.load(open(sys.argv[1] + '.pkl', 'rb'))
    src = smt.read_lines('/data/dev/source.de'); ref = [' '.join(x) for x in smt.read_lines('/data/dev/reference.en')]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    src = src[:n]; ref = ref[:n]
    for spec in sys.argv[3:]:
        W = [float(x) for x in spec.split(',')]
        b, hl, dt = ev(model, src, ref, W)
        print("W=%s  BLEU=%.2f len=%.1f (ref %.1f) t=%.1fs" % (spec, b, hl, np.mean([len(r.split()) for r in ref]), dt), flush=True)
