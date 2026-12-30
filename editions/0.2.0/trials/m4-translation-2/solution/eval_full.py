import sys, pickle, numpy as np, time
import smt, __main__
from sacrebleu.metrics import BLEU
__main__.Vocab = smt.Vocab
bleu = BLEU(tokenize='none', lowercase=True, smooth_method='none', effective_order=False)
model = pickle.load(open(sys.argv[1] + '.pkl', 'rb'))
n = int(sys.argv[2]); beam = int(sys.argv[3])
W = [float(x) for x in sys.argv[4].split(',')]
kw = {}
if len(sys.argv) > 5: kw['thresh'] = float(sys.argv[5])
src = smt.read_lines('/data/dev/source.de')[:n]
ref = [' '.join(x) for x in smt.read_lines('/data/dev/reference.en')[:n]]
t = time.time()
out = smt.translate(model, src, W, beam=beam, max_len=model['lm'].get('max_len', 6), **kw)
b = bleu.corpus_score(out, [ref]).score
print('BLEU %.2f len %.1f (ref %.1f) beam %d t=%.0fs W=%s' % (b, np.mean([len(o.split()) for o in out]), np.mean([len(r.split()) for r in ref]), beam, time.time()-t, sys.argv[4]), flush=True)
