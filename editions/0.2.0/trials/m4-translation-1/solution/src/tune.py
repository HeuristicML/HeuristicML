import numpy as np, time
from decode import decode_corpus
import sacrebleu

def bleu(hyp, ref):
    return sacrebleu.corpus_bleu(hyp, [ref], tokenize='none', lowercase=True, smooth_method='none', force=True).score

def bleu_s(hyp, ref):
    return sacrebleu.corpus_bleu(hyp, [ref], tokenize='none', lowercase=True).score

def rerank(nb, w, ref, smooth=False):
    hyp = []
    for item in nb:
        lst = item[1]
        if not lst:
            hyp.append(item[0])
            continue
        F = np.array([f for _, f in lst])
        s = F @ w
        hyp.append(' '.join(lst[int(np.argmax(s))][0]))
    return bleu_s(hyp, ref) if smooth else bleu(hyp, ref)

def tune_weights(nb, ref, w0, log=print, rounds=3):
    w = np.array(w0, np.float64)
    best = rerank(nb, w, ref, smooth=True)
    log(f'  start {np.round(w, 3).tolist()} -> {best:.2f}')
    n = len(w)
    for rnd in range(rounds):
        improved = False
        for i in range(n):
            cur = w[i]
            cands = set()
            for m in (0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0):
                cands.add(round(cur * m, 4))
            for d in (-2.0, -1.0, -0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 1.0):
                cands.add(round(cur + d, 4))
            for v in sorted(cands):
                w2 = w.copy(); w2[i] = v
                sc = rerank(nb, w2, ref, smooth=True)
                if sc > best + 1e-6:
                    best = sc; w = w2; improved = True
            if w[i] != cur:
                log(f'  round {rnd} w[{i}] {cur:.3f} -> {w[i]:.3f}  score {best:.2f}')
        if not improved:
            break
    log(f'  tuned {np.round(w, 3).tolist()} -> {best:.2f}')
    return w, best

def tune(M, dsrc, dtgt, w0, a):
    from pipeline import log
    w = np.array(w0, np.float64)
    t0 = time.time()
    res = decode_corpus(M, dsrc, w, beam=a.beam, window=a.window, maxlen=a.maxlen, nproc=a.nproc, nbest=100)
    log(f'n-best generated in {time.time()-t0:.1f}s; top1 BLEU={bleu([r[0] for r in res], dtgt):.2f}')
    w, best = tune_weights(res, dtgt, w, log)
    return w
