import sys, os, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines
from pipeline import train, train_ibm1, log
from decode import decode_corpus

DEFAULT_W = [0.25, 0.10, 0.20, 0.15, 0.3, 1.0, 0.0, 0.0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', default='/data/train')
    ap.add_argument('--dev_dir', default='/data/dev')
    ap.add_argument('--test_dir', default=os.environ.get('TEST_DIR', '/data/test'))
    ap.add_argument('--out', default='/output/predictions.en')
    ap.add_argument('--train_subset', type=int, default=0)
    ap.add_argument('--dev_subset', type=int, default=0)
    ap.add_argument('--add_dev', type=int, default=1)
    ap.add_argument('--beam', type=int, default=50)
    ap.add_argument('--window', type=int, default=1)
    ap.add_argument('--maxlen', type=int, default=1)
    ap.add_argument('--dec_maxlen', type=int, default=0)
    ap.add_argument('--K', type=int, default=60)
    ap.add_argument('--dict_mode', default='ibm1')
    ap.add_argument('--n1', type=int, default=5)
    ap.add_argument('--nproc', type=int, default=4)
    ap.add_argument('--weights', default='')
    ap.add_argument('--mode', default='decode')
    a = ap.parse_args()
    src = read_lines(a.train_dir + '/source.de'); tgt = read_lines(a.train_dir + '/reference.en')
    dev_src = a.dev_dir + '/source.de'; dev_tgt = a.dev_dir + '/reference.en'
    if a.add_dev and a.mode != 'tune' and os.path.exists(dev_src) and os.path.exists(dev_tgt):
        src = src + read_lines(dev_src); tgt = tgt + read_lines(dev_tgt)
    if a.train_subset:
        src = src[:a.train_subset]; tgt = tgt[:a.train_subset]
    if a.dict_mode == 'ibm1':
        M = train_ibm1(src, tgt, K=a.K, n1=a.n1)
    else:
        M = train(src, tgt, maxlen=a.maxlen, K=a.K)
    w = DEFAULT_W if not a.weights else [float(x) for x in a.weights.split(',')]
    if a.mode == 'tune':
        import tune
        dsrc = read_lines(a.dev_dir + '/source.de'); dtgt = read_lines(a.dev_dir + '/reference.en')
        if a.dev_subset:
            dsrc = dsrc[:a.dev_subset]; dtgt = dtgt[:a.dev_subset]
        tune.tune(M, dsrc, dtgt, w, a)
        return
    tsrc = read_lines(a.test_dir + '/source.de')
    t0 = time.time()
    dml = a.dec_maxlen if a.dec_maxlen > 0 else a.maxlen
    hyp = decode_corpus(M, tsrc, w, beam=a.beam, window=a.window, maxlen=dml, nproc=a.nproc)
    log(f'decoded {len(tsrc)} sentences in {time.time()-t0:.1f}s')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for h in hyp:
            if not h.strip():
                h = '.'
            f.write(h + '\n')
    log('done')

if __name__ == '__main__':
    main()
