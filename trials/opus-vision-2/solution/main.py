import os, sys, time, json
import numpy as np
import features as F, model
t0 = time.time()
def log(*a):
    print('[%6.0fs]' % (time.time() - t0), *a, flush=True)
DATA = os.environ.get('DATA_DIR', '/data'); TEST = os.environ.get('TEST_DIR', '/data/test')
CACHE = os.environ.get('DEV_CACHE')
PASSES = (('sift', 'lcs', 'csift'), ('lbp', 'ssim', 'patch'))
BUDGET = 3000.0

def read(d):
    im = sorted(f for f in os.listdir(d + '/images') if f.endswith('.png'))
    return [d + '/images/' + f for f in im], json.load(open(d + '/captions.json'))

def main():
    P, C = read(DATA + '/train/input'); own = json.load(open(DATA + '/train/owners.json'))
    if os.path.exists(DATA + '/dev/owners.json') and os.path.realpath(TEST) != os.path.realpath(DATA + '/dev/input'):   # development labels only join the final fit
        p, c = read(DATA + '/dev/input'); own += [o + len(P) for o in json.load(open(DATA + '/dev/owners.json'))]; P += p; C += c
    n = len(P); own = np.array(own); Pt, Ct = read(TEST)
    log('fit pictures', n, 'captions', len(C), 'test', len(Pt), len(Ct))
    KS = 0
    for i, types in enumerate(PASSES):
        t1 = time.time()
        fv, gl = F.extract(P + Pt, n, types, i == 0, nproc=int(os.environ.get('NPROC', 4)), log=log)
        for t in types:
            G = F.fv_grams(fv.pop(t))
            for r, w in (('w', 1.0), ('s', 2.0), ('c', 1.0)):
                if CACHE:
                    np.save(f'{CACHE}/G_{t}_{r}.npy', G[r])
                KS = KS + np.float32(w) * model.center(G.pop(r), n)
            log('gram', t)
        if gl is not None:
            for k in F.GLOBALS:
                G = F.global_kernel(gl[k], k, n)
                if CACHE:
                    np.save(f'{CACHE}/G_{k}.npy', G)
                KS = KS + np.float32(0.5) * model.center(G, n)
        del fv, gl
        if i + 1 < len(PASSES) and time.time() - t0 + 1.2 * (time.time() - t1) > BUDGET:
            log('time guard: remaining descriptor families skipped'); break
    K = model.combine([(1.0, KS)], n); del KS
    log('kernel', K.shape)
    if CACHE:
        np.save(CACHE + '/K_main.npy', K)
    finish(K, n, C, own, Ct)
    log('done')

def save(S, shape):
    S = np.asarray(S, np.float32)
    assert S.shape == shape and np.isfinite(S).all()
    np.save('/output/scores.npy', S)

def finish(K, n, C, own, Ct):
    out, sim = model.components(K, n, C, own, Ct, log)
    S = model.blend(out); shape = (len(K) - n, len(Ct))
    save(model.sinkhorn(S * 2.2), shape)          # simple balanced scores first, refined by the joint sampler below
    log('balanced scores written')
    try:
        import joint
        save(joint.infer(S, 0.5 * (sim['u'] + sim['ub']), log=log, chains=128, burn=120), shape)
    except Exception as e:
        log('joint inference failed, balanced scores kept', repr(e))

if __name__ == '__main__':
    main()
