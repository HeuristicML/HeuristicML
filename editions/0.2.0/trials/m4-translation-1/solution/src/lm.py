import numpy as np
from numba import njit
from hashing import mix, hash_rows, ht_build3
import numba

@njit(inline='always')
def lm_score(h, w, lk, lv, lb, lm, log_unk):
    score = 0.0
    for order in range(5, 0, -1):
        ch = np.uint64(0)
        for k in range(order - 2, -1, -1):
            ch = mix(ch, np.uint64((h >> np.uint64(16 * k)) & np.uint64(0xFFFF)))
        key = np.int64(mix(ch, np.uint64(w)))
        keys = lk[order - 1]
        mask = lm[order - 1]
        j = np.uint64(key) & mask
        found = False
        while True:
            k2 = keys[j]
            if k2 == key:
                found = True
                break
            if k2 == 0:
                break
            j = (j + np.uint64(1)) & mask
        if found:
            return score + lv[order - 1][j]
        if order > 1:
            ck = np.int64(ch)
            keys = lk[order - 2]
            mask = lm[order - 2]
            j = np.uint64(ck) & mask
            while True:
                k2 = keys[j]
                if k2 == ck:
                    score += lb[order - 2][j]
                    break
                if k2 == 0:
                    break
                j = (j + np.uint64(1)) & mask
    return score + log_unk

def build_lm(flat, order=5, D=0.75, vocab_size=65536, log=print):
    # flat: int32 tokens of all sentences padded with (order-1) BOS and ending with EOS
    T = len(flat)
    uniq_keys = []
    logp = []
    bo = []
    n = len(flat)
    for o in range(1, order + 1):
        rows = np.lib.stride_tricks.sliding_window_view(flat, o)
        hs = np.empty(len(rows), np.int64)
        hash_rows(rows, hs)
        u, idx, cnt = np.unique(hs, return_index=True, return_counts=True)
        urows = rows[idx]
        if o == 1:
            cnt_f = cnt.astype(np.float64)
            # continuation counts from bigrams
            b = np.lib.stride_tricks.sliding_window_view(flat, 2)
            bh = np.empty(len(b), np.int64)
            hash_rows(b, bh)
            bu, bidx = np.unique(bh, return_index=True)
            brows = b[bidx]
            cont = np.bincount(brows[:, 1], minlength=vocab_size).astype(np.float64)
            tot = cont.sum()
            lp = np.log(np.maximum(cont, 1e-9) / tot)
            lp[0] = np.log(1.0 / (tot + 1000.0))
            logp.append(lp)
            uniq_keys.append(u)
            bo.append(np.zeros(len(u), np.float32))
        else:
            c = cnt.astype(np.float64)
            ch = np.empty(len(u), np.int64)
            hash_rows(urows[:, :-1], ch)
            cu, cinv, ccnt = np.unique(ch, return_inverse=True, return_counts=True)
            prev_keys = uniq_keys[o - 2]
            pos = np.searchsorted(prev_keys, cu)
            ch_cnt = cnt_f_prev[pos]
            # log p for n-grams
            posn = np.searchsorted(prev_keys, ch)
            chn = cnt_f_prev[posn]
            lp = np.log(np.maximum(c - D, 0.0) / chn)
            logp.append(lp)
            uniq_keys.append(u)
            bo.append(np.zeros(len(u), np.float32))
            # backoff weights for contexts stored in previous table
            bprev = bo[o - 2]
            bprev[pos] = D * ccnt / ch_cnt
        cnt_f_prev = cnt.astype(np.float64)
        log(f'  lm order {o}: {len(u)} ngrams')
    lk = numba.typed.List(); lv = numba.typed.List(); lb = numba.typed.List(); lm = numba.typed.List()
    for o in range(order):
        cap = 1
        while cap < 2 * len(uniq_keys[o]):
            cap *= 2
        k, v1, v2 = ht_build3(uniq_keys[o], logp[o].astype(np.float32), bo[o].astype(np.float32), len(uniq_keys[o]), cap)
        lk.append(k); lv.append(v1); lb.append(v2); lm.append(np.uint64(cap - 1))
    return lk, lv, lb, lm
