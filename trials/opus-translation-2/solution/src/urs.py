# Map pairwise swap probabilities from split tokens to unsplit tokens (block averages).
import sys, numpy as np
b, m, o = sys.argv[1:4]
buf = open(b, 'rb').read(); p = 0; out = []
for l in open(m):
    n = int(np.frombuffer(buf, np.int32, 1, p)[0]); p += 4; k = n * (n - 1) // 2
    M = np.zeros((n + 1, n + 1)); iu = np.triu_indices(n, 1)
    M[iu[0] + 1, iu[1] + 1] = np.frombuffer(buf, np.uint8, k, p); p += k
    S = M.cumsum(0).cumsum(1); st = []; en = []; tk = []; c = 0
    for t, x in enumerate(l.split()):
        nb, nu = map(int, x.split(':'))
        for _ in range(nu): st.append(c); en.append(c + nb); tk.append(t)
        c += nb
    st = np.array(st, int); en = np.array(en, int); tk = np.array(tk, int); q = len(st)
    out.append(np.int32(q).tobytes())
    if q > 1:
        A = S[en][:, en] - S[st][:, en] - S[en][:, st] + S[st][:, st]
        ln = (en - st).astype(float); A = A / np.outer(ln, ln); A[tk[:, None] == tk[None, :]] = 0
        out.append(np.clip(np.rint(A), 0, 255).astype(np.uint8)[np.triu_indices(q, 1)].tobytes())
open(o, 'wb').write(b''.join(out))
