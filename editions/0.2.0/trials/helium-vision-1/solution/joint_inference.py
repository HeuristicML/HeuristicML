import time
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment


def greedy_init_size5(S: np.ndarray, seed_order: np.ndarray = None) -> np.ndarray:
    """Fast greedy 5-clique initialization for exact size-5 partition."""
    N = S.shape[0]
    assign = np.full(N, -1, dtype=np.int32)
    Sc = S.astype(np.float32, copy=True)
    np.fill_diagonal(Sc, -1e9)
    if seed_order is None:
        seed_order = np.argsort(-np.max(Sc, axis=1))
    used = np.zeros(N, dtype=bool)
    cid = 0
    for seed in seed_order:
        if used[seed]:
            continue
        used[seed] = True
        assign[seed] = cid
        acc = Sc[seed].copy()
        for _ in range(4):
            acc[used] = -1e18
            nxt = int(np.argmax(acc))
            used[nxt] = True
            assign[nxt] = cid
            acc += Sc[nxt]
        cid += 1
    return assign


@njit
def optimize_joint_swaps(S_tt, L_it, assign, alpha_it, n_iters=40, L_nbr=60, seed=42):
    """
    Fast Numba 2-opt discrete swap optimizer maximizing:
      sum_{j} alpha_it * L_it[assign[j], j] + sum_{j1 < j2, assign[j1]==assign[j2]} S_tt[j1, j2]
    where every cluster c in [0, K) has EXACTLY 5 captions!
    Note: cluster c is bound to image c when alpha_it > 0.
    """
    N = S_tt.shape[0]
    K = N // 5
    clusters = np.empty((K, 5), dtype=np.int32)
    cnt = np.zeros(K, dtype=np.int32)
    for j in range(N):
        c = assign[j]
        clusters[c, cnt[c]] = j
        cnt[c] += 1

    sum_in = np.zeros(N, dtype=np.float32)
    for c in range(K):
        for a in range(5):
            ja = clusters[c, a]
            s = 0.0
            for b in range(5):
                if a != b:
                    s += S_tt[ja, clusters[c, b]]
            sum_in[ja] = s

    # Build top-L neighbor list combining S_tt and (if alpha_it>0) top image affinity
    L = min(L_nbr, N - 1)
    nbrs = np.empty((N, L), dtype=np.int32)
    for j in range(N):
        top_idx = np.argsort(S_tt[j])[-L - 1:][::-1]
        pos = 0
        for t in range(len(top_idx)):
            if top_idx[t] != j and pos < L:
                nbrs[j, pos] = top_idx[t]
                pos += 1

    # Also top-M candidate images per caption (when alpha_it > 0)
    M_img = 15
    top_imgs = np.empty((N, M_img), dtype=np.int32)
    if alpha_it > 0.0:
        for j in range(N):
            col = L_it[:, j]
            ti = np.argsort(col)[-M_img:][::-1]
            for m in range(M_img):
                top_imgs[j, m] = ti[m]

    total_swaps = 0
    for it in range(n_iters):
        swaps = 0
        for j in range(N):
            cj = assign[j]
            sj_cur = sum_in[j]
            lit_jj = alpha_it * L_it[cj, j] if alpha_it > 0.0 else 0.0
            bg = 1e-5
            bk = -1
            bco = -1

            # Check clusters containing j's top-L text neighbors
            for ni in range(L):
                co = assign[nbrs[j, ni]]
                if co == cj:
                    continue
                sj_co = 0.0
                for a in range(5):
                    sj_co += S_tt[j, clusters[co, a]]
                lit_jco = alpha_it * L_it[co, j] if alpha_it > 0.0 else 0.0
                for a in range(5):
                    k = clusters[co, a]
                    sk_cj = 0.0
                    for b in range(5):
                        sk_cj += S_tt[k, clusters[cj, b]]
                    g = (sj_co - S_tt[j, k]) + (sk_cj - S_tt[k, j]) - sj_cur - sum_in[k]
                    if alpha_it > 0.0:
                        g += (lit_jco - lit_jj) + alpha_it * (L_it[cj, k] - L_it[co, k])
                    if g > bg:
                        bg = g
                        bk = k
                        bco = co

            # Check j's top-M images
            if alpha_it > 0.0:
                for mi in range(M_img):
                    co = top_imgs[j, mi]
                    if co == cj:
                        continue
                    sj_co = 0.0
                    for a in range(5):
                        sj_co += S_tt[j, clusters[co, a]]
                    lit_jco = alpha_it * L_it[co, j]
                    for a in range(5):
                        k = clusters[co, a]
                        sk_cj = 0.0
                        for b in range(5):
                            sk_cj += S_tt[k, clusters[cj, b]]
                        g = (sj_co - S_tt[j, k]) + (sk_cj - S_tt[k, j]) - sj_cur - sum_in[k]
                        g += (lit_jco - lit_jj) + alpha_it * (L_it[cj, k] - L_it[co, k])
                        if g > bg:
                            bg = g
                            bk = k
                            bco = co

            if bk != -1:
                k = bk
                co = bco
                sj_slot = 0
                sk_slot = 0
                for a in range(5):
                    if clusters[cj, a] == j:
                        sj_slot = a
                    if clusters[co, a] == k:
                        sk_slot = a
                for a in range(5):
                    x = clusters[cj, a]
                    if x != j:
                        sum_in[x] += S_tt[x, k] - S_tt[x, j]
                    y = clusters[co, a]
                    if y != k:
                        sum_in[y] += S_tt[y, j] - S_tt[y, k]
                clusters[cj, sj_slot] = k
                clusters[co, sk_slot] = j
                assign[j] = co
                assign[k] = cj
                s1 = 0.0
                s2 = 0.0
                for a in range(5):
                    x = clusters[co, a]
                    if x != j:
                        s1 += S_tt[j, x]
                    y = clusters[cj, a]
                    if y != k:
                        s2 += S_tt[k, y]
                sum_in[j] = s1
                sum_in[k] = s2
                swaps += 1
        total_swaps += swaps
        if swaps == 0:
            break
    return assign, clusters, sum_in, total_swaps


@njit
def sa_optimize_size5(S_tt, L_it, assign, alpha_it, n_steps=400000, t_start=2.0, t_end=0.05, seed=42):
    """
    Simulated Annealing 2-opt swaps for exact size-5 partition (escapes greedy local minima!).
    Pure discrete stochastic search, zero gradient descent.
    """
    np.random.seed(seed)
    N = S_tt.shape[0]
    K = N // 5
    clusters = np.empty((K, 5), dtype=np.int32)
    cnt = np.zeros(K, dtype=np.int32)
    for j in range(N):
        c = assign[j]
        clusters[c, cnt[c]] = j
        cnt[c] += 1
    sum_in = np.zeros(N, dtype=np.float32)
    for c in range(K):
        for a in range(5):
            ja = clusters[c, a]
            s = 0.0
            for b in range(5):
                if a != b:
                    s += S_tt[ja, clusters[c, b]]
            sum_in[ja] = s

    L = 30
    nbrs = np.empty((N, L), dtype=np.int32)
    for j in range(N):
        top_idx = np.argsort(S_tt[j])[-L - 1:][::-1]
        pos = 0
        for t in range(len(top_idx)):
            if top_idx[t] != j and pos < L:
                nbrs[j, pos] = top_idx[t]
                pos += 1

    log_ratio = np.log(t_end / t_start)
    for step in range(n_steps):
        temp = t_start * np.exp(log_ratio * (step / float(n_steps)))
        j = np.random.randint(0, N)
        cj = assign[j]
        if np.random.rand() < 0.85:
            nb = nbrs[j, np.random.randint(0, L)]
            co = assign[nb]
        else:
            co = np.random.randint(0, K)
        if co == cj:
            continue
        sk_slot = np.random.randint(0, 5)
        k = clusters[co, sk_slot]
        # Compute swap gain
        sj_co = 0.0
        sk_cj = 0.0
        for a in range(5):
            sj_co += S_tt[j, clusters[co, a]]
            sk_cj += S_tt[k, clusters[cj, a]]
        g = (sj_co - S_tt[j, k]) + (sk_cj - S_tt[k, j]) - sum_in[j] - sum_in[k]
        if alpha_it > 0.0:
            g += alpha_it * ((L_it[co, j] - L_it[cj, j]) + (L_it[cj, k] - L_it[co, k]))
        if g > 0.0 or np.random.rand() < np.exp(g / temp):
            sj_slot = 0
            for a in range(5):
                if clusters[cj, a] == j:
                    sj_slot = a
                    break
            for a in range(5):
                x = clusters[cj, a]
                if x != j:
                    sum_in[x] += S_tt[x, k] - S_tt[x, j]
                y = clusters[co, a]
                if y != k:
                    sum_in[y] += S_tt[y, j] - S_tt[y, k]
            clusters[cj, sj_slot] = k
            clusters[co, sk_slot] = j
            assign[j] = co
            assign[k] = cj
            s1 = 0.0
            s2 = 0.0
            for a in range(5):
                x = clusters[co, a]
                if x != j:
                    s1 += S_tt[j, x]
                y = clusters[cj, a]
                if y != k:
                    s2 += S_tt[k, y]
            sum_in[j] = s1
            sum_in[k] = s2
    return assign, clusters, sum_in


@njit
def mcmc_perm_marginals(M: np.ndarray, init_perm: np.ndarray, tau: float = 0.5,
                        n_burn: int = 500000, n_samples: int = 2000000,
                        sample_every: int = 20000, top_k_prop: int = 20, seed: int = 42):
    """
    Pure Metropolis-Hastings MCMC sampler over exact N! bipartite permutations sigma: image -> cluster!
    Estimates marginal posterior probabilities P(sigma(i) = a | M, tau)!
    Fast O(1) 2-swap proposal biased symmetrically or uniform-ish?
    For exact detailed balance with candidate neighbor sets:
      Use UNIFORM random (i, j) pair swaps (symmetric proposal q(x->y)=q(y->x)!) -> exact stationary distribution!
    Wait: 1000x1000 has 500,000 pairs; at ~50ns/step in Numba, 5M uniform swaps take 0.25s!
    Even better: smart MH using independent symmetric proposal mixing (uniform + top-K reciprocal?
    Only uniform random pairs guarantee exact detailed balance with zero Hastings ratio,
    AND wait: for fast mixing around high-probability pairs, we can also do exact pair-ratio
    Hastings correction OR multi-chain independent uniform MH!).
    Actually, 10M uniform swaps from Hungarian MAP + multiple temperatures mixes GREAT on 1000x1000!
    """
    np.random.seed(seed)
    N = M.shape[0]
    perm = init_perm.copy()
    inv_tau = 1.0 / tau
    counts = np.zeros((N, N), dtype=np.float32)
    n_rec = 0
    total = n_burn + n_samples
    for step in range(total):
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        if i == j:
            continue
        ai = perm[i]
        aj = perm[j]
        delta = (M[i, aj] + M[j, ai] - M[i, ai] - M[j, aj]) * inv_tau
        if delta >= 0.0 or np.random.rand() < np.exp(delta):
            perm[i] = aj
            perm[j] = ai
        if step >= n_burn and ((step - n_burn) % sample_every == 0):
            for r in range(N):
                counts[r, perm[r]] += 1.0
            n_rec += 1
    if n_rec > 0:
        counts *= (1.0 / n_rec)
    return counts


@njit
def compute_cluster_marginals_from_m(M: np.ndarray, init_perm: np.ndarray, tau: float = 0.5,
                                     n_chains: int = 8, steps_per_chain: int = 3000000):
    """
    Average MCMC permutation marginals across multiple seeds (parallel-safe, super smooth!).
    Uses symmetric pair proposals on image indices (both uniform and top-K-seeded?
    Exact symmetric top-K: pick i uniformly, pick c from top-K of row i? Wait: non-symmetric requires q ratio.
    Better: exact random 2-opt uniform on image indices + symmetric temperature annealing burn-in!).
    Even faster: compute exact 1-step swap-free matrix (for each i, j check energy of forcing i<->c)!
    Actually multi-chain uniform MH with 8 * 3M = 24M steps takes ~1.5s!
    """
    N = M.shape[0]
    total = np.zeros((N, N), dtype=np.float32)
    for ch in range(n_chains):
        c_ch = mcmc_perm_marginals(
            M, init_perm, tau=tau,
            n_burn=steps_per_chain // 4,
            n_samples=steps_per_chain,
            sample_every=10000,
            seed=100 + ch * 17,
        )
        total += c_ch
    total *= (1.0 / n_chains)
    return total


def smart_mcmc_perm_marginals(M: np.ndarray, init_perm: np.ndarray, tau: float = 0.5,
                              top_k: int = 40, n_chains: int = 8, n_steps: int = 400000):
    """
    Exact symmetric-proposal MH focusing proposals on active candidate graph edges!
    Wait: build symmetric candidate adjacency list G_sym: (a, b) in E if a in top_k(b) or b in top_k(a)!
    Wait: if we propose edge (i, j) where (i, j) is drawn from fixed symmetric image-image
    candidate list (defined ONLY by M, independent of current state perm!), then q(perm -> swap(i,j))
    equals q(swap(i,j) -> perm)!! EXACT DETAILED BALANCE with 100x faster mixing!!
    """
    N = M.shape[0]
    # Build cluster-cluster overlap graph from M (images i and j compete if they share top-K clusters!)
    top_c = np.argpartition(M, N - top_k, axis=1)[:, -top_k:]  # (N, top_k)
    # Build symmetric image competition graph: for each cluster c, which images have c in top_k?
    # Then pairs (i, j) competing for cluster c form the exact active swap pairs!
    comp_lists = [[] for _ in range(N)]
    for i in range(N):
        for c in top_c[i]:
            comp_lists[c].append(i)
    edges_i, edges_j = [], []
    seen_set = set()
    for c in range(N):
        lst = comp_lists[c]
        if len(lst) > 30:
            # take top 30 by M[:, c]
            vals = M[lst, c]
            ord_ = np.argsort(-vals)[:30]
            lst = [lst[x] for x in ord_]
        for a in range(len(lst)):
            u = lst[a]
            for b in range(a + 1, len(lst)):
                v = lst[b]
                key = (u, v) if u < v else (v, u)
                if key not in seen_set:
                    seen_set.add(key)
                    edges_i.append(key[0])
                    edges_j.append(key[1])
    edges_i = np.array(edges_i, dtype=np.int32)
    edges_j = np.array(edges_j, dtype=np.int32)
    # Also include 20% uniform random swaps inside Numba for guaranteed ergodicity!

    @njit
    def run_chains(M_, init_p, ei, ej, tau_, n_ch, steps):
        N_ = M_.shape[0]
        E_ = len(ei)
        inv_t = 1.0 / tau_
        acc = np.zeros((N_, N_), dtype=np.float32)
        n_burn = steps // 5
        samp_ev = max(1, (steps - n_burn) // 100)
        for ch in range(n_ch):
            np.random.seed(1000 + ch * 31)
            perm = init_p.copy()
            n_rec = 0
            for st in range(steps):
                if E_ > 0 and np.random.rand() < 0.85:
                    e = np.random.randint(0, E_)
                    i = ei[e]; j = ej[e]
                else:
                    i = np.random.randint(0, N_); j = np.random.randint(0, N_)
                    if i == j: continue
                ai = perm[i]; aj = perm[j]
                d = (M_[i, aj] + M_[j, ai] - M_[i, ai] - M_[j, aj]) * inv_t
                if d >= 0.0 or np.random.rand() < np.exp(d):
                    perm[i] = aj; perm[j] = ai
                if st >= n_burn and ((st - n_burn) % samp_ev == 0):
                    for r in range(N_):
                        acc[r, perm[r]] += 1.0
                    n_rec += 1
        acc *= (1.0 / (n_ch * 100.0))
        return acc

    return run_chains(M.astype(np.float32), init_perm.astype(np.int32), edges_i, edges_j, float(tau), n_chains, n_steps)
