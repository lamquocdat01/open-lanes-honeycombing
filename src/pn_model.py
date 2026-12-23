"""PN-1 rule: K, L, W of a lot from its size n and its source.
line lot: trips of s pallets to one block (block change with prob p), m tiers per trip, tiers drawn uniformly without repeat from a set of c tiers per block
          that is fixed for the lot (c non-integer: floor/ceil per block); with prob e a pick leaves the set and the new tier joins it (e = 0 in the base rule).
off lot : pallets one by one; into one of the lot's open lanes with prob r1 (one open) or r2 (two or more), else a new lane in a random slot without an open lane.
One open lane per slot; block 1 depth 10 or 20 (prob 1/2 per slot), block 2: 21, block 3: 20. Out per lot: W at nc, lanes opened, open at end, peak K, median K, W at n."""
import numpy as np, numba as nb
T, B = 9, 3
@nb.njit(cache=True)
def rs(x):
    f = int(np.floor(x)); return f+(1 if np.random.random() < x-f else 0)
@nb.njit(cache=True)
def lot(n, nc, off, s, m, p, c, e, r1, r2, out):
    x = np.zeros((B, T), np.int64); D = np.zeros((B, T), np.int64); D[1] = 21; D[2] = 20
    for t in range(T): D[0, t] = 10 if np.random.random() < .5 else 20
    S = np.zeros((B, T), np.bool_)
    for b in range(B):
        k = min(T, rs(c)); a = np.random.permutation(T)
        for t in a[:k]: S[b, t] = True
    hist = np.zeros(B*T+2, np.int64); L = O = pk = i = W = Wc = 0; b = np.random.randint(B); first = True; ts = np.zeros(T, np.int64); dr = np.zeros(T, np.int64); ch = np.zeros(T, np.bool_)
    while i < n:
        if off:
            go = O > 0 and (O == B*T or np.random.random() < (r1 if O == 1 else r2)); k = np.random.randint(O if go else B*T-O); bb = 0; h = 1; dr[0] = 1
            for q in range(B*T):
                if (x[q//T, q%T] > 0) == go:
                    if k == 0: bb = q//T; ts[0] = q%T; break
                    k -= 1
        else:
            if not first and np.random.random() < p: b = (b+1+np.random.randint(B-1)) % B
            first = False; bb = b; h = rs(m); ch[:] = False
            for j in range(h):
                inn = 0; ou = 0
                for t in range(T):
                    if not ch[t]:
                        if S[b, t]: inn += 1
                        else: ou += 1
                leave = ou > 0 and (inn == 0 or (e > 0 and np.random.random() < e)); k = np.random.randint(ou if leave else inn)
                for t in range(T):
                    if not ch[t] and S[b, t] != leave:
                        if k == 0: ts[j] = t; break
                        k -= 1
                ch[ts[j]] = True; S[b, ts[j]] = True; dr[j] = rs(s/m)
        for j in range(h):
            t = ts[j]; d = D[bb, t]
            for _ in range(dr[j]):
                if i >= n: break
                hist[O] += 1; i += 1
                if x[bb, t] == 0: L += 1; O += 1; W += d
                x[bb, t] += 1; W -= 1
                if x[bb, t] == d: x[bb, t] = 0; O -= 1
                if O > pk: pk = O
                if i == nc: Wc = W
    a = 0; lo = hi = -1
    for k in range(len(hist)):
        a += hist[k]
        if lo < 0 and a >= (n+1)//2: lo = k
        if a >= n//2+1: hi = k; break
    out[0] = Wc; out[1] = L; out[2] = O; out[3] = max(pk, 1); out[4] = (lo+hi)/2; out[5] = W
@nb.njit(parallel=True, cache=True)
def _sim(n, nc, off, R, P, seed):
    N = len(n); o = np.zeros((N, R, 6))
    for j in nb.prange(N):
        np.random.seed(seed*100003+j)
        for r in range(R): lot(n[j], nc[j], off[j], P[0], P[1], P[2], P[3], P[4], P[5], P[6], o[j, r])
    return o
def sim(n, nc, off, P, R=1000, seed=1):
    """P: dict s m p c e r1 r2 -> array (lots, R, 6)"""
    return _sim(np.asarray(n, np.int64), np.asarray(nc, np.int64), np.asarray(off, np.bool_), R, np.array([P[k] for k in ('s','m','p','c','e','r1','r2')], float), seed)
